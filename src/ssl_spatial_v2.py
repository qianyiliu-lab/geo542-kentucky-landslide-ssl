"""VICReg and SimSiam objectives for the Kentucky spatial-v2 dual-view encoder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from src.models_resnet18 import DualViewResNet18Encoder


class DualViewRepresentationBackbone(nn.Module):
    """Shared ResNet-18 encoder plus a symmetric local/global fusion MLP."""

    def __init__(self, in_channels: int = 15, hidden_dim: int = 512) -> None:
        super().__init__()
        self.encoder = DualViewResNet18Encoder(
            in_channels=in_channels,
            small_input_stem=True,
        )
        self.fusion = nn.Sequential(
            nn.Linear(1024, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, local_x: torch.Tensor, global_x: torch.Tensor) -> torch.Tensor:
        local_feature = self.encoder(local_x)
        global_feature = self.encoder(global_x)
        return self.fusion(torch.cat((local_feature, global_feature), dim=1))


def _projector(input_dim: int, hidden_dim: int, output_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim, bias=False),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(inplace=True),
        nn.Linear(hidden_dim, hidden_dim, bias=False),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(inplace=True),
        nn.Linear(hidden_dim, output_dim, bias=False),
    )


class DualViewVICRegModel(nn.Module):
    def __init__(
        self,
        in_channels: int = 15,
        representation_dim: int = 512,
        projection_dim: int = 512,
    ) -> None:
        super().__init__()
        self.backbone = DualViewRepresentationBackbone(in_channels, representation_dim)
        self.projector = _projector(representation_dim, 1024, projection_dim)

    @property
    def encoder(self) -> DualViewResNet18Encoder:
        return self.backbone.encoder

    def forward(self, local_x: torch.Tensor, global_x: torch.Tensor) -> dict[str, torch.Tensor]:
        representation = self.backbone(local_x, global_x)
        return {"h": representation, "z": self.projector(representation)}


def off_diagonal(matrix: torch.Tensor) -> torch.Tensor:
    n_rows, n_cols = matrix.shape
    if n_rows != n_cols:
        raise ValueError("Covariance matrix must be square.")
    return matrix.flatten()[:-1].view(n_rows - 1, n_rows + 1)[:, 1:].flatten()


def vicreg_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    *,
    invariance_weight: float = 25.0,
    variance_weight: float = 25.0,
    covariance_weight: float = 1.0,
    gamma: float = 1.0,
    epsilon: float = 1e-4,
) -> dict[str, torch.Tensor]:
    """Canonical VICReg invariance, variance, and covariance objective."""

    if z1.shape != z2.shape or z1.ndim != 2:
        raise ValueError("VICReg embeddings must have matching (batch, feature) shape.")
    invariance = F.mse_loss(z1, z2)
    z1_centered = z1 - z1.mean(dim=0)
    z2_centered = z2 - z2.mean(dim=0)
    std1 = torch.sqrt(z1_centered.var(dim=0, unbiased=False) + epsilon)
    std2 = torch.sqrt(z2_centered.var(dim=0, unbiased=False) + epsilon)
    variance = 0.5 * (F.relu(gamma - std1).mean() + F.relu(gamma - std2).mean())
    denominator = max(z1.shape[0] - 1, 1)
    covariance1 = (z1_centered.T @ z1_centered) / denominator
    covariance2 = (z2_centered.T @ z2_centered) / denominator
    covariance = (
        off_diagonal(covariance1).pow(2).sum() / z1.shape[1]
        + off_diagonal(covariance2).pow(2).sum() / z2.shape[1]
    )
    total = (
        invariance_weight * invariance
        + variance_weight * variance
        + covariance_weight * covariance
    )
    return {
        "loss": total,
        "invariance_loss": invariance,
        "variance_loss": variance,
        "covariance_loss": covariance,
        "embedding_std": 0.5 * (std1.mean() + std2.mean()),
    }


class DualViewSimSiamModel(nn.Module):
    def __init__(
        self,
        in_channels: int = 15,
        representation_dim: int = 512,
        projection_dim: int = 512,
        predictor_dim: int = 256,
    ) -> None:
        super().__init__()
        self.backbone = DualViewRepresentationBackbone(in_channels, representation_dim)
        self.projector = _projector(representation_dim, 1024, projection_dim)
        self.predictor = nn.Sequential(
            nn.Linear(projection_dim, predictor_dim, bias=False),
            nn.BatchNorm1d(predictor_dim),
            nn.ReLU(inplace=True),
            nn.Linear(predictor_dim, projection_dim),
        )

    @property
    def encoder(self) -> DualViewResNet18Encoder:
        return self.backbone.encoder

    def forward(self, local_x: torch.Tensor, global_x: torch.Tensor) -> dict[str, torch.Tensor]:
        representation = self.backbone(local_x, global_x)
        projection = self.projector(representation)
        prediction = self.predictor(projection)
        return {"h": representation, "z": projection, "p": prediction}


def negative_cosine_similarity(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return -F.cosine_similarity(prediction, target.detach(), dim=1).mean()


def simsiam_loss(
    prediction1: torch.Tensor,
    projection1: torch.Tensor,
    prediction2: torch.Tensor,
    projection2: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Symmetric SimSiam objective with stop-gradient targets."""

    forward = negative_cosine_similarity(prediction1, projection2)
    reverse = negative_cosine_similarity(prediction2, projection1)
    total = 0.5 * (forward + reverse)
    normalized = F.normalize(torch.cat((projection1, projection2), dim=0), dim=1)
    feature_std = normalized.std(dim=0, unbiased=False).mean()
    return {
        "loss": total,
        "forward_negative_cosine": forward,
        "reverse_negative_cosine": reverse,
        "predictor_target_similarity": -total,
        "embedding_spread": feature_std,
    }


def extract_ssl_encoder_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return the shared ResNet encoder only, independent of pretext heads."""

    encoder = getattr(model, "encoder", None)
    if encoder is None:
        raise ValueError("SSL model does not expose a shared encoder.")
    return {name: tensor.detach().cpu() for name, tensor in encoder.state_dict().items()}


@dataclass(frozen=True)
class SSLPairBatch:
    local_view1: torch.Tensor
    global_view1: torch.Tensor
    local_view2: torch.Tensor
    global_view2: torch.Tensor

    @classmethod
    def from_mapping(cls, batch: dict[str, Any], device: torch.device) -> "SSLPairBatch":
        return cls(
            local_view1=batch["local_view1"].to(device, non_blocking=True),
            global_view1=batch["global_view1"].to(device, non_blocking=True),
            local_view2=batch["local_view2"].to(device, non_blocking=True),
            global_view2=batch["global_view2"].to(device, non_blocking=True),
        )

