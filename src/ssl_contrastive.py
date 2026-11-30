"""SimCLR-style contrastive SSL utilities for 14-channel raster patches."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn.functional as F
from torch import nn

from src.models_resnet18 import (
    DualViewResNet18Encoder,
    create_resnet18_encoder_for_contrastive,
)
from src.patch_dataset import (
    DEFAULT_NODATA_VALUE,
    DualViewPaddedUnlabeledRasterPatchDataset,
    audit_raster_alignment,
    list_raster_files,
    read_multichannel_patch_from_sources,
)
from src.ssl_masked_recon import create_unlabeled_patch_index


DEFAULT_AUGMENTATION_CONFIG = {
    "use_hflip": True,
    "use_vflip": True,
    "use_rot90": True,
    "use_crop_resize": True,
    "crop_min_size": 28,
    "crop_max_size": 32,
    "use_gaussian_noise": True,
    "noise_prob": 0.5,
    "noise_std": 0.02,
    "channel_dropout_prob": 0.0,
    "max_channels_to_drop": 2,
}


def apply_geospatial_augmentations(
    X: torch.Tensor,
    patch_size: int = 32,
    config: dict | None = None,
) -> torch.Tensor:
    """Apply conservative spatial/noise augmentations to one 14-channel patch."""

    cfg = {**DEFAULT_AUGMENTATION_CONFIG, **(config or {})}
    view = X.clone()

    if cfg["use_hflip"] and torch.rand(()) < 0.5:
        view = torch.flip(view, dims=[2])
    if cfg["use_vflip"] and torch.rand(()) < 0.5:
        view = torch.flip(view, dims=[1])
    if cfg["use_rot90"] and torch.rand(()) < 0.5:
        k = int(torch.randint(0, 4, (1,)).item())
        view = torch.rot90(view, k=k, dims=[1, 2])

    if cfg["use_crop_resize"]:
        crop_min = int(cfg["crop_min_size"])
        crop_max = int(cfg["crop_max_size"])
        crop_size = int(torch.randint(crop_min, crop_max + 1, (1,)).item())
        if crop_size < patch_size:
            max_offset = patch_size - crop_size
            top = int(torch.randint(0, max_offset + 1, (1,)).item())
            left = int(torch.randint(0, max_offset + 1, (1,)).item())
            cropped = view[:, top : top + crop_size, left : left + crop_size]
            view = F.interpolate(
                cropped.unsqueeze(0),
                size=(patch_size, patch_size),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)

    if cfg["use_gaussian_noise"] and torch.rand(()) < float(cfg["noise_prob"]):
        view = view + torch.randn_like(view) * float(cfg["noise_std"])

    channel_dropout_prob = float(cfg.get("channel_dropout_prob", 0.0))
    if channel_dropout_prob > 0 and torch.rand(()) < channel_dropout_prob:
        max_drop = min(int(cfg.get("max_channels_to_drop", 2)), view.shape[0])
        n_drop = int(torch.randint(1, max_drop + 1, (1,)).item())
        channels = torch.randperm(view.shape[0])[:n_drop]
        view[channels] = 0.0

    return view.contiguous()


class ContrastiveRasterPatchDataset(torch.utils.data.Dataset):
    """Lazy unlabeled patch dataset that returns two augmented views."""

    def __init__(
        self,
        patch_index_csv: str | Path,
        raster_dir: str | Path,
        patch_size: int = 32,
        nodata_value: float = DEFAULT_NODATA_VALUE,
        normalize: bool = True,
        channel_means=None,
        channel_stds=None,
        return_metadata: bool = False,
        augment: bool = True,
        augmentation_config: dict | None = None,
    ) -> None:
        self.patch_index_csv = Path(patch_index_csv).resolve()
        self.raster_files = list_raster_files(raster_dir)
        audit_raster_alignment(self.raster_files, expected_nodata=nodata_value)
        self.patch_size = int(patch_size)
        self.nodata_value = float(nodata_value)
        self.normalize = bool(normalize)
        self.return_metadata = bool(return_metadata)
        self.augment = bool(augment)
        self.augmentation_config = {**DEFAULT_AUGMENTATION_CONFIG, **(augmentation_config or {})}
        self.index = pd.read_csv(self.patch_index_csv)
        self.index = self.index.loc[self.index["valid_patch"].astype(bool)].reset_index(drop=True)
        self._sources = None

        if self.normalize:
            if channel_means is None or channel_stds is None:
                raise ValueError("channel_means and channel_stds are required when normalize=True.")
            self.channel_means = np.asarray(channel_means, dtype="float32")[:, None, None]
            self.channel_stds = np.asarray(channel_stds, dtype="float32")[:, None, None]
            if len(self.channel_means) != len(self.raster_files):
                raise ValueError("channel_means length must match number of raster channels.")
            if len(self.channel_stds) != len(self.raster_files):
                raise ValueError("channel_stds length must match number of raster channels.")
        else:
            self.channel_means = None
            self.channel_stds = None

    def _get_sources(self):
        if self._sources is None:
            self._sources = [rasterio.open(path) for path in self.raster_files]
        return self._sources

    def close(self) -> None:
        if self._sources is not None:
            for src in self._sources:
                src.close()
            self._sources = None

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, index: int):
        row = self.index.iloc[index]
        window = {
            "window_row_start": int(row["window_row_start"]),
            "window_row_stop": int(row["window_row_stop"]),
            "window_col_start": int(row["window_col_start"]),
            "window_col_stop": int(row["window_col_stop"]),
        }
        patch = read_multichannel_patch_from_sources(self._get_sources(), window).astype("float32", copy=False)
        expected_shape = (len(self.raster_files), self.patch_size, self.patch_size)
        if patch.shape != expected_shape:
            raise ValueError(f"Patch shape mismatch for patch_id={row['patch_id']}: {patch.shape} != {expected_shape}.")
        if not np.isfinite(patch).all():
            raise ValueError(f"Patch patch_id={row['patch_id']} contains NaN or inf.")
        if np.isclose(patch, self.nodata_value, rtol=0.0, atol=0.0).any():
            raise ValueError(f"Patch patch_id={row['patch_id']} contains nodata.")

        if self.normalize:
            patch = (patch - self.channel_means) / (self.channel_stds + 1e-6)
        X = torch.as_tensor(patch, dtype=torch.float32)
        if self.augment:
            view1 = apply_geospatial_augmentations(X, self.patch_size, self.augmentation_config)
            view2 = apply_geospatial_augmentations(X, self.patch_size, self.augmentation_config)
        else:
            view1 = X.clone()
            view2 = X.clone()

        if not torch.isfinite(view1).all() or not torch.isfinite(view2).all():
            raise ValueError(f"Augmented views for patch_id={row['patch_id']} contain NaN or inf.")

        if not self.return_metadata:
            return view1, view2
        metadata = {
            "patch_id": row["patch_id"],
            "x": float(row["x"]),
            "y": float(row["y"]),
            "row": int(row["row"]),
            "col": int(row["col"]),
        }
        return view1, view2, metadata


class ProjectionHead(nn.Module):
    """SimCLR MLP projection head."""

    def __init__(
        self,
        feature_dim: int = 512,
        hidden_dim: int = 512,
        projection_dim: int = 128,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, projection_dim),
        )

    def forward(self, x):
        return self.net(x)


class ContrastiveResNet18Model(nn.Module):
    """ResNet-18 encoder plus SimCLR projection head."""

    def __init__(
        self,
        in_channels: int = 14,
        projection_dim: int = 128,
        small_patch_stem: bool = True,
    ) -> None:
        super().__init__()
        self.encoder = create_resnet18_encoder_for_contrastive(
            in_channels=in_channels,
            small_patch_stem=small_patch_stem,
            pretrained=False,
            projection_dim=projection_dim,
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.projection_head = ProjectionHead(
            feature_dim=512,
            hidden_dim=512,
            projection_dim=projection_dim,
        )

    def forward(self, x):
        feature_map = self.encoder(x)
        h = torch.flatten(self.avgpool(feature_map), 1)
        z = F.normalize(self.projection_head(h), dim=1)
        return h, z


def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    """Compute the NT-Xent loss for paired normalized embeddings."""

    if z1.shape != z2.shape:
        raise ValueError(f"z1 and z2 must have the same shape, got {z1.shape} and {z2.shape}.")
    if z1.ndim != 2:
        raise ValueError(f"Expected z tensors with shape (batch, dim), got {z1.shape}.")

    batch_size = z1.shape[0]
    if batch_size < 2:
        raise ValueError("NT-Xent loss requires batch_size >= 2.")

    z = torch.cat([z1, z2], dim=0)
    logits = torch.matmul(z, z.T) / float(temperature)
    self_mask = torch.eye(2 * batch_size, dtype=torch.bool, device=z.device)
    logits = logits.masked_fill(self_mask, -torch.inf)
    targets = torch.arange(2 * batch_size, device=z.device)
    targets = (targets + batch_size) % (2 * batch_size)
    return F.cross_entropy(logits, targets)


DUAL_VIEW_CONTRASTIVE_AUGMENTATION_CONFIG = {
    "noise_prob": 0.8,
    "noise_std": 0.03,
    "channel_dropout_prob": 0.2,
    "per_channel_drop_prob": 0.10,
    "block_mask_prob": 0.5,
    "block_mask_ratio": 0.15,
    "local_block_size": 3,
    "global_block_size": 4,
    "scaling_prob": 0.3,
    "scale_min": 0.95,
    "scale_max": 1.05,
    "factor_channels": 13,
    "mask_channel": 13,
}


class DualViewContrastiveAugmentation:
    """Mask-aware non-geometric augmentations for dual-view raster factors."""

    def __init__(self, config: dict | None = None) -> None:
        self.config = {**DUAL_VIEW_CONTRASTIVE_AUGMENTATION_CONFIG, **(config or {})}

    def _block_mask(self, x: torch.Tensor, block_size: int) -> torch.Tensor:
        cfg = self.config
        factor_channels = int(cfg["factor_channels"])
        mask_channel = int(cfg["mask_channel"])
        valid = (x[mask_channel : mask_channel + 1] > 0.5).float()
        height, width = x.shape[-2:]
        mask = torch.zeros((1, height, width), dtype=x.dtype, device=x.device)
        n_block_rows = int(np.ceil(height / block_size))
        n_block_cols = int(np.ceil(width / block_size))
        n_blocks = n_block_rows * n_block_cols
        n_mask_blocks = max(1, int(round(float(cfg["block_mask_ratio"]) * n_blocks)))
        block_ids = torch.randperm(n_blocks, device=x.device)[:n_mask_blocks]
        for block_id_tensor in block_ids:
            block_id = int(block_id_tensor.item())
            br = block_id // n_block_cols
            bc = block_id % n_block_cols
            r0 = br * block_size
            c0 = bc * block_size
            r1 = min(r0 + block_size, height)
            c1 = min(c0 + block_size, width)
            mask[:, r0:r1, c0:c1] = 1.0
        mask = mask * valid
        x[:factor_channels] = x[:factor_channels] * (1.0 - mask)
        return x

    def _augment_one(self, x: torch.Tensor, block_size: int) -> torch.Tensor:
        cfg = self.config
        factor_channels = int(cfg["factor_channels"])
        mask_channel = int(cfg["mask_channel"])
        out = x.clone()
        valid = (out[mask_channel : mask_channel + 1] > 0.5).float()
        original_mask = out[mask_channel].clone()

        if torch.rand((), device=out.device) < float(cfg["scaling_prob"]):
            scale = torch.empty((), device=out.device).uniform_(
                float(cfg["scale_min"]),
                float(cfg["scale_max"]),
            )
            out[:factor_channels] = out[:factor_channels] * (1.0 - valid) + (
                out[:factor_channels] * scale
            ) * valid

        if torch.rand((), device=out.device) < float(cfg["noise_prob"]):
            noise = torch.randn_like(out[:factor_channels]) * float(cfg["noise_std"])
            out[:factor_channels] = out[:factor_channels] + noise * valid

        if torch.rand((), device=out.device) < float(cfg["channel_dropout_prob"]):
            drop = (
                torch.rand((factor_channels, 1, 1), device=out.device)
                < float(cfg["per_channel_drop_prob"])
            ).float()
            out[:factor_channels] = out[:factor_channels] * (1.0 - drop * valid)

        if torch.rand((), device=out.device) < float(cfg["block_mask_prob"]):
            out = self._block_mask(out, block_size=block_size)

        out[mask_channel] = (original_mask > 0.5).float()
        return out.contiguous()

    def __call__(self, local_x: torch.Tensor, global_x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self._augment_one(local_x, block_size=int(self.config["local_block_size"])),
            self._augment_one(global_x, block_size=int(self.config["global_block_size"])),
        )


class DualViewContrastiveDataset(torch.utils.data.Dataset):
    """Return two independently augmented local/global dual-view samples."""

    def __init__(
        self,
        base_dataset: DualViewPaddedUnlabeledRasterPatchDataset,
        augmentation_config: dict | None = None,
        augment: bool = True,
        return_metadata: bool = True,
    ) -> None:
        self.base_dataset = base_dataset
        self.augment = bool(augment)
        self.return_metadata = bool(return_metadata)
        self.augmentation = DualViewContrastiveAugmentation(augmentation_config)

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int) -> dict[str, object]:
        sample = self.base_dataset[index]
        local = sample["local"]
        global_x = sample["global"]
        if self.augment:
            local_v1, global_v1 = self.augmentation(local, global_x)
            local_v2, global_v2 = self.augmentation(local, global_x)
        else:
            local_v1, global_v1 = local.clone(), global_x.clone()
            local_v2, global_v2 = local.clone(), global_x.clone()

        output = {
            "local_view1": local_v1,
            "global_view1": global_v1,
            "local_view2": local_v2,
            "global_view2": global_v2,
            "unlabeled_id": sample["unlabeled_id"],
        }
        if self.return_metadata and "metadata" in sample:
            output["metadata"] = sample["metadata"]
        return output


class DualViewContrastiveModel(nn.Module):
    """Dual-view encoder, fusion MLP, and SimCLR projection head."""

    def __init__(
        self,
        in_channels: int = 15,
        projection_dim: int = 128,
        hidden_dim: int = 512,
        small_input_stem: bool = True,
        return_features: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.projection_dim = int(projection_dim)
        self.hidden_dim = int(hidden_dim)
        self.return_features = bool(return_features)
        self.encoder = DualViewResNet18Encoder(
            in_channels=self.in_channels,
            small_input_stem=small_input_stem,
        )
        self.fusion_mlp = nn.Sequential(
            nn.Linear(1024, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.projection_head = ProjectionHead(
            feature_dim=hidden_dim,
            hidden_dim=hidden_dim,
            projection_dim=projection_dim,
        )

    def forward(self, local_x: torch.Tensor, global_x: torch.Tensor) -> dict[str, torch.Tensor]:
        local_feature = self.encoder(local_x)
        global_feature = self.encoder(global_x)
        h = self.fusion_mlp(torch.cat([local_feature, global_feature], dim=1))
        z = F.normalize(self.projection_head(h), dim=1)
        output = {"z": z, "h": h}
        if self.return_features:
            output["local_feature"] = local_feature
            output["global_feature"] = global_feature
        return output


def create_dual_view_contrastive_model(
    in_channels: int = 15,
    projection_dim: int = 128,
    hidden_dim: int = 512,
    small_input_stem: bool = True,
    return_features: bool = False,
) -> DualViewContrastiveModel:
    """Create R3 dual-view contrastive SSL model."""

    return DualViewContrastiveModel(
        in_channels=in_channels,
        projection_dim=projection_dim,
        hidden_dim=hidden_dim,
        small_input_stem=small_input_stem,
        return_features=return_features,
    )


def dual_view_nt_xent_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    temperature: float = 0.2,
) -> dict[str, torch.Tensor]:
    """Compute symmetric NT-Xent loss and similarity diagnostics."""

    if z1.shape != z2.shape:
        raise ValueError(f"z1 and z2 must have the same shape, got {z1.shape} and {z2.shape}.")
    if z1.ndim != 2:
        raise ValueError(f"Expected embeddings with shape (batch, dim), got {z1.shape}.")
    batch_size = z1.shape[0]
    if batch_size < 2:
        raise ValueError("Dual-view NT-Xent loss requires batch_size >= 2.")

    z = F.normalize(torch.cat([z1, z2], dim=0), dim=1)
    similarity = torch.matmul(z, z.T)
    logits = similarity / float(temperature)
    self_mask = torch.eye(2 * batch_size, dtype=torch.bool, device=z.device)
    logits = logits.masked_fill(self_mask, -torch.inf)
    targets = torch.arange(2 * batch_size, device=z.device)
    targets = (targets + batch_size) % (2 * batch_size)
    loss = F.cross_entropy(logits, targets)

    positive_indices = targets
    row_indices = torch.arange(2 * batch_size, device=z.device)
    positive_similarity = similarity[row_indices, positive_indices]
    negative_mask = ~self_mask
    negative_mask[row_indices, positive_indices] = False
    negative_similarity = similarity[negative_mask]
    embedding_norm = torch.cat([z1, z2], dim=0).norm(dim=1)
    return {
        "loss": loss,
        "positive_similarity_mean": positive_similarity.mean(),
        "negative_similarity_mean": negative_similarity.mean(),
        "embedding_norm_mean": embedding_norm.mean(),
        "temperature": torch.tensor(float(temperature), device=z.device),
    }
