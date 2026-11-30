"""Masked reconstruction SSL utilities for 14-channel raster patches."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
from torch import nn

from src.models_resnet18 import (
    DualViewResNet18Encoder,
    create_resnet18_encoder_for_ssl,
)
from src.patch_dataset import (
    DEFAULT_NODATA_VALUE,
    audit_raster_alignment,
    compute_nodata_ratio,
    compute_patch_window,
    is_window_inside_raster,
    list_raster_files,
    read_multichannel_patch_from_sources,
)


class MaskedReconstructionRasterDataset(torch.utils.data.Dataset):
    """Lazy unlabeled raster patch dataset for masked reconstruction."""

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
    ) -> None:
        self.patch_index_csv = Path(patch_index_csv).resolve()
        self.raster_files = list_raster_files(raster_dir)
        audit_raster_alignment(self.raster_files, expected_nodata=nodata_value)
        self.patch_size = int(patch_size)
        self.nodata_value = float(nodata_value)
        self.normalize = bool(normalize)
        self.return_metadata = bool(return_metadata)
        self.index = pd.read_csv(self.patch_index_csv)
        self.index = self.index.loc[self.index["valid_patch"].astype(bool)].reset_index(drop=True)
        self._sources = None

        if self.normalize:
            if channel_means is None or channel_stds is None:
                raise ValueError("channel_means and channel_stds are required when normalize=True.")
            self.channel_means = np.asarray(channel_means, dtype="float32")[:, None, None]
            self.channel_stds = np.asarray(channel_stds, dtype="float32")[:, None, None]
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
        if not self.return_metadata:
            return X
        metadata = {
            "patch_id": row["patch_id"],
            "x": float(row["x"]),
            "y": float(row["y"]),
            "row": int(row["row"]),
            "col": int(row["col"]),
        }
        return X, metadata


def _xy_from_row_col(row: int, col: int, transform) -> tuple[float, float]:
    x, y = transform * (col + 0.5, row + 0.5)
    return float(x), float(y)


def create_unlabeled_patch_index(
    raster_dir: str | Path,
    output_csv: str | Path,
    patch_size: int = 32,
    n_patches: int = 20_000,
    nodata_value: float = DEFAULT_NODATA_VALUE,
    max_nodata_ratio: float = 0.0,
    random_seed: int = 42,
    max_attempts: int = 1_000_000,
    force_regenerate: bool = False,
) -> pd.DataFrame:
    """Generate or load a valid unlabeled patch index."""

    output_csv = Path(output_csv).resolve()
    if output_csv.exists() and not force_regenerate:
        existing = pd.read_csv(output_csv)
        if len(existing.loc[existing["valid_patch"].astype(bool)]) >= n_patches:
            return existing.iloc[:n_patches].copy()

    raster_files = list_raster_files(raster_dir)
    audit = audit_raster_alignment(raster_files, expected_nodata=nodata_value)
    rng = np.random.default_rng(random_seed)
    half = patch_size // 2
    records: list[dict[str, object]] = []
    attempts = 0

    sources = [rasterio.open(path) for path in raster_files]
    try:
        while len(records) < n_patches and attempts < max_attempts:
            attempts += 1
            row = int(rng.integers(half, audit.height - half))
            col = int(rng.integers(half, audit.width - half))
            window = compute_patch_window(row, col, patch_size)
            if not is_window_inside_raster(window, audit.width, audit.height):
                continue
            patch = read_multichannel_patch_from_sources(sources, window)
            if patch.shape != (len(raster_files), patch_size, patch_size):
                continue
            if not np.isfinite(patch).all():
                continue
            nodata_ratio = compute_nodata_ratio(patch, nodata_value)
            if nodata_ratio > max_nodata_ratio:
                continue
            x, y = _xy_from_row_col(row, col, audit.transform)
            records.append(
                {
                    "patch_id": f"U_SSL_{len(records) + 1:06d}",
                    "x": x,
                    "y": y,
                    "row": row,
                    "col": col,
                    "patch_size": patch_size,
                    "window_row_start": window["window_row_start"],
                    "window_row_stop": window["window_row_stop"],
                    "window_col_start": window["window_col_start"],
                    "window_col_stop": window["window_col_stop"],
                    "valid_patch": True,
                    "nodata_ratio": float(nodata_ratio),
                }
            )
            if len(records) % 1000 == 0:
                print(f"Collected {len(records)} / {n_patches} valid SSL patches after {attempts} attempts.", flush=True)
    finally:
        for src in sources:
            src.close()

    if len(records) < n_patches:
        raise RuntimeError(
            f"Only collected {len(records)} valid patches after max_attempts={max_attempts}."
        )
    index = pd.DataFrame(records)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    index.to_csv(output_csv, index=False)
    return index


def compute_ssl_channel_stats(
    dataset: MaskedReconstructionRasterDataset,
    sample_size: int = 5000,
    batch_size: int = 64,
    random_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute channel means/stds from a random subset of unlabeled patches."""

    from torch.utils.data import DataLoader, Subset

    rng = np.random.default_rng(random_seed)
    n = len(dataset)
    sample_size = min(sample_size, n)
    indices = rng.choice(np.arange(n), size=sample_size, replace=False)
    loader = DataLoader(Subset(dataset, indices.tolist()), batch_size=batch_size, shuffle=False, num_workers=0)
    channel_sum = None
    channel_sumsq = None
    pixel_count = 0
    for X in loader:
        X = X.float()
        if channel_sum is None:
            channel_sum = X.sum(dim=(0, 2, 3))
            channel_sumsq = (X ** 2).sum(dim=(0, 2, 3))
        else:
            channel_sum += X.sum(dim=(0, 2, 3))
            channel_sumsq += (X ** 2).sum(dim=(0, 2, 3))
        pixel_count += X.shape[0] * X.shape[2] * X.shape[3]
    means = (channel_sum / pixel_count).numpy()
    variances = (channel_sumsq / pixel_count).numpy() - means**2
    stds = np.sqrt(np.maximum(variances, 1e-12))
    return means.astype("float32"), stds.astype("float32")


class ResNet18ReconstructionDecoder(nn.Module):
    """Lightweight decoder from ResNet-18 feature maps to 14x32x32 patches."""

    def __init__(self, out_channels: int = 14) -> None:
        super().__init__()
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, out_channels, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, x):
        return self.decoder(x)


class MaskedReconstructionModel(nn.Module):
    """Full masked reconstruction model: ResNet-18 encoder plus decoder."""

    def __init__(self, in_channels: int = 14, out_channels: int = 14) -> None:
        super().__init__()
        self.encoder = create_resnet18_encoder_for_ssl(
            in_channels=in_channels,
            small_patch_stem=True,
            pretrained=False,
            return_feature_map=True,
        )
        self.decoder = ResNet18ReconstructionDecoder(out_channels=out_channels)

    def forward(self, x_masked):
        features = self.encoder(x_masked)
        return self.decoder(features)


def generate_block_mask(
    batch_size: int,
    height: int = 32,
    width: int = 32,
    mask_ratio: float = 0.5,
    block_size: int = 4,
    device=None,
) -> torch.Tensor:
    """Generate block-wise spatial masks with 1 for masked pixels."""

    device = device or torch.device("cpu")
    mask = torch.zeros((batch_size, 1, height, width), device=device)
    n_block_rows = height // block_size
    n_block_cols = width // block_size
    n_blocks = n_block_rows * n_block_cols
    n_mask_blocks = max(1, int(round(mask_ratio * n_blocks)))
    for batch_index in range(batch_size):
        block_ids = torch.randperm(n_blocks, device=device)[:n_mask_blocks]
        for block_id in block_ids:
            block_id = int(block_id.item())
            br = block_id // n_block_cols
            bc = block_id % n_block_cols
            r0 = br * block_size
            c0 = bc * block_size
            mask[batch_index, :, r0 : r0 + block_size, c0 : c0 + block_size] = 1.0
    return mask


def masked_reconstruction_loss(X_recon: torch.Tensor, X: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """MSE reconstruction loss over masked pixels only."""

    squared_error = ((X_recon - X) ** 2) * mask
    denom = mask.sum() * X.shape[1]
    return squared_error.sum() / denom.clamp_min(1.0)


class DualViewReconstructionDecoder(nn.Module):
    """Lightweight decoder from a feature vector to a fixed-size factor patch."""

    def __init__(
        self,
        feature_dim: int = 512,
        out_channels: int = 14,
        output_size: int = 15,
        hidden_channels: int = 128,
    ) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.out_channels = int(out_channels)
        self.output_size = int(output_size)
        self.hidden_channels = int(hidden_channels)
        self.proj_size = 4
        self.projection = nn.Linear(
            self.feature_dim,
            self.hidden_channels * self.proj_size * self.proj_size,
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(self.hidden_channels, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, self.out_channels, kernel_size=3, padding=1),
        )
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        nn.init.normal_(self.projection.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.projection.bias)
        for module in self.decoder.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        x = self.projection(feature)
        x = x.view(feature.shape[0], self.hidden_channels, self.proj_size, self.proj_size)
        x = torch.nn.functional.interpolate(
            x,
            size=(self.output_size, self.output_size),
            mode="bilinear",
            align_corners=False,
        )
        return self.decoder(x)


class DualViewMaskedReconstructionModel(nn.Module):
    """Dual-view masked reconstruction model for final 14-channel padded patches."""

    def __init__(
        self,
        in_channels: int = 14,
        factor_channels: int = 13,
        local_size: int = 15,
        global_size: int = 31,
        shared_encoder: bool = True,
        small_input_stem: bool = True,
    ) -> None:
        super().__init__()
        if not shared_encoder:
            raise ValueError("DualViewMaskedReconstructionModel currently expects shared_encoder=True.")
        self.in_channels = int(in_channels)
        self.factor_channels = int(factor_channels)
        self.local_size = int(local_size)
        self.global_size = int(global_size)
        self.shared_encoder = bool(shared_encoder)
        self.encoder = DualViewResNet18Encoder(
            in_channels=self.in_channels,
            small_input_stem=small_input_stem,
        )
        self.local_decoder = DualViewReconstructionDecoder(
            feature_dim=self.encoder.feature_dim,
            out_channels=self.factor_channels,
            output_size=self.local_size,
        )
        self.global_decoder = DualViewReconstructionDecoder(
            feature_dim=self.encoder.feature_dim,
            out_channels=self.factor_channels,
            output_size=self.global_size,
        )

    def forward(
        self,
        local_masked: torch.Tensor,
        global_masked: torch.Tensor,
        local_input_mask: torch.Tensor | None = None,
        global_input_mask: torch.Tensor | None = None,
        local_recon_loss_mask: torch.Tensor | None = None,
        global_recon_loss_mask: torch.Tensor | None = None,
        local_masked_ratio: float | torch.Tensor | None = None,
        global_masked_ratio: float | torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | float | None]:
        local_feature = self.encoder(local_masked)
        global_feature = self.encoder(global_masked)
        return {
            "local_recon": self.local_decoder(local_feature),
            "global_recon": self.global_decoder(global_feature),
            "local_input_mask": local_input_mask,
            "global_input_mask": global_input_mask,
            "local_recon_loss_mask": local_recon_loss_mask,
            "global_recon_loss_mask": global_recon_loss_mask,
            "local_masked_ratio": local_masked_ratio,
            "global_masked_ratio": global_masked_ratio,
        }


def create_dual_view_masked_reconstruction_model(
    in_channels: int = 14,
    factor_channels: int = 13,
    local_size: int = 15,
    global_size: int = 31,
    shared_encoder: bool = True,
    small_input_stem: bool = True,
) -> DualViewMaskedReconstructionModel:
    """Create a dual-view masked reconstruction SSL model."""

    return DualViewMaskedReconstructionModel(
        in_channels=in_channels,
        factor_channels=factor_channels,
        local_size=local_size,
        global_size=global_size,
        shared_encoder=shared_encoder,
        small_input_stem=small_input_stem,
    )


def generate_valid_context_block_mask(
    valid_context_mask: torch.Tensor,
    mask_ratio: float = 0.5,
    block_size: int = 3,
) -> torch.Tensor:
    """Generate block-wise SSL masks restricted to valid-context pixels.

    Returns a tensor shaped ``(B, 1, H, W)`` with 1 for masked target pixels.
    """

    if valid_context_mask.ndim != 4 or valid_context_mask.shape[1] != 1:
        raise ValueError("valid_context_mask must have shape (B, 1, H, W).")
    batch_size, _, height, width = valid_context_mask.shape
    device = valid_context_mask.device
    random_mask = torch.zeros_like(valid_context_mask)
    n_block_rows = int(np.ceil(height / block_size))
    n_block_cols = int(np.ceil(width / block_size))
    n_blocks = n_block_rows * n_block_cols
    n_mask_blocks = max(1, int(round(float(mask_ratio) * n_blocks)))
    for batch_index in range(batch_size):
        block_ids = torch.randperm(n_blocks, device=device)[:n_mask_blocks]
        for block_id_tensor in block_ids:
            block_id = int(block_id_tensor.item())
            br = block_id // n_block_cols
            bc = block_id % n_block_cols
            r0 = br * block_size
            c0 = bc * block_size
            r1 = min(r0 + block_size, height)
            c1 = min(c0 + block_size, width)
            random_mask[batch_index, :, r0:r1, c0:c1] = 1.0
    return random_mask * (valid_context_mask > 0.5).float()


def apply_dual_view_factor_mask(
    local_x: torch.Tensor,
    global_x: torch.Tensor,
    local_mask_ratio: float = 0.5,
    global_mask_ratio: float = 0.5,
    local_block_size: int = 3,
    global_block_size: int = 4,
    factor_channels: int = 13,
) -> dict[str, torch.Tensor]:
    """Mask factor channels only while keeping valid-context masks visible."""

    local_valid = (local_x[:, factor_channels : factor_channels + 1] > 0.5).float()
    global_valid = (global_x[:, factor_channels : factor_channels + 1] > 0.5).float()
    local_ssl_mask = generate_valid_context_block_mask(
        local_valid,
        mask_ratio=local_mask_ratio,
        block_size=local_block_size,
    )
    global_ssl_mask = generate_valid_context_block_mask(
        global_valid,
        mask_ratio=global_mask_ratio,
        block_size=global_block_size,
    )
    local_masked = local_x.clone()
    global_masked = global_x.clone()
    local_masked[:, :factor_channels] = local_masked[:, :factor_channels] * (1.0 - local_ssl_mask)
    global_masked[:, :factor_channels] = global_masked[:, :factor_channels] * (1.0 - global_ssl_mask)
    return {
        "local_masked": local_masked,
        "global_masked": global_masked,
        "local_input_mask": local_valid,
        "global_input_mask": global_valid,
        "local_recon_loss_mask": local_ssl_mask,
        "global_recon_loss_mask": global_ssl_mask,
        "local_effective_masked_pixels": local_ssl_mask.sum(),
        "global_effective_masked_pixels": global_ssl_mask.sum(),
        "local_masked_ratio": local_ssl_mask.sum() / local_valid.sum().clamp_min(1.0),
        "global_masked_ratio": global_ssl_mask.sum() / global_valid.sum().clamp_min(1.0),
    }


def dual_view_masked_reconstruction_loss(
    local_recon: torch.Tensor,
    global_recon: torch.Tensor,
    local_target: torch.Tensor,
    global_target: torch.Tensor,
    local_loss_mask: torch.Tensor,
    global_loss_mask: torch.Tensor,
    lambda_global: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Compute factor-only masked reconstruction loss for local and global views."""

    factor_channels = local_recon.shape[1]
    local_denominator = local_loss_mask.sum() * factor_channels
    global_denominator = global_loss_mask.sum() * factor_channels
    local_loss = (((local_recon - local_target) ** 2) * local_loss_mask).sum() / local_denominator.clamp_min(1.0)
    global_loss = (((global_recon - global_target) ** 2) * global_loss_mask).sum() / global_denominator.clamp_min(1.0)
    loss = local_loss + float(lambda_global) * global_loss
    return {
        "loss": loss,
        "local_loss": local_loss,
        "global_loss": global_loss,
        "local_denominator": local_denominator.detach(),
        "global_denominator": global_denominator.detach(),
        "local_effective_masked_pixels": local_loss_mask.sum().detach(),
        "global_effective_masked_pixels": global_loss_mask.sum().detach(),
    }


def compute_dual_view_ssl_channel_stats(
    dataset,
    sample_size: int | None = None,
    batch_size: int = 64,
    random_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute factor-channel stats from valid global-view pixels only."""

    from torch.utils.data import DataLoader, Subset

    rng = np.random.default_rng(random_seed)
    n = len(dataset)
    if sample_size is None:
        indices = np.arange(n)
    else:
        sample_size = min(int(sample_size), n)
        indices = rng.choice(np.arange(n), size=sample_size, replace=False)
    loader = DataLoader(
        Subset(dataset, indices.tolist()),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    channel_sum = None
    channel_sumsq = None
    channel_count = None
    for batch in loader:
        global_x = batch["global"].float()
        factor_channels = int(global_x.shape[1] - 1)
        factors = global_x[:, :factor_channels]
        valid = (global_x[:, factor_channels : factor_channels + 1] > 0.5).float()
        if channel_sum is None:
            channel_sum = (factors * valid).sum(dim=(0, 2, 3))
            channel_sumsq = ((factors ** 2) * valid).sum(dim=(0, 2, 3))
            channel_count = valid.sum(dim=(0, 2, 3)).repeat(factor_channels)
        else:
            channel_sum += (factors * valid).sum(dim=(0, 2, 3))
            channel_sumsq += ((factors ** 2) * valid).sum(dim=(0, 2, 3))
            channel_count += valid.sum(dim=(0, 2, 3)).repeat(factor_channels)
    means = (channel_sum / channel_count.clamp_min(1.0)).numpy()
    variances = (channel_sumsq / channel_count.clamp_min(1.0)).numpy() - means**2
    stds = np.sqrt(np.maximum(variances, 1e-12))
    return means.astype("float32"), stds.astype("float32")
