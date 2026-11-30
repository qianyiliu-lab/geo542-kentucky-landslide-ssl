"""Shared normalized patch caches for the Kentucky spatial-v2 protocol."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Any
import warnings

import numpy as np
import pandas as pd
import rasterio
import torch

from src.kentucky_spatial_v2_data import (
    MODEL_FACTORS,
    PHYSICAL_FACTORS,
    SpatialV2Config,
    dataframe_hash,
)
from src.patch_dataset import list_raster_files


def _file_sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _normalization_payload(config: SpatialV2Config) -> tuple[np.ndarray, np.ndarray, str]:
    path = (
        config.paths.outputs
        / "stage0_protocol"
        / "normalization_stats_10m_14numerical_aspect_cyclic.json"
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["model_factor_names"] != MODEL_FACTORS:
        raise RuntimeError("Patch-cache normalization order does not match spatial-v2.")
    means = np.asarray(payload["means"], dtype="float32")[:, None, None]
    stds = np.asarray(payload["stds"], dtype="float32")[:, None, None]
    return means, stds, _file_sha256(path)


def _load_model_raster_stack(config: SpatialV2Config) -> tuple[np.ndarray, np.ndarray]:
    paths = list_raster_files(config.paths.raster_dir)
    if [path.stem.replace("_10m", "") for path in paths] != PHYSICAL_FACTORS:
        raise RuntimeError("Physical raster order is invalid for spatial-v2 cache.")
    sources = [rasterio.open(path) for path in paths]
    try:
        height, width = sources[0].height, sources[0].width
        physical = np.empty((13, height, width), dtype="float32")
        valid = np.ones((height, width), dtype=bool)
        for channel, source in enumerate(sources):
            source.read(1, out=physical[channel])
            channel_valid = np.isfinite(physical[channel])
            if source.nodata is not None:
                channel_valid &= physical[channel] != source.nodata
            valid &= channel_valid
            print(
                f"[spatial-v2 cache] loaded raster {channel + 1}/13: {paths[channel].name}",
                flush=True,
            )
    finally:
        for source in sources:
            source.close()
    aspect_radians = np.deg2rad(physical[0].astype("float64", copy=False))
    model_stack = np.empty((14, physical.shape[1], physical.shape[2]), dtype="float32")
    model_stack[0] = np.sin(aspect_radians).astype("float32")
    model_stack[1] = np.cos(aspect_radians).astype("float32")
    model_stack[2:] = physical[1:]
    del physical, aspect_radians
    return model_stack, valid


def _view_from_padded_stack(
    padded_stack: np.ndarray,
    padded_valid: np.ndarray,
    *,
    row: int,
    col: int,
    radius: int,
    pad: int,
    means: np.ndarray,
    stds: np.ndarray,
) -> np.ndarray:
    center_row = int(row) + pad
    center_col = int(col) + pad
    model_patch = padded_stack[
        :, center_row - radius : center_row + radius + 1,
        center_col - radius : center_col + radius + 1,
    ]
    valid_patch = padded_valid[
        center_row - radius : center_row + radius + 1,
        center_col - radius : center_col + radius + 1,
    ]
    expected_size = 2 * radius + 1
    if model_patch.shape != (14, expected_size, expected_size):
        raise RuntimeError(f"Unexpected spatial-v2 patch shape: {model_patch.shape}")
    if not valid_patch.any():
        raise RuntimeError(f"No valid context around center row={row}, col={col}.")
    valid_values = model_patch[:, valid_patch]
    fill = np.median(valid_values, axis=1).astype("float32")[:, None, None]
    filled = np.where(valid_patch[None, :, :], model_patch, fill)
    normalized = (filled - means) / (stds + 1e-6)
    return np.concatenate(
        (normalized.astype("float32", copy=False), valid_patch[None].astype("float32")),
        axis=0,
    )


def build_spatial_v2_patch_cache(
    config: SpatialV2Config,
    *,
    index_csv: str | Path,
    cache_dir: str | Path,
    id_column: str,
    overwrite: bool = False,
) -> Path:
    """Build one float32 memmap cache with cyclic Aspect and a binary mask."""

    index_csv = Path(index_csv).resolve()
    cache_dir = Path(cache_dir).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "cache_manifest.json"
    index = pd.read_csv(index_csv, low_memory=False)
    if id_column not in index.columns:
        raise ValueError(f"Patch index lacks ID column {id_column!r}.")
    required = {"row", "col", "x", "y", id_column}
    missing = required.difference(index.columns)
    if missing:
        raise ValueError(f"Patch index lacks columns: {sorted(missing)}")
    index_hash = dataframe_hash(index, [id_column, "row", "col"])
    means, stds, normalization_hash = _normalization_payload(config)
    required_files = [
        cache_dir / "local_normalized.dat",
        cache_dir / "global_normalized.dat",
        cache_dir / "metadata.csv",
    ]
    if manifest_path.exists() and all(path.exists() for path in required_files) and not overwrite:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("index_hash") == index_hash
            and manifest.get("normalization_sha256") == normalization_hash
            and manifest.get("in_channels") == 15
        ):
            return manifest_path

    model_stack, valid = _load_model_raster_stack(config)
    pad = 15
    padded_stack = np.pad(model_stack, ((0, 0), (pad, pad), (pad, pad)), constant_values=0)
    padded_valid = np.pad(valid, ((pad, pad), (pad, pad)), constant_values=False)
    del model_stack, valid

    local_shape = (len(index), 15, 15, 15)
    global_shape = (len(index), 15, 31, 31)
    local = np.memmap(
        cache_dir / "local_normalized.dat", mode="w+", dtype="float32", shape=local_shape
    )
    global_x = np.memmap(
        cache_dir / "global_normalized.dat", mode="w+", dtype="float32", shape=global_shape
    )
    finite = True
    mask_binary = True
    max_abs_factor = 0.0
    try:
        for position, row in enumerate(index.itertuples(index=False)):
            local_patch = _view_from_padded_stack(
                padded_stack,
                padded_valid,
                row=int(getattr(row, "row")),
                col=int(getattr(row, "col")),
                radius=7,
                pad=pad,
                means=means,
                stds=stds,
            )
            global_patch = _view_from_padded_stack(
                padded_stack,
                padded_valid,
                row=int(getattr(row, "row")),
                col=int(getattr(row, "col")),
                radius=15,
                pad=pad,
                means=means,
                stds=stds,
            )
            local[position] = local_patch
            global_x[position] = global_patch
            finite &= bool(np.isfinite(local_patch).all() and np.isfinite(global_patch).all())
            mask_binary &= bool(
                set(np.unique(local_patch[14])).issubset({0.0, 1.0})
                and set(np.unique(global_patch[14])).issubset({0.0, 1.0})
            )
            max_abs_factor = max(
                max_abs_factor,
                float(np.abs(local_patch[:14]).max()),
                float(np.abs(global_patch[:14]).max()),
            )
            if (position + 1) % 2_000 == 0 or position + 1 == len(index):
                print(
                    f"[spatial-v2 cache] {cache_dir.name}: {position + 1:,}/{len(index):,}",
                    flush=True,
                )
    finally:
        local.flush()
        global_x.flush()
        del padded_stack, padded_valid

    metadata_columns = [id_column, "row", "col", "x", "y"]
    metadata_columns += [
        column for column in ("label", "source", "outer_split") if column in index.columns
    ]
    index[metadata_columns].to_csv(cache_dir / "metadata.csv", index=False)
    manifest = {
        "protocol": config.raw["protocol_version"],
        "source_index": str(index_csv),
        "id_column": id_column,
        "index_hash": index_hash,
        "normalization_sha256": normalization_hash,
        "n_samples": len(index),
        "local_shape": list(local_shape),
        "global_shape": list(global_shape),
        "dtype": "float32",
        "physical_factor_names": PHYSICAL_FACTORS,
        "model_factor_names": MODEL_FACTORS,
        "n_physical_factors": 13,
        "n_numerical_channels": 14,
        "mask_channel_index": 14,
        "in_channels": 15,
        "aspect_transform": "sin_cos_before_invalid_context_fill_and_normalization",
        "invalid_context_fill": "per_view_channel_median_with_binary_mask",
        "finite": finite,
        "mask_binary": mask_binary,
        "max_abs_normalized_factor_value": max_abs_factor,
        "qa_passed": bool(finite and mask_binary),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if not manifest["qa_passed"]:
        raise RuntimeError(f"Patch cache QA failed: {cache_dir}")
    return manifest_path


class SpatialV2MemmapPatchDataset(torch.utils.data.Dataset):
    """Read-only spatial-v2 patch cache with unlabeled and labeled modes."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.root = Path(cache_dir).resolve()
        self.manifest = json.loads((self.root / "cache_manifest.json").read_text(encoding="utf-8"))
        if not self.manifest.get("qa_passed") or self.manifest.get("in_channels") != 15:
            raise RuntimeError(f"Invalid spatial-v2 cache contract: {self.root}")
        self.local = np.memmap(
            self.root / "local_normalized.dat",
            dtype=self.manifest["dtype"],
            mode="r",
            shape=tuple(self.manifest["local_shape"]),
        )
        self.global_x = np.memmap(
            self.root / "global_normalized.dat",
            dtype=self.manifest["dtype"],
            mode="r",
            shape=tuple(self.manifest["global_shape"]),
        )
        self.metadata = pd.read_csv(self.root / "metadata.csv", low_memory=False)
        self.id_column = str(self.manifest["id_column"])
        if len(self.metadata) != len(self.local):
            raise RuntimeError("Spatial-v2 patch cache metadata length mismatch.")

    def __len__(self) -> int:
        return len(self.metadata)

    def __getitem__(self, index: int) -> dict[str, Any]:
        metadata = self.metadata.iloc[index]
        result = {
            "local": torch.from_numpy(np.array(self.local[index], copy=True)),
            "global": torch.from_numpy(np.array(self.global_x[index], copy=True)),
            "row": int(metadata["row"]),
            "col": int(metadata["col"]),
        }
        identifier = str(metadata[self.id_column])
        if "label" in self.metadata.columns:
            result["sample_id"] = identifier
            result["label"] = torch.tensor(float(metadata["label"]), dtype=torch.float32)
        else:
            result["unlabeled_id"] = identifier
        return result


def build_ssl_patch_caches(config: SpatialV2Config, *, overwrite: bool = False) -> list[Path]:
    frozen_index_dir = (
        config.paths.outputs / "stage0_protocol" / "frozen_transductive_indices"
    )
    root = config.paths.outputs / "shared_patch_cache"
    return [
        build_spatial_v2_patch_cache(
            config,
            index_csv=frozen_index_dir / "ssl_transductive_unlabeled_index_50000.csv",
            cache_dir=root / "ssl_train_50000",
            id_column="unlabeled_id",
            overwrite=overwrite,
        ),
        build_spatial_v2_patch_cache(
            config,
            index_csv=frozen_index_dir / "fixed_spatial_monitor_index_50000.csv",
            cache_dir=root / "monitor_50000",
            id_column="unlabeled_id",
            overwrite=overwrite,
        ),
    ]
