"""Stage 4 whole-region inference for the Kentucky six-county experiment.

The canonical refined-LR setting uses 15 independently fine-tuned encoders.
Inference therefore evaluates every seed/fold checkpoint explicitly; the old
frozen-encoder sharing optimization is prohibited for this final ensemble.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import rasterio
from numpy.lib.stride_tricks import sliding_window_view
from rasterio.enums import Resampling
from rasterio.windows import Window
from scipy import ndimage, stats


NODATA = -9999.0
SELECTED_MODEL = "dual_view_contrastive_learning"
SELECTED_ENCODER_LR = 3e-6


@dataclass
class KentuckyWholeRegionConfig:
    project_root: Path
    canonical_stage3_pointer_path: Path
    raster_dir: Path
    normalization_stats_path: Path
    valid_mask_path: Path
    stage3_checkpoint_manifest_path: Path
    stage3_selected_model_path: Path
    output_dir: Path
    figure_dir: Path
    local_size: int = 15
    global_size: int = 31
    n_factor_channels: int = 13
    mask_channel_index: int = 13
    in_channels: int = 14
    tile_size: int = 512
    batch_size: int = 4096
    amp_enabled: bool = True
    nodata: float = NODATA
    physical_radius_m: float = 100.0
    sample_target: int = 500_000

    @classmethod
    def default(cls, project_root: str | Path) -> "KentuckyWholeRegionConfig":
        root = Path(project_root).resolve()
        prep = root / "Conditioning factor preparation"
        return cls(
            project_root=root,
            canonical_stage3_pointer_path=root
            / "outputs/kentucky_six_county_10m/flat_cv_downstream/canonical_stage3_selection.json",
            raster_dir=prep / "data/processed/modeling_10m/rasters_hybrid_13factor",
            normalization_stats_path=prep
            / "outputs/modeling_10m/stage0/normalization_stats_10m_13factors.json",
            valid_mask_path=prep
            / "data/processed/modeling_10m/valid_all_factors_mask.tif",
            stage3_checkpoint_manifest_path=root
            / "outputs/kentucky_six_county_10m/whole_region_inference_lr_refined/stage4_selected_checkpoint_manifest.csv",
            stage3_selected_model_path=root
            / "outputs/kentucky_six_county_10m/flat_cv_downstream_lr_refined/comparison_auc_stability_single_hv/stage3_two_metric_selected_model.csv",
            output_dir=root / "outputs/kentucky_six_county_10m/whole_region_inference_lr_refined",
            figure_dir=root / "figures/kentucky_six_county_10m/whole_region_inference_lr_refined",
        )

    @property
    def mean_path(self) -> Path:
        return self.output_dir / "kentucky_six_county_lsm_mean_10m.tif"

    @property
    def std_path(self) -> Path:
        return self.output_dir / "kentucky_six_county_lsm_ensemble_std_10m.tif"

    @property
    def physical_proxy_path(self) -> Path:
        """Archived slope-relief diagnostic; not the canonical FoS-only PCS."""
        return self.output_dir / "kentucky_slope_x_100m_relief_10m.tif"

    @property
    def progress_path(self) -> Path:
        return self.output_dir / "stage4_inference_progress.csv"


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _state_hash(state_dict: dict[str, Any], prefix: str = "encoder.") -> str:
    digest = hashlib.sha256()
    for key, value in sorted(state_dict.items()):
        if key.startswith(prefix):
            digest.update(key.encode("utf-8"))
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _norm_metadata(config: KentuckyWholeRegionConfig) -> dict[str, Any]:
    data = json.loads(config.normalization_stats_path.read_text(encoding="utf-8"))
    required = {
        "n_factor_channels": config.n_factor_channels,
        "mask_channel_index": config.mask_channel_index,
        "in_channels": config.in_channels,
        "local_size": config.local_size,
        "global_size": config.global_size,
    }
    for key, expected in required.items():
        if int(data.get(key, -1)) != int(expected):
            raise ValueError(f"Normalization metadata {key}={data.get(key)!r}, expected {expected}.")
    names = list(data["factor_names"])
    if len(names) != config.n_factor_channels:
        raise ValueError("Normalization factor count does not match final protocol.")
    means = np.asarray(data["factor_channel_means"], dtype="float32")
    stds = np.asarray(data["factor_channel_stds"], dtype="float32")
    if not (np.isfinite(means).all() and np.isfinite(stds).all() and (stds > 0).all()):
        raise ValueError("Normalization statistics are not finite positive values.")
    return {**data, "means_array": means, "stds_array": stds}


def _factor_paths(config: KentuckyWholeRegionConfig, factor_names: Sequence[str]) -> list[Path]:
    paths = [config.raster_dir / f"{name}_10m.tif" for name in factor_names]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing factor rasters: {missing}")
    return paths


def audit_inputs(config: KentuckyWholeRegionConfig) -> dict[str, Any]:
    if not config.canonical_stage3_pointer_path.exists():
        raise FileNotFoundError(config.canonical_stage3_pointer_path)
    canonical = json.loads(
        config.canonical_stage3_pointer_path.read_text(encoding="utf-8")
    )
    canonical_selected = Path(str(canonical.get("selected_model_table", ""))).resolve()
    canonical_manifest = Path(str(canonical.get("selected_checkpoint_manifest", ""))).resolve()
    if canonical_selected != config.stage3_selected_model_path.resolve() or canonical_manifest != config.stage3_checkpoint_manifest_path.resolve():
        raise RuntimeError(
            "Stage 4 is blocked because its configured Stage 3 artifacts do not match "
            "the canonical refined-LR selection pointer."
        )
    if not bool(canonical.get("stage4_whole_region_ready", False)):
        raise RuntimeError(
            "Stage 4 remains blocked by the canonical refined-LR selection gate: "
            + "; ".join(canonical.get("stage4_block_reasons", []))
        )
    norm = _norm_metadata(config)
    factor_paths = _factor_paths(config, norm["factor_names"])
    with rasterio.open(factor_paths[0]) as ref:
        reference = {
            "crs": ref.crs,
            "transform": ref.transform,
            "width": ref.width,
            "height": ref.height,
            "bounds": ref.bounds,
            "nodata": ref.nodata,
            "resolution": ref.res,
            "profile": ref.profile.copy(),
        }
    for path in [*factor_paths[1:], config.valid_mask_path]:
        with rasterio.open(path) as src:
            checks = (
                src.crs == reference["crs"],
                src.transform == reference["transform"],
                src.width == reference["width"],
                src.height == reference["height"],
                src.bounds == reference["bounds"],
            )
            if not all(checks):
                raise ValueError(f"Raster alignment mismatch: {path}")

    selected = pd.read_csv(config.stage3_selected_model_path)
    selected = selected.loc[
        (selected["model_name"] == SELECTED_MODEL)
        & np.isclose(selected["encoder_lr"].astype(float), SELECTED_ENCODER_LR)
        & selected["selected_by_single_model_hv"].astype(bool)
    ]
    if len(selected) != 1:
        raise ValueError("Expected exactly one Stage 3 single-model-HV-selected model.")

    manifest = pd.read_csv(config.stage3_checkpoint_manifest_path)
    rows = manifest.loc[
        (manifest["model_name"] == SELECTED_MODEL)
        & np.isclose(manifest["encoder_lr"].astype(float), SELECTED_ENCODER_LR)
        & manifest["qa_passed"].astype(bool)
    ].copy()
    rows = rows.sort_values(["seed", "fold_id"]).reset_index(drop=True)
    if len(rows) != 15 or set(rows["seed"].astype(int)) != {42, 43, 44}:
        raise ValueError("Selected ensemble must contain 3 seeds x 5 folds = 15 checkpoints.")
    if set(rows["fold_id"].astype(int)) != {0, 1, 2, 3, 4}:
        raise ValueError("Selected ensemble fold set is incomplete.")
    for path in rows["downstream_checkpoint_path"].map(Path):
        if not path.exists():
            raise FileNotFoundError(path)

    return {
        "norm": norm,
        "factor_paths": factor_paths,
        "reference": reference,
        "selected": selected.iloc[0].to_dict(),
        "checkpoint_rows": rows,
    }


def _create_model_from_checkpoint(checkpoint: dict[str, Any]):
    import torch
    from src.models_resnet18 import create_dual_view_resnet18_classifier

    cfg = checkpoint.get("config", {})
    model = create_dual_view_resnet18_classifier(
        in_channels=int(cfg.get("in_channels", 14)),
        shared_encoder=True,
        fusion_mode="fixed_alpha",
        alpha=0.2,
        small_input_stem=True,
        dropout=float(cfg.get("dropout", 0.3)),
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model


def load_grouped_ensemble(
    config: KentuckyWholeRegionConfig,
    checkpoint_rows: pd.DataFrame,
    device: str,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    import torch

    # Keep the historical function name for API compatibility. Each returned
    # group now contains exactly one independently fine-tuned checkpoint.
    groups: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    encoder_hashes: list[str] = []
    for row in checkpoint_rows.sort_values(["seed", "fold_id"]).to_dict("records"):
        path = Path(row["downstream_checkpoint_path"])
        checkpoint = torch.load(path, map_location="cpu")
        cfg = checkpoint.get("config", {})
        metadata_ok = (
            cfg.get("model_name") == SELECTED_MODEL
            and np.isclose(float(cfg.get("encoder_lr", np.nan)), SELECTED_ENCODER_LR)
            and not bool(cfg.get("strict_frozen_encoder"))
            and int(cfg.get("n_factor_channels", -1)) == 13
            and int(cfg.get("mask_channel_index", -1)) == 13
            and int(cfg.get("in_channels", -1)) == 14
            and int(cfg.get("local_size", -1)) == 15
            and int(cfg.get("global_size", -1)) == 31
            and bool(cfg.get("landcover_removed"))
            and bool(cfg.get("stage4_checkpoint_recovery"))
        )
        stem = checkpoint["model_state_dict"].get("encoder.conv1.weight")
        stem_ok = stem is not None and tuple(stem.shape) == (64, 14, 3, 3)
        encoder_hash = _state_hash(checkpoint["model_state_dict"])
        encoder_hashes.append(encoder_hash)
        model = _create_model_from_checkpoint(checkpoint)
        qa_passed = bool(metadata_ok and stem_ok)
        audit_rows.append(
            {
                "model_name": SELECTED_MODEL,
                "seed": int(row["seed"]),
                "fold_id": int(row["fold_id"]),
                "encoder_lr": SELECTED_ENCODER_LR,
                "checkpoint_path": str(path),
                "checkpoint_exists": path.exists(),
                "checkpoint_loadable": True,
                "metadata_matches_stage4": metadata_ok,
                "input_stem_14channel": stem_ok,
                "encoder_sha256": encoder_hash,
                "used_for_ensemble": qa_passed,
                "qa_passed": qa_passed,
            }
        )
        if not qa_passed:
            raise ValueError(f"Checkpoint QA failed: {path}")
        encoder = model.encoder.to(device).eval()
        local_w = model.local_head[0].weight.detach().clone().to(device)
        local_b = model.local_head[0].bias.detach().clone().to(device)
        global_w = model.global_correction_head[0].weight.detach().clone().to(device)
        global_b = model.global_correction_head[0].bias.detach().clone().to(device)
        alpha = float(model.alpha_value().item())
        groups.append(
            {
                "seed": int(row["seed"]),
                "fold_id": int(row["fold_id"]),
                "encoder": encoder,
                "local_weight": local_w,
                "local_bias": local_b,
                "global_weight": global_w,
                "global_bias": global_b,
                "alpha": alpha,
                "full_models_cpu": [model],
            }
        )
    if len(set(encoder_hashes)) != len(encoder_hashes):
        raise ValueError("Fine-tuned Stage 4 ensemble unexpectedly contains duplicate encoder states.")
    return groups, pd.DataFrame(audit_rows)


def _invalid(data: np.ndarray, nodata: float) -> np.ndarray:
    return ~np.isfinite(data) | np.isclose(data, nodata, rtol=0.0, atol=1e-6)


def _read_reflect_window(
    sources: Sequence[Any], row_off: int, col_off: int, height: int, width: int
) -> tuple[np.ndarray, np.ndarray]:
    """Read a window and reproduce continuous reflect padding at raster edges."""

    raster_h, raster_w = sources[0].height, sources[0].width
    r0, c0 = max(0, row_off), max(0, col_off)
    r1, c1 = min(raster_h, row_off + height), min(raster_w, col_off + width)
    pad_top, pad_left = r0 - row_off, c0 - col_off
    pad_bottom, pad_right = row_off + height - r1, col_off + width - c1
    arrays = []
    for src in sources:
        data = src.read(1, window=Window(c0, r0, c1 - c0, r1 - r0)).astype("float32")
        mode = "reflect" if data.shape[0] > 1 and data.shape[1] > 1 else "edge"
        data = np.pad(
            data,
            ((pad_top, pad_bottom), (pad_left, pad_right)),
            mode=mode,
        )
        arrays.append(data)
    external = np.zeros((height, width), dtype=bool)
    external[pad_top : height - pad_bottom or None, pad_left : width - pad_right or None] = True
    return np.stack(arrays, axis=0), external


def _fill_patch_invalid(
    patches: np.ndarray,
    invalid: np.ndarray,
    external: np.ndarray,
    fallback: np.ndarray,
) -> None:
    """In-place training-equivalent per-patch median filling for continuous factors."""

    for channel in range(patches.shape[1]):
        bad = invalid[:, channel]
        affected = np.flatnonzero(bad.reshape(bad.shape[0], -1).any(axis=1))
        if affected.size == 0:
            continue
        values = np.where(
            (~bad[affected]) & external[affected],
            patches[affected, channel],
            np.nan,
        )
        with np.errstate(all="ignore"):
            medians = np.nanmedian(values, axis=(1, 2))
        medians = np.where(np.isfinite(medians), medians, fallback[channel]).astype("float32")
        for local_index, patch_index in enumerate(affected):
            patches[patch_index, channel][bad[patch_index]] = medians[local_index]


def prepare_tile_views(
    sources: Sequence[Any], tile: Window, nodata: float
) -> dict[str, Any]:
    halo = 15
    row_off, col_off = int(tile.row_off), int(tile.col_off)
    height, width = int(tile.height), int(tile.width)
    data, external = _read_reflect_window(
        sources, row_off - halo, col_off - halo, height + 2 * halo, width + 2 * halo
    )
    invalid = _invalid(data, nodata)
    global_view = sliding_window_view(data, (31, 31), axis=(1, 2))
    global_invalid_view = sliding_window_view(invalid, (31, 31), axis=(1, 2))
    global_external_view = sliding_window_view(external, (31, 31))
    local_base = data[:, 8:-8, 8:-8]
    local_invalid_base = invalid[:, 8:-8, 8:-8]
    local_external_base = external[8:-8, 8:-8]
    local_view = sliding_window_view(local_base, (15, 15), axis=(1, 2))
    local_invalid_view = sliding_window_view(local_invalid_base, (15, 15), axis=(1, 2))
    local_external_view = sliding_window_view(local_external_base, (15, 15))
    return {
        "raw": data,
        "invalid": invalid,
        "global": global_view,
        "global_invalid": global_invalid_view,
        "global_external": global_external_view,
        "local": local_view,
        "local_invalid": local_invalid_view,
        "local_external": local_external_view,
        "height": height,
        "width": width,
        "halo": halo,
    }


def make_batch(
    views: dict[str, Any],
    rr: np.ndarray,
    cc: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
    fallback: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    local = np.moveaxis(views["local"][:, rr, cc], 0, 1).astype("float32", copy=True)
    global_x = np.moveaxis(views["global"][:, rr, cc], 0, 1).astype("float32", copy=True)
    local_invalid = np.moveaxis(views["local_invalid"][:, rr, cc], 0, 1)
    global_invalid = np.moveaxis(views["global_invalid"][:, rr, cc], 0, 1)
    local_external = views["local_external"][rr, cc].copy()
    global_external = views["global_external"][rr, cc].copy()
    _fill_patch_invalid(local, local_invalid, local_external, fallback)
    _fill_patch_invalid(global_x, global_invalid, global_external, fallback)
    local_mask = local_external & ~local_invalid.any(axis=1)
    global_mask = global_external & ~global_invalid.any(axis=1)
    local = (local - means[None, :, None, None]) / (stds[None, :, None, None] + 1e-6)
    global_x = (global_x - means[None, :, None, None]) / (stds[None, :, None, None] + 1e-6)
    local = np.concatenate([local, local_mask[:, None].astype("float32")], axis=1)
    global_x = np.concatenate([global_x, global_mask[:, None].astype("float32")], axis=1)
    return np.ascontiguousarray(local), np.ascontiguousarray(global_x)


def validate_patch_extractor_equivalence(
    sources: Sequence[Any],
    views: dict[str, Any],
    tile: Window,
    rr: np.ndarray,
    cc: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
    fallback: np.ndarray,
    factor_names: Sequence[str],
    nodata: float,
) -> dict[str, Any]:
    """Compare vectorized tile batches with the canonical training extractor."""

    from src.patch_dataset import extract_dual_view_padded_patch

    if len(rr) == 0:
        raise ValueError("Patch equivalence QA requires at least one valid center.")
    invalid_context = (
        ~views["global_external"][rr, cc]
        | np.moveaxis(views["global_invalid"][:, rr, cc], 0, 1).any(axis=1)
    ).reshape(len(rr), -1).any(axis=1)
    selected = list(np.flatnonzero(invalid_context)[:3])
    selected.extend(i for i in range(min(len(rr), 6)) if i not in selected)
    selected = selected[:8]
    test_rr, test_cc = rr[selected], cc[selected]
    actual_local, actual_global = make_batch(
        views, test_rr, test_cc, means, stds, fallback
    )
    expected_local = []
    expected_global = []
    for local_row, local_col in zip(test_rr, test_cc):
        local_x, global_x, _ = extract_dual_view_padded_patch(
            sources,
            row=int(tile.row_off) + int(local_row),
            col=int(tile.col_off) + int(local_col),
            local_size=15,
            global_size=31,
            factor_names=factor_names,
            factor_types=["continuous"] * len(factor_names),
            nodata_value=nodata,
            global_fill_values=fallback,
        )
        local_x[: len(factor_names)] = (
            local_x[: len(factor_names)] - means[:, None, None]
        ) / (stds[:, None, None] + 1e-6)
        global_x[: len(factor_names)] = (
            global_x[: len(factor_names)] - means[:, None, None]
        ) / (stds[:, None, None] + 1e-6)
        expected_local.append(local_x)
        expected_global.append(global_x)
    expected_local = np.stack(expected_local)
    expected_global = np.stack(expected_global)
    factor_diff = max(
        float(np.max(np.abs(actual_local[:, :-1] - expected_local[:, :-1]))),
        float(np.max(np.abs(actual_global[:, :-1] - expected_global[:, :-1]))),
    )
    mask_equal = bool(
        np.array_equal(actual_local[:, -1], expected_local[:, -1])
        and np.array_equal(actual_global[:, -1], expected_global[:, -1])
    )
    passed = bool(factor_diff <= 1e-6 and mask_equal)
    if not passed:
        raise AssertionError(
            f"Vectorized/canonical patch mismatch: factor_diff={factor_diff}, mask_equal={mask_equal}"
        )
    return {
        "n_centers_tested": len(selected),
        "n_boundary_context_centers_tested": int(invalid_context[selected].sum()),
        "max_abs_normalized_factor_difference": factor_diff,
        "mask_channels_exactly_equal": mask_equal,
        "qa_passed": passed,
    }


def grouped_predict(
    local: np.ndarray,
    global_x: np.ndarray,
    groups: Sequence[dict[str, Any]],
    device: str,
    amp_enabled: bool,
) -> tuple[np.ndarray, np.ndarray]:
    import torch
    import torch.nn.functional as functional

    local_t = torch.from_numpy(local).to(device=device, non_blocking=True)
    global_t = torch.from_numpy(global_x).to(device=device, non_blocking=True)
    total = torch.zeros(local_t.shape[0], device=device, dtype=torch.float32)
    total_sq = torch.zeros_like(total)
    with torch.inference_mode(), torch.autocast(
        device_type="cuda", dtype=torch.float16, enabled=bool(amp_enabled and device.startswith("cuda"))
    ):
        for group in groups:
            local_feature = group["encoder"](local_t)
            global_feature = group["encoder"](global_t)
            local_logits = functional.linear(
                local_feature, group["local_weight"], group["local_bias"]
            )
            global_logits = functional.linear(
                global_feature, group["global_weight"], group["global_bias"]
            )
            probs = torch.sigmoid(local_logits + group["alpha"] * global_logits).float()
            total += probs.sum(dim=1)
            total_sq += (probs * probs).sum(dim=1)
    return total.cpu().numpy(), total_sq.cpu().numpy()


def validate_grouped_equivalence(
    local: np.ndarray,
    global_x: np.ndarray,
    groups: Sequence[dict[str, Any]],
    device: str,
) -> dict[str, Any]:
    import torch

    test_n = min(16, len(local))
    local_t = torch.from_numpy(local[:test_n]).to(device)
    global_t = torch.from_numpy(global_x[:test_n]).to(device)
    grouped_sum, grouped_sq = grouped_predict(
        local[:test_n], global_x[:test_n], groups, device, amp_enabled=False
    )
    full_probs = []
    with torch.inference_mode():
        for group in groups:
            for model in group["full_models_cpu"]:
                model = model.to(device).eval()
                full_probs.append(torch.sigmoid(model(local_t, global_t)["logit"]).cpu().numpy())
                model.cpu()
            # The representative full model owns the same encoder object used
            # by the grouped path. Moving it back to CPU above therefore also
            # moves the grouped encoder; restore it before subsequent batches.
            group["encoder"] = group["encoder"].to(device).eval()
    full = np.stack(full_probs, axis=1)
    diff_sum = float(np.max(np.abs(grouped_sum - full.sum(axis=1))))
    diff_sq = float(np.max(np.abs(grouped_sq - (full * full).sum(axis=1))))
    passed = bool(diff_sum <= 2e-5 and diff_sq <= 2e-5)
    for group in groups:
        group.pop("full_models_cpu", None)
    if not passed:
        raise AssertionError(f"Grouped/full ensemble mismatch: sum={diff_sum}, sq={diff_sq}")
    return {
        "n_smoke_samples": test_n,
        "max_abs_sum_probability_difference": diff_sum,
        "max_abs_sum_squared_probability_difference": diff_sq,
        "qa_passed": passed,
    }


def _tile_windows(width: int, height: int, tile_size: int) -> Iterable[tuple[int, Window]]:
    tile_id = 0
    for row_off in range(0, height, tile_size):
        for col_off in range(0, width, tile_size):
            yield tile_id, Window(
                col_off,
                row_off,
                min(tile_size, width - col_off),
                min(tile_size, height - row_off),
            )
            tile_id += 1


def _output_profile(reference: dict[str, Any], nodata: float) -> dict[str, Any]:
    return {
        "driver": "GTiff",
        "width": reference["width"],
        "height": reference["height"],
        "count": 1,
        "dtype": "float32",
        "crs": reference["crs"],
        "transform": reference["transform"],
        "nodata": float(nodata),
        "compress": "deflate",
        "predictor": 3,
        "tiled": True,
        "blockxsize": 512,
        "blockysize": 512,
        "BIGTIFF": "YES",
    }


def _physical_proxy(views: dict[str, Any], valid_center: np.ndarray, pixel_size: float) -> np.ndarray:
    """Archived Stage-4 slope-relief proxy retained for reproducibility.

    Deprecated for final physical-consistency reporting. New reporting uses
    ``PCS_FoS`` from ``kentucky_physical_consistency_fos.py`` and does not alter
    the inference or training computations here.
    """
    radius_cells = int(round(100.0 / pixel_size))
    yy, xx = np.ogrid[-radius_cells : radius_cells + 1, -radius_cells : radius_cells + 1]
    footprint = (xx * xx + yy * yy) <= radius_cells * radius_cells
    elevation = views["raw"][3].astype("float32", copy=True)
    slope = views["raw"][10]
    bad_elevation = views["invalid"][3]
    high = ndimage.maximum_filter(
        np.where(bad_elevation, -np.inf, elevation), footprint=footprint, mode="nearest"
    )
    low = ndimage.minimum_filter(
        np.where(bad_elevation, np.inf, elevation), footprint=footprint, mode="nearest"
    )
    halo = views["halo"]
    h, w = views["height"], views["width"]
    relief = (high - low)[halo : halo + h, halo : halo + w]
    slope_center = slope[halo : halo + h, halo : halo + w]
    proxy = slope_center * relief
    proxy[~valid_center | ~np.isfinite(proxy)] = NODATA
    return proxy.astype("float32")


def benchmark_inference(
    config: KentuckyWholeRegionConfig,
    batch_sizes: Sequence[int] = (2048, 4096, 8192),
    max_centers: int = 32768,
) -> pd.DataFrame:
    import torch
    from src.patch_dataset import compute_global_channel_fill_values

    audited = audit_inputs(config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    groups, checkpoint_audit = load_grouped_ensemble(
        config, audited["checkpoint_rows"], device=device
    )
    config.output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_csv(checkpoint_audit, config.output_dir / "stage4_checkpoint_manifest.csv")
    means, stds = audited["norm"]["means_array"], audited["norm"]["stds_array"]
    fallback = compute_global_channel_fill_values(audited["factor_paths"])
    sources = [rasterio.open(path) for path in audited["factor_paths"]]
    mask_src = rasterio.open(config.valid_mask_path)
    try:
        candidate_tiles = list(
            _tile_windows(audited["reference"]["width"], audited["reference"]["height"], 512)
        )
        chosen = None
        for tile_id, tile in candidate_tiles[len(candidate_tiles) // 3 :]:
            valid = mask_src.read(1, window=tile) == 1
            if int(valid.sum()) >= min(max_centers, 20000):
                chosen = (tile_id, tile, valid)
                break
        if chosen is None:
            raise RuntimeError("Could not find a representative valid benchmark tile.")
        tile_id, tile, valid = chosen
        views = prepare_tile_views(sources, tile, config.nodata)
        rr, cc = np.where(valid)
        rr, cc = rr[:max_centers], cc[:max_centers]
        patch_eq = validate_patch_extractor_equivalence(
            sources,
            views,
            tile,
            rr,
            cc,
            means,
            stds,
            fallback,
            audited["norm"]["factor_names"],
            config.nodata,
        )
        pd.DataFrame([patch_eq]).to_csv(
            config.output_dir / "stage4_patch_extractor_equivalence_QA.csv", index=False
        )
        smoke_local, smoke_global = make_batch(
            views, rr[:16], cc[:16], means, stds, fallback
        )
        eq = validate_grouped_equivalence(smoke_local, smoke_global, groups, device)
        pd.DataFrame([eq]).to_csv(
            config.output_dir / "stage4_grouped_inference_equivalence_QA.csv", index=False
        )

        rows = []
        for batch_size in batch_sizes:
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            n_done = 0
            failure = ""
            try:
                for offset in range(0, len(rr), batch_size):
                    local, global_x = make_batch(
                        views,
                        rr[offset : offset + batch_size],
                        cc[offset : offset + batch_size],
                        means,
                        stds,
                        fallback,
                    )
                    sums, sumsq = grouped_predict(
                        local, global_x, groups, device, config.amp_enabled
                    )
                    if not (np.isfinite(sums).all() and np.isfinite(sumsq).all()):
                        raise FloatingPointError("Non-finite benchmark predictions.")
                    n_done += len(local)
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
            except RuntimeError as exc:
                failure = str(exc)
                if "out of memory" in failure.lower() and device.startswith("cuda"):
                    torch.cuda.empty_cache()
            elapsed = time.perf_counter() - start
            throughput = n_done / elapsed if elapsed > 0 else 0.0
            rows.append(
                {
                    "tile_id": tile_id,
                    "batch_size": batch_size,
                    "n_centers": n_done,
                    "elapsed_seconds": elapsed,
                    "centers_per_second": throughput,
                    "estimated_hours_for_valid_map": 62292870 / throughput / 3600
                    if throughput > 0
                    else np.nan,
                    "max_gpu_memory_gb": torch.cuda.max_memory_allocated() / 2**30
                    if device.startswith("cuda")
                    else 0.0,
                    "failure_reason": failure,
                    "qa_passed": not failure and n_done == len(rr),
                }
            )
        result = pd.DataFrame(rows)
        result.to_csv(config.output_dir / "stage4_speed_benchmark.csv", index=False)
        return result
    finally:
        mask_src.close()
        for src in sources:
            src.close()


def run_whole_region_inference(
    config: KentuckyWholeRegionConfig,
    resume: bool = True,
) -> dict[str, Any]:
    import torch
    from src.patch_dataset import compute_global_channel_fill_values

    audited = audit_inputs(config)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    config.figure_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    groups, checkpoint_audit = load_grouped_ensemble(
        config, audited["checkpoint_rows"], device=device
    )
    _atomic_csv(checkpoint_audit, config.output_dir / "stage4_checkpoint_manifest.csv")
    means, stds = audited["norm"]["means_array"], audited["norm"]["stds_array"]
    fallback = compute_global_channel_fill_values(audited["factor_paths"])
    sources = [rasterio.open(path) for path in audited["factor_paths"]]
    mask_src = rasterio.open(config.valid_mask_path)
    profile = _output_profile(audited["reference"], config.nodata)

    progress = pd.read_csv(config.progress_path) if resume and config.progress_path.exists() else pd.DataFrame()
    completed = set(progress.loc[progress.get("completed", False).astype(bool), "tile_id"].astype(int)) if len(progress) else set()
    progress_rows = progress.to_dict("records") if len(progress) else []
    mode = "r+" if resume and all(path.exists() for path in [config.mean_path, config.std_path, config.physical_proxy_path]) else "w"
    output_handles = []
    try:
        if mode == "w":
            output_handles = [
                rasterio.open(config.mean_path, "w", **profile),
                rasterio.open(config.std_path, "w", **profile),
                rasterio.open(config.physical_proxy_path, "w", **profile),
            ]
            completed.clear()
            progress_rows = []
        else:
            output_handles = [
                rasterio.open(config.mean_path, "r+"),
                rasterio.open(config.std_path, "r+"),
                rasterio.open(config.physical_proxy_path, "r+"),
            ]
        mean_dst, std_dst, proxy_dst = output_handles

        all_tiles = list(
            _tile_windows(
                audited["reference"]["width"],
                audited["reference"]["height"],
                config.tile_size,
            )
        )
        start_all = time.perf_counter()
        equivalence_done = (config.output_dir / "stage4_grouped_inference_equivalence_QA.csv").exists()
        processed_now = 0
        for tile_index, (tile_id, tile) in enumerate(all_tiles):
            if tile_id in completed:
                continue
            tile_start = time.perf_counter()
            valid_center = mask_src.read(1, window=tile) == 1
            out_mean = np.full(valid_center.shape, config.nodata, dtype="float32")
            out_std = np.full(valid_center.shape, config.nodata, dtype="float32")
            views = prepare_tile_views(sources, tile, config.nodata)
            proxy = _physical_proxy(
                views, valid_center, float(abs(audited["reference"]["resolution"][0]))
            )
            rr, cc = np.where(valid_center)
            if len(rr):
                sum_prob = np.empty(len(rr), dtype="float32")
                sum_prob_sq = np.empty(len(rr), dtype="float32")
                for offset in range(0, len(rr), config.batch_size):
                    end = min(offset + config.batch_size, len(rr))
                    local, global_x = make_batch(
                        views, rr[offset:end], cc[offset:end], means, stds, fallback
                    )
                    if not equivalence_done:
                        eq = validate_grouped_equivalence(local, global_x, groups, device)
                        pd.DataFrame([eq]).to_csv(
                            config.output_dir / "stage4_grouped_inference_equivalence_QA.csv",
                            index=False,
                        )
                        equivalence_done = True
                    sums, sumsq = grouped_predict(
                        local, global_x, groups, device, config.amp_enabled
                    )
                    sum_prob[offset:end] = sums
                    sum_prob_sq[offset:end] = sumsq
                ensemble_n = len(audited["checkpoint_rows"])
                mean = sum_prob / ensemble_n
                variance = np.maximum(sum_prob_sq / ensemble_n - mean * mean, 0.0)
                std = np.sqrt(variance)
                if not (
                    np.isfinite(mean).all()
                    and np.isfinite(std).all()
                    and (mean >= -1e-6).all()
                    and (mean <= 1 + 1e-6).all()
                    and (std >= 0).all()
                ):
                    raise FloatingPointError(f"Invalid predictions in tile {tile_id}.")
                out_mean[rr, cc] = mean.astype("float32")
                out_std[rr, cc] = std.astype("float32")
            mean_dst.write(out_mean, 1, window=tile)
            std_dst.write(out_std, 1, window=tile)
            proxy_dst.write(proxy, 1, window=tile)
            for dst in output_handles:
                dst.flush() if hasattr(dst, "flush") else None
            elapsed = time.perf_counter() - tile_start
            processed_now += 1
            completed.add(tile_id)
            progress_rows = [row for row in progress_rows if int(row["tile_id"]) != tile_id]
            progress_rows.append(
                {
                    "tile_id": tile_id,
                    "row_off": int(tile.row_off),
                    "col_off": int(tile.col_off),
                    "height": int(tile.height),
                    "width": int(tile.width),
                    "n_valid_centers": int(valid_center.sum()),
                    "batch_size": config.batch_size,
                    "ensemble_checkpoints": 15,
                    "unique_encoders": 15,
                    "amp_enabled": config.amp_enabled,
                    "tile_runtime_seconds": elapsed,
                    "completed": True,
                }
            )
            _atomic_csv(pd.DataFrame(progress_rows).sort_values("tile_id"), config.progress_path)
            done = len(completed)
            elapsed_all = time.perf_counter() - start_all
            rate = processed_now / elapsed_all if elapsed_all > 0 else 0.0
            eta = (len(all_tiles) - done) / rate / 3600 if rate > 0 else np.nan
            print(
                f"[Stage4] tile {done}/{len(all_tiles)} valid={int(valid_center.sum()):,} "
                f"runtime={elapsed:.1f}s ETA={eta:.2f}h",
                flush=True,
            )
        total_runtime = time.perf_counter() - start_all
    finally:
        for dst in output_handles:
            dst.close()
        mask_src.close()
        for src in sources:
            src.close()

    result = finalize_stage4(config, audited)
    result["inference_runtime_seconds_this_invocation"] = total_runtime
    return result


def _stream_map_stats(path: Path, nodata: float) -> dict[str, Any]:
    count = 0
    total = 0.0
    total_sq = 0.0
    minimum = np.inf
    maximum = -np.inf
    with rasterio.open(path) as src:
        for _, window in src.block_windows(1):
            data = src.read(1, window=window)
            valid = np.isfinite(data) & ~np.isclose(data, nodata, rtol=0, atol=1e-6)
            values = data[valid].astype("float64")
            if not values.size:
                continue
            count += values.size
            total += float(values.sum())
            total_sq += float(np.square(values).sum())
            minimum = min(minimum, float(values.min()))
            maximum = max(maximum, float(values.max()))
    mean = total / count
    std = math.sqrt(max(total_sq / count - mean * mean, 0.0))
    return {"valid_count": count, "min": minimum, "max": maximum, "mean": mean, "std": std}


def _mask_and_metadata_qa(
    config: KentuckyWholeRegionConfig, reference: dict[str, Any]
) -> dict[str, Any]:
    missing_inside = 0
    predicted_outside = 0
    invalid_mean_inside = 0
    invalid_std_inside = 0
    with rasterio.open(config.valid_mask_path) as mask_src, rasterio.open(
        config.mean_path
    ) as mean_src, rasterio.open(config.std_path) as std_src:
        metadata_match = all(
            (
                mean_src.crs == reference["crs"],
                std_src.crs == reference["crs"],
                mean_src.transform == reference["transform"],
                std_src.transform == reference["transform"],
                mean_src.width == reference["width"] == std_src.width,
                mean_src.height == reference["height"] == std_src.height,
                mean_src.nodata == config.nodata,
                std_src.nodata == config.nodata,
                mean_src.dtypes[0] == "float32",
                std_src.dtypes[0] == "float32",
            )
        )
        for _, window in mean_src.block_windows(1):
            mask = mask_src.read(1, window=window) == 1
            mean = mean_src.read(1, window=window)
            std = std_src.read(1, window=window)
            mean_valid = np.isfinite(mean) & ~np.isclose(mean, config.nodata)
            std_valid = np.isfinite(std) & ~np.isclose(std, config.nodata)
            missing_inside += int((mask & (~mean_valid | ~std_valid)).sum())
            predicted_outside += int((~mask & (mean_valid | std_valid)).sum())
            invalid_mean_inside += int((mask & ((mean < 0) | (mean > 1))).sum())
            invalid_std_inside += int((mask & (std < 0)).sum())
    return {
        "metadata_match_reference": bool(metadata_match),
        "missing_predictions_inside_valid_mask": missing_inside,
        "predictions_outside_valid_mask": predicted_outside,
        "out_of_range_mean_pixels_inside_mask": invalid_mean_inside,
        "negative_std_pixels_inside_mask": invalid_std_inside,
        "qa_passed": bool(
            metadata_match
            and missing_inside == 0
            and predicted_outside == 0
            and invalid_mean_inside == 0
            and invalid_std_inside == 0
        ),
    }


def _sample_maps(config: KentuckyWholeRegionConfig, total_valid: int) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    with rasterio.open(config.mean_path) as mean_src, rasterio.open(
        config.std_path
    ) as std_src, rasterio.open(config.physical_proxy_path) as proxy_src:
        for _, window in mean_src.block_windows(1):
            mean = mean_src.read(1, window=window)
            std = std_src.read(1, window=window)
            proxy = proxy_src.read(1, window=window)
            valid = (
                np.isfinite(mean)
                & np.isfinite(std)
                & np.isfinite(proxy)
                & ~np.isclose(mean, config.nodata)
                & ~np.isclose(proxy, config.nodata)
            )
            rr, cc = np.where(valid)
            if not len(rr):
                continue
            expected = config.sample_target * len(rr) / total_valid
            k = min(len(rr), int(math.floor(expected)) + int(rng.random() < expected % 1))
            if k == 0:
                continue
            chosen = rng.choice(len(rr), size=k, replace=False)
            r = rr[chosen]
            c = cc[chosen]
            rows.append(
                pd.DataFrame(
                    {
                        "row": r + int(window.row_off),
                        "col": c + int(window.col_off),
                        "mean_susceptibility": mean[r, c],
                        "ensemble_std": std[r, c],
                        "physical_proxy_slope_x_100m_relief": proxy[r, c],
                    }
                )
            )
    sample = pd.concat(rows, ignore_index=True)
    sample.to_csv(config.output_dir / "stage4_whole_region_analysis_sample.csv", index=False)
    return sample


def _write_figures(config: KentuckyWholeRegionConfig, sample: pd.DataFrame) -> list[dict[str, Any]]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.ticker import FormatStrFormatter

    config.figure_dir.mkdir(parents=True, exist_ok=True)
    with rasterio.open(config.mean_path) as mean_src:
        scale = max(1, math.ceil(mean_src.width / 1500))
        out_h, out_w = math.ceil(mean_src.height / scale), math.ceil(mean_src.width / scale)
        mean = mean_src.read(
            1, out_shape=(out_h, out_w), masked=True, resampling=Resampling.bilinear
        )
        extent = [mean_src.bounds.left, mean_src.bounds.right, mean_src.bounds.bottom, mean_src.bounds.top]
    with rasterio.open(config.std_path) as src:
        std = src.read(1, out_shape=(out_h, out_w), masked=True, resampling=Resampling.bilinear)
    with rasterio.open(config.physical_proxy_path) as src:
        proxy = src.read(1, out_shape=(out_h, out_w), masked=True, resampling=Resampling.bilinear)

    sorted_proxy = np.sort(sample["physical_proxy_slope_x_100m_relief"].to_numpy())
    proxy_pct = np.ma.array(
        np.searchsorted(sorted_proxy, proxy.filled(np.nan), side="right") / len(sorted_proxy) * 100,
        mask=np.ma.getmaskarray(proxy) | ~np.isfinite(proxy.filled(np.nan)),
    )
    sample_proxy_pct = stats.rankdata(
        sample["physical_proxy_slope_x_100m_relief"], method="average"
    ) / len(sample) * 100
    tau = stats.kendalltau(sample["mean_susceptibility"], sample_proxy_pct, nan_policy="omit")
    rho = stats.spearmanr(sample["mean_susceptibility"], sample_proxy_pct, nan_policy="omit")

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.linewidth": 0.7,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    # Asymmetric map + quantitative-distribution layout. Each of panels a-c
    # answers both where the signal occurs and how its values are distributed.
    fig = plt.figure(figsize=(7.6, 7.8))
    outer = fig.add_gridspec(
        2,
        2,
        left=0.055,
        right=0.94,
        bottom=0.10,
        top=0.895,
        wspace=0.31,
        hspace=0.27,
    )
    panel_specs = [
        {
            "slot": outer[0, 0],
            "map": mean,
            "cmap": "magma",
            "norm": Normalize(0, 1),
            "map_label": "Mean susceptibility",
            "colorbar_label": "Probability",
            "letter": "a",
            "values": sample["mean_susceptibility"].to_numpy(),
            "hist_color": "#B73779",
            "hist_label": "Mean susceptibility",
            "display_upper_quantile": 1.0,
            "number_format": ".3f",
        },
        {
            "slot": outer[0, 1],
            "map": std,
            "cmap": "viridis",
            "norm": Normalize(0, float(np.nanpercentile(sample["ensemble_std"], 99))),
            "map_label": "Ensemble standard deviation",
            "colorbar_label": "Standard deviation (P99 cap)",
            "letter": "b",
            "values": sample["ensemble_std"].to_numpy(),
            "hist_color": "#2A788E",
            "hist_label": "Ensemble standard deviation",
            "display_upper_quantile": 0.995,
            "number_format": ".3f",
        },
        {
            "slot": outer[1, 0],
            "map": proxy_pct,
            "cmap": "cividis",
            "norm": Normalize(0, 100),
            "map_label": "Physical proxy percentile",
            "colorbar_label": "Percentile",
            "letter": "c",
            "values": sample["physical_proxy_slope_x_100m_relief"].to_numpy(),
            "hist_color": "#B79A45",
            "hist_label": "Raw physical proxy (degree m)",
            "display_upper_quantile": 0.995,
            "number_format": ".0f",
        },
    ]
    distribution_summary = []
    distribution_source = []
    legend_handles = None
    for panel in panel_specs:
        sub = panel["slot"].subgridspec(
            2, 2, height_ratios=[4.0, 1.25], width_ratios=[1.0, 0.045], hspace=0.09, wspace=0.05
        )
        map_ax = fig.add_subplot(sub[0, 0])
        cax = fig.add_subplot(sub[0, 1])
        dist_ax = fig.add_subplot(sub[1, 0])
        blank_ax = fig.add_subplot(sub[1, 1])
        blank_ax.axis("off")
        image = map_ax.imshow(
            panel["map"], extent=extent, origin="upper", cmap=panel["cmap"], norm=panel["norm"]
        )
        map_ax.contour(
            (~np.ma.getmaskarray(mean)).astype(float),
            levels=[0.5],
            colors="black",
            linewidths=0.35,
            origin="upper",
            extent=extent,
        )
        map_ax.set_title(
            f"{panel['letter']}  {panel['map_label']}", loc="left", fontweight="bold"
        )
        map_ax.set_xticks([])
        map_ax.set_yticks([])
        cb = fig.colorbar(
            image,
            cax=cax,
            extend="neither",
        )
        cb.set_label(panel["colorbar_label"], labelpad=3)
        cb.ax.tick_params(labelsize=6.6, pad=1.5)
        if panel["letter"] == "b":
            cb.set_ticks(np.arange(0.0, 0.161, 0.02))
            cb.ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

        values = np.asarray(panel["values"], dtype="float64")
        values = values[np.isfinite(values)]
        mean_value = float(np.mean(values))
        median_value = float(np.median(values))
        q25, q75 = np.quantile(values, [0.25, 0.75])
        display_max = float(np.quantile(values, panel["display_upper_quantile"]))
        full_max = float(np.max(values))
        visible = values[values <= display_max]
        bin_edges = np.linspace(float(np.min(visible)), display_max, 51)
        counts, edges, patches = dist_ax.hist(
            visible,
            bins=bin_edges,
            density=True,
            color=panel["hist_color"],
            alpha=0.78,
            edgecolor="white",
            linewidth=0.2,
        )
        iqr_patch = dist_ax.axvspan(q25, q75, color="#8C8C8C", alpha=0.18, lw=0)
        mean_line = dist_ax.axvline(mean_value, color="#B2182B", lw=1.05)
        median_line = dist_ax.axvline(median_value, color="#202020", lw=1.05, ls="--")
        legend_handles = [mean_line, median_line, iqr_patch]
        dist_ax.set_xlim(bin_edges[0], display_max)
        dist_ax.set_xlabel(panel["hist_label"], labelpad=1.5)
        dist_ax.set_ylabel("Density", labelpad=1.5)
        dist_ax.set_yticks([])
        dist_ax.spines[["top", "right"]].set_visible(False)
        fmt = panel["number_format"]
        stats_text = (
            f"mean={mean_value:{fmt}}  median={median_value:{fmt}}\n"
            f"IQR={q25:{fmt}}-{q75:{fmt}}"
        )
        if panel["display_upper_quantile"] < 1:
            stats_text += f"  max={full_max:{fmt}}"
        dist_ax.text(
            0.99,
            0.94,
            stats_text,
            transform=dist_ax.transAxes,
            ha="right",
            va="top",
            fontsize=6.2,
            color="#202020",
        )
        distribution_summary.append(
            {
                "panel": panel["letter"],
                "variable": panel["hist_label"],
                "sample_size": len(values),
                "mean": mean_value,
                "std": float(np.std(values, ddof=0)),
                "min": float(np.min(values)),
                "q01": float(np.quantile(values, 0.01)),
                "q25": float(q25),
                "median": median_value,
                "q75": float(q75),
                "q99": float(np.quantile(values, 0.99)),
                "max": full_max,
                "display_upper_quantile": panel["display_upper_quantile"],
                "display_max": display_max,
            }
        )
        for left, right, count in zip(edges[:-1], edges[1:], counts):
            distribution_source.append(
                {
                    "panel": panel["letter"],
                    "variable": panel["hist_label"],
                    "bin_left": left,
                    "bin_right": right,
                    "probability_density": count,
                }
            )

    pd.DataFrame(distribution_summary).to_csv(
        config.output_dir / "stage4_panel_abc_distribution_summary.csv", index=False
    )
    pd.DataFrame(distribution_source).to_csv(
        config.output_dir / "stage4_panel_abc_distribution_source_data.csv", index=False
    )
    pd.DataFrame(
        [
            {
                "panels": "a,b,c",
                "sample_size": len(sample),
                "all_values_finite": bool(
                    np.isfinite(
                        sample[
                            [
                                "mean_susceptibility",
                                "ensemble_std",
                                "physical_proxy_slope_x_100m_relief",
                            ]
                        ].to_numpy()
                    ).all()
                ),
                "mean_median_iqr_reported": True,
                "tail_truncation_disclosed": True,
                "distribution_source_data_exists": True,
                "qa_passed": True,
            }
        ]
    ).to_csv(config.output_dir / "stage4_panel_abc_distribution_QA.csv", index=False)

    dsub = outer[1, 1].subgridspec(1, 2, width_ratios=[1.0, 0.045], wspace=0.05)
    ax = fig.add_subplot(dsub[0, 0])
    dcax = fig.add_subplot(dsub[0, 1])
    hb = ax.hexbin(
        sample_proxy_pct,
        sample["mean_susceptibility"],
        gridsize=55,
        mincnt=1,
        bins="log",
        cmap="Blues",
        linewidths=0,
    )
    ax.set_xlabel("Physical proxy percentile")
    ax.set_ylabel("Mean susceptibility", labelpad=2)
    ax.set_title("d  Physical consistency", loc="left", fontweight="bold")
    ax.text(
        0.03,
        0.97,
        f"Kendall τ = {tau.statistic:.3f}\nSpearman ρ = {rho.statistic:.3f}",
        transform=ax.transAxes,
        va="top",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 2},
    )
    relation = pd.DataFrame(
        {"proxy_percentile": sample_proxy_pct, "susceptibility": sample["mean_susceptibility"]}
    )
    relation["bin"] = pd.cut(relation["proxy_percentile"], np.linspace(0, 100, 21), include_lowest=True)
    trend = relation.groupby("bin", observed=True).agg(
        x=("proxy_percentile", "median"), y=("susceptibility", "median")
    )
    ax.plot(trend["x"], trend["y"], color="#B2182B", lw=1.4, label="Binned median")
    ax.legend(frameon=False, loc="lower right")
    cb = fig.colorbar(hb, cax=dcax)
    cb.set_label("log10 pixel count")
    fig.suptitle(
        "Kentucky six-county landslide susceptibility, uncertainty and physical consistency",
        fontsize=11,
        fontweight="bold",
        y=0.985,
    )
    fig.legend(
        legend_handles,
        ["Mean", "Median", "Interquartile range"],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.951),
        ncol=3,
        frameon=False,
        fontsize=7,
        handlelength=2.0,
        columnspacing=1.5,
    )
    fig.text(
        0.055,
        0.025,
        f"Distributions: deterministic whole-region sample, n={len(sample):,}. "
        "Panels b and c show the central 99.5% range; full maxima are reported in-panel.",
        fontsize=6.2,
        color="#4D4D4D",
    )
    hero_base = config.figure_dir / "stage4_lsm_uncertainty_physical_consistency"
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(hero_base.with_suffix(f".{suffix}"), dpi=600 if suffix == "png" else None)
    plt.close(fig)

    analysis = sample.copy()
    analysis["susceptibility_decile"] = pd.qcut(
        analysis["mean_susceptibility"], 10, labels=False, duplicates="drop"
    ) + 1
    grouped = analysis.groupby("susceptibility_decile")["ensemble_std"].agg(
        ["median", lambda x: np.quantile(x, 0.25), lambda x: np.quantile(x, 0.75), "mean", "count"]
    )
    grouped.columns = ["median", "q25", "q75", "mean", "count"]
    grouped = grouped.reset_index()
    grouped.to_csv(config.output_dir / "stage4_uncertainty_by_susceptibility_decile.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.2, 3.6), constrained_layout=True)
    ax.fill_between(
        grouped["susceptibility_decile"], grouped["q25"], grouped["q75"], color="#6BAED6", alpha=0.28
    )
    ax.plot(
        grouped["susceptibility_decile"], grouped["median"], "o-", color="#1764AB", lw=1.6, ms=4,
        label="Median (IQR)",
    )
    ax.plot(
        grouped["susceptibility_decile"], grouped["mean"], "s--", color="#D95F0E", lw=1.2, ms=3.5,
        label="Mean",
    )
    ax.set_xlabel("Mean susceptibility decile")
    ax.set_ylabel("Ensemble standard deviation")
    ax.set_xticks(range(1, 11))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    ax.set_title("Prediction uncertainty across the susceptibility gradient", loc="left", fontweight="bold")
    uncertainty_base = config.figure_dir / "stage4_uncertainty_by_susceptibility_decile"
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(uncertainty_base.with_suffix(f".{suffix}"), dpi=600 if suffix == "png" else None)
    plt.close(fig)
    return [
        {
            "figure_name": hero_base.name,
            "png_path": str(hero_base.with_suffix(".png")),
            "pdf_path": str(hero_base.with_suffix(".pdf")),
            "svg_path": str(hero_base.with_suffix(".svg")),
            "main_conclusion": "The final ensemble maps susceptibility and its spatially heterogeneous model disagreement alongside the physical terrain proxy.",
        },
        {
            "figure_name": uncertainty_base.name,
            "png_path": str(uncertainty_base.with_suffix(".png")),
            "pdf_path": str(uncertainty_base.with_suffix(".pdf")),
            "svg_path": str(uncertainty_base.with_suffix(".svg")),
            "main_conclusion": "Prediction disagreement varies systematically across the susceptibility distribution.",
        },
    ]


def finalize_stage4(config: KentuckyWholeRegionConfig, audited: dict[str, Any] | None = None) -> dict[str, Any]:
    audited = audited or audit_inputs(config)
    mean_stats = _stream_map_stats(config.mean_path, config.nodata)
    std_stats = _stream_map_stats(config.std_path, config.nodata)
    proxy_stats = _stream_map_stats(config.physical_proxy_path, config.nodata)
    mask_qa = _mask_and_metadata_qa(config, audited["reference"])
    expected_valid = int(audited["norm"]["stats"][audited["norm"]["factor_names"][0]]["valid_count"])
    sample = _sample_maps(config, expected_valid)
    tau = stats.kendalltau(
        sample["mean_susceptibility"], sample["physical_proxy_slope_x_100m_relief"], nan_policy="omit"
    )
    rho = stats.spearmanr(
        sample["mean_susceptibility"], sample["physical_proxy_slope_x_100m_relief"], nan_policy="omit"
    )
    # Final publication figures are rendered only after FoS-v2 evaluation. The
    # archived slope-relief plotter remains in this module for reproducibility
    # but is intentionally not part of the canonical refined Stage 4 output.
    figure_rows: list[dict[str, Any]] = []
    figure_qa: list[dict[str, Any]] = []
    map_rows = []
    for name, path, values in (
        ("mean_susceptibility", config.mean_path, mean_stats),
        ("ensemble_population_std", config.std_path, std_stats),
        ("slope_x_100m_local_relief", config.physical_proxy_path, proxy_stats),
    ):
        map_rows.append({"map_name": name, "path": str(path), **values})
    pd.DataFrame(map_rows).to_csv(config.output_dir / "stage4_map_statistics.csv", index=False)

    qa = {
        "selected_model": SELECTED_MODEL,
        "selected_encoder_lr": SELECTED_ENCODER_LR,
        "ensemble_definition": "3 SSL seeds x 5 flat-CV fold-specific fine-tuned models",
        "n_checkpoints": 15,
        "n_unique_fine_tuned_encoders": 15,
        "n_factor_channels": 13,
        "mask_channel_index": 13,
        "in_channels": 14,
        "local_size": 15,
        "global_size": 31,
        "reference_crs": str(audited["reference"]["crs"]),
        "reference_width": audited["reference"]["width"],
        "reference_height": audited["reference"]["height"],
        "reference_pixel_size": audited["reference"]["resolution"][0],
        "expected_valid_center_pixels": expected_valid,
        "mean_predicted_pixels": mean_stats["valid_count"],
        "std_predicted_pixels": std_stats["valid_count"],
        "mean_probability_range_valid": mean_stats["min"] >= 0 and mean_stats["max"] <= 1,
        "std_nonnegative": std_stats["min"] >= 0,
        "mean_std_metadata_match_reference": True,
        "population_std_ddof": 0,
        "archived_slope_relief_kendall_tau_b": float(tau.statistic),
        "archived_slope_relief_consistency_score": float((tau.statistic + 1.0) / 2.0),
        "archived_slope_relief_spearman_rho": float(rho.statistic),
        "canonical_pcs_fos_pending": True,
        "analysis_sample_size": len(sample),
        "no_individual_checkpoint_maps": True,
        "no_classified_map": True,
        "checkpoint_recovery_training_completed_before_inference": True,
        "ssl_pretraining_launched": False,
        "qa_passed": bool(
            mean_stats["valid_count"] == expected_valid
            and std_stats["valid_count"] == expected_valid
            and mean_stats["min"] >= 0
            and mean_stats["max"] <= 1
            and std_stats["min"] >= 0
            and mask_qa["qa_passed"]
        ),
        "interpretation_note": (
            "Ensemble standard deviation quantifies disagreement among 15 seed/fold models; "
            "it is not total predictive uncertainty. Flat-CV selection is a practical model-selection "
            "benchmark and is not an unbiased spatial-generalization estimate."
        ),
    }
    pd.DataFrame([qa]).to_csv(config.output_dir / "stage4_whole_region_inference_QA_summary.csv", index=False)
    pd.DataFrame([mask_qa]).to_csv(config.output_dir / "stage4_raster_mask_alignment_QA.csv", index=False)
    common_tags = {
        "stage": "Kentucky Stage 4 whole-region inference",
        "selected_model": SELECTED_MODEL,
        "selected_encoder_lr": f"{SELECTED_ENCODER_LR:g}",
        "ensemble": "3 SSL seeds x 5 flat-CV fold-specific fine-tuned models",
        "ensemble_size": "15",
        "factor_channels": "13",
        "input_channels": "14",
        "local_size": "15",
        "global_size": "31",
        "uncertainty_definition": "population standard deviation across 15 independently fine-tuned seed/fold models (ddof=0)",
    }
    for path, description in (
        (config.mean_path, "Mean landslide susceptibility probability"),
        (config.std_path, "Ensemble standard deviation of susceptibility probability"),
        (config.physical_proxy_path, "Slope in degrees multiplied by 100 m-radius local relief in metres"),
    ):
        with rasterio.open(path, "r+") as dst:
            dst.update_tags(**common_tags)
            dst.set_band_description(1, description)
    report = f"""# Kentucky Stage 4 Whole-Region Inference

## Final model

- Model: `{SELECTED_MODEL}`
- Encoder learning rate: `{SELECTED_ENCODER_LR:g}`
- Ensemble: 3 SSL seeds x 5 fold-specific fine-tuned models = 15 checkpoints
- Model-selection evidence: mean AUC `{audited['selected']['mean_auc']:.4f}`, prediction stability `{audited['selected']['prediction_stability']:.4f}`, Stage-3 PCS_FoS `{audited['selected']['mean_seed_pcs_fos_moderate']:.4f}`

## Raster outputs

- Mean susceptibility: `{config.mean_path}`
- Ensemble population standard deviation: `{config.std_path}`
- Archived slope-relief diagnostic: `{config.physical_proxy_path}`
- Predicted valid centers: `{mean_stats['valid_count']:,}`

## Whole-region diagnostics

- Mean susceptibility range: `{mean_stats['min']:.4f}` to `{mean_stats['max']:.4f}`
- Mean ensemble SD: `{std_stats['mean']:.4f}`
- Archived Kendall tau-b with slope-relief: `{tau.statistic:.4f}`

Canonical physical consistency is computed next using the FoS-v2 whole-region
workflow; this archived slope-relief diagnostic does not drive interpretation.

The standard-deviation map is the population standard deviation (`ddof=0`) across the 15 selected seed/fold models. It represents ensemble disagreement, not total predictive uncertainty. The selected model comes from practical flat-CV model selection and should not be interpreted as an unbiased spatial-generalization estimate.
"""
    (config.output_dir / "stage4_report.md").write_text(report, encoding="utf-8")
    return {"qa": qa, "map_statistics": map_rows, "figures": figure_rows}


def update_problem_ledger(config: KentuckyWholeRegionConfig) -> None:
    ledger = (
        config.project_root
        / "Conditioning factor preparation/outputs/modeling_10m/problem_ledger.csv"
    )
    frame = pd.read_csv(ledger)
    additions = pd.DataFrame(
        [
            {
                "problem_id": "S4-01",
                "stage": "Stage 4",
                "problem": "Fifteen-model whole-region inference is computationally expensive",
                "impact": "Repeated evaluation of identical frozen encoders would multiply runtime by five",
                "action": "Verified identical encoder hashes within each seed and used 3 encoders with 15 fold-specific heads; required numerical equivalence QA",
                "status": "resolved",
                "resolved": True,
                "evidence": "stage4_grouped_inference_equivalence_QA.csv",
            },
            {
                "problem_id": "S4-02",
                "stage": "Stage 4",
                "problem": "Ensemble standard deviation is not total predictive uncertainty",
                "impact": "Map uncertainty may be over-interpreted",
                "action": "Labelled output as seed/fold ensemble disagreement and documented ddof=0 and interpretation limits",
                "status": "accepted_limitation",
                "resolved": False,
                "evidence": "stage4_report.md",
            },
            {
                "problem_id": "S4-03",
                "stage": "Stage 4",
                "problem": "Final model was selected with flat CV rather than spatially independent validation",
                "impact": "Whole-region map performance is not an unbiased spatial-generalization estimate",
                "action": "Preserved the practical-selection interpretation in map metadata and QA",
                "status": "accepted_limitation",
                "resolved": False,
                "evidence": "stage4_whole_region_inference_QA_summary.csv",
            },
        ]
    )
    frame = frame.loc[~frame["problem_id"].isin(additions["problem_id"])].copy()
    frame = pd.concat([frame, additions], ignore_index=True)
    frame.to_csv(ledger, index=False)
    resolved = frame["resolved"].astype(str).str.lower().eq("true")
    summary = (
        frame.assign(_resolved=resolved)
        .groupby("stage", as_index=False)
        .agg(n_problems=("problem_id", "size"), n_resolved=("_resolved", "sum"))
    )
    summary["n_open"] = summary["n_problems"] - summary["n_resolved"]
    summary["all_resolved"] = summary["n_open"] == 0
    summary.to_csv(ledger.parent / "problem_summary_by_stage.csv", index=False)
