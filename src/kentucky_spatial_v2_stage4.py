"""Stage 4 whole-region inference for the Kentucky spatial-v2 protocol.

The module is intentionally gated by the spatial Stage 3 family-winner table.
Legacy Flat-CV selections and checkpoints are never inspected.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import time
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import rasterio
from numpy.lib.stride_tricks import sliding_window_view
from rasterio.windows import Window

from src.kentucky_spatial_v2_data import PHYSICAL_FACTORS, SpatialV2Config
from src.kentucky_whole_region_inference import _read_reflect_window


NODATA = -9999.0


@dataclass(frozen=True)
class Stage4Paths:
    root: Path
    outputs: Path
    checkpoints: Path
    comparison: Path

    @classmethod
    def from_config(cls, config: SpatialV2Config) -> "Stage4Paths":
        root = config.paths.outputs / "stage4_whole_region_inference"
        return cls(
            root=root,
            outputs=root / "rasters",
            checkpoints=config.paths.checkpoints / "stage3_spatial_model_development",
            comparison=config.paths.outputs / "stage3_spatial_model_development" / "comparison",
        )


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def _normalization(config: SpatialV2Config) -> tuple[np.ndarray, np.ndarray]:
    path = (
        config.paths.outputs
        / "stage0_protocol/normalization_stats_10m_14numerical_aspect_cyclic.json"
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("model_factor_names") != config.model_factor_names:
        raise RuntimeError("Stage 4 normalization channel order is not spatial-v2 canonical.")
    means = np.asarray(payload["means"], dtype="float32")[:, None, None]
    stds = np.asarray(payload["stds"], dtype="float32")[:, None, None]
    if means.shape != (14, 1, 1) or not np.isfinite(means).all() or not (stds > 0).all():
        raise RuntimeError("Invalid spatial-v2 normalization statistics.")
    return means, stds


def _factor_paths(config: SpatialV2Config) -> list[Path]:
    paths = [config.paths.raster_dir / f"{name}_10m.tif" for name in PHYSICAL_FACTORS]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing spatial-v2 factor rasters: {missing}")
    return paths


def resolve_selected_ensembles(config: SpatialV2Config) -> pd.DataFrame:
    """Resolve selected SSL and Scratch ensembles without accessing the outer test."""

    paths = Stage4Paths.from_config(config)
    winners_path = paths.comparison / "stage3_spatial_v2_family_winners.csv"
    if not winners_path.exists():
        raise RuntimeError("Stage 4 blocked: Stage 3 family winners do not exist.")
    winners = pd.read_csv(winners_path)
    scratch = winners.loc[winners["model_family"].eq("scratch")]
    ssl = winners.loc[winners["selected_overall_ssl"].astype(bool)]
    if len(scratch) != 1 or len(ssl) != 1:
        raise RuntimeError("Stage 4 requires one Scratch winner and one overall SSL winner.")

    manifest_path = config.paths.outputs / "stage3_spatial_model_development/stage3_manifest.csv"
    manifest = pd.read_csv(manifest_path)
    rows: list[dict[str, Any]] = []
    for ensemble_name, winner in (("Scratch", scratch.iloc[0]), ("Selected SSL", ssl.iloc[0])):
        matched = manifest.loc[
            manifest["model_family"].eq(winner["model_family"])
            & np.isclose(manifest["encoder_lr"].astype(float), float(winner["encoder_lr"]), rtol=1e-9, atol=0)
            & np.isclose(manifest["head_lr"].astype(float), float(winner["head_lr"]), rtol=1e-9, atol=0)
        ].copy()
        if len(matched) != 15:
            raise RuntimeError(f"{ensemble_name} setting does not contain 15 training realizations.")
        for item in matched.itertuples(index=False):
            checkpoint = paths.checkpoints / item.job_id / "best.pt"
            if not checkpoint.exists():
                raise RuntimeError(f"Stage 4 blocked by missing checkpoint: {checkpoint}")
            rows.append(
                {
                    "ensemble": ensemble_name,
                    "model_family": item.model_family,
                    "encoder_lr": float(item.encoder_lr),
                    "head_lr": float(item.head_lr),
                    "seed": int(item.seed),
                    "inner_fold_id": int(item.inner_fold_id),
                    "job_id": item.job_id,
                    "checkpoint_path": str(checkpoint.resolve()),
                }
            )
    result = pd.DataFrame(rows).sort_values(["ensemble", "seed", "inner_fold_id"])
    if result.groupby("ensemble").size().to_dict() != {"Scratch": 15, "Selected SSL": 15}:
        raise RuntimeError("Stage 4 ensemble cardinality QA failed.")
    paths.root.mkdir(parents=True, exist_ok=True)
    result.to_csv(paths.root / "stage4_selected_ensemble_manifest.csv", index=False)
    return result


def _create_model(checkpoint_path: str | Path, device: Any):
    import torch
    from src.models_resnet18 import create_dual_view_resnet18_classifier

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    metadata = payload.get("config", {})
    if metadata.get("protocol") != "spatial-v2.1" or int(metadata.get("in_channels", -1)) != 15:
        raise RuntimeError(f"Noncanonical Stage 4 checkpoint: {checkpoint_path}")
    model = create_dual_view_resnet18_classifier(
        in_channels=15,
        shared_encoder=True,
        fusion_mode="fixed_alpha",
        alpha=0.2,
        small_input_stem=True,
        dropout=float(metadata.get("dropout", 0.3)),
    )
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return model.to(device).eval()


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


def _prepare_views(sources: Sequence[Any], tile: Window) -> dict[str, Any]:
    halo = 15
    height, width = int(tile.height), int(tile.width)
    physical, external = _read_reflect_window(
        sources,
        int(tile.row_off) - halo,
        int(tile.col_off) - halo,
        height + 2 * halo,
        width + 2 * halo,
    )
    valid = np.isfinite(physical).all(axis=0) & (physical != NODATA).all(axis=0) & external
    radians = np.deg2rad(physical[0].astype("float64", copy=False))
    model_stack = np.empty((14, *physical.shape[1:]), dtype="float32")
    model_stack[0] = np.sin(radians).astype("float32")
    model_stack[1] = np.cos(radians).astype("float32")
    model_stack[2:] = physical[1:]
    global_values = sliding_window_view(model_stack, (31, 31), axis=(1, 2))
    global_valid = sliding_window_view(valid, (31, 31))
    local_values = sliding_window_view(model_stack[:, 8:-8, 8:-8], (15, 15), axis=(1, 2))
    local_valid = sliding_window_view(valid[8:-8, 8:-8], (15, 15))
    return {
        "local": local_values,
        "global": global_values,
        "local_valid": local_valid,
        "global_valid": global_valid,
    }


def _make_batch(
    views: dict[str, Any],
    rr: np.ndarray,
    cc: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    outputs = []
    for key, valid_key in (("local", "local_valid"), ("global", "global_valid")):
        values = np.moveaxis(views[key][:, rr, cc], 0, 1).astype("float32", copy=True)
        valid = views[valid_key][rr, cc].copy()
        for index in range(len(values)):
            if not valid[index].any():
                raise RuntimeError("Stage 4 encountered a patch without valid context.")
            medians = np.median(values[index][:, valid[index]], axis=1).astype("float32")
            values[index][:, ~valid[index]] = medians[:, None]
        values = (values - means[None]) / (stds[None] + 1e-6)
        outputs.append(
            np.ascontiguousarray(
                np.concatenate([values, valid[:, None].astype("float32")], axis=1)
            )
        )
    return outputs[0], outputs[1]


def _predict_models(models: Sequence[Any], local: np.ndarray, global_x: np.ndarray, device: Any) -> np.ndarray:
    import torch

    local_t = torch.from_numpy(local).to(device=device, non_blocking=True)
    global_t = torch.from_numpy(global_x).to(device=device, non_blocking=True)
    predictions = []
    with torch.inference_mode(), torch.autocast(
        device_type=device.type,
        dtype=torch.float16,
        enabled=device.type == "cuda",
    ):
        for model in models:
            predictions.append(torch.sigmoid(model(local_t, global_t)["logit"]).float().cpu())
    return torch.stack(predictions, dim=1).numpy()


def preflight_stage4(config: SpatialV2Config) -> pd.DataFrame:
    paths = Stage4Paths.from_config(config)
    checks: list[dict[str, Any]] = []
    try:
        manifest = resolve_selected_ensembles(config)
        checks.extend(
            [
                {"check": "selected_ensembles", "value": manifest["ensemble"].nunique(), "expected": 2, "qa_passed": True},
                {"check": "models_per_ensemble", "value": int(manifest.groupby("ensemble").size().min()), "expected": 15, "qa_passed": True},
            ]
        )
    except Exception as error:
        checks.append({"check": "stage3_gate", "value": str(error), "expected": "ready", "qa_passed": False})
    normalization_path = (
        config.paths.outputs
        / "stage0_protocol/normalization_stats_10m_14numerical_aspect_cyclic.json"
    )
    normalization = json.loads(normalization_path.read_text(encoding="utf-8"))
    expected_valid_centers = int(normalization["n_valid_pixels"])
    with rasterio.open(config.paths.valid_mask) as source:
        valid_centers = int((source.read(1) == 1).sum())
        checks.append(
            {
                "check": "valid_centers",
                "value": valid_centers,
                "expected": expected_valid_centers,
                "qa_passed": valid_centers == expected_valid_centers,
            }
        )
    frame = pd.DataFrame(checks)
    paths.root.mkdir(parents=True, exist_ok=True)
    frame.to_csv(paths.root / "stage4_preflight_QA.csv", index=False)
    return frame


def audit_stage4_outputs(config: SpatialV2Config, outputs: dict[str, Path]) -> Path:
    """Validate alignment, support, value ranges, and difference arithmetic."""

    paths = Stage4Paths.from_config(config)
    required = {"ssl_mean", "ssl_sd", "scratch_mean", "scratch_sd", "delta_mean", "delta_sd"}
    if set(outputs) != required or not all(Path(path).exists() for path in outputs.values()):
        raise RuntimeError("Stage 4 raster audit requires all six canonical outputs.")
    normalization = json.loads(
        (
            config.paths.outputs
            / "stage0_protocol/normalization_stats_10m_14numerical_aspect_cyclic.json"
        ).read_text(encoding="utf-8")
    )
    expected_valid = int(normalization["n_valid_pixels"])
    sources = {name: rasterio.open(path) for name, path in outputs.items()}
    rows: list[dict[str, Any]] = []
    try:
        reference = sources["ssl_mean"]
        alignment_passed = all(
            source.crs == reference.crs
            and source.transform == reference.transform
            and source.width == reference.width
            and source.height == reference.height
            and source.nodata == reference.nodata
            for source in sources.values()
        )
        valid_count = 0
        max_delta_mean_error = 0.0
        max_delta_sd_error = 0.0
        range_passed = True
        support_passed = True
        for _, window in reference.block_windows(1):
            arrays = {
                name: source.read(1, window=window).astype("float64")
                for name, source in sources.items()
            }
            valid_masks = {
                name: np.isfinite(array) & (array != sources[name].nodata)
                for name, array in arrays.items()
            }
            reference_valid = valid_masks["ssl_mean"]
            support_passed &= all(
                np.array_equal(mask, reference_valid) for mask in valid_masks.values()
            )
            if not reference_valid.any():
                continue
            valid_count += int(reference_valid.sum())
            ssl_mean = arrays["ssl_mean"][reference_valid]
            scratch_mean = arrays["scratch_mean"][reference_valid]
            ssl_sd = arrays["ssl_sd"][reference_valid]
            scratch_sd = arrays["scratch_sd"][reference_valid]
            delta_mean = arrays["delta_mean"][reference_valid]
            delta_sd = arrays["delta_sd"][reference_valid]
            range_passed &= bool(
                np.isfinite(
                    np.concatenate((ssl_mean, scratch_mean, ssl_sd, scratch_sd, delta_mean, delta_sd))
                ).all()
                and ((ssl_mean >= 0) & (ssl_mean <= 1)).all()
                and ((scratch_mean >= 0) & (scratch_mean <= 1)).all()
                and (ssl_sd >= 0).all()
                and (scratch_sd >= 0).all()
            )
            max_delta_mean_error = max(
                max_delta_mean_error,
                float(np.max(np.abs(delta_mean - (ssl_mean - scratch_mean)))),
            )
            max_delta_sd_error = max(
                max_delta_sd_error,
                float(np.max(np.abs(delta_sd - (ssl_sd - scratch_sd)))),
            )
        rows.extend(
            [
                {"check": "exact_raster_alignment", "value": alignment_passed, "expected": True, "qa_passed": alignment_passed},
                {"check": "identical_valid_support", "value": support_passed, "expected": True, "qa_passed": support_passed},
                {"check": "valid_center_count", "value": valid_count, "expected": expected_valid, "qa_passed": valid_count == expected_valid},
                {"check": "finite_probability_and_sd_ranges", "value": range_passed, "expected": True, "qa_passed": range_passed},
                {"check": "delta_mean_max_absolute_error", "value": max_delta_mean_error, "expected": "<=1e-6", "qa_passed": max_delta_mean_error <= 1e-6},
                {"check": "delta_sd_max_absolute_error", "value": max_delta_sd_error, "expected": "<=1e-6", "qa_passed": max_delta_sd_error <= 1e-6},
            ]
        )
    finally:
        for source in sources.values():
            source.close()
    output = paths.root / "stage4_raster_QA.csv"
    frame = pd.DataFrame(rows)
    frame.to_csv(output, index=False)
    if not frame["qa_passed"].astype(bool).all():
        raise RuntimeError(f"Stage 4 raster QA failed; see {output}")
    return output


def run_stage4_inference(
    config: SpatialV2Config,
    *,
    tile_size: int = 256,
    batch_size: int = 1024,
    device_name: str = "cuda",
) -> dict[str, Path]:
    """Generate selected-SSL and Scratch mean/SD maps plus their differences."""

    import torch

    paths = Stage4Paths.from_config(config)
    manifest = resolve_selected_ensembles(config)
    means, stds = _normalization(config)
    factor_paths = _factor_paths(config)
    device = torch.device(device_name if torch.cuda.is_available() else "cpu")
    models = {
        ensemble: [_create_model(path, device) for path in group["checkpoint_path"]]
        for ensemble, group in manifest.groupby("ensemble", sort=False)
    }
    paths.outputs.mkdir(parents=True, exist_ok=True)
    outputs = {
        "ssl_mean": paths.outputs / "selected_ssl_mean_susceptibility_10m.tif",
        "ssl_sd": paths.outputs / "selected_ssl_prediction_sd_10m.tif",
        "scratch_mean": paths.outputs / "selected_scratch_mean_susceptibility_10m.tif",
        "scratch_sd": paths.outputs / "selected_scratch_prediction_sd_10m.tif",
        "delta_mean": paths.outputs / "ssl_minus_scratch_mean_susceptibility_10m.tif",
        "delta_sd": paths.outputs / "ssl_minus_scratch_prediction_sd_10m.tif",
    }
    with rasterio.open(factor_paths[0]) as reference:
        profile = reference.profile.copy()
        width, height = reference.width, reference.height
    profile.update(
        driver="GTiff",
        dtype="float32",
        count=1,
        nodata=NODATA,
        tiled=True,
        compress="deflate",
        predictor=3,
        BIGTIFF="YES",
    )
    progress_path = paths.root / "stage4_tile_progress.csv"
    progress = pd.read_csv(progress_path) if progress_path.exists() else pd.DataFrame()
    completed = set(progress.loc[progress.get("qa_passed", False).astype(bool), "tile_id"].astype(int)) if len(progress) else set()
    if config.raw.get("adoption") and completed and not all(path.exists() for path in outputs.values()):
        raise RuntimeError("Stage 4 resume has completed tiles but missing raster files; do not overwrite or skip tiles.")
    mode = "r+" if completed and all(path.exists() for path in outputs.values()) else "w"
    destinations = {name: rasterio.open(path, mode, **profile) if mode == "w" else rasterio.open(path, "r+") for name, path in outputs.items()}
    sources = [rasterio.open(path) for path in factor_paths]
    mask_source = rasterio.open(config.paths.valid_mask)
    rows = progress.to_dict("records") if len(progress) else []
    try:
        tiles = list(_tile_windows(width, height, tile_size))
        for tile_id, tile in tiles:
            if tile_id in completed:
                continue
            if config.raw.get("adoption"):
                import shutil
                storage = Path(config.raw["execution"]["large_storage"])
                if shutil.disk_usage(storage).free < int(config.raw["execution"]["minimum_free_gib"]) * 2**30:
                    raise RuntimeError("Stage 4 stopped at the reserved free-space limit; no files deleted.")
            started = time.time()
            center_valid = mask_source.read(1, window=tile) == 1
            rr, cc = np.nonzero(center_valid)
            arrays = {name: np.full(center_valid.shape, NODATA, dtype="float32") for name in outputs}
            if len(rr):
                views = _prepare_views(sources, tile)
                predicted = {"Selected SSL": [], "Scratch": []}
                for start in range(0, len(rr), batch_size):
                    subset = slice(start, start + batch_size)
                    local, global_x = _make_batch(views, rr[subset], cc[subset], means, stds)
                    for ensemble in predicted:
                        predicted[ensemble].append(_predict_models(models[ensemble], local, global_x, device))
                ssl = np.concatenate(predicted["Selected SSL"], axis=0)
                scratch = np.concatenate(predicted["Scratch"], axis=0)
                if ssl.shape != (len(rr), 15) or scratch.shape != (len(rr), 15):
                    raise RuntimeError("Stage 4 ensemble prediction shape QA failed.")
                ssl_mean, ssl_sd = ssl.mean(axis=1), ssl.std(axis=1, ddof=0)
                scratch_mean, scratch_sd = scratch.mean(axis=1), scratch.std(axis=1, ddof=0)
                values = {
                    "ssl_mean": ssl_mean,
                    "ssl_sd": ssl_sd,
                    "scratch_mean": scratch_mean,
                    "scratch_sd": scratch_sd,
                    "delta_mean": ssl_mean - scratch_mean,
                    "delta_sd": ssl_sd - scratch_sd,
                }
                for name, value in values.items():
                    if not np.isfinite(value).all():
                        raise FloatingPointError(f"Nonfinite Stage 4 values in {name}, tile {tile_id}.")
                    arrays[name][rr, cc] = value.astype("float32")
            for name, destination in destinations.items():
                destination.write(arrays[name], 1, window=tile)
            rows = [row for row in rows if int(row["tile_id"]) != tile_id]
            rows.append(
                {
                    "tile_id": tile_id,
                    "n_valid_centers": len(rr),
                    "runtime_sec": time.time() - started,
                    "qa_passed": True,
                }
            )
            _atomic_csv(pd.DataFrame(rows).sort_values("tile_id"), progress_path)
            print(f"[spatial-v2 Stage 4] {tile_id + 1}/{len(tiles)} valid={len(rr):,}", flush=True)
    finally:
        for source in sources:
            source.close()
        mask_source.close()
        for destination in destinations.values():
            destination.close()
    audit_stage4_outputs(config, outputs)
    return outputs


def plot_stage4_figure(config: SpatialV2Config, *, display_metric=None, destination=None) -> list[Path]:
    """Render regional distributions with the publication's selected metric."""

    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize, TwoSlopeNorm
    from matplotlib.ticker import MaxNLocator
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from rasterio.enums import Resampling

    from src.kentucky_spatial_v2_manuscript import (
        MM,
        SpatialV2ManuscriptPaths,
        configure_nature_style,
        export_figure,
    )

    configure_nature_style()
    paths = Stage4Paths.from_config(config)
    manuscript = SpatialV2ManuscriptPaths.from_config(config)
    if display_metric is None:
        manifest = manuscript.output / "publication_numbering.json"
        display_metric = (json.loads(manifest.read_text(encoding="utf-8")).get("prediction_display_metric", "sd")
                          if manifest.exists() else "sd")
    if display_metric not in {"sd", "stability"}:
        raise ValueError(display_metric)
    if destination is not None:
        from dataclasses import replace
        destination = Path(destination)
        manuscript = replace(manuscript, output=destination / "metadata",
                             figures=destination / "figures", source_data=destination / "source_data")
    raster_qa = pd.read_csv(paths.root / "stage4_raster_QA.csv")
    if not raster_qa["qa_passed"].astype(bool).all():
        raise RuntimeError("Figure 10 requires passing Stage 4 raster QA.")
    selected_family = resolve_selected_ensembles(config).query("ensemble == 'Selected SSL'")["model_family"].iloc[0]
    ssl_name = {"vicreg": "VICReg", "simsiam": "SimSiam",
                "contrastive_learning": "SimCLR", "masked_reconstruction": "Masked reconstruction"}[selected_family]
    rasters = {
        "ssl_mean": paths.outputs / "selected_ssl_mean_susceptibility_10m.tif",
        "scratch_mean": paths.outputs / "selected_scratch_mean_susceptibility_10m.tif",
        "ssl_sd": paths.outputs / "selected_ssl_prediction_sd_10m.tif",
        "scratch_sd": paths.outputs / "selected_scratch_prediction_sd_10m.tif",
        "delta_mean": paths.outputs / "ssl_minus_scratch_mean_susceptibility_10m.tif",
        "delta_sd": paths.outputs / "ssl_minus_scratch_prediction_sd_10m.tif",
    }
    from src.kentucky_spatial_v2_map_sync import resolve_synced_maps
    synchronized = None if config.raw.get("adoption") else resolve_synced_maps(config.paths.root)
    if synchronized is not None:
        rasters = synchronized
    missing = [str(path) for path in rasters.values() if not path.exists()]
    if missing:
        raise RuntimeError(f"Figure 10 blocked by missing Stage 4 rasters: {missing}")

    arrays: dict[str, np.ndarray] = {}
    extent = None
    for name, path in rasters.items():
        with rasterio.open(path) as source:
            scale = min(1.0, 2_200 / max(source.width, source.height))
            out_shape = (
                max(1, int(round(source.height * scale))),
                max(1, int(round(source.width * scale))),
            )
            array = source.read(1, out_shape=out_shape, resampling=Resampling.bilinear).astype("float32")
            array[array == source.nodata] = np.nan
            arrays[name] = array
            if extent is None:
                extent = (source.bounds.left, source.bounds.right, source.bounds.bottom, source.bounds.top)
    common_valid = np.logical_and.reduce([np.isfinite(value) for value in arrays.values()])
    if not common_valid.any():
        raise RuntimeError("Figure 10 has no common valid map support.")
    for name in arrays:
        arrays[name][~common_valid] = np.nan

    sd_max = float(
        max(
            np.nanpercentile(arrays["ssl_sd"], 99.5),
            np.nanpercentile(arrays["scratch_sd"], 99.5),
        )
    )
    delta_mean_cap = float(np.nanpercentile(np.abs(arrays["delta_mean"]), 99))
    delta_sd_cap = float(np.nanpercentile(np.abs(arrays["delta_sd"]), 99))
    specifications = [
        ("ssl_mean", f"{ssl_name}\nMean susceptibility", "RdYlGn_r", 0.0, 1.0, None, "Mean susceptibility"),
        ("scratch_mean", "Supervised baseline\nMean susceptibility", "RdYlGn_r", 0.0, 1.0, None, "Mean susceptibility"),
        ("ssl_sd", f"{ssl_name}\nPrediction SD", "magma", 0.0, sd_max, None, "Prediction SD"),
        ("scratch_sd", "Supervised baseline\nPrediction SD", "magma", 0.0, sd_max, None, "Prediction SD"),
        ("delta_mean", "Mean susceptibility difference", "RdBu_r", -delta_mean_cap, delta_mean_cap, 0.0, f"{ssl_name} minus\nSupervised baseline"),
        ("delta_sd", "Prediction SD difference", "RdBu_r", -delta_sd_cap, delta_sd_cap, 0.0, f"{ssl_name} minus\nSupervised baseline"),
    ]
    if display_metric == "stability":
        arrays["ssl_sd"] = 1.0 - arrays["ssl_sd"].astype("float64")
        arrays["scratch_sd"] = 1.0 - arrays["scratch_sd"].astype("float64")
        arrays["delta_sd"] = -arrays["delta_sd"].astype("float64")
        np.testing.assert_allclose(arrays["ssl_sd"] - arrays["scratch_sd"],
                                   arrays["delta_sd"], atol=2e-7, rtol=0)
        specifications[2] = ("ssl_sd", f"{ssl_name}\nPrediction stability", "magma", 1-sd_max, 1., None, "Prediction stability")
        specifications[3] = ("scratch_sd", "Supervised baseline\nPrediction stability", "magma", 1-sd_max, 1., None, "Prediction stability")
        specifications[5] = ("delta_sd", "Prediction stability difference", "RdBu", -delta_sd_cap, delta_sd_cap, 0., f"{ssl_name} minus\nSupervised baseline")
        # Each row compares VICReg/selected SSL, the baseline, and their difference.
        specifications = [specifications[i] for i in (0, 1, 4, 2, 3, 5)]
    landscape = display_metric == "stability"
    font_size = 10.0
    plt.rcParams.update({
        "font.size": font_size, "axes.titlesize": font_size,
        "axes.labelsize": font_size, "xtick.labelsize": font_size,
        "ytick.labelsize": font_size, "legend.fontsize": font_size,
    })
    layout_height = 237.49 * MM
    row_heading_space = 10.0 / 72
    figure_height = layout_height + 3 * row_heading_space
    axes, histogram_axes, colorbar_axes = [], [], []
    if landscape:
        width, height = 234., 166.
        fig = plt.figure(figsize=(width * MM, height * MM))
        def axis_mm(x, y, w, h):
            return fig.add_axes([x / width, y / height, w / width, h / height])
        map_width = 54.5
        map_height = map_width * (extent[3]-extent[2]) / (extent[1]-extent[0])
        hist_height, map_hist_gap = 12., 7.5
        for i in range(6):
            row, col = divmod(i, 3)
            x, hist_y = 10.5 + 74 * col, (97. if row == 0 else 18.5)
            map_y = hist_y + hist_height + map_hist_gap
            axes.append(axis_mm(x, map_y, map_width, map_height))
            colorbar_axes.append(axis_mm(x + map_width + 1.1, map_y, 1.9, map_height))
            histogram_axes.append(axis_mm(x, hist_y, map_width, hist_height))
    else:
        fig = plt.figure(figsize=(183 * MM, figure_height))
        outer = fig.add_gridspec(3, 1, hspace=0.25, left=0.075, right=0.900,
                                bottom=0.08, top=0.968)
        for row in range(3):
            row_grid = outer[row].subgridspec(
                2, 5, height_ratios=[4.25, 1.06], width_ratios=[1, 0.032, 0.24, 1, 0.032],
                wspace=0.055, hspace=0.16,
            )
            for column in (0, 3):
                axes.append(fig.add_subplot(row_grid[0, column]))
                colorbar_axes.append(fig.add_subplot(row_grid[0, column + 1]))
                histogram_axes.append(fig.add_subplot(row_grid[1, column]))
        for index, panels in enumerate(zip(axes, colorbar_axes, histogram_axes)):
            row_shift = (2 - index // 2) * row_heading_space
            for panel in panels:
                position = panel.get_position(original=True)
                panel.set_position([position.x0, (position.y0 * layout_height + row_shift) / figure_height,
                                    position.width, position.height * layout_height / figure_height])
    source_rows: list[dict[str, Any]] = []
    histogram_rows: list[dict[str, Any]] = []
    if not landscape:
        evaluation = pd.read_csv(config.paths.outputs / "stage3_spatial_model_development/comparison/stage3_spatial_v2_locked_outer_test_family_evaluation.csv")
    for index, (axis, spec) in enumerate(zip(axes, specifications)):
        name, title, cmap_name, vmin, vmax, center, colorbar_label = spec
        norm = TwoSlopeNorm(vmin=vmin, vcenter=center, vmax=vmax) if center is not None else Normalize(vmin, vmax)
        image = axis.imshow(
            arrays[name], extent=extent, origin="upper", cmap=cmap_name,
            vmin=None if norm else vmin, vmax=None if norm else vmax, norm=norm,
            interpolation="nearest", rasterized=True,
        )
        axis.contour(
            np.isfinite(arrays[name]).astype("uint8"), levels=[0.5], colors="#333333",
            linewidths=0.35, extent=extent, origin="upper",
        )
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)
        axis.set_axis_off()
        if landscape and "\n" in title:
            model, metric = title.split("\n")
            short_metric = {"Mean susceptibility": "susceptibility", "Prediction stability": "stability"}
            title = f"{model}: {short_metric[metric]}"
        axis.set_title(f"({'abcdef'[index]}) {title}", loc="left", fontweight="bold",
                       pad=7.5 if landscape else 3)
        cax = colorbar_axes[index]
        ticks = [vmin, 0.5 * (vmin + vmax), vmax]
        colorbar = fig.colorbar(image, cax=cax, orientation="vertical", ticks=ticks, format="%.2f")
        colorbar.set_label(colorbar_label, labelpad=2.0)
        colorbar.ax.tick_params(pad=1.5, length=2.0, width=0.6)

        # Float64 clipping keeps both float32-rounded tails inside the edge bins.
        values = arrays[name][common_valid].astype("float64")
        hist_axis = histogram_axes[index]
        epsilon = max((vmax - vmin) * 1e-9, np.finfo(float).eps)
        counts, edges = np.histogram(np.clip(values, vmin + epsilon, vmax - epsilon),
                                    bins=np.linspace(vmin, vmax, 41))
        percentages = counts / len(values) * 100.0
        bars = hist_axis.bar((edges[:-1] + edges[1:]) / 2, percentages, width=np.diff(edges),
                             edgecolor="white", linewidth=0.18)
        for bar, midpoint in zip(bars, (edges[:-1] + edges[1:]) / 2):
            bar.set_facecolor(image.cmap(image.norm(midpoint)))
        mean, median = float(np.mean(values)), float(np.median(values))
        q25, q75 = np.quantile(values, [0.25, 0.75])
        hist_axis.axvspan(max(q25, vmin), min(q75, vmax), color="#4D4D4D", alpha=0.10, lw=0)
        hist_axis.axvline(np.clip(mean, vmin, vmax), color="#171717", lw=0.9)
        hist_axis.axvline(np.clip(median, vmin, vmax), color="#171717", lw=0.9, ls="--")
        hist_axis.set_xlim(vmin, vmax)
        hist_axis.set_ylim(0, max(float(percentages.max()) * 1.18, 1.0))
        hist_axis.xaxis.set_major_locator(MaxNLocator(nbins=4 if landscape else 5))
        hist_axis.set_ylabel("Cells (%)", labelpad=2)
        stability_label = "Prediction stability" if display_metric == "stability" else "Prediction SD"
        hist_axis.set_xlabel(colorbar_label if not name.startswith("delta_") else
                             "Mean susceptibility difference" if name == "delta_mean" else
                             stability_label + " difference", labelpad=1.8)
        hist_axis.spines[["top", "right"]].set_visible(False)
        hist_axis.tick_params(length=2, pad=3.5)
        summary = f"Mean {mean:.3f}; median {median:.3f}"
        if landscape:
            hist_axis.annotate(summary, (0, 1), xycoords="axes fraction", xytext=(0, 3),
                               textcoords="offset points", ha="left", va="bottom", fontsize=font_size)
        else:
            hist_axis.text(1.0, 1.03, summary, transform=hist_axis.transAxes,
                           ha="right", va="bottom", fontsize=font_size)
        if not landscape and index < 2:
            family = selected_family if index == 0 else "scratch"
            score = evaluation.loc[evaluation["model_family"].eq(family)].iloc[0]
            metrics = f"AUC {score['ensemble_record_weighted_auc']:.3f}\nStability {score['prediction_stability']:.3f}"
            axis.text(-0.085, -0.075, metrics, transform=axis.transAxes,
                      va="bottom", fontsize=font_size, linespacing=1.0)
        histogram_rows.extend({"panel": "abcdef"[index], "left": float(left), "right": float(right),
                               "count": int(count), "percent": float(percent),
                               "n_display_cells": len(values)}
                              for left, right, count, percent in zip(edges[:-1], edges[1:], counts, percentages))
        source_rows.append(
            {
                "panel": "abcdef"[index],
                "raster": name,
                "source_raster": str(rasters[name]),
                "display_transform": ("negative" if name == "delta_sd" else "one_minus") if display_metric == "stability" and name.endswith("sd") else "identity",
                "n_display_cells": int(values.size),
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "sd": float(np.std(values, ddof=0)),
                "minimum": float(np.min(values)),
                "maximum": float(np.max(values)),
                "display_vmin": vmin,
                "display_vmax": vmax,
            }
        )
    fig.legend(handles=[
        Patch(facecolor="#4D4D4D", alpha=0.10, edgecolor="none", label="Interquartile range"),
        Line2D([0], [0], color="#171717", lw=0.9, label="Mean"),
        Line2D([0], [0], color="#171717", lw=0.9, ls="--", label="Median"),
    ], loc="lower center", bbox_to_anchor=(0.5, .006 if landscape else 0.003 * layout_height / figure_height), ncol=3, frameon=False,
        handlelength=2, columnspacing=1.5, fontsize=font_size)
    qa = manuscript.output / "figure_QA"
    qa.mkdir(parents=True, exist_ok=True)
    (qa / "Figure_10_display_notes.txt").write_text(
        ("Displayed location-wise stability is 1 - population SD; stability differences are the negative of SD differences. "
         "Stability maps share a lower display limit at one minus the larger SD 99.5th percentile, and upper limit one. "
         if display_metric == "stability" else
         "Prediction SD maps share an upper display limit at the larger of the two 99.5th percentiles. ") +
        "Difference maps use symmetric limits at the 99th percentile of absolute differences. "
        "Histogram tails beyond these limits are accumulated in the edge bins. "
        "Histograms summarize the common valid resampled display grid, not every native 10 m cell. "
        "Mean, median and IQR are computed before clipping." +
        ("\n" if landscape else " AUC and stability annotations use the locked outer test.\n"),
        encoding="utf-8")
    manuscript.source_data.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(source_rows).to_csv(manuscript.source_data / "Figure_10_source_data.csv", index=False)
    pd.DataFrame(histogram_rows).to_csv(manuscript.source_data / "Figure_10_histogram_source_data.csv", index=False)
    outputs = export_figure(
        fig,
        manuscript.figures / "Figure_10_whole_region_susceptibility_and_prediction_stability",
        tight=False,
    )
    pd.DataFrame(
        [{"path": str(path.resolve()), "suffix": path.suffix.lower()} for path in outputs]
    ).to_csv(manuscript.output / "spatial_v2_stage4_figure_export_manifest.csv", index=False)
    return outputs
