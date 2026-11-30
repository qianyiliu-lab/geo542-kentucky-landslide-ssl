"""Independent, descriptive terrain-position analysis; no model fitting."""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from scipy.signal import fftconvolve


RADII = (100, 300, 900)
COVERAGE = 0.8
NODATA = -9999.0
MTPI_CLASSES = ["Very low", "Low", "Middle", "High", "Very high"]
DELTA_CLASSES = ["Large negative", "Small negative", "Near zero", "Small positive", "Large positive"]


def paths(root):
    config = root if hasattr(root, "paths") else None
    root = config.paths.root if config else root
    base = config.paths.outputs if config else root / "outputs/kentucky_six_county_10m/spatial_v2"
    out = base / "mtpi_analysis"
    maps = base / "stage4_whole_region_inference/rasters"
    return {
        "root": root, "base": base, "out": out,
        "figures": config.paths.figures / "mtpi_analysis" if config else root / "figures/kentucky_six_county_10m/spatial_v2/mtpi_analysis",
        "dem": root / "Conditioning factor preparation/data/processed/modeling_10m/rasters_hybrid_13factor/elevation_10m.tif",
        "context_dem": root / "Conditioning factor preparation/data/intermediate/dem_buffered_10m.tif",
        "vicreg_mean": maps / "selected_ssl_mean_susceptibility_10m.tif",
        "scratch_mean": maps / "selected_scratch_mean_susceptibility_10m.tif",
        "vicreg_sd": maps / "selected_ssl_prediction_sd_10m.tif",
        "scratch_sd": maps / "selected_scratch_prediction_sd_10m.tif",
        "delta_mean": maps / "ssl_minus_scratch_mean_susceptibility_10m.tif",
        "delta_sd": maps / "ssl_minus_scratch_prediction_sd_10m.tif",
        "manifest": base / "stage4_whole_region_inference/stage4_selected_ensemble_manifest.csv",
        "winners": base / "stage3_spatial_model_development/comparison/stage3_spatial_v2_family_winners.csv",
    }


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_record(path):
    path = Path(path)
    stat = path.stat()
    return {"path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": sha256(path)}


def preflight(root):
    """Check provenance and reproduce a deterministic geographic sample of map cells."""
    import torch
    from src.kentucky_spatial_v2_data import load_spatial_v2_config
    from src.kentucky_spatial_v2_stage4 import _normalization, _factor_paths, _prepare_views, _make_batch, _create_model, _predict_models

    p = paths(root)
    p["out"].mkdir(parents=True, exist_ok=True)
    config = root if hasattr(root, "paths") else load_spatial_v2_config(root / "Conditioning factor preparation/config/kentucky_modeling_spatial_v2.yaml")
    manifest = pd.read_csv(p["manifest"])
    winners = pd.read_csv(p["winners"])
    assert set(manifest.model_family) == {"vicreg", "scratch"}
    for family, group in manifest.groupby("model_family"):
        win = winners.loc[winners.model_family.eq(family)].iloc[0]
        assert len(group) == 15 and group[["seed", "inner_fold_id"]].drop_duplicates().shape[0] == 15
        assert np.allclose(group.encoder_lr, win.encoder_lr, atol=0, rtol=1e-12)
        assert np.allclose(group.head_lr, win.head_lr, atol=0, rtol=1e-12)
    assert bool(winners.loc[winners.model_family.eq("vicreg"), "selected_overall_ssl"].iloc[0])
    metadata = []
    inputs = {key: file_record(p[key]) for key in ("dem", "vicreg_mean", "scratch_mean", "vicreg_sd", "scratch_sd", "delta_mean", "delta_sd", "manifest", "winners")}
    with rasterio.open(p["dem"]) as dem:
        reference = (dem.shape, dem.transform, dem.bounds)
        assert dem.crs.to_epsg() == 3088 and dem.res == (10, 10)
        for key in ("dem", "vicreg_mean", "scratch_mean", "vicreg_sd", "scratch_sd", "delta_mean", "delta_sd"):
            with rasterio.open(p[key]) as source:
                assert (source.shape, source.transform, source.bounds) == reference
                if source.crs != dem.crs:
                    assert str(source.crs).startswith("LOCAL_CS[") and "Kentucky Single Zone" in str(source.crs)
                metadata.append({"raster": key, "crs_read": str(source.crs), "shape": source.shape, "transform": list(source.transform)[:6]})

    rng = np.random.default_rng(420900)
    centers = []
    with rasterio.open(p["vicreg_mean"]) as source:
        # One valid center in each occupied macro-cell covers the map rather than one patch.
        for rlo, rhi in zip(np.linspace(0, source.height, 7, dtype=int)[:-1], np.linspace(0, source.height, 7, dtype=int)[1:]):
            for clo, chi in zip(np.linspace(0, source.width, 9, dtype=int)[:-1], np.linspace(0, source.width, 9, dtype=int)[1:]):
                block = source.read(1, window=Window(clo, rlo, chi-clo, rhi-rlo))
                idx = np.flatnonzero(np.isfinite(block) & (block != source.nodata))
                if len(idx):
                    rr, cc = np.unravel_index(rng.choice(idx), block.shape)
                    centers.append((int(rlo+rr), int(clo+cc)))
    means, stds = _normalization(config)
    local, global_x = [], []
    with ExitStack() as stack:
        sources = [stack.enter_context(rasterio.open(x)) for x in _factor_paths(config)]
        for row, col in centers:
            views = _prepare_views(sources, Window(col, row, 1, 1))
            a, b = _make_batch(views, np.array([0]), np.array([0]), means, stds)
            local.append(a)
            global_x.append(b)
    local, global_x = np.concatenate(local), np.concatenate(global_x)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    probe_rows, checkpoints, repairs, original_errors = [], [], [], []
    for family, group in manifest.groupby("model_family"):
        predictions, original_predictions = [], []
        for item in group.itertuples():
            print(f"Probe {item.job_id}", flush=True)
            record = file_record(item.checkpoint_path)
            record.update({"model_family": family, "job_id": item.job_id})
            checkpoints.append(record)
            model = _create_model(item.checkpoint_path, device)
            predicted = _predict_models([model], local, global_x, device)[:, 0]
            predictions.append(predicted)
            del model
            backup = Path(item.checkpoint_path).with_name("best_before_epoch_rule_v1.pt")
            if backup.exists():
                model = _create_model(backup, device)
                original_predictions.append(_predict_models([model], local, global_x, device)[:, 0])
                del model
                repairs.append({"family": family, "old_checkpoint": file_record(backup), "new_checkpoint": record})
            else:
                original_predictions.append(predicted)
        values = np.stack(predictions, axis=1)
        original = np.stack(original_predictions, axis=1)
        for stat, actual in (("mean", values.mean(axis=1)), ("sd", values.std(axis=1, ddof=0))):
            with rasterio.open(p[f"{family}_{stat}"]) as source:
                saved = np.array([source.read(1, window=Window(c, r, 1, 1))[0, 0] for r, c in centers])
            before = original.mean(axis=1) if stat == "mean" else original.std(axis=1, ddof=0)
            original_errors.append(float(np.max(np.abs(saved-before))))
            for (r, c), observed, recalculated in zip(centers, saved, actual):
                probe_rows.append({"model_family": family, "statistic": stat, "row": r, "col": c, "map_value": float(observed), "recomputed_value": float(recalculated), "absolute_error": float(abs(observed-recalculated))})
    frame = pd.DataFrame(probe_rows)
    frame.to_csv(p["out"] / "checkpoint_map_probe.csv", index=False)
    max_error = float(frame.absolute_error.max())
    current = max_error <= 0.001
    original_error = max(original_errors)
    result = {"passed": current or original_error <= 0.001, "maps_match_current_checkpoints": current,
              "repair_required": not current, "checkpoint_replacements": repairs if not current else [],
              "old_checkpoint_map_probe_max_error": original_error,
              "probe_centers": len(centers), "max_map_probe_absolute_error": max_error,
              "tolerance": 0.001, "tolerance_reason": "FP16 inference may depend on batch geometry; probe is not a full-map proof.",
              "raster_metadata": metadata, "input_files": inputs, "checkpoint_files": checkpoints,
              "crs_action": "Use DEM EPSG:3088 for derived assets; grids and Stage 4 source-profile code agree. Do not reproject or modify original rasters.",
              "limitations": ["Checkpoint consistency tested at deterministic spatially distributed centers, not every pixel."]}
    dump(p["out"] / "preflight_QA.json", result)
    print(json.dumps({k: v for k, v in result.items() if k in ("passed", "probe_centers", "max_map_probe_absolute_error")}), flush=True)
    if not result["passed"]:
        raise RuntimeError("Neither current nor archived checkpoints reproduce existing maps; analysis blocked.")
    return result


def verified_preflight(root):
    p = paths(root)
    report = json.loads((p["out"] / "preflight_QA.json").read_text())
    if not report["passed"]:
        raise RuntimeError("Input preflight has not passed.")
    for item in [*report["input_files"].values(), *report["checkpoint_files"]]:
        stat = Path(item["path"]).stat()
        if stat.st_size != item["bytes"] or stat.st_mtime_ns != item["mtime_ns"]:
            if sha256(item["path"]) != item["sha256"]:
                raise RuntimeError(f"Input changed since preflight: {item['path']}")
    return report


def replace_moments(mean, sd, old, new, n=15):
    """Replace one ensemble member using its first and second moments."""
    mean, sd, old, new = [np.asarray(x, dtype="float64") for x in (mean, sd, old, new)]
    updated_mean = mean + (new-old)/n
    variance = sd**2 + mean**2 + (new**2-old**2)/n - updated_mean**2
    if np.nanmin(variance) < -1e-5:
        raise RuntimeError("Negative variance after checkpoint replacement: input version mismatch.")
    return updated_mean.astype("float32"), np.sqrt(np.maximum(variance, 0)).astype("float32")


def audit_stored_tiles(reference_path, output_paths, completed):
    """A progress marker is insufficient: check durable on-disk support and ranges."""
    from src.kentucky_spatial_v2_stage4 import _tile_windows
    bad = []
    with ExitStack() as stack:
        source = stack.enter_context(rasterio.open(reference_path))
        outputs = {key: stack.enter_context(rasterio.open(path)) for key, path in output_paths.items()}
        for tile_id, window in _tile_windows(source.width, source.height, 512):
            if tile_id not in completed:
                continue
            reference = source.read(1, window=window)
            expected = np.isfinite(reference) & (reference != source.nodata)
            for key, dataset in outputs.items():
                value = dataset.read(1, window=window)
                valid = np.isfinite(value) & (value != dataset.nodata)
                upper = .5 if key == "vicreg_sd_current" else 1
                if not np.array_equal(valid, expected) or not ((value[valid] >= 0) & (value[valid] <= upper+1e-6)).all():
                    bad.append(tile_id)
                    break
    return bad


def repair_maps(root, resume=False):
    """Update only the changed member, retaining the unchanged fourteen members."""
    import torch
    from src.kentucky_spatial_v2_data import load_spatial_v2_config
    from src.kentucky_spatial_v2_stage4 import _normalization, _factor_paths, _prepare_views, _create_model, _predict_models, _tile_windows

    p = paths(root)
    pre = verified_preflight(root)
    if not pre["repair_required"]:
        return
    replacements = pre["checkpoint_replacements"]
    if len(replacements) != 1 or replacements[0]["family"] != "vicreg":
        raise RuntimeError("Incremental repair requires exactly one verified VICReg replacement.")
    stamp = p["out"] / "map_update_QA.json"
    if resume and stamp.exists():
        prior = json.loads(stamp.read_text())
        if prior["passed"] and prior["preflight_sha256"] == sha256(p["out"] / "preflight_QA.json"):
            return
    cfg = load_spatial_v2_config(root / "Conditioning factor preparation/config/kentucky_modeling_spatial_v2.yaml")
    means, stds = _normalization(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    models = [_create_model(replacements[0][key]["path"], device).to(memory_format=torch.channels_last) for key in ("old_checkpoint", "new_checkpoint")]
    rasters = p["out"] / "rasters"
    rasters.mkdir(parents=True, exist_ok=True)
    log = p["out"] / "map_update_progress.json"
    signature = sha256(p["out"] / "preflight_QA.json")
    done = set()
    if resume and log.exists():
        state = json.loads(log.read_text())
        if state["preflight_sha256"] != signature:
            raise RuntimeError("Map update resume input signature changed.")
        done = set(state["completed_tiles"])
    with rasterio.open(p["dem"]) as dem:
        profile = dem.profile.copy()
    profile.update(driver="GTiff", dtype="float32", count=1, nodata=NODATA, tiled=True, blockxsize=256, blockysize=256, compress="deflate", predictor=3, BIGTIFF="IF_SAFER")
    target_names = ("vicreg_mean_current", "vicreg_sd_current", "replaced_member_old_probability", "replaced_member_new_probability")
    output_paths = {key: rasters / f"{key}_10m.tif" for key in target_names}
    if done:
        bad = audit_stored_tiles(p["vicreg_mean"], output_paths, done)
        if bad:
            dump(p["out"] / "map_update_durability_recovery.json", {"invalid_marked_complete_tiles": bad, "completed_markers_before": len(done), "action": "Recompute only tiles whose saved support/ranges do not match the reference; flush rasters before progress commit."})
            done.difference_update(bad)
            dump(log, {"preflight_sha256": signature, "completed_tiles": sorted(done)})
            print(f"Recompute {len(bad)} non-durable tiles; preserve {len(done)} validated tiles", flush=True)
    with ExitStack() as stack:
        factors = [stack.enter_context(rasterio.open(x)) for x in _factor_paths(cfg)]
        old_mean, old_sd = [stack.enter_context(rasterio.open(p[key])) for key in ("vicreg_mean", "vicreg_sd")]
        destinations = {}
        for key in target_names:
            destination = rasters / f"{key}_10m.tif"
            if done and not destination.exists():
                raise RuntimeError("Incomplete map update resume assets.")
            destinations[key] = stack.enter_context(rasterio.open(destination, "r+") if done else rasterio.open(destination, "w", **profile))
        tiles = list(_tile_windows(profile["width"], profile["height"], 512))
        start = time.time()
        pixels = 0
        for tile_id, window in tiles:
            if tile_id in done:
                continue
            mu, sd = old_mean.read(1, window=window), old_sd.read(1, window=window)
            rr, cc = np.nonzero(np.isfinite(mu) & (mu != NODATA))
            arrays = {key: np.full(mu.shape, NODATA, dtype="float32") for key in target_names}
            if len(rr):
                views = _prepare_views(factors, window)
                parts = []
                for start_i in range(0, len(rr), 256):
                    r, c = rr[start_i:start_i+256], cc[start_i:start_i+256]
                    inputs = []
                    for key, mask_key in (("local", "local_valid"), ("global", "global_valid")):
                        values = np.moveaxis(views[key][:, r, c], 0, 1).astype("float32", copy=True)
                        valid = views[mask_key][r, c]
                        # All-valid patches need no median calculation or imputation.
                        for i in np.flatnonzero(~valid.all(axis=(1, 2))):
                            median = np.median(values[i][:, valid[i]], axis=1).astype("float32")
                            values[i][:, ~valid[i]] = median[:, None]
                        values = (values-means[None])/(stds[None]+1e-6)
                        inputs.append(np.ascontiguousarray(np.concatenate((values, valid[:, None].astype("float32")), axis=1)))
                    parts.append(_predict_models(models, *inputs, device))
                predictions = np.concatenate(parts)
                new_mu, new_sd = replace_moments(mu[rr, cc], sd[rr, cc], predictions[:, 0], predictions[:, 1])
                for key, val in zip(target_names, (new_mu, new_sd, predictions[:, 0], predictions[:, 1])):
                    arrays[key][rr, cc] = val
                pixels += len(rr)
            for key, destination in destinations.items():
                destination.write(arrays[key], 1, window=window)
            # Closing commits GDAL's block cache and TIFF directory before the marker.
            for destination in destinations.values():
                destination.close()
            done.add(tile_id)
            dump(log, {"preflight_sha256": signature, "completed_tiles": sorted(done)})
            destinations = {key: stack.enter_context(rasterio.open(path, "r+")) for key, path in output_paths.items()}
            if tile_id % 10 == 0 or tile_id == len(tiles)-1:
                print(f"Map update {len(done)}/{len(tiles)} tiles; {pixels:,} pixels; elapsed {time.time()-start:.0f}s", flush=True)
    probe = pd.read_csv(p["out"] / "checkpoint_map_probe.csv")
    errors = []
    for statistic in ("mean", "sd"):
        with rasterio.open(rasters / f"vicreg_{statistic}_current_10m.tif") as source:
            for row in probe.loc[probe.model_family.eq("vicreg") & probe.statistic.eq(statistic)].itertuples():
                val = source.read(1, window=Window(row.col, row.row, 1, 1))[0, 0]
                errors.append(float(abs(val-row.recomputed_value)))
    bad = audit_stored_tiles(p["vicreg_mean"], output_paths, done)
    report = {"passed": max(errors) <= 0.001 and not bad, "preflight_sha256": signature, "checkpoint_replacement": replacements[0],
              "invalid_stored_tiles": bad, "all_450_tiles_durable_support_and_range_checked": len(done) == 450 and not bad,
              "updated_mean_sd_probe_max_error": max(errors), "n_models": 15,
              "method": "Replace old member first and second moments with updated checkpoint probabilities; unchanged 14 members retained.",
              "inference_precision": "FP16; channels-last layout, 256-cell batches; initial resumed tiles used NCHW 1024-cell batches; final probe tolerance 0.001.",
              "original_maps_unchanged": True, "outputs": [file_record(rasters / f"{key}_10m.tif") for key in target_names]}
    dump(stamp, report)
    if not report["passed"]:
        raise RuntimeError("Updated ensemble maps failed current-checkpoint probe.")


def circular_kernel(radius, resolution=10):
    half = int(np.ceil(radius/resolution))
    y, x = np.mgrid[-half:half+1, -half:half+1]
    kernel = ((x*resolution)**2 + (y*resolution)**2 <= radius**2).astype("float64")
    kernel[half, half] = 0
    return kernel


def standardized_tpi(elevation, valid, in_bounds, kernel):
    count = np.rint(fftconvolve(valid.astype("float64"), kernel, mode="same"))
    available = np.rint(fftconvolve(in_bounds.astype("float64"), kernel, mode="same"))
    centered = np.where(valid, elevation, 0).astype("float64")
    # Centering improves variance precision on locally nearly flat high terrain.
    offset = float(np.median(elevation[valid])) if valid.any() else 0
    centered = np.where(valid, centered-offset, 0)
    sums = fftconvolve(centered, kernel, mode="same")
    squares = fftconvolve(centered**2, kernel, mode="same")
    mean = np.divide(sums, count, out=np.zeros_like(sums), where=count > 0)
    variance = np.divide(squares, count, out=np.zeros_like(sums), where=count > 0)-mean**2
    sd = np.sqrt(np.maximum(variance, 0))
    output_valid = valid & (count >= COVERAGE*available) & (available > 0) & (sd > 1e-9)
    values = np.full(elevation.shape, np.nan, dtype="float32")
    values[output_valid] = ((centered[output_valid]-mean[output_valid])/sd[output_valid]).astype("float32")
    return values, (count/kernel.sum()).astype("float32")


def context_grid_offset(reference, context, halo):
    """Use existing DEM context without resampling or extrapolating elevations."""
    if reference.crs != context.crs:
        raise ValueError("Context DEM CRS must match the modeling grid.")
    a, b = reference.transform, context.transform
    if (a.a, a.b, a.d, a.e) != (b.a, b.b, b.d, b.e):
        raise ValueError("Context DEM pixel geometry must match the modeling grid.")
    col, row = (~b) * (a.c, a.f)
    if not np.allclose([col, row], np.rint([col, row]), atol=1e-7, rtol=0):
        raise ValueError("Context DEM must have integer-aligned pixel centers.")
    col, row = int(round(col)), int(round(row))
    if (min(col, row) < halo or col+reference.width+halo > context.width
            or row+reference.height+halo > context.height):
        raise ValueError("Context DEM does not cover the maximum-radius neighborhood.")
    return col, row


def compute_mtpi(root, resume=False):
    from src.kentucky_spatial_v2_stage4 import _tile_windows
    p = paths(root)
    pre = verified_preflight(root)
    raster_dir = p["out"] / "rasters"
    raster_dir.mkdir(parents=True, exist_ok=True)
    target = raster_dir / "mtpi_standardized_100_300_900m_10m.tif"
    coverage_path = raster_dir / "mtpi_minimum_full_neighborhood_coverage_10m.tif"
    stamp = p["out"] / "terrain_QA.json"
    context_record = file_record(p["context_dem"])
    protocol = "buffered_dem_full_circle_v2"
    if resume and stamp.exists() and target.exists() and coverage_path.exists():
        report = json.loads(stamp.read_text())
        if (report["dem_sha256"] == pre["input_files"]["dem"]["sha256"]
                and report["radii_m"] == list(RADII) and report.get("protocol") == protocol
                and report.get("context_dem", {}).get("sha256") == context_record["sha256"]):
            return
    count_valid, count_strict, compared_centers = 0, 0, 0
    minimum_coverage = 1.0
    kernels = [circular_kernel(radius) for radius in RADII]
    halo = max(RADII)//10
    start = time.time()
    with rasterio.open(p["dem"]) as dem, rasterio.open(p["context_dem"]) as context:
        col_offset, row_offset = context_grid_offset(dem, context, halo)
        profile = dem.profile.copy()
        profile.update(dtype="float32", count=4, nodata=NODATA, tiled=True, blockxsize=256, blockysize=256, compress="deflate", predictor=3, BIGTIFF="IF_SAFER")
        with rasterio.open(target, "w", **profile) as dst, rasterio.open(coverage_path, "w", **dict(profile, count=1)) as cov_dst:
            dst.descriptions = ("mTPI", "Standardized TPI: radius 100 m", "Standardized TPI: radius 300 m", "Standardized TPI: radius 900 m")
            dst.update_tags(radii_metres="100,300,900", definition="mean_locally_standardized_TPI", center_excluded="true", min_coverage="0.8", coverage_denominator="full_circle", context_protocol=protocol)
            windows = list(_tile_windows(dem.width, dem.height, 512))
            for tile_id, window in windows:
                h, w = int(window.height), int(window.width)
                r, c = int(window.row_off)-halo, int(window.col_off)-halo
                e = context.read(1, window=Window(c+col_offset, r+row_offset, w+2*halo, h+2*halo), masked=True)
                valid = ~np.ma.getmaskarray(e) & np.isfinite(e.data)
                e = e.filled(NODATA).astype("float64")
                # The administrative boundary limits output centers, not terrain neighborhoods.
                in_bounds = np.ones(e.shape, dtype=bool)
                crop = (slice(halo, halo+h), slice(halo, halo+w))
                reference = dem.read(1, window=window, masked=True)
                center_valid = ~np.ma.getmaskarray(reference) & np.isfinite(reference.data)
                if not valid[crop][center_valid].all() or not np.array_equal(e[crop][center_valid], reference.data[center_valid]):
                    raise ValueError(f"Context elevations disagree with modeling DEM in tile {tile_id}.")
                compared_centers += int(center_valid.sum())
                if center_valid.any():
                    comps, cover = [], []
                    for kernel in kernels:
                        value, fraction = standardized_tpi(e, valid, in_bounds, kernel)
                        comps.append(value[crop])
                        cover.append(fraction[crop])
                    components = np.stack(comps)
                    components[:, ~center_valid] = np.nan
                    all_valid = np.isfinite(components).all(axis=0)
                    mtpi = components.mean(axis=0)
                    fraction = np.minimum.reduce(cover)
                    minimum_coverage = min(minimum_coverage, float(fraction[center_valid].min()))
                    count_valid += int(all_valid.sum())
                    count_strict += int((all_valid & (fraction >= COVERAGE)).sum())
                    bands = np.concatenate([mtpi[None], components], axis=0)
                    bands = np.where(np.isfinite(bands), bands, NODATA).astype("float32")
                    fraction[~center_valid] = NODATA
                else:
                    bands = np.full((4, h, w), NODATA, dtype="float32")
                    fraction = np.full((h, w), NODATA, dtype="float32")
                dst.write(bands, window=window)
                cov_dst.write(fraction, 1, window=window)
                if tile_id % 25 == 0 or tile_id == len(windows)-1:
                    print(f"mTPI {tile_id+1}/{len(windows)} tiles; elapsed {time.time()-start:.0f}s", flush=True)
    dump(stamp, {"dem_sha256": pre["input_files"]["dem"]["sha256"], "radii_m": list(RADII), "center_excluded": True,
                 "protocol": protocol, "context_dem": context_record,
                 "context_grid_offset_col_row": [col_offset, row_offset],
                 "identical_elevation_centers_checked": compared_centers, "maximum_center_elevation_difference": 0.0,
                 "minimum_valid_neighbor_fraction": COVERAGE, "coverage_denominator": "full_circle",
                 "minimum_observed_full_circle_coverage": minimum_coverage,
                 "valid_mtpi_centers": count_valid, "full_circle_80pct_valid_centers": count_strict,
                 "crs": "EPSG:3088", "resolution_m": 10,
                 "edge_caveat": "Real terrain beyond the study boundary supplies neighborhoods; no elevation or map-value filling. Output centers remain on the original study mask."})


def classify(mtpi, response, mtpi_breaks=None, response_breaks=None):
    if not np.isfinite(mtpi).all() or not np.isfinite(response).all():
        raise ValueError("Classification requires finite common-support arrays.")
    if mtpi_breaks is None:
        mtpi_breaks = np.quantile(mtpi, [0.2, 0.4, 0.6, 0.8])
    if response_breaks is None:
        low, high = np.quantile(np.abs(response), [0.2, 0.6])
        response_breaks = np.array([-high, -low, low, high])
    if not (np.diff(mtpi_breaks) > 0).all() or not (np.diff(response_breaks) > 0).all():
        raise ValueError("Insufficient distinct values for five ordered classes.")
    x = np.digitize(mtpi, mtpi_breaks, right=True)
    y = np.digitize(response, response_breaks, right=True)
    classes = (5*y+x).astype("uint8")
    counts = np.bincount(classes, minlength=25).reshape(5, 5)
    return classes, counts, np.asarray(mtpi_breaks), np.asarray(response_breaks)


def analyze(root, resume=False):
    p = paths(root)
    pre = verified_preflight(root)
    raster_dir = p["out"] / "rasters"
    if pre["repair_required"]:
        repair = json.loads((p["out"] / "map_update_QA.json").read_text())
        if not repair["passed"] or repair["preflight_sha256"] != sha256(p["out"] / "preflight_QA.json"):
            raise RuntimeError("Map update has not passed QA for these inputs.")
        for stat in ("mean", "sd"):
            p[f"vicreg_{stat}"] = raster_dir / f"vicreg_{stat}_current_10m.tif"
    compute_mtpi(root, resume=resume)
    with rasterio.open(raster_dir / "mtpi_standardized_100_300_900m_10m.tif") as source:
        mtpi = source.read(1)
        profile = source.profile.copy()
    with rasterio.open(raster_dir / "mtpi_minimum_full_neighborhood_coverage_10m.tif") as source:
        cover = source.read(1)
    sources = {}
    masks = {}
    for key in ("vicreg_mean", "vicreg_sd", "scratch_mean", "scratch_sd"):
        with rasterio.open(p[key]) as source:
            sources[key] = source.read(1)
            masks[key] = np.isfinite(sources[key]) & (sources[key] != source.nodata)
            assert source.shape == mtpi.shape and source.transform == profile["transform"]
    map_mask = masks["vicreg_mean"]
    assert all(np.array_equal(map_mask, value) for value in masks.values())
    for key, values in sources.items():
        upper = 0.5 if key.endswith("sd") else 1
        assert ((values[map_mask] >= 0) & (values[map_mask] <= upper+1e-6)).all()
    common = map_mask & np.isfinite(mtpi) & (mtpi != NODATA)
    strict = common & (cover >= COVERAGE)
    terrain = mtpi[common]
    mtpi_breaks = np.quantile(terrain, [0.2, 0.4, 0.6, 0.8])
    terrain_classes = np.digitize(terrain, mtpi_breaks, right=True)
    class_rows, continuous, sensitivity, thresholds, overall = [], [], [], [], []
    src_dir = p["out"] / "source_data"
    src_dir.mkdir(exist_ok=True)
    profile.update(count=1, dtype="uint8", nodata=255, predictor=1)
    for response, stat in (("delta_mean", "mean"), ("delta_sd", "sd")):
        delta = sources[f"vicreg_{stat}"] - sources[f"scratch_{stat}"]
        values = delta[common]
        classes, counts, xb, yb = classify(terrain, values, mtpi_breaks=mtpi_breaks)
        assert counts.sum() == common.sum()
        raster = np.full(mtpi.shape, 255, dtype="uint8")
        raster[common] = classes
        with rasterio.open(raster_dir / f"{response}_mtpi_bivariate_classes_10m.tif", "w", **profile) as dst:
            dst.write(raster, 1)
            dst.update_tags(code="5 * response_class + mtpi_class; classes indexed from zero", response_direction="VICReg minus Scratch")
        delta_raster = np.where(common, delta, NODATA).astype("float32")
        with rasterio.open(raster_dir / f"vicreg_minus_scratch_{stat}_current_10m.tif", "w", **dict(profile, dtype="float32", nodata=NODATA, predictor=3)) as dst:
            dst.write(delta_raster, 1)
        counts_out = []
        for i, label in enumerate(DELTA_CLASSES):
            for j, terrain_label in enumerate(MTPI_CLASSES):
                row = {"response": response, "response_class_id": i, "response_class": label,
                       "mtpi_class_id": j, "mtpi_class": terrain_label, "n_pixels": int(counts[i, j]),
                       "area_km2": float(counts[i, j]*0.0001), "region_percent": float(100*counts[i, j]/counts.sum()),
                       "within_mtpi_class_percent": float(100*counts[i, j]/counts[:, j].sum())}
                class_rows.append(row)
                counts_out.append(row)
        pd.DataFrame(counts_out).to_csv(src_dir / f"panel_{'a' if stat == 'mean' else 'b'}_class_proportions.csv", index=False)
        thresholds.append({"response": response, **{f"mtpi_q{q}": float(v) for q, v in zip([20, 40, 60, 80], xb)},
                           **{f"delta_boundary_{i+1}": float(v) for i, v in enumerate(yb)}})
        def summary(arr):
            q = np.quantile(arr, [0.25, 0.5, 0.75])
            return {"n_pixels": len(arr), "mean": float(np.mean(arr, dtype="float64")), "q25": float(q[0]), "median": float(q[1]), "q75": float(q[2]),
                    "negative_percent": float(100*np.count_nonzero(arr < 0)/len(arr)), "positive_percent": float(100*np.count_nonzero(arr > 0)/len(arr))}
        overall.append({"response": response, **summary(values)})
        strict_in_common = cover[common] >= COVERAGE
        for j, label in enumerate(MTPI_CLASSES):
            chosen = terrain_classes == j
            continuous.append({"response": response, "mtpi_class": label, **summary(values[chosen]),
                               "vicreg_mean_value": float(np.mean(sources[f"vicreg_{stat}"][common][chosen], dtype="float64")),
                               "scratch_mean_value": float(np.mean(sources[f"scratch_{stat}"][common][chosen], dtype="float64"))})
            retained = chosen & strict_in_common
            sensitivity.append({"response": response, "mtpi_class": label, **summary(values[retained])})
        print(f"Summarized {response}: {len(values):,} valid pixels", flush=True)
    pd.DataFrame(class_rows).to_csv(src_dir / "bivariate_class_counts.csv", index=False)
    pd.DataFrame(thresholds).to_csv(src_dir / "classification_thresholds.csv", index=False)
    pd.DataFrame(continuous).to_csv(src_dir / "continuous_summary_by_mtpi_class.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(src_dir / "strict_boundary_support_sensitivity.csv", index=False)
    pd.DataFrame(overall).to_csv(src_dir / "overall_delta_summary.csv", index=False)
    class_frame = pd.DataFrame(class_rows)
    sums = class_frame.groupby(["response", "mtpi_class"]).within_mtpi_class_percent.sum()
    assert np.allclose(sums, 100)
    report = {"passed": True, "map_valid_pixels": int(map_mask.sum()), "common_analysis_pixels": int(common.sum()),
              "excluded_insufficient_terrain_support": int((map_mask & ~common).sum()), "strict_support_pixels": int(strict.sum()),
              "analysis_area_km2": float(common.sum()*0.0001), "radii_m": list(RADII), "mtpi_thresholds": list(mtpi_breaks),
              "response_direction": "VICReg minus Scratch", "ensemble_size_each": 15,
              "descriptive_analysis": True, "pixel_independence_not_assumed": True, "no_significance_test": True,
              "matrix_normalization": "within mTPI class; each column sums to 100%", "overall": overall,
              "response_maps": {key: str(p[key]) for key in sources}, "updated_vicreg_map_used": pre["repair_required"]}
    report["terrain_support"] = json.loads((p["out"] / "terrain_QA.json").read_text())
    dump(p["out"] / "analysis_QA.json", report)
    dump(p["out"] / "figure_contract.json", {
        "question": "How do VICReg-minus-Scratch susceptibility and prediction SD differences vary with multiscale terrain position?",
        "core_conclusion": "Descriptive terrain dependence to be interpreted from continuous summaries, not assumed in advance.",
        "archetype": "image plate + quant", "backend": "python", "reuse_level": "structural adaptation",
        "panels": {"a": "mTPI by mean susceptibility difference map and within-mTPI proportions", "b": "mTPI by prediction SD difference map and within-mTPI proportions"},
        "statistics": "All common-support 10 m pixels; descriptive class percentages and continuous medians/IQR; no IID confidence intervals.",
        "export": {"width_mm": 183, "font": "Arial", "font_pt": 8, "formats": ["PNG 300 dpi", "editable PDF", "TIFF 600 dpi LZW"]},
        "risks": ["Higher susceptibility is not higher accuracy", "Negative SD difference means more stable VICReg predictions", "Quantile mTPI classes are relative, not landform labels", "Three radii are reference choices, not optimized scales", "Transductive within-region model comparison, not external transfer", "This is not causal attribution"]})
