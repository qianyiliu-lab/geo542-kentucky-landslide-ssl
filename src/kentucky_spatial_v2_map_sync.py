"""Publish verified checkpoint-corrected maps without altering historical Stage 4."""
import json
from pathlib import Path

import numpy as np
import rasterio

from src.kentucky_mtpi import NODATA, dump, file_record, paths, sha256, verified_preflight


def manifest_path(root):
    return paths(root)["base"] / "stage4_whole_region_inference/checkpoint_sync/canonical_rasters.json"


def build_synced_maps(root):
    p = paths(root)
    pre = verified_preflight(root)
    qa_path = p["out"] / "map_update_QA.json"
    repair = json.loads(qa_path.read_text())
    if not (repair["passed"] and repair["all_450_tiles_durable_support_and_range_checked"]
            and repair["preflight_sha256"] == sha256(p["out"] / "preflight_QA.json")):
        raise RuntimeError("Checkpoint-corrected map QA is not current.")
    destination = manifest_path(root).parent
    destination.mkdir(parents=True, exist_ok=True)
    rasters = {
        "ssl_mean": p["out"] / "rasters/vicreg_mean_current_10m.tif",
        "ssl_sd": p["out"] / "rasters/vicreg_sd_current_10m.tif",
        "scratch_mean": p["scratch_mean"], "scratch_sd": p["scratch_sd"],
    }
    counts = {}
    # mTPI differences have a terrain mask; Figure 10 must retain the full prediction mask.
    for stat in ("mean", "sd"):
        output = destination / f"vicreg_minus_scratch_{stat}_full_prediction_support_10m.tif"
        with rasterio.open(rasters[f"ssl_{stat}"]) as ssl, rasterio.open(rasters[f"scratch_{stat}"]) as scratch:
            assert ssl.shape == scratch.shape and ssl.transform == scratch.transform
            profile = ssl.profile.copy()
            profile.update(crs="EPSG:3088", count=1, dtype="float32", nodata=NODATA,
                           compress="deflate", predictor=3)
            count = 0
            with rasterio.open(output, "w", **profile) as dst:
                for _, window in ssl.block_windows(1):
                    a, b = ssl.read(1, window=window, masked=True), scratch.read(1, window=window, masked=True)
                    ma = ~np.ma.getmaskarray(a) & np.isfinite(a.data)
                    mb = ~np.ma.getmaskarray(b) & np.isfinite(b.data)
                    if not np.array_equal(ma, mb):
                        raise RuntimeError("Prediction masks differ; no implicit intersection permitted.")
                    delta = np.full(a.shape, NODATA, dtype="float32")
                    delta[ma] = a.data[ma] - b.data[ma]
                    assert np.isfinite(delta[ma]).all()
                    count += int(ma.sum())
                    dst.write(delta, 1, window=window)
                dst.update_tags(direction="VICReg minus Scratch", support="full prediction mask; not mTPI mask")
            counts[stat] = count
        rasters[f"delta_{stat}"] = output
    assert counts["mean"] == counts["sd"] and counts["mean"] > 0
    report = {
        "passed": True, "selected_ssl": "vicreg", "ensemble_size_each": 15,
        "valid_prediction_centers": counts["mean"], "original_stage4_rasters_preserved": True,
        "new_training": False, "new_inference": False,
        "repair_qa": file_record(qa_path),
        "current_checkpoint_files": pre["checkpoint_files"],
        "rasters": {key: file_record(value) for key, value in rasters.items()},
    }
    dump(manifest_path(root), report)
    return {key: Path(value) for key, value in rasters.items()}


def resolve_synced_maps(root):
    manifest = manifest_path(root)
    if not manifest.exists():
        return None
    verified_preflight(root)
    payload = json.loads(manifest.read_text())
    if not payload["passed"]:
        raise RuntimeError("Synchronized regional maps did not pass QA.")
    for item in [payload["repair_qa"], *payload["rasters"].values()]:
        path = Path(item["path"])
        if path.stat().st_size != item["bytes"] or sha256(path) != item["sha256"]:
            raise RuntimeError(f"Synchronized map artifact changed: {path}")
    return {key: Path(item["path"]) for key, item in payload["rasters"].items()}
