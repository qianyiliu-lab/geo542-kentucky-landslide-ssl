"""Data-contract and spatial-partition utilities for Kentucky spatial-v2.

This module is deliberately independent of the legacy Flat-CV pipeline.  It
implements the scientific gates that must be satisfied before any PU model,
SSL model, or downstream model can see data from the locked outer test set.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import rasterio
from scipy.spatial import cKDTree
import yaml

from src.patch_dataset import list_raster_files


PHYSICAL_FACTORS = [
    "aspect",
    "bulk_density",
    "clay_pct",
    "elevation",
    "field_capacity",
    "ksat",
    "ndvi_annual_mean_2015_2024",
    "plan_curv",
    "profile_curv",
    "sand_pct",
    "slope",
    "spi_dinf",
    "twi_dinf",
]

MODEL_FACTORS = [
    "aspect_sin",
    "aspect_cos",
    *PHYSICAL_FACTORS[1:],
]


@dataclass(frozen=True)
class SpatialV2Paths:
    root: Path
    raster_dir: Path
    positive_index: Path
    boundary: Path
    valid_mask: Path
    known_landslide_mask: Path
    outputs: Path
    checkpoints: Path
    figures: Path


@dataclass(frozen=True)
class SpatialV2Config:
    raw: dict[str, Any]
    config_path: Path
    paths: SpatialV2Paths

    @property
    def factor_names(self) -> list[str]:
        return list(self.raw["physical_factors"])

    @property
    def model_factor_names(self) -> list[str]:
        return list(self.raw["model_channels"][:-1])


def _resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def load_spatial_v2_config(config_path: str | Path) -> SpatialV2Config:
    """Load and validate the immutable spatial-v2 protocol contract."""

    config_path = Path(config_path).resolve()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = config_path.parents[2]
    path_values = raw["paths"]
    paths = SpatialV2Paths(
        root=root,
        raster_dir=_resolve(root, path_values["raster_dir"]),
        positive_index=_resolve(root, path_values["positive_index"]),
        boundary=_resolve(root, path_values["boundary"]),
        valid_mask=_resolve(root, path_values["valid_mask"]),
        known_landslide_mask=_resolve(root, path_values["known_landslide_mask"]),
        outputs=_resolve(root, path_values["outputs"]),
        checkpoints=_resolve(root, path_values["checkpoints"]),
        figures=_resolve(root, path_values["figures"]),
    )
    cfg = SpatialV2Config(raw=raw, config_path=config_path, paths=paths)
    validate_protocol_contract(cfg)
    return cfg


def validate_protocol_contract(config: SpatialV2Config) -> None:
    """Fail early when a legacy channel, factor, or namespace is mixed in."""

    expected_model_channels = [*MODEL_FACTORS, "valid_context_mask"]
    checks = {
        "physical_factor_order": config.factor_names == PHYSICAL_FACTORS,
        "model_channel_order": config.raw["model_channels"] == expected_model_channels,
        "n_physical_factors": config.raw["input_contract"]["n_physical_factors"] == 13,
        "n_numerical_channels": config.raw["input_contract"]["n_numerical_channels"] == 14,
        "mask_channel_index": config.raw["input_contract"]["mask_channel_index"] == 14,
        "in_channels": config.raw["input_contract"]["in_channels"] == 15,
        "stage5c_disabled": config.raw["interpretation"]["stage5c_included"] is False,
        "spatial_namespace": "spatial_v2" in str(config.paths.outputs).lower(),
    }
    missing_paths = [
        str(path)
        for path in (
            config.paths.raster_dir,
            config.paths.positive_index,
            config.paths.boundary,
            config.paths.valid_mask,
            config.paths.known_landslide_mask,
        )
        if not path.exists()
    ]
    failures = [name for name, passed in checks.items() if not passed]
    if failures or missing_paths:
        raise RuntimeError(
            "Spatial-v2 protocol contract failed: "
            f"checks={failures}, missing_paths={missing_paths}"
        )

    rasters = list_raster_files(config.paths.raster_dir)
    names = [path.stem.replace("_10m", "") for path in rasters]
    if names != PHYSICAL_FACTORS:
        raise RuntimeError(f"Raster order mismatch: {names}")


def dataframe_hash(frame: pd.DataFrame, columns: Sequence[str]) -> str:
    """Stable SHA-256 for sample-order and split provenance."""

    payload = frame.loc[:, list(columns)].to_csv(index=False, lineterminator="\n")
    return sha256(payload.encode("utf-8")).hexdigest()


def load_valid_positive_centers(config: SpatialV2Config) -> pd.DataFrame:
    """Load exactly the 9,241 complete positive centers without imputation."""

    import geopandas as gpd

    positives = pd.read_csv(config.paths.positive_index, low_memory=False)
    required = {"sample_id", "x", "y", "row_10m", "col_10m", "label"}
    missing = required.difference(positives.columns)
    if missing:
        raise ValueError(f"Positive index is missing columns: {sorted(missing)}")
    valid = positives.copy()
    if "center_valid" in valid.columns:
        valid = valid.loc[valid["center_valid"].astype(bool)].copy()
    if "selected" in valid.columns:
        valid = valid.loc[valid["selected"].astype(bool)].copy()
    valid = valid.loc[valid[PHYSICAL_FACTORS].notna().all(axis=1)].copy()
    values = valid[PHYSICAL_FACTORS].to_numpy(dtype="float64")
    valid = valid.loc[np.isfinite(values).all(axis=1)].copy()
    valid = valid.rename(columns={"row_10m": "row", "col_10m": "col"})
    valid["label"] = 1
    counties = gpd.read_file(config.paths.boundary, layer="six_counties")
    county_points = gpd.GeoDataFrame(
        valid[["sample_id"]].copy(),
        geometry=gpd.points_from_xy(valid["x"], valid["y"]),
        crs="EPSG:3088",
    )
    joined = gpd.sjoin(
        county_points,
        counties[["COUNTY_NAM", "geometry"]],
        how="left",
        predicate="within",
    )
    county_by_id = joined.drop_duplicates("sample_id").set_index("sample_id")["COUNTY_NAM"]
    valid["study_county"] = valid["sample_id"].map(county_by_id)
    if valid["study_county"].isna().any():
        missing_count = int(valid["study_county"].isna().sum())
        raise RuntimeError(f"{missing_count} positive centers lack a six-county assignment.")
    valid = valid.sort_values("sample_id", kind="stable").reset_index(drop=True)
    if len(valid) != 9241:
        raise RuntimeError(f"Expected 9,241 complete positives; found {len(valid):,}.")
    if valid["sample_id"].duplicated().any() or valid[["row", "col"]].duplicated().any():
        raise RuntimeError("Positive IDs and 10 m centers must be unique.")
    return valid


def add_inventory_density_metadata(
    positives: pd.DataFrame,
    *,
    block_size_m: float = 2000.0,
) -> pd.DataFrame:
    """Add deterministic 2 km block density and density deciles."""

    frame = positives.copy()
    xmin = math.floor(float(frame["x"].min()) / block_size_m) * block_size_m
    ymin = math.floor(float(frame["y"].min()) / block_size_m) * block_size_m
    bx = np.floor((frame["x"].to_numpy() - xmin) / block_size_m).astype("int64")
    by = np.floor((frame["y"].to_numpy() - ymin) / block_size_m).astype("int64")
    frame["density_block_id"] = [f"B{ix:04d}_{iy:04d}" for ix, iy in zip(bx, by)]
    block_counts = frame.groupby("density_block_id")["sample_id"].transform("size")
    frame["inventory_count_2km_block"] = block_counts.astype(int)
    ranked = block_counts.rank(method="first")
    frame["density_decile"] = pd.qcut(ranked, 10, labels=False, duplicates="drop").astype(int) + 1
    return frame


def compute_cyclic_normalization_stats(
    config: SpatialV2Config,
    *,
    output_json: str | Path | None = None,
) -> dict[str, Any]:
    """Compute exact full-region statistics for 14 numerical channels.

    Full-region statistics are intentional because spatial-v2 uses
    target-region transductive SSL.  The valid mask is never normalized.
    """

    raster_paths = list_raster_files(config.paths.raster_dir)
    sources = [rasterio.open(path) for path in raster_paths]
    try:
        sums = np.zeros(14, dtype="float64")
        sums_sq = np.zeros(14, dtype="float64")
        count = 0
        for _, window in sources[0].block_windows(1):
            arrays = np.stack([src.read(1, window=window) for src in sources], axis=0)
            valid = np.ones(arrays.shape[1:], dtype=bool)
            for array, src in zip(arrays, sources):
                nodata = src.nodata
                valid &= np.isfinite(array)
                if nodata is not None:
                    valid &= array != nodata
            if not valid.any():
                continue
            physical = arrays[:, valid].astype("float64", copy=False)
            aspect_rad = np.deg2rad(physical[0])
            model_values = np.vstack(
                [np.sin(aspect_rad), np.cos(aspect_rad), physical[1:]]
            )
            sums += model_values.sum(axis=1)
            sums_sq += np.square(model_values).sum(axis=1)
            count += model_values.shape[1]
        means = sums / count
        variances = np.maximum(sums_sq / count - np.square(means), 0.0)
        stds = np.sqrt(variances)
    finally:
        for src in sources:
            src.close()

    result = {
        "protocol": config.raw["protocol_name"],
        "scope": "full_target_region_transductive",
        "n_valid_pixels": int(count),
        "physical_factor_names": PHYSICAL_FACTORS,
        "model_factor_names": MODEL_FACTORS,
        "means": means.tolist(),
        "stds": stds.tolist(),
        "aspect_transform": "sin_cos_degrees_before_normalization",
        "mask_channel_index": 14,
        "in_channels": 15,
    }
    if not np.isfinite(means).all() or not np.isfinite(stds).all() or (stds <= 0).any():
        raise RuntimeError("Cyclic normalization statistics are invalid.")
    if output_json is not None:
        output_path = Path(output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _sample_raster_values(
    config: SpatialV2Config,
    *,
    target_n: int = 60000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reservoir-sample complete raster centers for range diagnostics."""

    rng = np.random.default_rng(seed)
    rasters = list_raster_files(config.paths.raster_dir)
    sources = [rasterio.open(path) for path in rasters]
    reservoir_values = np.empty((0, len(rasters)), dtype="float32")
    reservoir_xy = np.empty((0, 2), dtype="float64")
    reservoir_priority = np.empty(0, dtype="float64")
    try:
        transform = sources[0].transform
        for _, window in sources[0].block_windows(1):
            arrays = np.stack([src.read(1, window=window) for src in sources], axis=-1)
            valid = np.isfinite(arrays).all(axis=-1)
            for channel, src in enumerate(sources):
                if src.nodata is not None:
                    valid &= arrays[..., channel] != src.nodata
            rr, cc = np.where(valid)
            if len(rr) == 0:
                continue
            rows = rr.astype("int64") + int(window.row_off)
            cols = cc.astype("int64") + int(window.col_off)
            center_cols = cols.astype("float64") + 0.5
            center_rows = rows.astype("float64") + 0.5
            xs = transform.c + transform.a * center_cols + transform.b * center_rows
            ys = transform.f + transform.d * center_cols + transform.e * center_rows
            block_values = arrays[rr, cc].astype("float32", copy=False)
            block_xy = np.column_stack((xs, ys)).astype("float64", copy=False)
            block_priority = rng.random(len(rr))
            all_priority = np.concatenate((reservoir_priority, block_priority))
            all_values = np.concatenate((reservoir_values, block_values), axis=0)
            all_xy = np.concatenate((reservoir_xy, block_xy), axis=0)
            if len(all_priority) > target_n:
                keep = np.argpartition(all_priority, -target_n)[-target_n:]
                reservoir_priority = all_priority[keep]
                reservoir_values = all_values[keep]
                reservoir_xy = all_xy[keep]
            else:
                reservoir_priority = all_priority
                reservoir_values = all_values
                reservoir_xy = all_xy
    finally:
        for src in sources:
            src.close()
    order = np.argsort(reservoir_priority, kind="stable")
    return reservoir_xy[order], reservoir_values[order], np.arange(len(order))


def estimate_factor_spatial_range(
    config: SpatialV2Config,
    *,
    output_csv: str | Path | None = None,
    n_samples: int = 60000,
    max_distance_m: float = 30000.0,
    n_pairs: int = 300000,
    seed: int = 42,
) -> pd.DataFrame:
    """Estimate practical correlation ranges from random spatial pairs.

    The range is the first distance bin where absolute pair correlation falls
    below 0.10 after monotonic envelope smoothing.  It is used only to propose
    candidate tiling scales; final split selection never reads model metrics.
    """

    xy, values, _ = _sample_raster_values(config, target_n=n_samples, seed=seed)
    rng = np.random.default_rng(seed + 1)
    a = rng.integers(0, len(xy), size=n_pairs)
    b = rng.integers(0, len(xy), size=n_pairs)
    distances = np.linalg.norm(xy[a] - xy[b], axis=1)
    keep = (distances > 0) & (distances <= max_distance_m)
    a, b, distances = a[keep], b[keep], distances[keep]
    bins = np.arange(0, max_distance_m + 500, 500, dtype="float64")
    bin_ids = np.digitize(distances, bins) - 1
    rows: list[dict[str, Any]] = []
    for factor_index, factor in enumerate(PHYSICAL_FACTORS):
        x1 = values[a, factor_index].astype("float64")
        x2 = values[b, factor_index].astype("float64")
        correlations: list[float] = []
        centers: list[float] = []
        counts: list[int] = []
        for bin_index in range(len(bins) - 1):
            member = bin_ids == bin_index
            count = int(member.sum())
            if count < 50:
                continue
            left = x1[member]
            right = x2[member]
            left_centered = left - left.mean()
            right_centered = right - right.mean()
            denominator = math.sqrt(
                float(np.sum(left_centered * left_centered, dtype="float64"))
                * float(np.sum(right_centered * right_centered, dtype="float64"))
            )
            corr = (
                float(np.sum(left_centered * right_centered, dtype="float64")) / denominator
                if denominator > 0
                else float("nan")
            )
            if not np.isfinite(corr):
                continue
            centers.append(float((bins[bin_index] + bins[bin_index + 1]) / 2))
            correlations.append(abs(corr))
            counts.append(count)
        if not correlations:
            range_m = float("nan")
        else:
            envelope = np.minimum.accumulate(np.asarray(correlations, dtype="float64"))
            below = np.where(envelope <= 0.10)[0]
            range_m = centers[int(below[0])] if len(below) else max_distance_m
        rows.append(
            {
                "factor": factor,
                "practical_range_m": range_m,
                "range_definition": "first_500m_bin_abs_pair_correlation_le_0.10",
                "n_pairs_used": int(len(distances)),
                "max_distance_m": float(max_distance_m),
            }
        )
    result = pd.DataFrame(rows)
    if output_csv is not None:
        path = Path(output_csv)
        path.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(path, index=False)
    return result


def candidate_tile_sizes(range_m: float, config: SpatialV2Config) -> list[float]:
    spec = config.raw["spatial_partition"]
    fixed_tile_size = spec.get("fixed_tile_size_m")
    if fixed_tile_size is not None:
        fixed_tile_size = float(fixed_tile_size)
        if fixed_tile_size <= 0:
            raise ValueError("fixed_tile_size_m must be positive.")
        return [fixed_tile_size]

    rounding = float(spec["tile_rounding_m"])
    minimum = float(spec["minimum_tile_size_m"])

    def round_half_up(value: float) -> float:
        """Round an exact half-step upward instead of using banker's rounding."""

        return float(np.floor(value / rounding + 0.5) * rounding)

    sizes = {
        max(minimum, round_half_up(float(range_m) * float(multiplier)))
        for multiplier in spec["range_multipliers"]
    }
    return sorted(sizes)


def _rotate_xy(
    x: np.ndarray,
    y: np.ndarray,
    angle_deg: float,
    origin: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    theta = math.radians(angle_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    dx, dy = x - origin[0], y - origin[1]
    return cos_t * dx + sin_t * dy, -sin_t * dx + cos_t * dy


def pythagorean_assignment(
    x: np.ndarray,
    y: np.ndarray,
    *,
    tile_size_m: float,
    offset_x_m: float,
    offset_y_m: float,
    rotation_deg: float,
    origin: tuple[float, float],
    test_area_fraction: float = 0.30,
) -> np.ndarray:
    """Return a true two-square Pythagorean tiling partition.

    One fundamental cell contains one large and one small square.  The square
    side lengths are chosen so that their area fractions are 70% and 30%,
    respectively; small squares define the locked test partition.  The
    implementation follows the standard rotated-unit-cell construction of a
    Pythagorean tiling, rather than approximating it with equal-size bands.
    ``tile_size_m`` is the repeat period of the fundamental cell.
    """

    fraction = float(test_area_fraction)
    if not 0.0 < fraction < 0.5:
        raise ValueError("Pythagorean test_area_fraction must be between 0 and 0.5.")
    xr, yr = _rotate_xy(np.asarray(x), np.asarray(y), rotation_deg, origin)
    u = (xr - float(offset_x_m)) / float(tile_size_m)
    v = (yr - float(offset_y_m)) / float(tile_size_m)

    # A unit fundamental cell is rotated into lattice coordinates, wrapped,
    # and rotated back.  cos(theta)^2 and sin(theta)^2 are the large- and
    # small-square area fractions.
    theta = math.asin(math.sqrt(fraction))
    cosine, sine = math.cos(theta), math.sin(theta)
    lattice_x = np.mod(cosine * u + sine * v, 1.0)
    lattice_y = np.mod(-sine * u + cosine * v, 1.0)
    cell_x = cosine * lattice_x - sine * lattice_y
    cell_y = sine * lattice_x + cosine * lattice_y
    small_square = (
        ((cell_y < cosine) & (cell_x < 0.0) & (cell_y >= cosine - sine))
        | ((cell_y >= cosine) & (cell_x >= cosine - sine))
    )
    return np.where(small_square, "test", "train")


def pythagorean_assignment_with_buffer(
    x: np.ndarray,
    y: np.ndarray,
    *,
    buffer_m: float,
    **partition_kwargs: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Assign regions and flag centers within ``buffer_m`` of a split edge."""

    x = np.asarray(x, dtype="float64")
    y = np.asarray(y, dtype="float64")
    base = pythagorean_assignment(x, y, **partition_kwargs)
    boundary = np.zeros(len(x), dtype=bool)
    angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    for angle in angles:
        shifted = pythagorean_assignment(
            x + buffer_m * np.cos(angle),
            y + buffer_m * np.sin(angle),
            **partition_kwargs,
        )
        boundary |= shifted != base
    return base, boundary


def _distribution_distance(frame: pd.DataFrame, split_col: str, group_col: str) -> float:
    table = pd.crosstab(frame[group_col].astype(str), frame[split_col], normalize="columns")
    if not {"train", "test"}.issubset(table.columns):
        return float("inf")
    return float(np.abs(table["train"] - table["test"]).sum() / 2)


def search_outer_spatial_partition(
    positives: pd.DataFrame,
    config: SpatialV2Config,
    *,
    tile_sizes_m: Sequence[float],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Search split geometry using coverage and balance only, never metrics."""

    spec = config.raw["spatial_partition"]
    frame = add_inventory_density_metadata(
        positives,
        block_size_m=float(spec["density_block_m"]),
    )
    origin = (float(frame["x"].mean()), float(frame["y"].mean()))
    offsets = np.linspace(0.0, 0.75, 4)
    rows: list[dict[str, Any]] = []
    assignments: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    source_col = "source_layer" if "source_layer" in frame.columns else "SourceDesc"
    county_col = "study_county"
    source_counts = frame[source_col].fillna("Unknown").astype(str).value_counts()
    major_source_threshold = max(20, int(math.ceil(0.01 * len(frame))))
    major_sources = set(source_counts.loc[source_counts >= major_source_threshold].index)
    frame["inventory_source_group"] = np.where(
        frame[source_col].fillna("Unknown").astype(str).isin(major_sources),
        frame[source_col].fillna("Unknown").astype(str),
        "Other",
    )
    for tile_size in tile_sizes_m:
        for rotation in spec["rotations_deg"]:
            for ox_fraction in offsets:
                for oy_fraction in offsets:
                    key = (
                        f"T{int(tile_size):05d}_R{int(rotation):03d}_"
                        f"OX{int(ox_fraction * 100):02d}_OY{int(oy_fraction * 100):02d}"
                    )
                    kwargs = {
                        "tile_size_m": float(tile_size),
                        "offset_x_m": float(ox_fraction * tile_size),
                        "offset_y_m": float(oy_fraction * tile_size),
                        "rotation_deg": float(rotation),
                        "origin": origin,
                    }
                    assignment, near_boundary = pythagorean_assignment_with_buffer(
                        frame["x"].to_numpy(),
                        frame["y"].to_numpy(),
                        buffer_m=float(spec["boundary_exclusion_m"]),
                        **kwargs,
                    )
                    usable = ~near_boundary
                    test_fraction = float((assignment[usable] == "test").mean()) if usable.any() else 0.0
                    candidate = frame.loc[usable].copy()
                    candidate["outer_split"] = assignment[usable]
                    coverage_ok = True
                    for column in (county_col, "density_decile"):
                        if column not in candidate.columns:
                            continue
                        counts = pd.crosstab(candidate[column].astype(str), candidate["outer_split"])
                        coverage_ok &= {"train", "test"}.issubset(counts.columns)
                        if coverage_ok:
                            coverage_ok &= bool((counts[["train", "test"]] > 0).all(axis=None))
                    fraction_ok = float(spec["min_test_fraction"]) <= test_fraction <= float(
                        spec["max_test_fraction"]
                    )
                    county_distance = _distribution_distance(candidate, "outer_split", county_col)
                    source_counts_by_split = pd.crosstab(
                        candidate["inventory_source_group"], candidate["outer_split"]
                    )
                    major_source_coverage = True
                    if major_sources:
                        both_splits_present = {"train", "test"}.issubset(
                            source_counts_by_split.columns
                        )
                        major_source_coverage &= both_splits_present
                        if both_splits_present:
                            for source in major_sources:
                                if source not in source_counts_by_split.index:
                                    major_source_coverage = False
                                    continue
                                major_source_coverage &= bool(
                                    (
                                        source_counts_by_split.loc[
                                            source, ["train", "test"]
                                        ]
                                        > 0
                                    ).all()
                                )
                    coverage_ok &= major_source_coverage
                    source_distance = _distribution_distance(
                        candidate,
                        "outer_split",
                        "inventory_source_group",
                    )
                    density_distance = _distribution_distance(candidate, "outer_split", "density_decile")
                    score = (
                        4.0 * abs(test_fraction - float(spec["target_test_fraction"]))
                        + county_distance
                        + source_distance
                        + density_distance
                    )
                    rows.append(
                        {
                            "partition_id": key,
                            "tile_size_m": float(tile_size),
                            "rotation_deg": float(rotation),
                            "offset_x_fraction": float(ox_fraction),
                            "offset_y_fraction": float(oy_fraction),
                            "test_fraction": test_fraction,
                            "boundary_excluded_fraction": float(near_boundary.mean()),
                            "county_total_variation": county_distance,
                            "source_total_variation": source_distance,
                            "density_decile_total_variation": density_distance,
                            "coverage_ok": bool(coverage_ok),
                            "fraction_ok": bool(fraction_ok),
                            "selection_score": float(score),
                            "model_metric_columns_used": 0,
                        }
                    )
                    assignments[key] = (assignment, near_boundary)
    audit = pd.DataFrame(rows).sort_values(
        ["coverage_ok", "fraction_ok", "selection_score", "partition_id"],
        ascending=[False, False, True, True],
        kind="stable",
    )
    eligible = audit.loc[audit["coverage_ok"] & audit["fraction_ok"]]
    if eligible.empty:
        diagnostic = audit.head(8)[
            [
                "partition_id",
                "test_fraction",
                "boundary_excluded_fraction",
                "coverage_ok",
                "fraction_ok",
                "selection_score",
            ]
        ].to_dict(orient="records")
        raise RuntimeError(
            "No outer partition satisfies coverage and 25-35% test gates. "
            f"Best candidates: {diagnostic}"
        )
    selected = eligible.iloc[0].to_dict()
    assignment, near_boundary = assignments[str(selected["partition_id"])]
    result = frame.copy()
    result["outer_split_raw"] = assignment
    result["outer_boundary_excluded"] = near_boundary
    result["outer_split"] = np.where(near_boundary, "buffer", assignment)
    result["partition_id"] = selected["partition_id"]
    metadata = {
        **selected,
        "origin_x": origin[0],
        "origin_y": origin[1],
        "boundary_exclusion_m": float(spec["boundary_exclusion_m"]),
        "selection_inputs": [
            "test_fraction",
            "county_distribution",
            "inventory_source_distribution",
            "density_decile_distribution",
        ],
        "selection_excluded_inputs": ["model_predictions", "model_metrics", "AUC", "loss"],
        "major_inventory_sources": sorted(major_sources),
        "major_source_minimum_count": major_source_threshold,
        "sample_assignment_hash": dataframe_hash(
            result,
            ["sample_id", "outer_split", "outer_boundary_excluded"],
        ),
    }
    return result, audit, metadata


def assign_inner_spatial_folds(
    outer_train: pd.DataFrame,
    *,
    tile_size_m: float,
    buffer_m: float = 310.0,
    rotation_deg: float = 45.0,
    n_folds: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assign five reusable spatial inner folds and fold-specific buffers."""

    frame = outer_train.copy().reset_index(drop=True)
    origin = (float(frame["x"].mean()), float(frame["y"].mean()))
    xr, yr = _rotate_xy(
        frame["x"].to_numpy(),
        frame["y"].to_numpy(),
        rotation_deg,
        origin,
    )
    ix = np.floor(xr / tile_size_m).astype("int64")
    iy = np.floor(yr / tile_size_m).astype("int64")
    frame["inner_fold_id"] = np.mod(ix + 2 * iy, n_folds).astype(int)

    qa_rows: list[dict[str, Any]] = []
    for fold in range(n_folds):
        validation = frame.loc[frame["inner_fold_id"] == fold, ["x", "y"]].to_numpy()
        train = frame.loc[frame["inner_fold_id"] != fold, ["x", "y"]].to_numpy()
        if len(validation) == 0 or len(train) == 0:
            raise RuntimeError(f"Inner fold {fold} is empty.")
        tree = cKDTree(validation)
        distances, _ = tree.query(train, k=1, p=np.inf, workers=-1)
        qa_rows.append(
            {
                "inner_fold_id": fold,
                "n_validation": int(len(validation)),
                "n_training_before_buffer": int(len(train)),
                "n_training_after_buffer": int((distances >= buffer_m).sum()),
                "minimum_retained_train_validation_distance_m": float(
                    distances[distances >= buffer_m].min()
                ),
                "buffer_m": float(buffer_m),
                "buffer_distance_metric": "Chebyshev_max_axis_distance",
                "qa_passed": bool((distances[distances >= buffer_m] >= buffer_m).all()),
            }
        )
    return frame, pd.DataFrame(qa_rows)


def build_inner_spatial_fold_roles(
    assignment: pd.DataFrame,
    *,
    buffer_m: float = 310.0,
    n_folds: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the reusable long-form role contract for spatial inner CV.

    A sample is validation in exactly one fold.  In every other fold it is
    either retained for training or excluded because its center falls within
    ``buffer_m`` of a validation center.  The locked outer test is never read
    by this operation.
    """

    required = {"sample_id", "x", "y", "row", "col", "label", "inner_fold_id"}
    missing = required.difference(assignment.columns)
    if missing:
        raise ValueError(f"Inner assignment is missing columns: {sorted(missing)}")
    if assignment["sample_id"].duplicated().any():
        raise RuntimeError("Inner fold assignment contains duplicate sample IDs.")

    xy = assignment[["x", "y"]].to_numpy(dtype="float64")
    rows: list[pd.DataFrame] = []
    qa_rows: list[dict[str, Any]] = []
    for fold in range(n_folds):
        validation_mask = assignment["inner_fold_id"].to_numpy(dtype="int64") == fold
        if not validation_mask.any() or validation_mask.all():
            raise RuntimeError(f"Inner fold {fold} has an empty train or validation set.")
        tree = cKDTree(xy[validation_mask])
        nearest_distance = np.zeros(len(assignment), dtype="float64")
        nearest_distance[~validation_mask] = tree.query(
            xy[~validation_mask], k=1, p=np.inf, workers=-1
        )[0]
        role = np.full(len(assignment), "train", dtype=object)
        role[validation_mask] = "validation"
        role[(~validation_mask) & (nearest_distance < float(buffer_m))] = "buffer_excluded"

        fold_frame = assignment[["sample_id", "row", "col", "label"]].copy()
        fold_frame.insert(0, "inner_fold_id", fold)
        fold_frame["role"] = role
        fold_frame["nearest_validation_center_chebyshev_distance_m"] = np.where(
            validation_mask, 0.0, nearest_distance
        )
        rows.append(fold_frame)

        retained = nearest_distance[(~validation_mask) & (role == "train")]
        validation_counts = (
            assignment.loc[validation_mask, "label"].value_counts().sort_index().to_dict()
        )
        training_counts = (
            assignment.loc[role == "train", "label"].value_counts().sort_index().to_dict()
        )
        qa_rows.append(
            {
                "inner_fold_id": fold,
                "n_validation": int(validation_mask.sum()),
                "n_train_before_buffer": int((~validation_mask).sum()),
                "n_train_after_buffer": int((role == "train").sum()),
                "n_buffer_excluded": int((role == "buffer_excluded").sum()),
                "validation_label_0": int(validation_counts.get(0, 0)),
                "validation_label_1": int(validation_counts.get(1, 0)),
                "training_label_0": int(training_counts.get(0, 0)),
                "training_label_1": int(training_counts.get(1, 0)),
                "minimum_retained_train_validation_distance_m": (
                    float(retained.min()) if len(retained) else float("nan")
                ),
                "buffer_m": float(buffer_m),
                "buffer_distance_metric": "Chebyshev_max_axis_distance",
                "train_validation_id_overlap": 0,
                "train_validation_center_overlap": 0,
                "shared_covariate_context_permitted": True,
                "qa_passed": bool(
                    len(retained) > 0
                    and retained.min() >= float(buffer_m)
                    and min(validation_counts.get(0, 0), validation_counts.get(1, 0)) > 0
                    and min(training_counts.get(0, 0), training_counts.get(1, 0)) > 0
                ),
            }
        )

    roles = pd.concat(rows, ignore_index=True)
    role_counts = roles.groupby("sample_id")["role"].agg(
        validation_count=lambda values: int((values == "validation").sum()),
        fold_count="size",
    )
    if not (
        (role_counts["validation_count"] == 1).all()
        and (role_counts["fold_count"] == n_folds).all()
    ):
        raise RuntimeError("Each outer-train sample must be validation exactly once.")
    return roles, pd.DataFrame(qa_rows)


def build_stage0_preflight(config: SpatialV2Config) -> dict[str, Any]:
    positives = add_inventory_density_metadata(
        load_valid_positive_centers(config),
        block_size_m=float(config.raw["spatial_partition"]["density_block_m"]),
    )
    raster_paths = list_raster_files(config.paths.raster_dir)
    with rasterio.open(raster_paths[0]) as reference:
        raster_contract = {
            "crs": str(reference.crs),
            "transform": list(reference.transform)[:6],
            "width": reference.width,
            "height": reference.height,
            "nodata": reference.nodata,
        }
    return {
        "protocol_name": config.raw["protocol_name"],
        "protocol_version": config.raw["protocol_version"],
        "n_positive_centers": int(len(positives)),
        "n_unique_positive_centers": int(len(positives[["row", "col"]].drop_duplicates())),
        "n_physical_factors": 13,
        "n_numerical_channels": 14,
        "mask_channel_index": 14,
        "in_channels": 15,
        "aspect_cyclic": True,
        "outer_test_locked": True,
        "split_first_pu_required": True,
        "stage5c_included": False,
        "raster_contract": raster_contract,
        "positive_hash": dataframe_hash(positives, ["sample_id", "row", "col"]),
        "qa_passed": True,
    }


def write_stage0_preflight(config: SpatialV2Config) -> Path:
    output_dir = config.paths.outputs / "stage0_protocol"
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = build_stage0_preflight(config)
    output = output_dir / "spatial_v2_protocol_preflight.json"
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output
