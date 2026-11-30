"""Patch index generation and lazy raster patch Dataset utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import warnings

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window

try:
    import torch as _torch

    _TorchDatasetBase = _torch.utils.data.Dataset
except ModuleNotFoundError:
    _torch = None
    _TorchDatasetBase = object


FACTOR_NAMES = [f"factor_{index:02d}" for index in range(1, 15)]
FINAL_10M_FACTOR_NAMES = [
    "aspect",
    "bulk_density",
    "clay_pct",
    "elevation",
    "field_capacity",
    "lithology",
    "ndvi_10yr_mean_2015_2024",
    "plan_curv",
    "profile_curv",
    "sand_pct",
    "slope",
    "spi_dinf",
    "twi_dinf",
]
DEFAULT_NODATA_VALUE = -9999
FACTOR_TYPE_CATEGORICAL_KEYWORDS = (
    "landcover",
    "land_cover",
    "lulc",
    "lithology",
    "geology",
    "class",
    "category",
    "categorical",
)


@dataclass(frozen=True)
class RasterGridAudit:
    """Shared metadata for an aligned raster stack."""

    crs: object
    transform: object
    width: int
    height: int
    resolution: tuple[float, float]
    bounds: object
    nodata: float


def list_raster_files(raster_dir: str | Path) -> list[Path]:
    """Return cleaned raster files in canonical order.

    Legacy exploratory runs use the original 14-factor 30 m stack. The final
    10 m protocol uses 13 factors and excludes Landcover.
    """

    raster_dir = Path(raster_dir).resolve()
    if raster_dir.name == "rasters_cleaned_10m":
        return list_raster_files_10m(raster_dir)
    raster_files = sorted(raster_dir.glob("*.tif"), key=lambda path: path.name.lower())
    if len(raster_files) not in (13, 14):
        raise ValueError(
            f"Expected exactly 13 or 14 .tif rasters in {raster_dir}, found "
            f"{len(raster_files)}."
        )
    return raster_files


def list_raster_files_10m(raster_dir: str | Path | None = None) -> list[Path]:
    """Return final 10 m rasters in canonical order, excluding Landcover."""

    if raster_dir is None:
        raster_dir = Path(__file__).resolve().parents[1] / "data" / "processed" / "rasters_cleaned_10m"
    raster_dir = Path(raster_dir).resolve()
    raster_files = [raster_dir / f"{factor_name}_10m.tif" for factor_name in FINAL_10M_FACTOR_NAMES]
    missing = [path for path in raster_files if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing final 10 m conditioning-factor rasters: "
            + ", ".join(str(path) for path in missing)
        )
    return raster_files


def default_factor_names_for_rasters(raster_files: Sequence[str | Path]) -> list[str]:
    """Return factor names that match the raster stack cardinality.

    Legacy exploratory outputs use the original 14-factor stack. The final
    10 m experiments use 13 factors after removing Landcover, so callers that
    do not explicitly pass ``factor_names`` should still get the correct mask
    channel position and metadata.
    """

    raster_files = [Path(path) for path in raster_files]
    if len(raster_files) == len(FINAL_10M_FACTOR_NAMES) and all(
        path.name.lower() == f"{factor_name}_10m.tif"
        for path, factor_name in zip(raster_files, FINAL_10M_FACTOR_NAMES)
    ):
        return list(FINAL_10M_FACTOR_NAMES)
    names = [path.stem[:-4] if path.stem.lower().endswith("_10m") else path.stem for path in raster_files]
    if len(names) == len(set(names)):
        return names
    return list(FACTOR_NAMES[: len(raster_files)])


def _transform_equal(left: object, right: object, atol: float = 1e-9) -> bool:
    return bool(np.allclose(tuple(left), tuple(right), rtol=0.0, atol=atol))


def _bounds_equal(left: object, right: object, atol: float = 1e-9) -> bool:
    return bool(np.allclose(tuple(left), tuple(right), rtol=0.0, atol=atol))


def audit_raster_alignment(
    raster_files: Sequence[str | Path],
    expected_nodata: float = DEFAULT_NODATA_VALUE,
    expected_count: int | None = 14,
) -> RasterGridAudit:
    """Check cleaned rasters share grid metadata and nodata = -9999."""

    raster_files = [Path(path).resolve() for path in raster_files]
    if expected_count is not None and len(raster_files) != int(expected_count):
        raise ValueError(
            f"Expected {int(expected_count)} rasters for audit, found {len(raster_files)}."
        )

    with rasterio.open(raster_files[0]) as reference:
        ref_crs = reference.crs
        ref_transform = reference.transform
        ref_width = reference.width
        ref_height = reference.height
        ref_resolution = reference.res
        ref_bounds = reference.bounds
        ref_nodata = reference.nodata

    errors: list[str] = []
    if not np.isclose(ref_nodata, expected_nodata, rtol=0.0, atol=0.0):
        errors.append(
            f"{raster_files[0].name}: nodata is {ref_nodata}, expected {expected_nodata}."
        )

    for path in raster_files[1:]:
        with rasterio.open(path) as src:
            mismatches: list[str] = []
            if src.crs != ref_crs:
                mismatches.append("CRS")
            if not _transform_equal(src.transform, ref_transform):
                mismatches.append("transform")
            if src.width != ref_width:
                mismatches.append("width")
            if src.height != ref_height:
                mismatches.append("height")
            if not np.allclose(src.res, ref_resolution, rtol=0.0, atol=1e-9):
                mismatches.append("resolution")
            if not _bounds_equal(src.bounds, ref_bounds):
                mismatches.append("bounds")
            if not np.isclose(src.nodata, expected_nodata, rtol=0.0, atol=0.0):
                mismatches.append(f"nodata={src.nodata}")
            if mismatches:
                errors.append(f"{path.name}: {', '.join(mismatches)}")

    if errors:
        raise ValueError(
            "Cleaned raster audit failed. Mismatches: " + "; ".join(errors)
        )

    return RasterGridAudit(
        crs=ref_crs,
        transform=ref_transform,
        width=ref_width,
        height=ref_height,
        resolution=ref_resolution,
        bounds=ref_bounds,
        nodata=float(ref_nodata),
    )


def xy_to_rowcol(x: float, y: float, transform: object) -> tuple[int, int]:
    """Convert x/y to raster row/column using the inverse affine transform."""

    col_float, row_float = (~transform) * (float(x), float(y))
    return int(np.floor(row_float)), int(np.floor(col_float))


def compute_patch_window(row: int, col: int, patch_size: int) -> dict[str, int]:
    """Compute centered even-sized patch window bounds."""

    if patch_size <= 0 or patch_size % 2 != 0:
        raise ValueError(f"patch_size must be a positive even integer, got {patch_size}.")
    half = patch_size // 2
    return {
        "half_size_top": half,
        "half_size_bottom": half,
        "half_size_left": half,
        "half_size_right": half,
        "window_row_start": int(row - half),
        "window_row_stop": int(row + half),
        "window_col_start": int(col - half),
        "window_col_stop": int(col + half),
    }


def is_window_inside_raster(window: dict[str, int], width: int, height: int) -> bool:
    """Return True when the patch window is fully inside raster bounds."""

    return (
        window["window_row_start"] >= 0
        and window["window_col_start"] >= 0
        and window["window_row_stop"] <= height
        and window["window_col_stop"] <= width
    )


def _window_to_rasterio(window: dict[str, int]) -> Window:
    return Window(
        col_off=window["window_col_start"],
        row_off=window["window_row_start"],
        width=window["window_col_stop"] - window["window_col_start"],
        height=window["window_row_stop"] - window["window_row_start"],
    )


def read_multichannel_patch(
    raster_files: Sequence[str | Path],
    window: dict[str, int],
) -> np.ndarray:
    """Read a raster window from all 14 rasters as (channels, rows, cols)."""

    raster_window = _window_to_rasterio(window)
    patches = []
    for path in raster_files:
        with rasterio.open(path) as src:
            band = src.read(1, window=raster_window, boundless=False)
            patches.append(band)
    return np.stack(patches, axis=0)


def read_multichannel_patch_from_sources(
    sources: Sequence[object],
    window: dict[str, int],
) -> np.ndarray:
    """Read a raster window from already-open rasterio sources."""

    raster_window = _window_to_rasterio(window)
    return np.stack(
        [src.read(1, window=raster_window, boundless=False) for src in sources],
        axis=0,
    )


def compute_nodata_ratio(
    patch: np.ndarray,
    nodata_value: float = DEFAULT_NODATA_VALUE,
) -> float:
    """Compute fraction of values equal to nodata across all channels/pixels."""

    return float(np.isclose(patch, nodata_value, rtol=0.0, atol=0.0).sum() / patch.size)


def _required_sample_columns(factor_names: Sequence[str]) -> list[str]:
    return ["sample_id", "x", "y", "label", "source", "cluster_id", *factor_names]


def create_patch_index(
    samples_df: pd.DataFrame,
    raster_files: Sequence[str | Path],
    patch_size: int,
    max_nodata_ratio: float = 0.0,
    factor_names: Sequence[str] | None = None,
    nodata_value: float = DEFAULT_NODATA_VALUE,
) -> pd.DataFrame:
    """Create a patch index with validity and NoData checks."""

    raster_files = [Path(path).resolve() for path in raster_files]
    factor_names = list(factor_names or default_factor_names_for_rasters(raster_files))
    missing = [
        column
        for column in _required_sample_columns(factor_names)
        if column not in samples_df.columns
    ]
    if missing:
        raise ValueError(f"Sample table is missing columns: {missing}")

    audit = audit_raster_alignment(
        raster_files,
        expected_nodata=nodata_value,
        expected_count=len(raster_files),
    )
    records: list[dict[str, object]] = []

    for _, sample in samples_df.iterrows():
        row, col = xy_to_rowcol(sample["x"], sample["y"], audit.transform)
        inside_point = 0 <= row < audit.height and 0 <= col < audit.width
        window = compute_patch_window(row, col, patch_size)
        edge_touching = not is_window_inside_raster(window, audit.width, audit.height)

        nodata_ratio = 1.0
        valid_patch = False
        if inside_point and not edge_touching:
            patch = read_multichannel_patch(raster_files, window)
            expected_shape = (len(raster_files), patch_size, patch_size)
            if patch.shape != expected_shape:
                raise ValueError(
                    f"Patch shape mismatch for sample {sample['sample_id']}: "
                    f"got {patch.shape}, expected {expected_shape}."
                )
            nodata_ratio = compute_nodata_ratio(patch, nodata_value)
            valid_patch = nodata_ratio <= max_nodata_ratio

        record = {
            "sample_id": sample["sample_id"],
            "x": sample["x"],
            "y": sample["y"],
            "label": int(sample["label"]),
            "source": sample["source"],
            "cluster_id": int(sample["cluster_id"]),
            "row": int(row),
            "col": int(col),
            "patch_size": int(patch_size),
            **window,
            "valid_patch": bool(valid_patch),
            "nodata_ratio": float(nodata_ratio),
            "edge_touching": bool(edge_touching),
        }
        for factor_name in factor_names:
            record[factor_name] = sample[factor_name]
        records.append(record)

    columns = [
        "sample_id",
        "x",
        "y",
        "label",
        "source",
        "cluster_id",
        "row",
        "col",
        "patch_size",
        "half_size_top",
        "half_size_bottom",
        "half_size_left",
        "half_size_right",
        "window_row_start",
        "window_row_stop",
        "window_col_start",
        "window_col_stop",
        "valid_patch",
        "nodata_ratio",
        "edge_touching",
        *factor_names,
    ]
    return pd.DataFrame(records, columns=columns)


def save_patch_index(patch_index: pd.DataFrame, output_csv: str | Path) -> Path:
    """Save one patch index CSV."""

    output_csv = Path(output_csv).resolve()
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    patch_index.to_csv(output_csv, index=False)
    return output_csv


def load_patch_indices(paths_by_patch_size: dict[int, str | Path]) -> dict[int, pd.DataFrame]:
    """Load patch index CSV files keyed by patch size."""

    return {
        int(patch_size): pd.read_csv(Path(path).resolve())
        for patch_size, path in sorted(paths_by_patch_size.items())
    }


def valid_sample_ids_by_patch_size(
    patch_indices: dict[int, pd.DataFrame],
) -> dict[int, set[str]]:
    """Return valid sample IDs for each patch size."""

    valid_ids = {}
    for patch_size, patch_index in patch_indices.items():
        if "valid_patch" not in patch_index.columns:
            raise ValueError(f"Patch index ps{patch_size} is missing valid_patch.")
        valid = patch_index.loc[patch_index["valid_patch"].astype(bool)]
        valid_ids[patch_size] = set(valid["sample_id"].astype(str))
    return valid_ids


def common_valid_sample_ids(patch_indices: dict[int, pd.DataFrame]) -> set[str]:
    """Compute sample IDs valid in all provided patch index files."""

    valid_ids = valid_sample_ids_by_patch_size(patch_indices)
    if not valid_ids:
        raise ValueError("No patch indices supplied.")
    return set.intersection(*valid_ids.values())


def build_common_valid_dataframe(
    patch_indices: dict[int, pd.DataFrame],
    common_ids: set[str],
    reference_patch_size: int | None = None,
) -> pd.DataFrame:
    """Create common-valid sample metadata from one patch index file."""

    if reference_patch_size is None:
        reference_patch_size = sorted(patch_indices)[0]
    reference = patch_indices[reference_patch_size].copy()
    common = reference.loc[reference["sample_id"].astype(str).isin(common_ids)].copy()
    common = common.loc[common["valid_patch"].astype(bool)].copy()
    if common["sample_id"].duplicated().any():
        raise ValueError("Duplicate sample_id found in common valid dataframe.")
    return common


def cluster_wise_balance_common_valid(
    common_valid_df: pd.DataFrame,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Select equal label 0/1 sample counts within each cluster."""

    selected_parts = []
    for cluster_id in sorted(common_valid_df["cluster_id"].unique()):
        cluster = common_valid_df.loc[common_valid_df["cluster_id"] == cluster_id]
        label0 = cluster.loc[cluster["label"] == 0]
        label1 = cluster.loc[cluster["label"] == 1]
        n_select = min(len(label0), len(label1))
        if n_select == 0:
            raise ValueError(
                f"Cluster {cluster_id} has no samples for one label in the common "
                "valid subset."
            )
        original_total = len(cluster)
        retained_total = 2 * n_select
        lost_fraction = 1.0 - retained_total / original_total
        if lost_fraction >= 0.25:
            print(
                f"WARNING: Cluster {cluster_id} loses {original_total - retained_total} "
                f"of {original_total} common-valid samples during label balancing."
            )

        selected_parts.append(
            label0.sample(
                n=n_select,
                replace=False,
                random_state=random_seed + int(cluster_id) * 2,
            )
        )
        selected_parts.append(
            label1.sample(
                n=n_select,
                replace=False,
                random_state=random_seed + int(cluster_id) * 2 + 1,
            )
        )

    selected = pd.concat(selected_parts, ignore_index=True)
    selected = selected.sort_values(
        ["cluster_id", "label", "sample_id"],
        ascending=[True, True, True],
    ).reset_index(drop=True)
    return selected


def make_common_valid_balanced_sample_id_table(
    selected_common_valid: pd.DataFrame,
) -> pd.DataFrame:
    """Build the common selected sample ID table."""

    table = selected_common_valid[
        ["sample_id", "label", "source", "cluster_id"]
    ].copy()
    table["selected"] = True
    return table.sort_values(["cluster_id", "label", "sample_id"]).reset_index(drop=True)


def quality_check_common_balanced_outputs(
    selected_ids: set[str],
    output_patch_indices: dict[int, pd.DataFrame],
) -> None:
    """Validate common-balanced patch index outputs before saving."""

    reference_ids = None
    for patch_size, patch_index in output_patch_indices.items():
        ids = set(patch_index["sample_id"].astype(str))
        if ids != selected_ids:
            raise ValueError(
                f"Patch size {patch_size} selected IDs differ from selected table."
            )
        if reference_ids is None:
            reference_ids = ids
        elif ids != reference_ids:
            raise ValueError("Selected sample IDs are not identical across patch sizes.")
        if not patch_index["valid_patch"].astype(bool).all():
            raise ValueError(f"Patch size {patch_size} contains invalid patches.")
        if not np.isclose(
            patch_index["nodata_ratio"].to_numpy(dtype="float64"),
            0.0,
            rtol=0.0,
            atol=0.0,
        ).all():
            raise ValueError(f"Patch size {patch_size} contains nonzero nodata_ratio.")

        cluster_label_counts = pd.crosstab(patch_index["cluster_id"], patch_index["label"])
        for cluster_id, row in cluster_label_counts.iterrows():
            count0 = int(row.get(0, 0))
            count1 = int(row.get(1, 0))
            if count0 != count1:
                raise ValueError(
                    f"Patch size {patch_size}, cluster {cluster_id} is imbalanced: "
                    f"label0={count0}, label1={count1}."
                )

        label_counts = patch_index["label"].value_counts()
        if int(label_counts.get(0, 0)) != int(label_counts.get(1, 0)):
            raise ValueError(
                f"Patch size {patch_size} is not overall label balanced."
            )


def filter_patch_indices_to_selected_ids(
    patch_indices: dict[int, pd.DataFrame],
    selected_ids: set[str],
) -> dict[int, pd.DataFrame]:
    """Filter each patch index to identical selected sample IDs."""

    filtered = {}
    for patch_size, patch_index in patch_indices.items():
        part = patch_index.loc[patch_index["sample_id"].astype(str).isin(selected_ids)].copy()
        part = part.sort_values(["cluster_id", "label", "sample_id"]).reset_index(drop=True)
        filtered[patch_size] = part
    quality_check_common_balanced_outputs(selected_ids, filtered)
    return filtered


def save_common_valid_balanced_outputs(
    selected_table: pd.DataFrame,
    filtered_patch_indices: dict[int, pd.DataFrame],
    selected_table_path: str | Path,
    output_paths_by_patch_size: dict[int, str | Path],
) -> dict[str, Path]:
    """Save selected ID table and common-balanced patch index CSV files."""

    selected_ids = set(selected_table["sample_id"].astype(str))
    quality_check_common_balanced_outputs(selected_ids, filtered_patch_indices)

    selected_table_path = Path(selected_table_path).resolve()
    selected_table_path.parent.mkdir(parents=True, exist_ok=True)
    selected_table.to_csv(selected_table_path, index=False)

    saved: dict[str, Path] = {"selected_table": selected_table_path}
    for patch_size, patch_index in filtered_patch_indices.items():
        output_path = Path(output_paths_by_patch_size[patch_size]).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        patch_index.to_csv(output_path, index=False)
        saved[f"ps{patch_size}"] = output_path
    return saved


class RasterPatchDataset(_TorchDatasetBase):
    """Lazy-loading 14-channel raster patch dataset.

    The class imports PyTorch at initialization so patch index generation can run
    in geospatial-only environments. In a PyTorch environment, instances behave
    like ``torch.utils.data.Dataset`` objects and can be used by DataLoader.
    """

    def __init__(
        self,
        patch_index_csv: str | Path,
        raster_dir: str | Path,
        patch_size: int,
        factor_names: Sequence[str] | None = None,
        nodata_value: float = DEFAULT_NODATA_VALUE,
        normalize: bool = False,
        channel_means: Sequence[float] | None = None,
        channel_stds: Sequence[float] | None = None,
        return_metadata: bool = False,
        valid_only: bool = True,
    ) -> None:
        if _torch is None:
            raise ModuleNotFoundError(
                "PyTorch is required to instantiate RasterPatchDataset. Install "
                "torch in the active environment before running Dataset smoke tests "
                "or model training."
            )

        super().__init__()
        self.torch = _torch
        self.patch_index_csv = Path(patch_index_csv).resolve()
        self.raster_files = list_raster_files(raster_dir)
        audit_raster_alignment(
            self.raster_files,
            expected_nodata=nodata_value,
            expected_count=len(self.raster_files),
        )
        self.patch_size = int(patch_size)
        self.factor_names = list(factor_names or FACTOR_NAMES)
        self.nodata_value = float(nodata_value)
        self.normalize = bool(normalize)
        self.return_metadata = bool(return_metadata)

        self.index = pd.read_csv(self.patch_index_csv)
        if valid_only:
            self.index = self.index.loc[self.index["valid_patch"].astype(bool)].copy()
        self.index = self.index.reset_index(drop=True)
        self._sources = None

        if self.normalize:
            if channel_means is None or channel_stds is None:
                raise ValueError(
                    "channel_means and channel_stds must be provided when "
                    "normalize=True."
                )
            self.channel_means = np.asarray(channel_means, dtype="float32")[:, None, None]
            self.channel_stds = np.asarray(channel_stds, dtype="float32")[:, None, None]
            if len(self.channel_means) != len(self.raster_files):
                raise ValueError("channel_means length must match number of rasters.")
            if len(self.channel_stds) != len(self.raster_files):
                raise ValueError("channel_stds length must match number of rasters.")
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
        try:
            patch = read_multichannel_patch_from_sources(self._get_sources(), window).astype(
                "float32",
                copy=False,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to read patch for sample_id={row['sample_id']} from "
                f"{self.patch_index_csv}."
            ) from exc

        expected_shape = (len(self.raster_files), self.patch_size, self.patch_size)
        if patch.shape != expected_shape:
            raise ValueError(
                f"Patch shape mismatch for sample_id={row['sample_id']}: got "
                f"{patch.shape}, expected {expected_shape}."
            )
        if np.isclose(patch, self.nodata_value, rtol=0.0, atol=0.0).any():
            raise ValueError(
                f"Valid patch for sample_id={row['sample_id']} contains nodata "
                f"value {self.nodata_value}."
            )

        if self.normalize:
            patch = (patch - self.channel_means) / (self.channel_stds + 1e-6)

        X = self.torch.as_tensor(patch, dtype=self.torch.float32)
        y = self.torch.tensor(int(row["label"]), dtype=self.torch.long)
        if not self.return_metadata:
            return X, y

        metadata = {
            "sample_id": row["sample_id"],
            "x": float(row["x"]),
            "y": float(row["y"]),
            "source": row["source"],
            "cluster_id": int(row["cluster_id"]),
            "row": int(row["row"]),
            "col": int(row["col"]),
        }
        return X, y, metadata


def compute_centered_patch_window_any_size(
    row: int,
    col: int,
    patch_size: int,
) -> dict[str, int]:
    """Compute centered patch bounds for odd or even patch sizes.

    Odd patch sizes include the center pixel exactly. Even patch sizes follow
    the existing project convention used by ``compute_patch_window``.
    """

    if patch_size <= 0:
        raise ValueError(f"patch_size must be positive, got {patch_size}.")
    half = int(patch_size) // 2
    if patch_size % 2 == 1:
        row_start = int(row) - half
        row_stop = int(row) + half + 1
        col_start = int(col) - half
        col_stop = int(col) + half + 1
        half_bottom = half
        half_right = half
    else:
        row_start = int(row) - half
        row_stop = int(row) + half
        col_start = int(col) - half
        col_stop = int(col) + half
        half_bottom = half
        half_right = half
    return {
        "half_size_top": half,
        "half_size_bottom": half_bottom,
        "half_size_left": half,
        "half_size_right": half_right,
        "window_row_start": row_start,
        "window_row_stop": row_stop,
        "window_col_start": col_start,
        "window_col_stop": col_stop,
    }


def infer_factor_types(raster_files: Sequence[str | Path]) -> list[str]:
    """Infer factor types from cleaned raster names.

    The returned values are ``continuous`` or ``categorical``. Aspect-like
    rasters are treated as continuous-like for tensor construction and filling.
    Unknown factors default to continuous, matching the conservative behavior
    used for the existing cleaned raster stack.
    """

    factor_types: list[str] = []
    for path in raster_files:
        name = Path(path).name.lower()
        if any(keyword in name for keyword in FACTOR_TYPE_CATEGORICAL_KEYWORDS):
            factor_types.append("categorical")
        else:
            factor_types.append("continuous")
    return factor_types


def _is_invalid_array(
    values: np.ndarray,
    nodata_value: float = DEFAULT_NODATA_VALUE,
) -> np.ndarray:
    invalid = ~np.isfinite(values)
    invalid |= np.isclose(values, nodata_value, rtol=0.0, atol=0.0, equal_nan=True)
    return invalid


def _safe_mode(values: np.ndarray, fallback: float) -> float:
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float(fallback)
    unique, counts = np.unique(values, return_counts=True)
    return float(unique[int(np.argmax(counts))])


def _safe_median(values: np.ndarray, fallback: float) -> float:
    values = np.asarray(values, dtype="float64")
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float(fallback)
    return float(np.median(values))


def compute_global_channel_fill_values(
    raster_files: Sequence[str | Path],
    factor_types: Sequence[str] | None = None,
    nodata_value: float = DEFAULT_NODATA_VALUE,
    max_sample_pixels: int = 1_000_000,
) -> np.ndarray:
    """Compute robust per-channel fallback values for invalid pixel filling."""

    raster_files = [Path(path).resolve() for path in raster_files]
    factor_types = list(factor_types or infer_factor_types(raster_files))
    if len(factor_types) != len(raster_files):
        raise ValueError("factor_types length must match raster_files length.")

    fill_values: list[float] = []
    for path, factor_type in zip(raster_files, factor_types):
        with rasterio.open(path) as src:
            scale = max(1.0, np.sqrt((src.width * src.height) / max_sample_pixels))
            out_height = max(1, int(src.height / scale))
            out_width = max(1, int(src.width / scale))
            data = src.read(
                1,
                out_shape=(out_height, out_width),
                resampling=Resampling.nearest,
            ).astype("float32", copy=False)
        valid = data[~_is_invalid_array(data, nodata_value)]
        if valid.size == 0:
            warnings.warn(
                f"No valid fallback values found for {path.name}; using 0.0 as a "
                "last-resort fill value."
            )
            fill_values.append(0.0)
        elif factor_type == "categorical":
            fill_values.append(_safe_mode(valid, fallback=float(valid[0])))
        else:
            fill_values.append(_safe_median(valid, fallback=float(valid[0])))
    return np.asarray(fill_values, dtype="float32")


def _as_open_sources(raster_stack: Sequence[object]):
    opened_here = False
    if len(raster_stack) == 0:
        raise ValueError("raster_stack is empty.")
    first = raster_stack[0]
    if hasattr(first, "read") and hasattr(first, "width") and hasattr(first, "height"):
        return list(raster_stack), opened_here
    sources = [rasterio.open(Path(path).resolve()) for path in raster_stack]
    opened_here = True
    return sources, opened_here


def _pad_2d_to_patch(
    data: np.ndarray,
    pad_top: int,
    pad_bottom: int,
    pad_left: int,
    pad_right: int,
    mode: str,
    fallback_value: float,
) -> np.ndarray:
    if data.size == 0 or data.shape[0] == 0 or data.shape[1] == 0:
        return np.full(
            (pad_top + pad_bottom, pad_left + pad_right),
            fallback_value,
            dtype="float32",
        )
    pad_width = ((pad_top, pad_bottom), (pad_left, pad_right))
    if mode == "reflect":
        try:
            return np.pad(data, pad_width, mode="reflect").astype("float32", copy=False)
        except Exception:
            return np.pad(data, pad_width, mode="edge").astype("float32", copy=False)
    if mode in {"edge", "nearest"}:
        return np.pad(data, pad_width, mode="edge").astype("float32", copy=False)
    return np.pad(
        data,
        pad_width,
        mode="constant",
        constant_values=fallback_value,
    ).astype("float32", copy=False)


def is_center_valid(
    raster_stack: Sequence[object],
    row: int,
    col: int,
    nodata_value: float = DEFAULT_NODATA_VALUE,
) -> tuple[bool, str, np.ndarray | None]:
    """Return whether a center pixel is valid for all channels."""

    sources, opened_here = _as_open_sources(raster_stack)
    try:
        if not (0 <= int(row) < sources[0].height and 0 <= int(col) < sources[0].width):
            return False, "outside_raster_extent", None
        values = []
        for src in sources:
            value = src.read(
                1,
                window=Window(int(col), int(row), 1, 1),
                boundless=False,
            )[0, 0]
            values.append(value)
        values_array = np.asarray(values, dtype="float32")
        if _is_invalid_array(values_array, nodata_value).any():
            return False, "invalid_center_values", values_array
        return True, "retained", values_array
    finally:
        if opened_here:
            for src in sources:
                src.close()


def _extract_factor_patch_without_mask(
    sources: Sequence[object],
    row: int,
    col: int,
    patch_size: int,
    factor_types: Sequence[str],
    nodata_value: float,
    global_fill_values: Sequence[float],
    continuous_padding_mode: str,
    categorical_padding_mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract padded factors and invalid masks without appending mask channel."""

    window = compute_centered_patch_window_any_size(row, col, patch_size)
    row_start = window["window_row_start"]
    row_stop = window["window_row_stop"]
    col_start = window["window_col_start"]
    col_stop = window["window_col_stop"]
    height = sources[0].height
    width = sources[0].width

    clipped_row_start = max(0, row_start)
    clipped_row_stop = min(height, row_stop)
    clipped_col_start = max(0, col_start)
    clipped_col_stop = min(width, col_stop)
    real_h = max(0, clipped_row_stop - clipped_row_start)
    real_w = max(0, clipped_col_stop - clipped_col_start)

    pad_top = clipped_row_start - row_start
    pad_bottom = row_stop - clipped_row_stop
    pad_left = clipped_col_start - col_start
    pad_right = col_stop - clipped_col_stop

    external_real_mask = np.zeros((patch_size, patch_size), dtype=bool)
    if real_h > 0 and real_w > 0:
        external_real_mask[
            pad_top : pad_top + real_h,
            pad_left : pad_left + real_w,
        ] = True

    patches = []
    per_channel_invalid = []
    for channel_index, src in enumerate(sources):
        fallback = float(global_fill_values[channel_index])
        if real_h > 0 and real_w > 0:
            data = src.read(
                1,
                window=Window(clipped_col_start, clipped_row_start, real_w, real_h),
                boundless=False,
            ).astype("float32", copy=False)
        else:
            data = np.empty((0, 0), dtype="float32")

        factor_type = factor_types[channel_index]
        pad_mode = (
            categorical_padding_mode
            if factor_type == "categorical"
            else continuous_padding_mode
        )
        padded = _pad_2d_to_patch(
            data,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            pad_mode,
            fallback,
        )
        if padded.shape != (patch_size, patch_size):
            padded = np.resize(padded, (patch_size, patch_size)).astype("float32")

        invalid_full = _is_invalid_array(padded, nodata_value)
        internal_invalid = invalid_full & external_real_mask
        local_valid = padded[external_real_mask & ~invalid_full]
        if factor_type == "categorical":
            fill_value = _safe_mode(local_valid, fallback=fallback)
        else:
            fill_value = _safe_median(local_valid, fallback=fallback)
        if invalid_full.any():
            padded = padded.copy()
            padded[invalid_full] = fill_value

        patches.append(padded.astype("float32", copy=False))
        per_channel_invalid.append(internal_invalid)

    return (
        np.stack(patches, axis=0),
        external_real_mask,
        np.stack(per_channel_invalid, axis=0),
    )


def extract_padded_patch(
    raster_stack: Sequence[object],
    row: int,
    col: int,
    patch_size: int,
    valid_mask: np.ndarray | None = None,
    factor_names: Sequence[str] | None = None,
    factor_types: Sequence[str] | None = None,
    continuous_padding_mode: str = "reflect",
    categorical_padding_mode: str = "edge",
    return_mask: bool = True,
    nodata_value: float = DEFAULT_NODATA_VALUE,
    global_fill_values: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Extract a boundary-aware padded raster patch.

    ``pad_ratio`` and ``external_pad_ratio`` are external padding only: pixels
    outside the raster extent or outside available context. Internal invalid
    pixels are reported separately and remain 0 in the returned mask even after
    factor values are safely filled.
    """

    sources, opened_here = _as_open_sources(raster_stack)
    try:
        source_paths = [getattr(src, "name", None) for src in sources]
        if factor_names is None:
            named_source_paths = [path for path in source_paths if path is not None]
            if len(named_source_paths) == len(sources):
                factor_names = default_factor_names_for_rasters(named_source_paths)
            elif len(sources) == len(FINAL_10M_FACTOR_NAMES):
                factor_names = list(FINAL_10M_FACTOR_NAMES)
            else:
                factor_names = list(FACTOR_NAMES[: len(sources)])
        factor_names = list(factor_names)
        if factor_types is None:
            source_names = [getattr(src, "name", f"factor_{i}") for i, src in enumerate(sources)]
            factor_types = infer_factor_types(source_names)
        factor_types = list(factor_types)
        if len(factor_types) != len(sources):
            raise ValueError("factor_types length must match number of raster sources.")
        if global_fill_values is None:
            source_paths = [getattr(src, "name", None) for src in sources]
            if any(path is None for path in source_paths):
                global_fill_values = np.zeros(len(sources), dtype="float32")
            else:
                global_fill_values = compute_global_channel_fill_values(
                    source_paths,
                    factor_types=factor_types,
                    nodata_value=nodata_value,
                )
        global_fill_values = np.asarray(global_fill_values, dtype="float32")

        patch_factors, external_real_mask, internal_invalid_by_channel = (
            _extract_factor_patch_without_mask(
                sources=sources,
                row=int(row),
                col=int(col),
                patch_size=int(patch_size),
                factor_types=factor_types,
                nodata_value=nodata_value,
                global_fill_values=global_fill_values,
                continuous_padding_mode=continuous_padding_mode,
                categorical_padding_mode=categorical_padding_mode,
            )
        )

        if valid_mask is not None:
            if valid_mask.shape != external_real_mask.shape:
                raise ValueError(
                    f"valid_mask shape {valid_mask.shape} does not match patch "
                    f"shape {external_real_mask.shape}."
                )
            external_real_mask = external_real_mask & valid_mask.astype(bool)

        internal_invalid_any = internal_invalid_by_channel.any(axis=0)
        valid_context = external_real_mask & ~internal_invalid_any
        patch_valid_mask = valid_context.astype("float32")[None, :, :]

        n_pixels = int(patch_size * patch_size)
        n_external_padded = int((~external_real_mask).sum())
        n_internal_invalid = int((external_real_mask & internal_invalid_any).sum())
        n_total_invalid_context = int((~valid_context).sum())
        n_valid_context = int(valid_context.sum())

        aspect_warnings = []
        source_names = [Path(getattr(src, "name", "")).name.lower() for src in sources]
        for idx, source_name in enumerate(source_names):
            if "aspect" not in source_name:
                continue
            aspect_invalid_ratio = float(
                (external_real_mask & internal_invalid_by_channel[idx]).sum() / n_pixels
            )
            if aspect_invalid_ratio > 0.05:
                warning = (
                    f"Aspect-like channel {source_name} has internal invalid ratio "
                    f"{aspect_invalid_ratio:.4f} for row={row}, col={col}."
                )
                warnings.warn(warning)
                aspect_warnings.append(warning)

        metadata = {
            "pad_ratio": float(n_external_padded / n_pixels),
            "external_pad_ratio": float(n_external_padded / n_pixels),
            "real_ratio": float(external_real_mask.sum() / n_pixels),
            "internal_invalid_ratio": float(n_internal_invalid / n_pixels),
            "total_invalid_context_ratio": float(n_total_invalid_context / n_pixels),
            "n_real_pixels": int(external_real_mask.sum()),
            "n_padded_pixels": n_external_padded,
            "n_external_padded_pixels": n_external_padded,
            "n_internal_invalid_pixels": n_internal_invalid,
            "n_total_invalid_context_pixels": n_total_invalid_context,
            "n_valid_context_pixels": n_valid_context,
            "patch_size": int(patch_size),
            "row": int(row),
            "col": int(col),
            "aspect_warnings": aspect_warnings,
        }
        return patch_factors, patch_valid_mask if return_mask else None, metadata
    finally:
        if opened_here:
            for src in sources:
                src.close()


def extract_dual_view_padded_patch(
    raster_stack: Sequence[object],
    row: int,
    col: int,
    local_size: int = 15,
    global_size: int = 31,
    valid_mask: np.ndarray | None = None,
    factor_names: Sequence[str] | None = None,
    factor_types: Sequence[str] | None = None,
    nodata_value: float = DEFAULT_NODATA_VALUE,
    global_fill_values: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Extract local and global padded views with the mask as final channel."""

    local_factors, local_mask, local_meta = extract_padded_patch(
        raster_stack=raster_stack,
        row=row,
        col=col,
        patch_size=local_size,
        valid_mask=valid_mask,
        factor_names=factor_names,
        factor_types=factor_types,
        nodata_value=nodata_value,
        global_fill_values=global_fill_values,
    )
    global_factors, global_mask, global_meta = extract_padded_patch(
        raster_stack=raster_stack,
        row=row,
        col=col,
        patch_size=global_size,
        valid_mask=valid_mask,
        factor_names=factor_names,
        factor_types=factor_types,
        nodata_value=nodata_value,
        global_fill_values=global_fill_values,
    )
    local_x = np.concatenate([local_factors, local_mask], axis=0).astype("float32")
    global_x = np.concatenate([global_factors, global_mask], axis=0).astype("float32")
    metadata = {
        "local_pad_ratio": local_meta["pad_ratio"],
        "global_pad_ratio": global_meta["pad_ratio"],
        "local_external_pad_ratio": local_meta["external_pad_ratio"],
        "global_external_pad_ratio": global_meta["external_pad_ratio"],
        "local_real_ratio": local_meta["real_ratio"],
        "global_real_ratio": global_meta["real_ratio"],
        "local_internal_invalid_ratio": local_meta["internal_invalid_ratio"],
        "global_internal_invalid_ratio": global_meta["internal_invalid_ratio"],
        "local_total_invalid_context_ratio": local_meta["total_invalid_context_ratio"],
        "global_total_invalid_context_ratio": global_meta["total_invalid_context_ratio"],
        "local_n_valid_context_pixels": local_meta["n_valid_context_pixels"],
        "global_n_valid_context_pixels": global_meta["n_valid_context_pixels"],
        "local_n_external_padded_pixels": local_meta["n_external_padded_pixels"],
        "global_n_external_padded_pixels": global_meta["n_external_padded_pixels"],
        "local_n_internal_invalid_pixels": local_meta["n_internal_invalid_pixels"],
        "global_n_internal_invalid_pixels": global_meta["n_internal_invalid_pixels"],
    }
    return local_x, global_x, metadata


def create_dual_view_padded_patch_index(
    sample_csv: str | Path,
    raster_dir: str | Path,
    output_csv: str | Path,
    local_size: int = 15,
    global_size: int = 31,
    require_center_valid: bool = True,
    nodata_value: float = DEFAULT_NODATA_VALUE,
    factor_names: Sequence[str] | None = None,
    return_removed: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Create a center-valid dual-view padded patch index.

    The output contains retained center-valid samples only. Removed samples are
    available via ``return_removed=True`` for QA reporting.
    """

    sample_csv = Path(sample_csv).resolve()
    output_csv = Path(output_csv).resolve()
    samples_df = pd.read_csv(sample_csv)
    required_columns = ["sample_id", "x", "y", "label", "source", "cluster_id"]
    missing = [column for column in required_columns if column not in samples_df.columns]
    if missing:
        raise ValueError(f"Sample table is missing required columns: {missing}")

    raster_files = list_raster_files(raster_dir)
    factor_names = list(factor_names or default_factor_names_for_rasters(raster_files))
    audit = audit_raster_alignment(
        raster_files,
        expected_nodata=nodata_value,
        expected_count=len(raster_files),
    )
    factor_types = infer_factor_types(raster_files)
    global_fill_values = compute_global_channel_fill_values(
        raster_files,
        factor_types=factor_types,
        nodata_value=nodata_value,
    )

    retained_records: list[dict[str, object]] = []
    removed_records: list[dict[str, object]] = []
    sources = [rasterio.open(path) for path in raster_files]
    try:
        for _, sample in samples_df.iterrows():
            base_record = {
                "sample_id": sample.get("sample_id"),
                "label": sample.get("label"),
                "source": sample.get("source"),
                "cluster_id": sample.get("cluster_id"),
                "x": sample.get("x"),
                "y": sample.get("y"),
            }
            try:
                x = sample.get("x")
                y = sample.get("y")
                if pd.isna(x) or pd.isna(y) or not np.isfinite(float(x)) or not np.isfinite(float(y)):
                    removed_records.append({**base_record, "remove_reason": "missing_coordinates"})
                    continue
                try:
                    row, col = xy_to_rowcol(float(x), float(y), audit.transform)
                except Exception as exc:
                    removed_records.append(
                        {
                            **base_record,
                            "remove_reason": "failed_rowcol_conversion",
                            "error": str(exc),
                        }
                    )
                    continue
                center_valid, reason, _ = is_center_valid(
                    sources,
                    row=row,
                    col=col,
                    nodata_value=nodata_value,
                )
                if require_center_valid and not center_valid:
                    removed_records.append(
                        {
                            **base_record,
                            "row": row,
                            "col": col,
                            "remove_reason": reason,
                        }
                    )
                    continue

                _, _, dual_meta = extract_dual_view_padded_patch(
                    sources,
                    row=row,
                    col=col,
                    local_size=local_size,
                    global_size=global_size,
                    factor_names=factor_names,
                    factor_types=factor_types,
                    nodata_value=nodata_value,
                    global_fill_values=global_fill_values,
                )
                retained_records.append(
                    {
                        **base_record,
                        "label": int(sample["label"]),
                        "cluster_id": int(sample["cluster_id"]),
                        "row": int(row),
                        "col": int(col),
                        "center_valid": bool(center_valid),
                        "local_patch_size": int(local_size),
                        "global_patch_size": int(global_size),
                        "local_pad_ratio": dual_meta["local_pad_ratio"],
                        "global_pad_ratio": dual_meta["global_pad_ratio"],
                        "local_external_pad_ratio": dual_meta["local_external_pad_ratio"],
                        "global_external_pad_ratio": dual_meta["global_external_pad_ratio"],
                        "local_real_ratio": dual_meta["local_real_ratio"],
                        "global_real_ratio": dual_meta["global_real_ratio"],
                        "local_internal_invalid_ratio": dual_meta["local_internal_invalid_ratio"],
                        "global_internal_invalid_ratio": dual_meta["global_internal_invalid_ratio"],
                        "local_total_invalid_context_ratio": dual_meta[
                            "local_total_invalid_context_ratio"
                        ],
                        "global_total_invalid_context_ratio": dual_meta[
                            "global_total_invalid_context_ratio"
                        ],
                        "n_factor_channels": len(raster_files),
                        "n_total_channels": len(raster_files) + 1,
                        "selected": True,
                    }
                )
            except Exception as exc:
                removed_records.append(
                    {
                        **base_record,
                        "remove_reason": "other_errors",
                        "error": str(exc),
                    }
                )
    finally:
        for src in sources:
            src.close()

    output_columns = [
        "sample_id",
        "label",
        "source",
        "cluster_id",
        "x",
        "y",
        "row",
        "col",
        "center_valid",
        "local_patch_size",
        "global_patch_size",
        "local_pad_ratio",
        "global_pad_ratio",
        "local_external_pad_ratio",
        "global_external_pad_ratio",
        "local_real_ratio",
        "global_real_ratio",
        "local_internal_invalid_ratio",
        "global_internal_invalid_ratio",
        "local_total_invalid_context_ratio",
        "global_total_invalid_context_ratio",
        "n_factor_channels",
        "n_total_channels",
        "selected",
    ]
    patch_index = pd.DataFrame(retained_records, columns=output_columns)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    patch_index.to_csv(output_csv, index=False)
    removed = pd.DataFrame(removed_records)
    if return_removed:
        return patch_index, removed
    return patch_index


def expand_aspect_to_cyclic_channels(
    patch: np.ndarray,
    factor_names: Sequence[str],
) -> tuple[np.ndarray, list[str]]:
    """Replace a degree-valued aspect channel with sine and cosine channels.

    ``patch`` must contain factor channels only.  The operation is performed
    before normalization so north-facing aspects remain continuous across the
    0/360 degree boundary.  The returned factor order is deterministic and
    inserts ``aspect_sin`` and ``aspect_cos`` at the original aspect position.
    """

    names = [str(name) for name in factor_names]
    normalized_names = [name.lower().strip() for name in names]
    if normalized_names.count("aspect") != 1:
        raise ValueError("factor_names must contain exactly one 'aspect' channel.")
    aspect_index = normalized_names.index("aspect")
    if patch.ndim != 3 or patch.shape[0] != len(names):
        raise ValueError("patch must have shape (n_factors, height, width).")

    radians = np.deg2rad(patch[aspect_index].astype("float32", copy=False))
    expanded = np.concatenate(
        (
            patch[:aspect_index],
            np.sin(radians)[None, ...].astype("float32"),
            np.cos(radians)[None, ...].astype("float32"),
            patch[aspect_index + 1 :],
        ),
        axis=0,
    )
    expanded_names = (
        names[:aspect_index]
        + ["aspect_sin", "aspect_cos"]
        + names[aspect_index + 1 :]
    )
    return expanded, expanded_names


def _prepare_model_patch_channels(
    patch_with_mask: np.ndarray,
    factor_names: Sequence[str],
    *,
    aspect_cyclic: bool,
) -> tuple[np.ndarray, list[str]]:
    """Return model channels while preserving the final binary context mask."""

    n_factors = len(factor_names)
    if patch_with_mask.shape[0] != n_factors + 1:
        raise ValueError("Expected factor channels followed by one context-mask channel.")
    factors = patch_with_mask[:n_factors]
    mask = np.where(patch_with_mask[n_factors] > 0.5, 1.0, 0.0).astype("float32")
    if aspect_cyclic:
        factors, model_factor_names = expand_aspect_to_cyclic_channels(
            factors,
            factor_names,
        )
    else:
        model_factor_names = [str(name) for name in factor_names]
    return np.concatenate((factors.astype("float32"), mask[None, ...]), axis=0), model_factor_names


class DualViewPaddedRasterPatchDataset(_TorchDatasetBase):
    """Lazy dual-view padded raster patch dataset.

    Factor channels precede the valid-context mask, which is never normalized.
    Set ``aspect_cyclic=True`` for the spatial-v2 protocol: the 13 physical
    factors become 14 numerical channels and the mask remains the final,
    fifteenth channel.
    """

    def __init__(
        self,
        patch_index_csv: str | Path,
        raster_dir: str | Path,
        local_size: int = 15,
        global_size: int = 31,
        factor_names: Sequence[str] | None = None,
        nodata_value: float = DEFAULT_NODATA_VALUE,
        normalize: bool = False,
        channel_means: Sequence[float] | None = None,
        channel_stds: Sequence[float] | None = None,
        return_metadata: bool = True,
        selected_only: bool = True,
        cluster_ids: Sequence[int] | None = None,
        transform: object | None = None,
        aspect_cyclic: bool = False,
    ) -> None:
        if _torch is None:
            raise ModuleNotFoundError(
                "PyTorch is required to instantiate DualViewPaddedRasterPatchDataset."
            )
        super().__init__()
        self.torch = _torch
        self.patch_index_csv = Path(patch_index_csv).resolve()
        self.raster_files = list_raster_files(raster_dir)
        audit_raster_alignment(
            self.raster_files,
            expected_nodata=nodata_value,
            expected_count=len(self.raster_files),
        )
        self.local_size = int(local_size)
        self.global_size = int(global_size)
        self.factor_names = list(
            factor_names or default_factor_names_for_rasters(self.raster_files)
        )
        self.nodata_value = float(nodata_value)
        self.normalize = bool(normalize)
        self.return_metadata = bool(return_metadata)
        self.transform = transform
        self.aspect_cyclic = bool(aspect_cyclic)
        self.model_factor_names = (
            [
                replacement
                for name in self.factor_names
                for replacement in (
                    ("aspect_sin", "aspect_cos")
                    if str(name).lower().strip() == "aspect" and self.aspect_cyclic
                    else (str(name),)
                )
            ]
        )
        self.factor_types = infer_factor_types(self.raster_files)
        self.global_fill_values = compute_global_channel_fill_values(
            self.raster_files,
            factor_types=self.factor_types,
            nodata_value=self.nodata_value,
        )

        self.index = pd.read_csv(self.patch_index_csv)
        if selected_only and "selected" in self.index.columns:
            self.index = self.index.loc[self.index["selected"].astype(bool)].copy()
        if cluster_ids is not None:
            cluster_ids = [int(cluster_id) for cluster_id in cluster_ids]
            self.index = self.index.loc[self.index["cluster_id"].isin(cluster_ids)].copy()
        self.index = self.index.reset_index(drop=True)
        self._sources = None

        if self.normalize:
            if channel_means is None or channel_stds is None:
                raise ValueError(
                    "channel_means and channel_stds are required when normalize=True."
                )
            self.channel_means = np.asarray(channel_means, dtype="float32")[:, None, None]
            self.channel_stds = np.asarray(channel_stds, dtype="float32")[:, None, None]
            expected_channels = len(self.model_factor_names)
            if len(self.channel_means) != expected_channels:
                raise ValueError("channel_means length must match numerical model channels.")
            if len(self.channel_stds) != expected_channels:
                raise ValueError("channel_stds length must match numerical model channels.")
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
        local_x, global_x, metadata = extract_dual_view_padded_patch(
            self._get_sources(),
            row=int(row["row"]),
            col=int(row["col"]),
            local_size=self.local_size,
            global_size=self.global_size,
            factor_names=self.factor_names,
            factor_types=self.factor_types,
            nodata_value=self.nodata_value,
            global_fill_values=self.global_fill_values,
        )
        local_x, model_factor_names = _prepare_model_patch_channels(
            local_x,
            self.factor_names,
            aspect_cyclic=self.aspect_cyclic,
        )
        global_x, _ = _prepare_model_patch_channels(
            global_x,
            self.factor_names,
            aspect_cyclic=self.aspect_cyclic,
        )
        n_model_factors = len(model_factor_names)
        if self.normalize:
            local_x = local_x.copy()
            global_x = global_x.copy()
            local_x[:n_model_factors] = (
                local_x[:n_model_factors] - self.channel_means
            ) / (self.channel_stds + 1e-6)
            global_x[:n_model_factors] = (
                global_x[:n_model_factors] - self.channel_means
            ) / (self.channel_stds + 1e-6)
            local_x[n_model_factors] = np.where(
                local_x[n_model_factors] > 0.5,
                1.0,
                0.0,
            )
            global_x[n_model_factors] = np.where(
                global_x[n_model_factors] > 0.5,
                1.0,
                0.0,
            )

        sample = {
            "local": self.torch.as_tensor(local_x, dtype=self.torch.float32),
            "global": self.torch.as_tensor(global_x, dtype=self.torch.float32),
            "label": self.torch.tensor(int(row["label"]), dtype=self.torch.long),
            "sample_id": row["sample_id"],
            "cluster_id": int(row["cluster_id"]),
        }
        if self.return_metadata:
            sample["metadata"] = {
                "sample_id": row["sample_id"],
                "x": float(row["x"]),
                "y": float(row["y"]),
                "source": row["source"],
                "cluster_id": int(row["cluster_id"]),
                "row": int(row["row"]),
                "col": int(row["col"]),
                "model_factor_names": model_factor_names,
                "aspect_cyclic": self.aspect_cyclic,
                **metadata,
            }
        if self.transform is not None:
            sample = self.transform(sample)
        return sample


def _load_excluded_center_set(
    exclude_labeled_csv: str | Path | None,
) -> set[tuple[int, int]]:
    """Load row/col centers that should not be reused for unlabeled SSL."""

    if exclude_labeled_csv is None:
        return set()
    exclude_labeled_csv = Path(exclude_labeled_csv)
    if not exclude_labeled_csv.exists():
        return set()
    labeled_df = pd.read_csv(exclude_labeled_csv)
    if "row" not in labeled_df.columns or "col" not in labeled_df.columns:
        return set()
    labeled_df = labeled_df.dropna(subset=["row", "col"])
    return {
        (int(row), int(col))
        for row, col in zip(labeled_df["row"].to_numpy(), labeled_df["col"].to_numpy())
    }


def _rowcol_to_xy(transform: object, rows: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized center-coordinate conversion for raster row/col arrays."""

    cols = cols.astype("float64", copy=False) + 0.5
    rows = rows.astype("float64", copy=False) + 0.5
    x = transform.c + transform.a * cols + transform.b * rows
    y = transform.f + transform.d * cols + transform.e * rows
    return x, y


def _candidate_records_from_block(
    valid_mask: np.ndarray,
    window: Window,
    transform: object,
    excluded_centers: set[tuple[int, int]],
) -> list[dict[str, object]]:
    """Convert a valid-center block mask to row/col/x/y candidate records."""

    local_rows, local_cols = np.where(valid_mask)
    if len(local_rows) == 0:
        return []
    rows = local_rows.astype("int64") + int(window.row_off)
    cols = local_cols.astype("int64") + int(window.col_off)
    if excluded_centers:
        keep = np.fromiter(
            ((int(row), int(col)) not in excluded_centers for row, col in zip(rows, cols)),
            dtype=bool,
            count=len(rows),
        )
        rows = rows[keep]
        cols = cols[keep]
    if len(rows) == 0:
        return []
    xs, ys = _rowcol_to_xy(transform, rows, cols)
    return [
        {
            "row": int(row),
            "col": int(col),
            "x": float(x),
            "y": float(y),
            "center_valid": True,
        }
        for row, col, x, y in zip(rows, cols, xs, ys)
    ]


def sample_unlabeled_centers(
    eligible_centers: pd.DataFrame,
    target_n: int = 20000,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Sample eligible center records without replacement."""

    if len(eligible_centers) <= int(target_n):
        return eligible_centers.reset_index(drop=True).copy()
    return (
        eligible_centers.sample(n=int(target_n), replace=False, random_state=int(random_seed))
        .reset_index(drop=True)
        .copy()
    )


def get_center_valid_pixel_table(
    raster_dir: str | Path,
    target_n: int | None = 20000,
    random_seed: int = 42,
    exclude_labeled_csv: str | Path | None = None,
    nodata_value: float = DEFAULT_NODATA_VALUE,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Block-scan the raster stack and sample center-valid unlabeled pixels.

    If ``target_n`` is provided, this function uses reservoir sampling and
    returns at most ``target_n`` sampled records while still counting all
    eligible centers. If ``target_n`` is ``None``, it returns all eligible
    centers, which can be very large.
    """

    raster_files = list_raster_files(raster_dir)
    audit = audit_raster_alignment(
        raster_files,
        expected_nodata=nodata_value,
        expected_count=len(raster_files),
    )
    excluded_centers = _load_excluded_center_set(exclude_labeled_csv)
    rng = np.random.default_rng(int(random_seed))
    reservoir: list[dict[str, object]] = []
    all_records: list[dict[str, object]] = []
    total_center_valid_before_exclusion = 0
    total_excluded_labeled_centers_seen = 0
    total_eligible_after_exclusion = 0

    sources = [rasterio.open(path) for path in raster_files]
    try:
        for _, window in sources[0].block_windows(1):
            valid = None
            for src in sources:
                data = src.read(1, window=window, boundless=False)
                channel_valid = ~_is_invalid_array(data, nodata_value)
                valid = channel_valid if valid is None else (valid & channel_valid)
            if valid is None or not valid.any():
                continue

            total_center_valid_before_exclusion += int(valid.sum())
            if excluded_centers:
                row_start = int(window.row_off)
                row_stop = row_start + int(window.height)
                col_start = int(window.col_off)
                col_stop = col_start + int(window.width)
                for row, col in excluded_centers:
                    if row_start <= row < row_stop and col_start <= col < col_stop:
                        local_row = row - row_start
                        local_col = col - col_start
                        if valid[local_row, local_col]:
                            valid[local_row, local_col] = False
                            total_excluded_labeled_centers_seen += 1

            block_records = _candidate_records_from_block(
                valid,
                window=window,
                transform=audit.transform,
                excluded_centers=set(),
            )
            if target_n is None:
                all_records.extend(block_records)
                total_eligible_after_exclusion += len(block_records)
                continue

            for record in block_records:
                total_eligible_after_exclusion += 1
                if len(reservoir) < int(target_n):
                    reservoir.append(record)
                else:
                    replace_index = int(rng.integers(0, total_eligible_after_exclusion))
                    if replace_index < int(target_n):
                        reservoir[replace_index] = record
    finally:
        for src in sources:
            src.close()

    records = all_records if target_n is None else reservoir
    centers_df = pd.DataFrame(records)
    if len(centers_df) > 0:
        centers_df = centers_df.sort_values(["row", "col"]).reset_index(drop=True)
    diagnostics = {
        "total_center_valid_before_exclusion": int(total_center_valid_before_exclusion),
        "excluded_labeled_center_count_requested": int(len(excluded_centers)),
        "excluded_labeled_center_count_seen": int(total_excluded_labeled_centers_seen),
        "total_eligible_center_pixels": int(total_eligible_after_exclusion),
        "target_n": int(target_n) if target_n is not None else None,
        "sampled_count": int(len(centers_df)),
        "random_seed": int(random_seed),
        "raster_height": int(audit.height),
        "raster_width": int(audit.width),
        "raster_crs": str(audit.crs),
        "raster_transform": str(audit.transform),
    }
    return centers_df, diagnostics


def compute_dual_view_padding_metadata_for_centers(
    centers_df: pd.DataFrame,
    raster_dir: str | Path,
    local_size: int = 15,
    global_size: int = 31,
    nodata_value: float = DEFAULT_NODATA_VALUE,
    progress_every: int | None = 1000,
) -> pd.DataFrame:
    """Compute dual-view padding metadata for sampled centers without saving patches."""

    raster_files = list_raster_files(raster_dir)
    audit_raster_alignment(
        raster_files,
        expected_nodata=nodata_value,
        expected_count=len(raster_files),
    )
    factor_types = infer_factor_types(raster_files)
    global_fill_values = compute_global_channel_fill_values(
        raster_files,
        factor_types=factor_types,
        nodata_value=nodata_value,
    )
    records: list[dict[str, object]] = []
    sources = [rasterio.open(path) for path in raster_files]
    try:
        for index, center in centers_df.reset_index(drop=True).iterrows():
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=r"Aspect-like channel .* has internal invalid ratio .*",
                    category=UserWarning,
                )
                _, _, dual_meta = extract_dual_view_padded_patch(
                    sources,
                    row=int(center["row"]),
                    col=int(center["col"]),
                    local_size=int(local_size),
                    global_size=int(global_size),
                    factor_types=factor_types,
                    nodata_value=nodata_value,
                    global_fill_values=global_fill_values,
                )
            records.append(
                {
                    "local_patch_size": int(local_size),
                    "global_patch_size": int(global_size),
                    "local_pad_ratio": dual_meta["local_pad_ratio"],
                    "global_pad_ratio": dual_meta["global_pad_ratio"],
                    "local_external_pad_ratio": dual_meta["local_external_pad_ratio"],
                    "global_external_pad_ratio": dual_meta["global_external_pad_ratio"],
                    "local_internal_invalid_ratio": dual_meta[
                        "local_internal_invalid_ratio"
                    ],
                    "global_internal_invalid_ratio": dual_meta[
                        "global_internal_invalid_ratio"
                    ],
                    "local_total_invalid_context_ratio": dual_meta[
                        "local_total_invalid_context_ratio"
                    ],
                    "global_total_invalid_context_ratio": dual_meta[
                        "global_total_invalid_context_ratio"
                    ],
                    "local_real_ratio": dual_meta["local_real_ratio"],
                    "global_real_ratio": dual_meta["global_real_ratio"],
                    "n_factor_channels": len(raster_files),
                    "n_total_channels": len(raster_files) + 1,
                }
            )
            if progress_every and (index + 1) % int(progress_every) == 0:
                print(
                    f"Computed dual-view padding metadata for "
                    f"{index + 1}/{len(centers_df)} centers."
                )
    finally:
        for src in sources:
            src.close()

    meta_df = pd.DataFrame(records)
    return pd.concat([centers_df.reset_index(drop=True), meta_df], axis=1)


def _add_coarse_grid_columns(
    index_df: pd.DataFrame,
    raster_height: int,
    raster_width: int,
    n_bins: int = 10,
) -> pd.DataFrame:
    output = index_df.copy()
    output["coarse_grid_row"] = np.minimum(
        (output["row"].astype(int) * int(n_bins) // int(raster_height)).astype(int),
        int(n_bins) - 1,
    )
    output["coarse_grid_col"] = np.minimum(
        (output["col"].astype(int) * int(n_bins) // int(raster_width)).astype(int),
        int(n_bins) - 1,
    )
    return output


def _build_unlabeled_qa_summary(
    index_df: pd.DataFrame,
    diagnostics: dict[str, object],
    exclude_labeled_csv: str | Path | None,
    old_unlabeled_csv: str | Path | None,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = [
        {"metric": "total_eligible_center_pixels", "value": diagnostics.get("total_eligible_center_pixels")},
        {"metric": "target_n", "value": diagnostics.get("target_n")},
        {"metric": "sampled_count", "value": len(index_df)},
        {
            "metric": "labeled_centers_excluded",
            "value": bool(exclude_labeled_csv is not None and Path(exclude_labeled_csv).exists()),
        },
        {
            "metric": "excluded_labeled_center_count_requested",
            "value": diagnostics.get("excluded_labeled_center_count_requested"),
        },
        {
            "metric": "excluded_labeled_center_count_seen",
            "value": diagnostics.get("excluded_labeled_center_count_seen"),
        },
    ]
    ratio_cols = [
        "local_external_pad_ratio",
        "global_external_pad_ratio",
        "local_internal_invalid_ratio",
        "global_internal_invalid_ratio",
        "local_total_invalid_context_ratio",
        "global_total_invalid_context_ratio",
    ]
    for col in ratio_cols:
        for stat in ["min", "mean", "median", "max"]:
            rows.append({"metric": f"{col} {stat}", "value": float(getattr(index_df[col], stat)())})
        for threshold in [0.25, 0.50, 0.75]:
            rows.append(
                {
                    "metric": f"{col} count_gt_{threshold}",
                    "value": int((index_df[col] > threshold).sum()),
                }
            )
    for col in ["row", "col", "x", "y"]:
        rows.append({"metric": f"{col} min", "value": float(index_df[col].min())})
        rows.append({"metric": f"{col} max", "value": float(index_df[col].max())})
    if old_unlabeled_csv is not None and Path(old_unlabeled_csv).exists():
        old_df = pd.read_csv(old_unlabeled_csv)
        rows.append({"metric": "old_ps32_unlabeled_count", "value": len(old_df)})
        if {"row", "col"}.issubset(old_df.columns):
            old_pairs = set(zip(old_df["row"].astype(int), old_df["col"].astype(int)))
            new_pairs = set(zip(index_df["row"].astype(int), index_df["col"].astype(int)))
            rows.append({"metric": "old_ps32_rowcol_overlap_count", "value": len(old_pairs & new_pairs)})
    return pd.DataFrame(rows)


def create_dual_view_padded_unlabeled_index(
    raster_dir: str | Path,
    output_csv: str | Path,
    target_n: int = 20000,
    local_size: int = 15,
    global_size: int = 31,
    random_seed: int = 42,
    exclude_labeled_csv: str | Path | None = "data/processed/patches/dual_view_padded_patch_index.csv",
    qa_output_csv: str | Path | None = None,
    old_unlabeled_csv: str | Path | None = "data/processed/ssl_unlabeled_indices/unlabeled_patch_index_ps32_n20000.csv",
    nodata_value: float = DEFAULT_NODATA_VALUE,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Create an R3 center-valid dual-view padded unlabeled SSL index."""

    raster_files = list_raster_files(raster_dir)
    audit = audit_raster_alignment(
        raster_files,
        expected_nodata=nodata_value,
        expected_count=len(raster_files),
    )
    centers_df, diagnostics = get_center_valid_pixel_table(
        raster_dir=raster_dir,
        target_n=target_n,
        random_seed=random_seed,
        exclude_labeled_csv=exclude_labeled_csv,
        nodata_value=nodata_value,
    )
    if len(centers_df) < int(target_n):
        warnings.warn(
            f"Only {len(centers_df)} eligible unlabeled centers were available, "
            f"less than target_n={target_n}."
        )
    index_df = compute_dual_view_padding_metadata_for_centers(
        centers_df,
        raster_dir=raster_dir,
        local_size=local_size,
        global_size=global_size,
        nodata_value=nodata_value,
    )
    index_df = _add_coarse_grid_columns(index_df, audit.height, audit.width, n_bins=10)
    index_df.insert(
        0,
        "unlabeled_id",
        [f"U_DV_SSL_{i:06d}" for i in range(1, len(index_df) + 1)],
    )
    index_df["sampling_seed"] = int(random_seed)
    index_df["source"] = "unlabeled_raster_center"
    index_df["notes"] = ""
    index_df["selected"] = True

    output_columns = [
        "unlabeled_id",
        "row",
        "col",
        "x",
        "y",
        "center_valid",
        "local_patch_size",
        "global_patch_size",
        "local_pad_ratio",
        "global_pad_ratio",
        "local_external_pad_ratio",
        "global_external_pad_ratio",
        "local_internal_invalid_ratio",
        "global_internal_invalid_ratio",
        "local_total_invalid_context_ratio",
        "global_total_invalid_context_ratio",
        "local_real_ratio",
        "global_real_ratio",
        "n_factor_channels",
        "n_total_channels",
        "selected",
        "coarse_grid_row",
        "coarse_grid_col",
        "sampling_seed",
        "source",
        "notes",
    ]
    index_df = index_df[output_columns]
    output_csv = Path(output_csv).resolve()
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    index_df.to_csv(output_csv, index=False)

    if qa_output_csv is not None:
        qa_output_csv = Path(qa_output_csv).resolve()
        qa_output_csv.parent.mkdir(parents=True, exist_ok=True)
        qa_df = _build_unlabeled_qa_summary(
            index_df,
            diagnostics=diagnostics,
            exclude_labeled_csv=exclude_labeled_csv,
            old_unlabeled_csv=old_unlabeled_csv,
        )
        qa_df.to_csv(qa_output_csv, index=False)

    return index_df, diagnostics


class DualViewPaddedUnlabeledRasterPatchDataset(_TorchDatasetBase):
    """Lazy dual-view padded unlabeled raster patch dataset for SSL."""

    def __init__(
        self,
        patch_index_csv: str | Path,
        raster_dir: str | Path,
        local_size: int = 15,
        global_size: int = 31,
        factor_names: Sequence[str] | None = None,
        nodata_value: float = DEFAULT_NODATA_VALUE,
        normalize: bool = False,
        channel_means: Sequence[float] | None = None,
        channel_stds: Sequence[float] | None = None,
        return_metadata: bool = True,
        selected_only: bool = True,
        transform: object | None = None,
        aspect_cyclic: bool = False,
    ) -> None:
        if _torch is None:
            raise ModuleNotFoundError(
                "PyTorch is required to instantiate DualViewPaddedUnlabeledRasterPatchDataset."
            )
        super().__init__()
        self.torch = _torch
        self.patch_index_csv = Path(patch_index_csv).resolve()
        self.raster_files = list_raster_files(raster_dir)
        audit_raster_alignment(
            self.raster_files,
            expected_nodata=nodata_value,
            expected_count=len(self.raster_files),
        )
        self.local_size = int(local_size)
        self.global_size = int(global_size)
        self.factor_names = list(
            factor_names or default_factor_names_for_rasters(self.raster_files)
        )
        self.nodata_value = float(nodata_value)
        self.normalize = bool(normalize)
        self.return_metadata = bool(return_metadata)
        self.transform = transform
        self.aspect_cyclic = bool(aspect_cyclic)
        self.model_factor_names = (
            [
                replacement
                for name in self.factor_names
                for replacement in (
                    ("aspect_sin", "aspect_cos")
                    if str(name).lower().strip() == "aspect" and self.aspect_cyclic
                    else (str(name),)
                )
            ]
        )
        self.factor_types = infer_factor_types(self.raster_files)
        self.global_fill_values = compute_global_channel_fill_values(
            self.raster_files,
            factor_types=self.factor_types,
            nodata_value=self.nodata_value,
        )
        self.index = pd.read_csv(self.patch_index_csv)
        if selected_only and "selected" in self.index.columns:
            self.index = self.index.loc[self.index["selected"].astype(bool)].copy()
        self.index = self.index.reset_index(drop=True)
        self._sources = None

        if self.normalize:
            if channel_means is None or channel_stds is None:
                raise ValueError(
                    "channel_means and channel_stds are required when normalize=True."
                )
            self.channel_means = np.asarray(channel_means, dtype="float32")[:, None, None]
            self.channel_stds = np.asarray(channel_stds, dtype="float32")[:, None, None]
            expected_channels = len(self.model_factor_names)
            if len(self.channel_means) != expected_channels:
                raise ValueError("channel_means length must match numerical model channels.")
            if len(self.channel_stds) != expected_channels:
                raise ValueError("channel_stds length must match numerical model channels.")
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
        local_x, global_x, metadata = extract_dual_view_padded_patch(
            self._get_sources(),
            row=int(row["row"]),
            col=int(row["col"]),
            local_size=self.local_size,
            global_size=self.global_size,
            factor_names=self.factor_names,
            factor_types=self.factor_types,
            nodata_value=self.nodata_value,
            global_fill_values=self.global_fill_values,
        )
        local_x, model_factor_names = _prepare_model_patch_channels(
            local_x,
            self.factor_names,
            aspect_cyclic=self.aspect_cyclic,
        )
        global_x, _ = _prepare_model_patch_channels(
            global_x,
            self.factor_names,
            aspect_cyclic=self.aspect_cyclic,
        )
        n_model_factors = len(model_factor_names)
        if self.normalize:
            local_x = local_x.copy()
            global_x = global_x.copy()
            local_x[:n_model_factors] = (
                local_x[:n_model_factors] - self.channel_means
            ) / (self.channel_stds + 1e-6)
            global_x[:n_model_factors] = (
                global_x[:n_model_factors] - self.channel_means
            ) / (self.channel_stds + 1e-6)
            local_x[n_model_factors] = np.where(
                local_x[n_model_factors] > 0.5,
                1.0,
                0.0,
            )
            global_x[n_model_factors] = np.where(
                global_x[n_model_factors] > 0.5,
                1.0,
                0.0,
            )

        sample = {
            "local": self.torch.as_tensor(local_x, dtype=self.torch.float32),
            "global": self.torch.as_tensor(global_x, dtype=self.torch.float32),
            "unlabeled_id": row["unlabeled_id"],
            "row": int(row["row"]),
            "col": int(row["col"]),
        }
        if self.return_metadata:
            sample["metadata"] = {
                "unlabeled_id": row["unlabeled_id"],
                "x": float(row["x"]),
                "y": float(row["y"]),
                "row": int(row["row"]),
                "col": int(row["col"]),
                "source": row.get("source", "unlabeled_raster_center"),
                "model_factor_names": model_factor_names,
                "aspect_cyclic": self.aspect_cyclic,
                **metadata,
            }
        if self.transform is not None:
            sample = self.transform(sample)
        return sample
