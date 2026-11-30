"""Nature-style manuscript assets for the Kentucky spatial-v2 protocol."""

from __future__ import annotations

from dataclasses import dataclass
import json
import hashlib
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.kentucky_spatial_v2_data import pythagorean_assignment_with_buffer


# Manuscript rendering must never depend on an interactive desktop backend.
os.environ.setdefault("MPLBACKEND", "Agg")


MM = 1.0 / 25.4
COLORS = {
    "scratch": "#7A746E",
    "masked_reconstruction": "#4C78A8",
    "contrastive_learning": "#2A9D8F",
    "vicreg": "#8A6FB0",
    "simsiam": "#D07A55",
    "outer_train": "#6BAFA6",
    "outer_test": "#E7B85C",
    "buffer": "#D8DADD",
}


@dataclass(frozen=True)
class SpatialV2ManuscriptPaths:
    root: Path
    output: Path
    figures: Path
    source_data: Path
    random_sampling: bool = False

    @classmethod
    def from_config(cls, config):
        output = config.paths.outputs / "manuscript_main"
        return cls(config.paths.root, output, config.paths.figures / "manuscript_main",
                   output / "source_data", bool(config.raw.get("negative_sampling", {}).get("method") == "uniform_random_background_no_pu"))

    @classmethod
    def default(cls, root: str | Path = ".") -> "SpatialV2ManuscriptPaths":
        root = Path(root).resolve()
        output = root / "outputs/kentucky_six_county_10m/spatial_v2/manuscript_main"
        return cls(
            root=root,
            output=output,
            figures=root / "figures/kentucky_six_county_10m/spatial_v2/manuscript_main",
            source_data=output / "source_data",
        )


def configure_nature_style() -> None:
    import matplotlib as mpl
    import matplotlib.font_manager as fm

    mpl.use("Agg", force=True)

    if not any(font.name == "Arial" for font in fm.fontManager.ttflist):
        raise RuntimeError("Arial is required for spatial-v2 manuscript figures.")
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 7.0,
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.default": "regular",
            "axes.titlesize": 7.5,
            "axes.labelsize": 7.0,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.linewidth": 0.65,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def panel_label(ax: Any, label: str, x: float = -0.08, y: float = 1.04) -> None:
    ax.text(x, y, f"({label})", transform=ax.transAxes, fontsize=8, fontweight="bold")


def export_figure(fig: Any, stem: Path, *, tight: bool = True) -> list[Path]:
    from PIL import Image
    from matplotlib.text import Text
    from src.kentucky_manuscript_numbering import publication_stem

    stem = publication_stem(stem)

    fig.canvas.draw()
    text_artists = [
        artist
        for artist in fig.findobj(match=Text)
        if artist.get_visible() and str(artist.get_text()).strip()
    ]
    undersized = [
        (artist.get_text(), float(artist.get_fontsize()))
        for artist in text_artists
        if float(artist.get_fontsize()) < 6.5 - 1e-9
    ]
    non_arial = [
        (artist.get_text(), artist.get_fontfamily())
        for artist in text_artists
        if "Arial" not in artist.get_fontfamily()
    ]
    if undersized:
        raise RuntimeError(f"Figure contains text below 6.5 pt: {undersized[:8]}")
    if non_arial:
        raise RuntimeError(f"Figure contains non-Arial text: {non_arial[:8]}")

    stem.parent.mkdir(parents=True, exist_ok=True)
    png = stem.with_suffix(".png")
    pdf = stem.with_suffix(".pdf")
    tiff = stem.with_suffix(".tiff")
    bbox = "tight" if tight else None
    fig.savefig(png, dpi=300, bbox_inches=bbox, facecolor="white")
    fig.savefig(pdf, dpi=600, bbox_inches=bbox, facecolor="white")
    temporary = stem.with_name(stem.name + "__600dpi.png")
    fig.savefig(temporary, dpi=600, bbox_inches=bbox, facecolor="white")
    with Image.open(temporary) as image:
        image.save(tiff, dpi=(600, 600), compression="tiff_lzw")
    temporary.unlink()
    return [png, pdf, tiff]


def _arrow(ax, start, end, *, color="#4B5563", linewidth=0.8, connectionstyle=None):
    from matplotlib.patches import FancyArrowPatch

    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=8,
            linewidth=linewidth,
            color=color,
            connectionstyle=connectionstyle,
        )
    )


def _box(
    ax,
    xy,
    width,
    height,
    title,
    lines,
    facecolor,
    *,
    edge="#4B5563",
    title_size=7.0,
    body_size=6.5,
):
    from matplotlib.patches import FancyBboxPatch

    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.006,rounding_size=0.006",
        facecolor=facecolor,
        edgecolor=edge,
        linewidth=0.75,
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2,
        y + height - 0.035,
        title,
        ha="center",
        va="top",
        fontweight="bold",
        fontsize=title_size,
    )
    ax.text(
        x + width / 2,
        y + height - 0.095,
        lines,
        ha="center",
        va="top",
        linespacing=1.25,
        fontsize=body_size,
    )
    return patch


def plot_figure3(paths: SpatialV2ManuscriptPaths) -> list[Path]:
    """Protocol schematic with a visually locked outer-test branch."""

    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    configure_nature_style()
    fig, ax = plt.subplots(figsize=(183 * MM, 110 * MM))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    top = [
        (0.015, "Data and channels", "13 conditioning factors\nAspect sine and cosine\n14 numeric + mask channels", "#E7F0F4"),
        (0.212, "Spatial outer split", "Pythagorean tiling\nCenter-based assignment\nLocked test cells", "#F6EDDC"),
        (0.409, "Split first PU", "Train positives only\nTrain OOB score\nTest out-of-sample score", "#E7F2ED"),
        (0.606, "Transductive SSL", "50,000 target-region centers\nMasked reconstruction\nSimCLR, VICReg, SimSiam", "#E6F2EF"),
        (0.803, "Spatial model development", "5 inner spatial folds\n9 × 3 learning-rate grid\n3 random seeds", "#EFEAF5"),
    ]
    if paths.random_sampling:
        top[2] = (0.409, "Random negative sampling", "Valid background centers\nKnown landslides excluded\nBalanced within each split", "#E7F2ED")
    for index, (x, title, body, color) in enumerate(top):
        _box(ax, (x, 0.69), 0.182, 0.25, title, body, color, title_size=6.6, body_size=6.5)
        if index:
            _arrow(ax, (x - 0.015, 0.815), (x, 0.815))

    test_box = FancyBboxPatch(
        (0.04, 0.53),
        0.92,
        0.085,
        boxstyle="round,pad=0.006,rounding_size=0.006",
        facecolor="#FFF7E5",
        edgecolor="#B8862B",
        linewidth=1.0,
    )
    ax.add_patch(test_box)
    ax.text(0.065, 0.572, "Locked outer test", va="center", ha="left", fontweight="bold", color="#8A641F")
    ax.text(
        0.225,
        0.572,
        "Outer-test outcomes are excluded from checkpoint and hyperparameter selection",
        va="center",
        ha="left",
        color="#6D5529",
    )
    _arrow(ax, (0.303, 0.69), (0.303, 0.615), color="#B8862B")

    lower = [
        (0.76, "Model selection", "Mean spatial OOF ROC AUC\nPrediction stability\nPareto and individual HV", "#F2F3F5"),
        (0.52, "Final spatial evaluation", "15-model ensemble\nOuter-test ensemble ROC AUC\nBlock-weighting sensitivity", "#FFF7E5"),
        (0.28, "Whole-region mapping", "Mean susceptibility\nPrediction SD\nSSL minus Scratch", "#E8F1F5"),
        (0.04, "Interpretation and labels", "Integrated Gradients\nAttribution stability\nSpatial label efficiency", "#EDF4EC"),
    ]
    for x, title, body, color in lower:
        _box(ax, (x, 0.17), 0.20, 0.25, title, body, color, title_size=6.7, body_size=6.5)
    _arrow(ax, (0.894, 0.69), (0.86, 0.42))
    _arrow(ax, (0.76, 0.295), (0.72, 0.295))
    _arrow(ax, (0.52, 0.295), (0.48, 0.295))
    _arrow(ax, (0.28, 0.295), (0.24, 0.295))
    _arrow(ax, (0.60, 0.53), (0.62, 0.42), color="#B8862B")

    ax.text(
        0.50,
        0.06,
        "SSL uses unlabeled target-region inputs; outer-test labels and outcomes are excluded from model selection.",
        ha="center",
        va="center",
        color="#4B5563",
    )
    paths.source_data.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {"stage": title, "description": body.replace("\n", "; ")}
            for _, title, body, _ in top + lower
        ]
    ).to_csv(paths.source_data / "Figure_03_source_data.csv", index=False)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    return export_figure(fig, paths.figures / "Figure_03_modeling_framework")


def _probability_density_by_seed(frame: pd.DataFrame, prefix: str) -> pd.DataFrame:
    bins = np.linspace(0, 1, 81)
    centers = 0.5 * (bins[:-1] + bins[1:])
    rows = []
    for seed in (42, 43, 44):
        values = frame[f"{prefix}{seed}"].to_numpy(dtype="float64")
        density_raw, _ = np.histogram(values[np.isfinite(values)], bins=bins, density=True)
        # A short symmetric kernel suppresses bin-edge noise without changing the
        # probability support or obscuring differences among the three PU seeds.
        kernel = np.array([1.0, 2.0, 3.0, 2.0, 1.0], dtype="float64")
        kernel /= kernel.sum()
        density = np.convolve(density_raw, kernel, mode="same")
        integral = np.trapz(density, centers)
        if integral > 0:
            density /= integral
        rows.extend(
            {
                "probability": x,
                "density": y,
                "raw_histogram_density": raw,
                "seed": seed,
                "bin_width": bins[1] - bins[0],
                "smoothing_kernel": "symmetric_1_2_3_2_1",
            }
            for x, y, raw in zip(centers, density, density_raw)
        )
    return pd.DataFrame(rows)


def plot_figure4(paths: SpatialV2ManuscriptPaths) -> list[Path]:
    """Spatial partition, PU provenance and composition evidence."""

    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    import rasterio
    from rasterio.enums import Resampling

    configure_nature_style()
    sv2 = paths.output.parent
    partition_dir = sv2 / "stage1_spatial_partition"
    pu_dir = sv2 / "stage1_split_first_pu"
    partition = json.loads((partition_dir / "selected_outer_partition.json").read_text())
    provenance_path = pu_dir / "split_first_pu_provenance.json"
    if not paths.random_sampling and not provenance_path.exists():
        raise RuntimeError(
            "Figure 4 is blocked until split-first PU is regenerated for the current partition."
        )
    provenance = json.loads(provenance_path.read_text(encoding="utf-8")) if not paths.random_sampling else {}

    def sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    current_hashes = {
        "partition_json_sha256": sha256(partition_dir / "selected_outer_partition.json"),
        "positive_assignment_sha256": sha256(
            partition_dir / "outer_positive_split_assignment.csv"
        ),
    }
    if not paths.random_sampling and any(provenance.get(key) != value for key, value in current_hashes.items()):
        raise RuntimeError(
            "Figure 4 blocked: the split-first PU provenance does not match the current outer partition."
        )
    positives = pd.read_csv(partition_dir / "outer_positive_split_assignment.csv", low_memory=False)
    if not paths.random_sampling:
        train_scored = pd.read_csv(pu_dir / "train_pu_all_candidates_scored.csv")
        test_scored = pd.read_csv(pu_dir / "test_pu_all_candidates_scored.csv")
    else:
        audit = json.loads((sv2 / "qa/adoption_QA.json").read_text())
        if not audit["passed"] or audit["sampling_method"] != "uniform_random_background_no_pu":
            raise RuntimeError("Random Figure 4 requires verified adopted cohorts.")
    train_dataset = pd.read_csv(pu_dir / "outer_train_balanced_dataset.csv", low_memory=False)
    test_dataset = pd.read_csv(pu_dir / "locked_outer_test_balanced_dataset.csv", low_memory=False)
    valid_path = paths.root / "Conditioning factor preparation/data/processed/modeling_10m/valid_all_factors_mask.tif"

    if paths.random_sampling:
        from src.kentucky_spatial_v2_figure4 import draw_random_partition
        return draw_random_partition(paths, partition, positives, train_dataset, test_dataset, valid_path)

    with rasterio.open(valid_path) as source:
        output_height = 900
        output_width = max(1, int(round(source.width * output_height / source.height)))
        valid = source.read(
            1,
            out_shape=(output_height, output_width),
            resampling=Resampling.nearest,
        ) == 1
        transform = source.transform * type(source.transform).scale(
            source.width / output_width, source.height / output_height
        )
        rows, cols = np.indices(valid.shape)
        x = transform.c + transform.a * (cols + 0.5)
        y = transform.f + transform.e * (rows + 0.5)
    assignment, near_boundary = pythagorean_assignment_with_buffer(
        x.ravel(),
        y.ravel(),
        tile_size_m=float(partition["tile_size_m"]),
        offset_x_m=float(partition["offset_x_fraction"]) * float(partition["tile_size_m"]),
        offset_y_m=float(partition["offset_y_fraction"]) * float(partition["tile_size_m"]),
        rotation_deg=float(partition["rotation_deg"]),
        origin=(float(partition["origin_x"]), float(partition["origin_y"])),
        buffer_m=float(partition["boundary_exclusion_m"]),
    )
    partition_image = np.full(valid.size, np.nan, dtype="float32")
    partition_image[(assignment == "train") & ~near_boundary] = 0
    partition_image[(assignment == "test") & ~near_boundary] = 1
    partition_image[near_boundary] = 2
    partition_image = partition_image.reshape(valid.shape)
    partition_image[~valid] = np.nan

    density = pd.DataFrame(columns=["PU support", "probability", "seed", "density"])
    if not paths.random_sampling:
        train_density = _probability_density_by_seed(train_scored, "mean_oob_seed_")
        test_density = _probability_density_by_seed(test_scored, "mean_out_of_sample_seed_")
        train_density["PU support"] = "Outer train OOB"
        test_density["PU support"] = "Locked test out of sample"
        density = pd.concat([train_density, test_density], ignore_index=True)
        density.to_csv(paths.source_data / "Figure_04_panel_b_source_data.csv", index=False)
    panel_a_source = positives[
        [
            "sample_id",
            "x",
            "y",
            "outer_split",
            "outer_boundary_excluded",
            "study_county",
            "inventory_source_group",
            "density_decile",
        ]
    ].copy()
    panel_a_source["tile_period_m"] = float(partition["tile_size_m"])
    panel_a_source["tiling_orientation_deg"] = float(partition["rotation_deg"])
    panel_a_source.to_csv(paths.source_data / "Figure_04_panel_a_source_data.csv", index=False)

    coverage_rows = []
    for split_name, dataset in (("Outer train", train_dataset), ("Locked test", test_dataset)):
        positive = dataset.loc[dataset["label"].astype(int) == 1]
        if "inventory_source_group" not in positive:
            positive = positive.merge(positives[["sample_id", "inventory_source_group"]],
                                      on="sample_id", how="left", validate="one_to_one")
            if positive.inventory_source_group.isna().any():
                raise RuntimeError("Figure 4 positive-source metadata is incomplete.")
        coverage_rows.append(
            {
                "split": split_name,
                "positive_samples": int((dataset["label"].astype(int) == 1).sum()),
                "negative_samples": int((dataset["label"].astype(int) == 0).sum()),
                "counties_covered": int(positive["study_county"].nunique()),
                "major_sources_covered": int(positive["inventory_source_group"].nunique()),
                "density_deciles_covered": int(positive["density_decile"].nunique()),
            }
        )
    coverage = pd.DataFrame(coverage_rows)
    coverage.to_csv(paths.source_data / ("Figure_04_panel_b_source_data.csv" if paths.random_sampling else "Figure_04_panel_c_source_data.csv"), index=False)

    from matplotlib.patches import Patch, Polygon, Rectangle
    from pyproj import CRS, Transformer

    fig = plt.figure(figsize=(183 * MM, 116 * MM))
    grid = fig.add_gridspec(
        2,
        2,
        width_ratios=[1.60, 1.0],
        height_ratios=[1.10, 0.90],
        wspace=0.24,
        hspace=0.50,
    )
    ax_a = fig.add_subplot(grid[:, 0])
    extent = (x.min(), x.max(), y.min(), y.max())
    train_cell = "#E3ECF2"
    test_cell = "#F5DDA8"
    train_line = "#2166AC"
    test_line = "#B23A33"
    train_point = "#174F86"
    test_point = "#A5162C"
    cmap = ListedColormap([train_cell, test_cell])
    ax_a.imshow(
        partition_image,
        extent=extent,
        origin="upper",
        cmap=cmap,
        vmin=0,
        vmax=1,
        interpolation="nearest",
        alpha=1.0,
        rasterized=True,
    )
    # The valid-factor mask follows the dissolved six-county study-area boundary.
    ax_a.contour(x, y, valid.astype("uint8"), levels=[0.5], colors="#2E3438", linewidths=0.65, zorder=4)
    for split_name, point_color, point_size, point_alpha in (
        ("train", train_point, 1.05, 0.46),
        ("test", test_point, 1.35, 0.62),
    ):
        subset = positives.loc[positives["outer_split"].eq(split_name)]
        ax_a.scatter(
            subset["x"],
            subset["y"],
            s=point_size,
            c=point_color,
            alpha=point_alpha,
            linewidths=0,
            rasterized=True,
            zorder=3,
        )
    ax_a.set_aspect("equal")
    ax_a.set_anchor("N")
    ax_a.set_xticks([])
    ax_a.set_yticks([])
    ax_a.set_title("Spatial partition", pad=7)
    for spine in ax_a.spines.values():
        spine.set_visible(False)
    x_span = float(x.max() - x.min())
    y_span = float(y.max() - y.min())
    scale_x = float(x.min()) + 0.79 * x_span
    scale_y = float(y.min()) + 0.84 * y_span
    projection = CRS.from_user_input(source.crs)
    inverse = Transformer.from_crs(projection, projection.geodetic_crs, always_xy=True)
    forward = Transformer.from_crs(projection.geodetic_crs, projection, always_xy=True)
    geod = projection.get_geod()
    start_lon, start_lat = inverse.transform(scale_x, scale_y)
    offsets = [0.0]
    for distance in (10_000, 20_000):
        low, high = 0.0, 40_000.0
        for _ in range(45):
            mid = (low + high) / 2
            lon, lat = inverse.transform(scale_x + mid, scale_y)
            if geod.inv(start_lon, start_lat, lon, lat)[2] < distance:
                low = mid
            else:
                high = mid
        offsets.append((low + high) / 2)
    for i, color in enumerate(("black", "white")):
        ax_a.add_patch(Rectangle((scale_x + offsets[i], scale_y), offsets[i+1]-offsets[i],
                                .007*y_span, facecolor=color, edgecolor="black", linewidth=.6, zorder=6))
    for offset, label in zip(offsets, ("0", "10", "20 km")):
        ax_a.text(scale_x + offset, scale_y + .016*y_span, label, ha="center", va="bottom", fontsize=7)
    center = np.array([scale_x + offsets[-1]/2, scale_y + .095*y_span])
    lon, lat = inverse.transform(*center)
    north_lon, north_lat, _ = geod.fwd(lon, lat, 0, 1000)
    nx, ny = forward.transform(north_lon, north_lat)
    angle = np.arctan2(nx-center[0], ny-center[1])
    rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    for vertices, color in [([[0,.025],[-.010,-.025],[0,-.012]], "black"),
                            ([[0,.025],[0,-.012],[.010,-.025]], "white")]:
        ax_a.add_patch(Polygon(np.asarray(vertices)*y_span @ rotation.T + center,
                               facecolor=color, edgecolor="black", linewidth=.6, zorder=6))
    ax_a.text(center[0], center[1]+.035*y_span, "N", ha="center", va="bottom", fontsize=7)
    positive_color = "#C86452"
    negative_color = "#557DA5"
    train_label = "Outer training" if paths.random_sampling else "Outer train"
    test_label = "Spatially held-out\ntest" if paths.random_sampling else "Locked test"
    legend_groups = [
        (0.00, "Spatial cells", [
            Patch(facecolor=train_cell, edgecolor="#95AEC0", linewidth=.5, label=train_label),
            Patch(facecolor=test_cell, edgecolor="#D4AB56", linewidth=.5, label=test_label)]),
        (0.31, "Mapped landslides", [
            Line2D([0], [0], marker="o", color="none", markerfacecolor=train_point, markeredgecolor="none", markersize=3.2, label=train_label),
            Line2D([0], [0], marker="o", color="none", markerfacecolor=test_point, markeredgecolor="none", markersize=3.2, label=test_label)]),
        (0.65, "Sample classes", [
            Patch(facecolor=positive_color, label="Observed landslides"),
            Patch(facecolor=negative_color, label="Random negatives" if paths.random_sampling else "PU-derived negatives")]),
    ]
    for xpos, title, handles in legend_groups:
        legend_parent = fig if paths.random_sampling else ax_a
        legend = legend_parent.legend(handles=handles, title=title, title_fontsize=7,
                                      loc="upper left", bbox_to_anchor=(xpos, -.035),
                                      bbox_transform=ax_a.transAxes,
                                      frameon=False, borderaxespad=0, handlelength=1.5,
                                      labelspacing=.5, handletextpad=.5)
        legend._legend_box.align = "left"
        if not paths.random_sampling:
            ax_a.add_artist(legend)
    ax_a.text(-.03, 1.02, "(a)", transform=ax_a.transAxes, va="bottom", fontsize=7)

    ax_b = fig.add_subplot(grid[0, 1])
    density_colors = {"Outer train OOB": train_line, "Locked test out of sample": test_line}
    density_styles = {"Outer train OOB": "-", "Locked test out of sample": (0, (4, 2))}
    for support in (() if paths.random_sampling else ("Outer train OOB", "Locked test out of sample")):
        group = density.loc[density["PU support"].eq(support)]
        pivot = group.pivot(index="probability", columns="seed", values="density").sort_index()
        mean = pivot.mean(axis=1)
        sd = pivot.std(axis=1, ddof=1)
        color = density_colors[support]
        ax_b.fill_between(
            pivot.index,
            np.maximum(mean - sd, 0),
            mean + sd,
            color=color,
            alpha=0.16,
            linewidth=0,
        )
        ax_b.plot(
            pivot.index,
            mean,
            color=color,
            linestyle=density_styles[support],
            lw=1.35,
            label=support,
        )
    ax_b.axvline(0.5, color="#6B7074", ls=":", lw=0.9)
    ax_b.set_xlim(0, 1)
    ax_b.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax_b.set_xlabel("PU landslide probability")
    ax_b.set_ylabel("Probability density")
    ax_b.set_title("PU probability distributions", pad=7)
    ax_b.text(
        1.0,
        0.975,
        "",
        transform=ax_b.transAxes,
        ha="right",
        va="top",
        color="#5A6268",
        fontsize=6.5,
    )
    ax_b.text(
        0.515,
        0.04,
        "",
        transform=ax_b.get_xaxis_transform(),
        ha="left",
        va="bottom",
        color="#87443A",
        fontsize=6.5,
    )
    handles, labels = ax_b.get_legend_handles_labels()
    handles.append(Line2D([0], [0], color="#6B7074", ls=":", lw=.9))
    labels = ["Training OOB", "Test out of sample", "Threshold (0.5)"]
    ax_b.legend(handles, labels, frameon=False, loc="upper right",
                ncol=1, handlelength=1.0, borderaxespad=.3, labelspacing=.4)
    ax_b.set_ylim(top=2.15)
    ax_b.grid(axis="y", color="#D9DDDF", linewidth=0.45, alpha=0.75)
    ax_b.set_axisbelow(True)
    ax_b.spines[["top", "right"]].set_visible(False)
    ax_b.text(-.08, 1.02, "(b)", transform=ax_b.transAxes, va="bottom", fontsize=7)

    ax_c = fig.add_subplot(grid[1, 1])
    y_positions = np.array([1, 0])
    positive_counts = coverage["positive_samples"].to_numpy(dtype="float64")
    negative_counts = coverage["negative_samples"].to_numpy(dtype="float64")
    ax_c.barh(y_positions, positive_counts, color=positive_color, height=0.52)
    ax_c.barh(y_positions, negative_counts, left=positive_counts, color=negative_color, height=0.52)
    for y_position, (_, row) in zip(y_positions, coverage.iterrows()):
        positive_count = int(row["positive_samples"])
        negative_count = int(row["negative_samples"])
        total = positive_count + negative_count
        ax_c.text(positive_count / 2, y_position, f"{positive_count:,}", ha="center", va="center", color="white")
        ax_c.text(positive_count + negative_count / 2, y_position, f"{negative_count:,}", ha="center", va="center", color="white")
    ax_c.set_yticks(y_positions, [train_label, test_label])
    ax_c.set_xlim(0, 14_400)
    ax_c.set_xticks([0, 5_000, 10_000])
    ax_c.set_xticklabels(["0", "5,000", "10,000"])
    ax_c.set_title("Modeling samples", pad=7)
    ax_c.set_xlabel("Number of samples")
    ax_c.grid(axis="x", color="#D9DDDF", linewidth=0.45, alpha=0.75)
    ax_c.set_axisbelow(True)
    ax_c.spines[["top", "right"]].set_visible(False)
    ax_c.spines["left"].set_visible(True)
    ax_c.tick_params(axis="y", length=3.0, direction="out")
    ax_c.set_ylim(-0.65, 1.65)
    ax_c.text(-.08, 1.02, "(b)" if paths.random_sampling else "(c)", transform=ax_c.transAxes, va="bottom", fontsize=7)

    fig.subplots_adjust(left=0.035, right=0.975, top=0.93, bottom=0.19)
    from matplotlib.text import Text

    # Apply the larger type only to Figure 4, including legend and tick text.
    for artist in fig.findobj(match=Text):
        artist.set_fontsize(8.0)
    if paths.random_sampling:
        fig.delaxes(ax_b)
        fig.set_size_inches(183 * MM, 93 * MM)
        ax_a.set_position([0.025, 0.24, 0.57, 0.69])
        ax_c.set_position([0.705, 0.35, 0.28, 0.46])
        return export_figure(fig, paths.figures / "Figure_04_spatial_partition_and_random_negative_sampling")
    return export_figure(fig, paths.figures / "Figure_04_spatial_partition_and_split_first_pu")


def plot_figure5(paths: SpatialV2ManuscriptPaths) -> list[Path]:
    """15-channel dual-view architecture without repeating protocol details."""

    import matplotlib.pyplot as plt

    configure_nature_style()
    fig, ax = plt.subplots(figsize=(183 * MM, 88 * MM))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    _box(ax, (0.02, 0.62), 0.15, 0.22, "Local input", "15 × 15 pixels\n14 numerical channels\n+ context mask", "#E7F0F4")
    _box(ax, (0.02, 0.18), 0.15, 0.22, "Global input", "31 × 31 pixels\n14 numerical channels\n+ context mask", "#E7F2ED")
    ax.text(0.095, 0.51, "Same center", ha="center", va="center", color="#6B7280")
    _box(ax, (0.25, 0.36), 0.20, 0.30, "Shared ResNet 18 encoder", "3 × 3 stride 1 stem\nNo max pooling\nGlobal average pooling\n512 dimensional embedding", "#E6F2EF")
    _box(ax, (0.52, 0.62), 0.13, 0.18, "Local branch", "Dropout 0.3\nLinear head\nLocal logit", "#F3EDF6")
    _box(ax, (0.52, 0.22), 0.13, 0.18, "Global branch", "Dropout 0.3\nLinear head\nGlobal correction", "#F3EDF6")
    _box(ax, (0.73, 0.36), 0.22, 0.28, "Fixed dual view fusion", "Local logit\n+ 0.2 × global correction\n\nSigmoid susceptibility", "#F8F0E8")
    for start, end in [
        ((0.17, 0.73), (0.25, 0.58)),
        ((0.17, 0.29), (0.25, 0.44)),
        ((0.45, 0.56), (0.52, 0.71)),
        ((0.45, 0.45), (0.52, 0.31)),
        ((0.65, 0.71), (0.73, 0.57)),
        ((0.65, 0.31), (0.73, 0.43)),
    ]:
        _arrow(ax, start, end)
    ax.text(
        0.35,
        0.20,
        "SSL initializes the shared encoder only",
        ha="center",
        va="center",
        color="#1F6F66",
        fontweight="bold",
    )
    _arrow(ax, (0.35, 0.24), (0.35, 0.36), color="#2A9D8F")
    ax.text(
        0.35,
        0.10,
        "Aspect is encoded as sine and cosine; the valid context mask remains binary and unnormalized.",
        ha="center",
        va="center",
        color="#4B5563",
    )
    paths.source_data.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {"component": "local_input", "shape": "15 x 15 x 15"},
            {"component": "global_input", "shape": "15 x 31 x 31"},
            {"component": "encoder", "configuration": "shared small stem ResNet 18"},
            {"component": "fusion", "configuration": "local logit + 0.2 x global correction"},
        ]
    ).to_csv(paths.source_data / "Figure_05_source_data.csv", index=False)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    return export_figure(fig, paths.figures / "Figure_05_dual_view_cnn_architecture")


def _mean_t_ci(frame: pd.DataFrame, value: str) -> pd.DataFrame:
    from scipy.stats import t

    grouped = frame.groupby("epoch")[value]
    result = grouped.agg(["mean", "std", "count"]).reset_index()
    result["half_ci"] = t.ppf(0.975, result["count"] - 1) * result["std"] / np.sqrt(result["count"])
    return result.loc[result["count"].eq(3)].copy()


def _ssl_log_table(paths: SpatialV2ManuscriptPaths, task: str) -> pd.DataFrame:
    root = paths.root / "outputs/kentucky_six_county_10m/spatial_v2/stage2_ssl_pretraining" / task
    frames = []
    for seed in (42, 43, 44):
        path = root / f"seed_{seed}" / "training_log.csv"
        if not path.exists():
            raise RuntimeError(f"Figure 7 blocked by missing SSL log: {path}")
        frame = pd.read_csv(path)
        frame["seed"] = seed
        frames.append(frame)
    common_epoch = min(int(frame["epoch"].max()) for frame in frames)
    return pd.concat(
        [frame.loc[frame["epoch"].astype(int).le(common_epoch)] for frame in frames],
        ignore_index=True,
    )


def plot_figure6(paths: SpatialV2ManuscriptPaths) -> list[Path]:
    # Module filenames retain their historical identifiers; output numbers follow the manuscript.
    from src.kentucky_spatial_v2_figure7 import plot_figure7_compact

    return plot_figure7_compact(paths)


def _plot_figure6_legacy_common_epoch(paths: SpatialV2ManuscriptPaths) -> list[Path]:
    """Four SSL learning curves with common-epoch three-seed intervals."""

    import matplotlib.pyplot as plt

    configure_nature_style()
    tasks = [
        (
            "masked_reconstruction",
            "Masked reconstruction",
            [("val_local_loss", "Local reconstruction loss"), ("val_global_loss", "Global reconstruction loss")],
            "Validation Masked Pixel MSE",
            "Reconstruction Loss by View",
        ),
        (
            "contrastive_learning",
            "Contrastive learning",
            [("val_pos_sim", "Positive similarity"), ("val_neg_sim", "Negative similarity")],
            "Cosine Similarity",
            "Positive and Negative Pair Similarity",
        ),
        (
            "vicreg",
            "VICReg",
            [("val_invariance_loss", "Invariance"), ("val_variance_loss", "Variance"), ("val_covariance_loss", "Covariance")],
            "Validation Loss Component",
            "VICReg Loss Components",
        ),
        (
            "simsiam",
            "SimSiam",
            [("val_predictor_target_similarity", "Predictor–target similarity"), ("val_embedding_spread", "Embedding spread")],
            None,
            "Representation Alignment and Spread",
        ),
    ]
    task_colors = {
        "masked_reconstruction": COLORS["masked_reconstruction"],
        "contrastive_learning": COLORS["contrastive_learning"],
        "vicreg": COLORS["vicreg"],
        "simsiam": COLORS["simsiam"],
    }
    fig, axes = plt.subplots(4, 2, figsize=(183 * MM, 178 * MM), constrained_layout=False)
    source_rows = []
    row_labels = "abcd"
    for row_index, (task, display, diagnostics, diagnostic_ylabel, diagnostic_title) in enumerate(tasks):
        frame = _ssl_log_table(paths, task)
        color = task_colors[task]
        ax_loss = axes[row_index, 0]
        for value, label, linestyle in (("train_loss", "Training", "-"), ("val_loss", "Validation", "--")):
            summary = _mean_t_ci(frame, value)
            ax_loss.fill_between(
                summary["epoch"], summary["mean"] - summary["half_ci"], summary["mean"] + summary["half_ci"],
                color=color, alpha=0.16, linewidth=0,
            )
            ax_loss.plot(summary["epoch"], summary["mean"], color=color, linestyle=linestyle, lw=1.2, label=label)
            for item in summary.itertuples(index=False):
                source_rows.append({"task": task, "panel": "loss", "metric": value, **item._asdict()})
        ax_loss.set_ylabel("Loss")
        ax_loss.set_title(display, loc="left", fontweight="bold")
        ax_loss.legend(frameon=False, loc="best")
        # Each task row is one manuscript panel. The right axis is the
        # task-specific diagnostic within that same panel, not a new panel.
        panel_label(ax_loss, row_labels[row_index], x=-0.12)
        ax_diag = axes[row_index, 1]
        ax_diag.set_title(diagnostic_title, loc="left")
        if task == "simsiam":
            similarity_color = color
            spread_color = "#55737D"
            similarity_value, similarity_label = diagnostics[0]
            spread_value, spread_label = diagnostics[1]
            for value in (similarity_value, spread_value):
                if value not in frame.columns:
                    raise RuntimeError(f"Figure 7 log lacks required metric {value} for {task}.")

            similarity_summary = _mean_t_ci(frame, similarity_value)
            similarity_lower = np.maximum(similarity_summary["mean"] - similarity_summary["half_ci"], 0.0)
            similarity_upper = np.minimum(similarity_summary["mean"] + similarity_summary["half_ci"], 1.0)
            ax_diag.fill_between(
                similarity_summary["epoch"], similarity_lower, similarity_upper,
                color=similarity_color, alpha=0.14, linewidth=0,
            )
            similarity_line = ax_diag.plot(
                similarity_summary["epoch"], similarity_summary["mean"],
                color=similarity_color, lw=1.15, label=similarity_label,
            )[0]
            ax_diag.set_ylabel("Predictor–Target Similarity", color=similarity_color)
            ax_diag.tick_params(axis="y", colors=similarity_color)
            ax_diag.spines["left"].set_color(similarity_color)
            ax_diag.set_ylim(0, 1)
            ax_diag.set_yticks([0, 0.5, 1.0])

            spread_axis = ax_diag.twinx()
            spread_summary = _mean_t_ci(frame, spread_value)
            theoretical_spread_max = 1.0 / np.sqrt(512.0)
            spread_lower = np.maximum(spread_summary["mean"] - spread_summary["half_ci"], 0.0)
            spread_upper = np.minimum(spread_summary["mean"] + spread_summary["half_ci"], theoretical_spread_max)
            spread_axis.fill_between(
                spread_summary["epoch"], spread_lower, spread_upper,
                color=spread_color, alpha=0.14, linewidth=0,
            )
            spread_line = spread_axis.plot(
                spread_summary["epoch"], spread_summary["mean"],
                color=spread_color, lw=1.15, label=spread_label,
            )[0]
            spread_axis.set_ylabel("Embedding Spread", color=spread_color)
            spread_axis.tick_params(axis="y", colors=spread_color)
            spread_axis.spines["right"].set_color(spread_color)
            spread_axis.spines["top"].set_visible(False)
            spread_axis.spines["left"].set_visible(False)
            spread_axis.set_ylim(0, theoretical_spread_max)
            spread_axis.set_yticks([0, theoretical_spread_max / 2, theoretical_spread_max])
            spread_axis.set_yticklabels(["0", f"{theoretical_spread_max / 2:.3f}", f"{theoretical_spread_max:.3f}"])
            ax_diag.legend(
                [similarity_line, spread_line],
                [similarity_label, spread_label],
                frameon=False,
                loc="center right",
            )
            for value, axis_name, summary in (
                (similarity_value, "left", similarity_summary),
                (spread_value, "right", spread_summary),
            ):
                for item in summary.itertuples(index=False):
                    source_rows.append(
                        {"task": task, "panel": "diagnostic", "axis": axis_name, "metric": value, **item._asdict()}
                    )
        else:
            metric_colors = [color, "#646B73", "#C38B42"]
            for metric_index, (value, label) in enumerate(diagnostics):
                if value not in frame.columns:
                    raise RuntimeError(f"Figure 7 log lacks required metric {value} for {task}.")
                summary = _mean_t_ci(frame, value)
                metric_color = metric_colors[metric_index]
                ax_diag.fill_between(
                    summary["epoch"], summary["mean"] - summary["half_ci"], summary["mean"] + summary["half_ci"],
                    color=metric_color, alpha=0.14, linewidth=0,
                )
                ax_diag.plot(summary["epoch"], summary["mean"], color=metric_color, lw=1.15, label=label)
                for item in summary.itertuples(index=False):
                    source_rows.append(
                        {"task": task, "panel": "diagnostic", "axis": "left", "metric": value, **item._asdict()}
                    )
            ax_diag.set_ylabel(diagnostic_ylabel)
            ax_diag.legend(frameon=False, loc="best")
        for axis in (ax_loss, ax_diag):
            axis.spines[["top", "right"]].set_visible(False)
            axis.grid(axis="y", color="#D9DDE1", linewidth=0.45, alpha=0.65)
            if row_index == 3:
                axis.set_xlabel("Epoch")
    paths.source_data.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(source_rows).to_csv(paths.source_data / "Figure_07_source_data.csv", index=False)
    fig.subplots_adjust(left=0.08, right=0.925, top=0.98, bottom=0.055, hspace=0.50, wspace=0.34)
    return export_figure(fig, paths.figures / "Figure_07_ssl_pretraining_results")


def plot_figure7(paths: SpatialV2ManuscriptPaths) -> list[Path]:
    """Pretraining trajectories and validation diagnostics."""

    from src.kentucky_spatial_v2_figure6 import plot_seed_trajectories

    return plot_seed_trajectories(paths)

    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    from matplotlib.patches import Circle, ConnectionPatch, FancyBboxPatch, Rectangle

    from src.kentucky_spatial_v2_data import load_spatial_v2_config
    from src.kentucky_spatial_v2_pretext_examples import prepare_pretext_example_data

    configure_nature_style()
    config = load_spatial_v2_config(
        paths.root
        / "Conditioning factor preparation"
        / "config"
        / "kentucky_modeling_spatial_v2.yaml"
    )
    arrays, metrics, array_source = prepare_pretext_example_data(config, seed=42)
    metrics.to_csv(paths.source_data / "Figure_06_metrics_source_data.csv", index=False)
    array_source.to_csv(paths.source_data / "Figure_06_patch_source_data.csv", index=False)
    value_min = min(float(np.nanmin(arrays["original_local"])), float(np.nanmin(arrays["original_global"])))
    value_max = max(float(np.nanmax(arrays["original_local"])), float(np.nanmax(arrays["original_global"])))
    error_max = max(float(np.nanpercentile(arrays["error_local"], 99)), float(np.nanpercentile(arrays["error_global"], 99)))

    def metric(task: str, name: str) -> float:
        selected = metrics.loc[metrics["task"].eq(task) & metrics["metric"].eq(name), "value"]
        if len(selected) != 1:
            raise RuntimeError(f"Figure 6 requires one {task}/{name} metric; found {len(selected)}.")
        return float(selected.iloc[0])

    def row_title(axis: Any, label: str, title: str) -> None:
        axis.axis("off")
        axis.text(
            0,
            0.5,
            f"({label})  {title}",
            fontsize=8,
            fontweight="bold",
            ha="left",
            va="center",
        )

    def clean_image_axis(axis: Any, title: str | None = None, ylabel: str | None = None) -> None:
        axis.set_xticks([])
        axis.set_yticks([])
        if title:
            axis.set_title(title, fontsize=6.5, pad=1.5)
        if ylabel:
            axis.set_ylabel(ylabel, fontsize=6.5, labelpad=2)
        for spine in axis.spines.values():
            spine.set_linewidth(0.45)
            spine.set_color("#6B7280")

    def mechanism_box(
        axis: Any,
        xy: tuple[float, float],
        width: float,
        height: float,
        text: str,
        *,
        facecolor: str,
        edgecolor: str = "#4B5563",
        fontweight: str = "normal",
    ) -> None:
        axis.add_patch(
            FancyBboxPatch(
                xy,
                width,
                height,
                boxstyle="round,pad=0.015,rounding_size=0.025",
                facecolor=facecolor,
                edgecolor=edgecolor,
                linewidth=0.65,
            )
        )
        axis.text(
            xy[0] + width / 2,
            xy[1] + height / 2,
            text,
            ha="center",
            va="center",
            fontsize=6.5,
            fontweight=fontweight,
        )

    def draw_dual_view_columns(
        spec: Any,
        columns: list[tuple[str, str, str]],
    ) -> list[Any]:
        grid = spec.subgridspec(2, len(columns), hspace=0.06, wspace=0.06)
        axes: list[Any] = []
        for column_index, (title, local_name, global_name) in enumerate(columns):
            for row_index, (view, name) in enumerate((("Local", local_name), ("Global", global_name))):
                axis = fig.add_subplot(grid[row_index, column_index])
                axis.imshow(
                    arrays[name],
                    cmap="terrain",
                    vmin=value_min,
                    vmax=value_max,
                    interpolation="nearest",
                )
                clean_image_axis(
                    axis,
                    title=title if row_index == 0 else None,
                    ylabel=view if column_index == 0 else None,
                )
                axes.append(axis)
        return axes

    fig = plt.figure(figsize=(183 * MM, 218 * MM))
    outer = fig.add_gridspec(
        5,
        1,
        height_ratios=[0.83, 1.28, 1.08, 1.0, 1.08],
        left=0.060,
        right=0.982,
        top=0.985,
        bottom=0.045,
        hspace=0.22,
    )

    # (a) The global patch is shown first so that the nested local support reads
    # as a true spatial enlargement rather than as two unrelated inputs.
    shared = outer[0].subgridspec(2, 1, height_ratios=[0.17, 0.83], hspace=0.08)
    title_axis = fig.add_subplot(shared[0, 0])
    row_title(title_axis, "a", "Shared dual view input")
    shared_content = shared[1, 0].subgridspec(1, 3, width_ratios=[0.47, 0.34, 0.19], wspace=0.28)
    global_axis = fig.add_subplot(shared_content[0, 0])
    local_axis = fig.add_subplot(shared_content[0, 1])
    global_axis.imshow(arrays["original_global"], cmap="terrain", vmin=value_min, vmax=value_max, interpolation="nearest")
    local_axis.imshow(arrays["original_local"], cmap="terrain", vmin=value_min, vmax=value_max, interpolation="nearest")
    clean_image_axis(global_axis, "Global view (31 × 31)")
    clean_image_axis(local_axis, "Local view (15 × 15)")
    local_offset = (31 - 15) // 2
    local_extent = Rectangle(
        (local_offset - 0.5, local_offset - 0.5),
        15,
        15,
        fill=False,
        edgecolor="#F2C14E",
        linewidth=1.15,
    )
    global_axis.add_patch(local_extent)
    for global_corner, local_corner in (
        ((local_offset + 14.5, local_offset - 0.5), (-0.5, -0.5)),
        ((local_offset + 14.5, local_offset + 14.5), (-0.5, 14.5)),
    ):
        fig.add_artist(
            ConnectionPatch(
                xyA=global_corner,
                coordsA=global_axis.transData,
                xyB=local_corner,
                coordsB=local_axis.transData,
                color="#9A7A16",
                linewidth=0.8,
                linestyle="--",
                clip_on=False,
            )
        )
    note_axis = fig.add_subplot(shared_content[0, 2])
    note_axis.axis("off")
    note_axis.text(0.02, 0.66, "Same center", fontweight="bold", fontsize=7)
    note_axis.text(0.02, 0.48, "Local context: 150 m", fontsize=6.5)
    note_axis.text(0.02, 0.34, "Global context: 310 m", fontsize=6.5)
    note_axis.text(0.02, 0.14, "Yellow box = local extent", color="#7A5E00", fontsize=6.5)
    color_axis = note_axis.inset_axes([0.02, 0.00, 0.92, 0.10])
    fig.colorbar(
        ScalarMappable(norm=Normalize(value_min, value_max), cmap="terrain"),
        cax=color_axis,
        orientation="horizontal",
        ticks=[value_min, 0.5 * (value_min + value_max), value_max],
    ).set_label("Elevation (m)")

    # (b) Preserve the accepted reconstruction example and quantitative RMSE.
    masked_row = outer[1].subgridspec(2, 1, height_ratios=[0.16, 0.84], hspace=0.08)
    masked_title = fig.add_subplot(masked_row[0, 0])
    row_title(masked_title, "b", "Masked reconstruction")
    masked_content = masked_row[1, 0].subgridspec(
        1,
        3,
        width_ratios=[0.73, 0.21, 0.025],
        wspace=0.24,
    )
    image_grid = masked_content[0, 0].subgridspec(2, 3, hspace=0.06, wspace=0.06)
    for view_index, view in enumerate(("local", "global")):
        panels = (
            (f"masked_{view}", "Masked input", "terrain", value_min, value_max),
            (f"reconstruction_{view}", "Reconstruction", "terrain", value_min, value_max),
            (f"error_{view}", "Absolute error", "magma", 0, error_max),
        )
        for column_index, (name, title, cmap, vmin, vmax) in enumerate(panels):
            axis = fig.add_subplot(image_grid[view_index, column_index])
            axis.imshow(arrays[name], cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
            clean_image_axis(
                axis,
                title=title if view_index == 0 else None,
                ylabel=view.capitalize() if column_index == 0 else None,
            )
    output_axis = fig.add_subplot(masked_content[0, 1])
    output_axis.bar(
        ["Local", "Global"],
        [metric("masked_reconstruction", "local_masked_RMSE"), metric("masked_reconstruction", "global_masked_RMSE")],
        color=[COLORS["masked_reconstruction"], "#91B8CF"],
        width=0.62,
    )
    output_axis.set_ylabel("Masked pixel RMSE (m)")
    output_axis.set_title("Reconstruction error", fontsize=6.5, pad=2)
    output_axis.spines[["top", "right"]].set_visible(False)
    error_color_axis = fig.add_subplot(masked_content[0, 2])
    error_colorbar = fig.colorbar(
        ScalarMappable(norm=Normalize(0, error_max), cmap="magma"),
        cax=error_color_axis,
        orientation="vertical",
        ticks=[0, 0.5 * error_max, error_max],
    )
    error_color_axis.set_title("Absolute\nerror (m)", fontsize=6.5, pad=3)

    # (c) SimCLR uses explicit negatives. Four real dual-view samples are shown,
    # and the embedding sketch encodes attraction and repulsion directly.
    simclr_row = outer[2].subgridspec(2, 1, height_ratios=[0.16, 0.84], hspace=0.08)
    simclr_title = fig.add_subplot(simclr_row[0, 0])
    row_title(simclr_title, "c", "SimCLR with explicit negatives")
    simclr_content = simclr_row[1, 0].subgridspec(1, 2, width_ratios=[0.65, 0.35], wspace=0.16)
    draw_dual_view_columns(
        simclr_content[0, 0],
        [
            ("Anchor", "augmented_local_1", "augmented_global_1"),
            ("Positive", "augmented_local_2", "augmented_global_2"),
            ("Negative sample 1", "negative_original_local_1", "negative_original_global_1"),
            ("Negative sample 2", "negative_original_local_2", "negative_original_global_2"),
        ],
    )
    simclr_axis = fig.add_subplot(simclr_content[0, 1])
    simclr_axis.set_xlim(0, 1)
    simclr_axis.set_ylim(0, 1)
    simclr_axis.axis("off")
    positions = {"Anchor": (0.25, 0.50), "Positive": (0.43, 0.50), "Negative 1": (0.82, 0.80), "Negative 2": (0.82, 0.20)}
    for label, (x, y) in positions.items():
        color = COLORS["contrastive_learning"] if "Negative" not in label else "#C86454"
        simclr_axis.add_patch(Circle((x, y), 0.055, facecolor=color, edgecolor="#30343B", linewidth=0.7))
        label_y = y - 0.10 if "Negative" not in label else y + (0.09 if y > 0.5 else -0.09)
        simclr_axis.text(x, label_y, label, ha="center", va="center", fontsize=6.5)
    simclr_axis.annotate(
        "",
        xy=positions["Anchor"],
        xytext=positions["Positive"],
        arrowprops={"arrowstyle": "-|>", "color": "#267A6F", "lw": 1.2},
        ha="center",
        va="bottom",
        fontsize=6.5,
        color="#267A6F",
    )
    simclr_axis.text(0.34, 0.68, "attract positive pair", color="#267A6F", ha="center", fontsize=6.5)
    for target in ("Negative 1", "Negative 2"):
        start = positions[target]
        simclr_axis.annotate(
            "",
            xy=start,
            xytext=positions["Anchor"],
            arrowprops={"arrowstyle": "-|>", "color": "#B3483A", "lw": 1.0, "linestyle": "--"},
        )
    simclr_axis.text(0.72, 0.49, "repel negative pairs", color="#B3483A", ha="center", fontsize=6.5)
    simclr_axis.text(
        0.02,
        0.02,
        "cosine similarity\n"
        f"positive = {metric('contrastive_learning', 'positive_cosine_similarity'):.2f}\n"
        f"negative mean = {metric('contrastive_learning', 'mean_negative_cosine_similarity'):.2f}",
        ha="left",
        va="bottom",
        fontsize=6.5,
    )

    # (d) VICReg is separated from pairwise contrast by its three concurrent
    # representation constraints.
    vicreg_row = outer[3].subgridspec(2, 1, height_ratios=[0.16, 0.84], hspace=0.08)
    vicreg_title = fig.add_subplot(vicreg_row[0, 0])
    row_title(vicreg_title, "d", "VICReg representation constraints")
    vicreg_content = vicreg_row[1, 0].subgridspec(1, 2, width_ratios=[0.43, 0.57], wspace=0.16)
    draw_dual_view_columns(
        vicreg_content[0, 0],
        [
            ("Augmented view 1", "augmented_local_1", "augmented_global_1"),
            ("Augmented view 2", "augmented_local_2", "augmented_global_2"),
        ],
    )
    vicreg_axis = fig.add_subplot(vicreg_content[0, 1])
    vicreg_axis.set_xlim(0, 1)
    vicreg_axis.set_ylim(0, 1)
    vicreg_axis.axis("off")
    mechanism_box(vicreg_axis, (0.05, 0.67), 0.14, 0.20, "z1", facecolor="#E8E2F2", fontweight="bold")
    mechanism_box(vicreg_axis, (0.81, 0.67), 0.14, 0.20, "z2", facecolor="#E8E2F2", fontweight="bold")
    vicreg_axis.annotate(
        "",
        xy=(0.80, 0.77),
        xytext=(0.20, 0.77),
        arrowprops={"arrowstyle": "<->", "color": "#3C7F76", "lw": 1.1},
    )
    vicreg_axis.text(
        0.50,
        0.91,
        "Invariance: match paired embeddings\n"
        f"weighted loss = {metric('vicreg', 'best_val_weighted_invariance'):.2f}",
        ha="center",
        va="center",
        fontsize=6.5,
        color="#2C655E",
    )
    mechanism_box(
        vicreg_axis,
        (0.08, 0.16),
        0.38,
        0.32,
        "Variance\nmaintain feature spread\n"
        f"weighted loss = {metric('vicreg', 'best_val_weighted_variance'):.2f}",
        facecolor="#F2E8D5",
    )
    mechanism_box(
        vicreg_axis,
        (0.54, 0.16),
        0.38,
        0.32,
        "Covariance\nreduce feature redundancy\n"
        f"loss = {metric('vicreg', 'best_val_weighted_covariance'):.2f}",
        facecolor="#E7E2F0",
    )
    vicreg_axis.text(0.50, 0.02, "No explicit negative samples", ha="center", color="#5A5F66", fontsize=6.5)

    # (e) SimSiam's predictor and stop-gradient target branches make the
    # optimization asymmetric even though both views share network weights.
    simsiam_row = outer[4].subgridspec(2, 1, height_ratios=[0.16, 0.84], hspace=0.08)
    simsiam_title = fig.add_subplot(simsiam_row[0, 0])
    row_title(simsiam_title, "e", "SimSiam asymmetric predictor and stop gradient")
    simsiam_content = simsiam_row[1, 0].subgridspec(1, 2, width_ratios=[0.38, 0.62], wspace=0.13)
    draw_dual_view_columns(
        simsiam_content[0, 0],
        [
            ("Augmented view 1", "augmented_local_1", "augmented_global_1"),
            ("Augmented view 2", "augmented_local_2", "augmented_global_2"),
        ],
    )
    simsiam_axis = fig.add_subplot(simsiam_content[0, 1])
    simsiam_axis.set_xlim(0, 1)
    simsiam_axis.set_ylim(0, 1)
    simsiam_axis.axis("off")
    for y, source, target in ((0.70, 1, 2), (0.28, 2, 1)):
        simsiam_axis.text(0.005, y, f"View {source}", ha="left", va="center", fontsize=6.5, fontweight="bold")
        mechanism_box(simsiam_axis, (0.10, y - 0.09), 0.15, 0.18, "Shared encoder\n+ projector", facecolor="#F3E4DC")
        mechanism_box(simsiam_axis, (0.31, y - 0.09), 0.10, 0.18, f"z{source}", facecolor="#F8F2EE", fontweight="bold")
        mechanism_box(simsiam_axis, (0.47, y - 0.09), 0.15, 0.18, "Predictor", facecolor="#F0D2C4")
        mechanism_box(simsiam_axis, (0.68, y - 0.09), 0.10, 0.18, f"p{source}", facecolor="#F8F2EE", fontweight="bold")
        mechanism_box(simsiam_axis, (0.85, y - 0.09), 0.13, 0.18, f"sg(z{target})", facecolor="#E5E7EB", fontweight="bold")
        _arrow(simsiam_axis, (0.25, y), (0.31, y), color="#6B7280")
        _arrow(simsiam_axis, (0.41, y), (0.47, y), color="#6B7280")
        _arrow(simsiam_axis, (0.62, y), (0.68, y), color="#6B7280")
        simsiam_axis.annotate(
            "match",
            xy=(0.85, y),
            xytext=(0.78, y),
            arrowprops={"arrowstyle": "-|>", "linestyle": "--", "color": COLORS["simsiam"], "lw": 1.0},
            color=COLORS["simsiam"],
            ha="center",
            va="bottom",
            fontsize=6.5,
        )
    simsiam_axis.text(0.915, 0.93, "stop gradient", ha="center", fontsize=6.5, color="#4B5563")
    simsiam_axis.text(
        0.30,
        0.94,
        f"predictor target similarity = {metric('simsiam', 'best_val_predictor_target_similarity'):.2f}",
        ha="center",
        va="center",
        fontsize=6.5,
    )
    simsiam_axis.text(
        0.50,
        0.07,
        "symmetric loss; asymmetric gradient flow",
        ha="center",
        va="bottom",
        fontsize=6.5,
        color="#5A5F66",
    )
    return export_figure(fig, paths.figures / "Figure_06_ssl_pretext_examples")


def core_figure_contracts(paths: SpatialV2ManuscriptPaths) -> pd.DataFrame:
    from src.kentucky_manuscript_numbering import publication_manifest

    approved = publication_manifest(paths.output)
    if approved is not None and 'contracts' in approved:
        frame = pd.DataFrame(approved['contracts'])
        frame.to_csv(paths.output / 'spatial_v2_core_figure_contracts.csv', index=False)
        manuscript_figure_catalog(paths)
        return frame

    rows = [
        {
            "figure": "Figure 1",
            "core_conclusion": "The six county study area contains a spatially clustered but region-wide mapped landslide inventory across heterogeneous elevation.",
            "statistics": "9,241 valid positive centers; descriptive map",
            "reviewer_risk": "Mapped inventory density reflects both landslide occurrence and source-specific survey effort.",
        },
        {
            "figure": "Figure 2",
            "core_conclusion": "Thirteen conditioning factors provide aligned topographic, hydrologic, vegetation and soil information across the study area.",
            "statistics": "Thirteen conditioning factors aligned to a common 10 m grid; display limits use the 2nd to 98th percentiles",
            "reviewer_risk": "Display resolution and aligned grid spacing must not be confused with the native information resolution of soil and Landsat products.",
        },
        {
            "figure": "Figure 3",
            "core_conclusion": "The locked spatial test is isolated from supervised model development while SSL uses label independent target region data.",
            "statistics": "Protocol schematic; no inferential statistic",
            "reviewer_risk": "Transductive SSL must not be confused with supervised access to test labels.",
        },
        {
            "figure": "Figure 4",
            "core_conclusion": "Spatially separated train and test sets use different PU scoring paths without test positive participation in PU fitting.",
            "statistics": "Three PU seeds; mean density and seed SD; exact sample counts",
            "reviewer_risk": "The fixed 2.5 km axis-aligned Pythagorean partition and offset selection must be documented; shared covariate context is permitted without shared labels or center cells.",
        },
        {
            "figure": "Figure 5",
            "core_conclusion": "Both views share one 15 channel encoder and differ only in spatial context before fixed logit fusion.",
            "statistics": "Architecture schematic; no inferential statistic",
            "reviewer_risk": "Conditioning factor count and numerical channel count must not be conflated.",
        },
        {
            "figure": "Figure 7",
            "core_conclusion": "The four pretext objectives show task-specific convergence and representation diagnostics across three seeds.",
            "statistics": "Complete individual seed trajectories with selected encoder epochs; no confidence intervals",
            "reviewer_risk": "Pretext diagnostics are task specific and must not be compared as a common performance scale.",
        },
        {
            "figure": "Figure 6",
            "core_conclusion": "The four objectives impose distinct learning signals on the same dual view sample through reconstruction, explicit contrast, variance-covariance regularization or asymmetric stop-gradient alignment.",
            "statistics": "Representative monitor sample; seed 42 canonical checkpoint",
            "reviewer_risk": "Negative samples are real monitor patches, but all examples remain illustrative and do not replace aggregate pretext QA.",
        },
        {
            "figure": "Figure 8",
            "core_conclusion": "Encoder and head learning rates jointly control spatial OOF discrimination, prediction stability and continuous overfitting diagnostics.",
            "statistics": "Three-seed OOF AUC 95% t CI; 2 km spatial-block stability CI; continuous diagnostic means and sample SD across 15 runs",
            "reviewer_risk": "Trigger thresholds are sensitivity diagnostics rather than objective eligibility boundaries.",
        },
        {
            "figure": "Figure 9",
            "core_conclusion": "Pareto analysis identifies nondominated discrimination-stability settings and individual dominated hypervolume selects the trade-off optimum.",
            "statistics": "135 valid settings; reference point (0.5, 0.5); all Pareto candidates shown",
            "reviewer_risk": "Selection uses inner spatial results only; the locked outer test must remain inaccessible.",
        },
        {
            "figure": "Figure 10",
            "core_conclusion": "Selected SSL and Scratch ensembles differ in whole-region susceptibility and sensitivity to training realizations.",
            "statistics": "Mean and population SD from 15 seed-fold models per ensemble",
            "reviewer_risk": "Prediction SD measures training-realization variability, not total predictive uncertainty.",
        },
        {
            "figure": "Figure 11",
            "core_conclusion": "VICReg-minus-Scratch prediction differences vary with multiscale topographic position.",
            "statistics": "All common-support 10 m cells; within-class proportions; no independent-pixel significance test",
            "reviewer_risk": "Lower susceptibility is not improved accuracy; prediction SD is not total uncertainty.",
        },
        {
            "figure": "Figure 12",
            "core_conclusion": "Integrated Gradients reveals systematic differences in factor reliance between selected SSL and Scratch ensembles.",
            "statistics": "5,000 common monitor locations; paired 2 km spatial-block bootstrap 95% CI",
            "reviewer_risk": "Attribution describes model reliance and is not a causal environmental effect.",
        },
        {
            "figure": "Figure 13",
            "core_conclusion": "Stable locked-test disagreements expose spatially organized differences in fused dual-view attribution.",
            "statistics": "One positive and one PU-derived negative case selected under fixed reproducibility criteria",
            "reviewer_risk": "Cases are representative examples selected after a prespecified filter and do not replace population summaries.",
        },
        {
            "figure": "Figure 14",
            "core_conclusion": "Same-location attribution patterns quantify mechanistic consistency across seed and spatial-fold training realizations.",
            "statistics": "5,000 common locations; 15 models; 105 checkpoint pairs; block CI and pairwise median-IQR summaries",
            "reviewer_risk": "Attribution stability and selectivity are interpretation diagnostics, not predictive performance metrics.",
        },
        {
            "figure": "Figure 15",
            "core_conclusion": "Spatial label-efficiency curves quantify how much labeled training data SSL requires to match the full-label Scratch baseline.",
            "statistics": "Locked outer-test ensemble metrics and paired 2 km spatial-block bootstrap 95% CI",
            "reviewer_risk": "Label requirement is interpolated only within observed budgets and is not extrapolated.",
        },
    ]
    archetypes = {
        1: "asymmetric mixed-modality figure",
        2: "image plate + quant",
        3: "schematic-led composite",
        4: "asymmetric mixed-modality figure",
        5: "schematic-led composite",
        6: "image plate + quant",
        7: "quantitative grid",
        8: "quantitative grid",
        9: "quantitative grid",
        10: "image plate + quant",
        11: "image plate + quant",
        12: "asymmetric mixed-modality figure",
        13: "image plate + quant",
        14: "quantitative grid",
        15: "quantitative grid",
    }
    panel_roles = {
        1: "(a) national location; (b) six-county context; (c) elevation and inventory density",
        2: "(a-m) spatial distributions of the thirteen conditioning factors",
        3: "End-to-end protocol, locked-test boundary and downstream analysis branches",
        4: "(a) spatial partition; (b) split-specific PU scoring; (c) balanced sample counts",
        5: "Dual-view inputs, shared encoder, heads and fixed logit fusion",
        6: "(a) shared input; (b-e) construction and model output for four SSL objectives",
        7: "(a-d) convergence and task-specific validation diagnostics for four SSL objectives",
        8: "(a-b) discrimination and stability; (c-e) continuous overfitting diagnostics",
        9: "(a) all configurations and Pareto front; (b) HV ranking",
        10: "(a-b) mean susceptibility; (c-d) prediction SD; (e-f) SSL-minus-Scratch differences",
        11: "(a) mTPI and mean susceptibility difference; (b) mTPI and prediction SD difference",
        12: "(a) overall factor reliance; (b) paired SSL-minus-Scratch attribution differences",
        13: "Observed-landslide locked-test disagreement attribution case",
        14: "(a) attribution stability; (b) training perturbations; (c) factor-specific consistency",
        15: "(a) AUC; (b) prediction stability; (c) SSL advantage; (d) label requirement and saving",
    }
    frame = pd.DataFrame(rows)
    frame = frame.iloc[frame["figure"].str.extract(r"(\d+)")[0].astype(int).argsort()].reset_index(drop=True)
    figure_numbers = frame["figure"].str.extract(r"(\d+)")[0].astype(int)
    frame["archetype"] = figure_numbers.map(archetypes)
    frame["panel_roles"] = figure_numbers.map(panel_roles)
    if paths.random_sampling:
        frame.loc[frame.figure.eq("Figure 4"), ["core_conclusion", "statistics", "panel_roles"]] = [
            "Fixed spatial partitions contain balanced landslide and randomly sampled background records.",
            "One fixed sampling draw, seed 42; exact sample counts",
            "(a) spatial partition, mapped landslides and sample-allocation inset; (b) local enlargement"]
        frame.loc[frame.figure.eq("Figure 13"), "statistics"] = "One observed landslide; all five selected model families; case confirmation pending"
        frame.loc[frame.figure.eq("Figure 9"), "reviewer_risk"] = "Model selection uses inner spatial results; the outer-test cohort was previously evaluated in the sampling comparison."
    if frame[["archetype", "panel_roles"]].isna().any().any():
        raise RuntimeError("Every manuscript figure requires an archetype and panel-role contract.")
    paths.output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(paths.output / "spatial_v2_core_figure_contracts.csv", index=False)
    manuscript_figure_catalog(paths)
    return frame


def manuscript_figure_catalog(paths: SpatialV2ManuscriptPaths) -> pd.DataFrame:
    """Write the current publication catalog, or the legacy catalog when unversioned."""

    from src.kentucky_manuscript_numbering import publication_manifest

    approved = publication_manifest(paths.output)
    if approved is not None:
        frame = pd.DataFrame(approved['catalog'])
        frame['figure_number'] = frame['figure_number'].astype(int)
        frame.to_csv(paths.output / 'spatial_v2_manuscript_figure_catalog.csv', index=False)
        return frame

    from src.kentucky_spatial_v2_figure6 import CAPTION as figure6_caption
    from src.kentucky_spatial_v2_figure7 import CAPTION as figure7_caption
    from src.kentucky_spatial_v2_stage3_figures import FIGURE8_CAPTION, FIGURE9_CAPTION
    from src.kentucky_mtpi_figures import CAPTION as mtpi_caption

    rows = [
        (1, "2.1", "Study area and landslide inventory", "Overview of the study area: (a) location of the study area within the U.S.; (b) regional context of the six Kentucky counties; and (c) elevation and spatial distribution of mapped landslides."),
        (2, "2.2", "Landslide conditioning factors", "Landslide conditioning factors for the study area: (a) elevation; (b) slope; (c) aspect; (d) profile curvature; (e) plan curvature; (f) topographic wetness index (TWI); (g) log-transformed stream power index (SPI); (h) annual mean normalized difference vegetation index (NDVI); (i) sand content; (j) clay content; (k) bulk density; (l) field capacity; and (m) saturated hydraulic conductivity (Ksat). Aspect is represented by sine and cosine channels during modeling."),
        (3, "3.1", "Modeling framework", "Overview of the spatial validation and modeling framework used in this study."),
        (4, "3.2", "Spatial partition and negative sampling", "Spatial partition and split-first positive-unlabeled sampling: (a) fixed 2.5 km axis-aligned Pythagorean outer partition and mapped landslides; (b) training out-of-bag and locked-test out-of-sample PU probability distributions; and (c) balanced training and locked-test sample counts."),
        (5, "3.3.1", "Dual view CNN architecture", "The architecture of the dual view convolutional neural network used in this study."),
        (6, "3.3.2", "Self-supervised pretext examples", figure7_caption),
        (7, "4.1", "Self-supervised pretraining", figure6_caption),
        (8, "4.2", "Learning rate response and training diagnostics", FIGURE8_CAPTION),
        (9, "4.2", "Pareto and hypervolume model selection", FIGURE9_CAPTION),
        (10, "4.3", "Whole region susceptibility and prediction stability", "Whole region landslide susceptibility and prediction stability: (a) selected SSL mean susceptibility; (b) selected Scratch mean susceptibility; (c) selected SSL prediction SD; (d) selected Scratch prediction SD; (e) mean susceptibility difference; and (f) prediction SD difference. Differences are SSL minus Scratch. Maps summarize 15 seed-fold models. AUC and stability annotations refer to the locked outer test. Histograms summarize the common valid resampled display grid. Prediction SD maps share an upper display limit at the larger of their 99.5th percentiles; difference maps use symmetric limits at the 99th percentile of absolute differences. Histogram values outside these limits enter the edge bins; summary statistics are computed before clipping."),
        (11, "4.3", "Multiscale topographic position and prediction differences", mtpi_caption),
        (12, "4.4", "Conditioning factor reliance", "Conditioning factor reliance estimated using Integrated Gradients: (a) sample level normalized absolute attribution distributions; and (b) paired local, global and total attribution differences between selected SSL and Scratch."),
        (13, "4.4", "Stable disagreement attribution", "Spatial attribution at a selected observed landslide. Rows show factor inputs, Masked reconstruction, SimCLR, VICReg, SimSiam and Scratch attribution, followed by selected SSL minus Scratch attribution, for the five highest-ranked factors."),
        (14, "4.4", "Attribution stability", "Attribution stability across training realizations: (a) same-location absolute composition stability, directional attribution consistency and attribution selectivity; (b) signed-direction agreement under seed and spatial-fold perturbations; and (c) factor-specific signed spatial consistency."),
        (15, "4.5", "Spatial label efficiency", "Spatial label efficiency of selected SSL and Scratch models: (a) locked outer-test ensemble ROC AUC; (b) prediction stability; (c) SSL minus Scratch differences; and (d) SSL label requirement and label saving relative to the full-label Scratch benchmark."),
    ]
    frame = pd.DataFrame(
        rows,
        columns=["figure_number", "manuscript_section", "short_title", "caption"],
    )
    if paths.random_sampling:
        if (paths.figures / "Figure_06.png").exists():
            frame.loc[frame.figure_number.eq(6), "short_title"] = "Self-supervised pretraining objectives"
            frame.loc[frame.figure_number.eq(6), "caption"] = (
                "Self-supervised pretraining objectives: (a) masked reconstruction; (b) SimCLR; "
                "(c) VICReg; and (d) SimSiam. x denotes the paired local and global input, and t1 and t2 "
                "denote independently sampled augmentations. MSE, mean squared error; NT-Xent, normalized "
                "temperature-scaled cross-entropy; VICReg, variance-invariance-covariance regularization; "
                "sg, stop-gradient. Panel (d) shows one direction of the symmetric SimSiam objective.")
        from src.kentucky_spatial_v2_figure4 import CAPTION as figure4_caption
        frame.loc[frame.figure_number.eq(4), "caption"] = figure4_caption
        frame.loc[frame.figure_number.eq(14), "caption"] = (
            "Attribution stability across training realizations: (a) absolute composition stability (ACS), "
            "directional attribution consistency (DAC) and attribution concentration (AC) for the fused 13-factor attributions; "
            "(b) DAC across changes in random seed and spatial fold; and (c) factor-specific signed spatial consistency "
            "for local, global and fused attributions.")
    attribution_captions = paths.output / "spatial_v2_stage5a_figure_captions.csv"
    if attribution_captions.exists():
        updates = pd.read_csv(attribution_captions).set_index("figure_number")["caption"]
        for number in (12, 13, 14):
            if number in updates.index:
                frame.loc[frame.figure_number.eq(number), "caption"] = updates.loc[number]
    label_efficiency_caption = paths.output / "spatial_v2_stage5b_figure_caption.csv"
    if label_efficiency_caption.exists():
        updates = pd.read_csv(label_efficiency_caption).set_index("figure_number")["caption"]
        if 15 in updates.index:
            frame.loc[frame.figure_number.eq(15), "caption"] = updates.loc[15]
    figure10_caption = paths.output / "figure_QA/Figure_10_caption.txt"
    if figure10_caption.exists():
        frame.loc[frame.figure_number.eq(10), "caption"] = figure10_caption.read_text(encoding="utf-8").strip()
    paths.output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(paths.output / "spatial_v2_manuscript_figure_catalog.csv", index=False)
    return frame


def build_core_figures(paths: SpatialV2ManuscriptPaths) -> list[Path]:
    paths.output.mkdir(parents=True, exist_ok=True)
    paths.figures.mkdir(parents=True, exist_ok=True)
    paths.source_data.mkdir(parents=True, exist_ok=True)
    core_figure_contracts(paths)
    outputs = []
    outputs.extend(plot_figure3(paths))
    outputs.extend(plot_figure4(paths))
    if not paths.random_sampling:
        outputs.extend(plot_figure5(paths))
    pd.DataFrame(
        [{"path": str(path.resolve()), "suffix": path.suffix.lower()} for path in outputs]
    ).to_csv(paths.output / "spatial_v2_core_figure_export_manifest.csv", index=False)
    return outputs


def build_ssl_figures(paths: SpatialV2ManuscriptPaths) -> list[Path]:
    paths.output.mkdir(parents=True, exist_ok=True)
    paths.figures.mkdir(parents=True, exist_ok=True)
    paths.source_data.mkdir(parents=True, exist_ok=True)
    outputs = []
    outputs.extend(plot_figure6(paths))
    outputs.extend(plot_figure7(paths))
    pd.DataFrame(
        [{"path": str(path.resolve()), "suffix": path.suffix.lower()} for path in outputs]
    ).to_csv(paths.output / "spatial_v2_ssl_figure_export_manifest.csv", index=False)
    return outputs
