"""Compact manuscript Figure 6 with task-specific SSL mechanisms."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

CAPTION = (
    "Fig. 6. Representative inputs and results for the four self-supervised tasks: "
    "(a) shared local and global elevation views; (b) masked inputs, reconstructions, "
    "absolute errors and masked-pixel root mean squared error (RMSE); "
    "(c) augmented views and cosine similarity for a positive pair and one negative pair; "
    "(d) VICReg weighted loss components; and (e) SimSiam predictor-target cosine "
    "similarity and mean normalized embedding standard deviation (SD). "
    "All results use the selected seed 42 encoders. Elevation illustrates spatial "
    "inputs; representation metrics use all model input channels. Error maps in (b) "
    "include all pixels, whereas RMSE includes masked pixels only. In (c), View 1 "
    "and View 2 form the positive pair; View 1 and the displayed augmented view "
    "from another location form the negative pair. Negative does not mean "
    "non-landslide. Panels (b-c) report example-level results, whereas (d-e) report "
    "validation-set diagnostics at the selected epoch. VICReg weights are 25, 25 "
    "and 1. The SimSiam embedding SD upper bound is 1/sqrt(512); nonzero SD alone "
    "does not rule out dimensional collapse. The shared example was selected for "
    "high elevation variability, not as a population summary."
)


def plot_figure7_compact(paths: Any) -> list[Path]:
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import ConnectionPatch, Patch, Rectangle

    from src.kentucky_spatial_v2_data import load_spatial_v2_config
    from src.kentucky_spatial_v2_manuscript import COLORS, MM, configure_nature_style, export_figure
    from src.kentucky_spatial_v2_pretext_examples import prepare_pretext_example_data

    configure_nature_style()
    text_size = 8.0
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": text_size,
            "axes.titlesize": text_size,
            "axes.labelsize": text_size,
            "xtick.labelsize": text_size,
            "ytick.labelsize": text_size,
            "legend.fontsize": text_size,
        }
    )
    config = load_spatial_v2_config(
        paths.root
        / "Conditioning factor preparation"
        / "config"
        / "kentucky_modeling_spatial_v2.yaml"
    )
    arrays, metrics, array_source = prepare_pretext_example_data(config, seed=42)
    paths.source_data.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(paths.source_data / "Figure_06_metrics_source_data.csv", index=False)
    array_source.to_csv(paths.source_data / "Figure_06_patch_source_data.csv", index=False)

    display_names = [
        "original_local",
        "original_global",
        "masked_local",
        "masked_global",
        "reconstruction_local",
        "reconstruction_global",
        "augmented_local_1",
        "augmented_global_1",
        "augmented_local_2",
        "augmented_global_2",
        "negative_local_1",
        "negative_global_1",
    ]
    displayed_values = np.concatenate([np.asarray(arrays[name]).ravel() for name in display_names])
    value_min, value_max = np.nanpercentile(displayed_values, [1, 99])
    elevation_cmap = LinearSegmentedColormap.from_list(
        "esri_brown_to_blue_green_diverging_bright",
        ["#1593A2", "#FFFECD", "#AF6A2E"],
        N=256,
    )
    reconstruction_mask_color = "#D3D6DA"
    augmentation_mask_color = "#D8CEE6"
    local_extent_color = "#D5A72E"
    reconstruction_elevation_cmap = elevation_cmap.copy()
    reconstruction_elevation_cmap.set_bad(reconstruction_mask_color)
    augmentation_elevation_cmap = elevation_cmap.copy()
    augmentation_elevation_cmap.set_bad(augmentation_mask_color)
    error_max = max(
        float(np.nanpercentile(arrays["error_local"], 99)),
        float(np.nanpercentile(arrays["error_global"], 99)),
    )

    def metric(task: str, name: str) -> float:
        values = metrics.loc[metrics["task"].eq(task) & metrics["metric"].eq(name), "value"]
        if len(values) != 1:
            raise RuntimeError(f"Figure 6 requires one {task}/{name} value; found {len(values)}.")
        return float(values.iloc[0])

    def title_axis(spec: Any, label: str, title: str) -> None:
        axis = fig.add_subplot(spec)
        axis.axis("off")
        axis.text(0, 0.5, f"({label})  {title}", fontsize=text_size, fontweight="normal", va="center")

    def clean_image(axis: Any, *, title: str | None = None, ylabel: str | None = None) -> None:
        axis.set_xticks([])
        axis.set_yticks([])
        if title:
            axis.set_title(title, fontsize=text_size, pad=1.2)
        if ylabel:
            axis.set_ylabel(ylabel, fontsize=text_size, labelpad=1.5)
        for spine in axis.spines.values():
            spine.set_color("#7B8188")
            spine.set_linewidth(0.45)

    def plot_dual_columns(spec: Any, columns: list[tuple[str, str, str]]) -> None:
        grid = spec.subgridspec(2, len(columns), hspace=0.06, wspace=0.07)
        for column, (title, local_name, global_name) in enumerate(columns):
            for row, (view, name) in enumerate((("Local", local_name), ("Global", global_name))):
                axis = fig.add_subplot(grid[row, column])
                image_values = arrays[name]
                image_cmap = elevation_cmap
                augmentation_mask_name = name.replace("augmented_", "augmentation_mask_")
                if name.startswith("negative_"):
                    augmentation_mask_name = name.replace("negative_", "negative_mask_")
                if augmentation_mask_name != name and augmentation_mask_name in arrays:
                    image_values = np.ma.array(
                        image_values,
                        mask=arrays[augmentation_mask_name] > 0.5,
                    )
                    image_cmap = augmentation_elevation_cmap
                axis.imshow(
                    image_values,
                    cmap=image_cmap,
                    vmin=value_min,
                    vmax=value_max,
                    interpolation="nearest",
                )
                clean_image(
                    axis,
                    title=title if row == 0 else None,
                    ylabel=view if column == 0 else None,
                )

    def annotate_positive_bars(axis: Any, values: list[float], *, decimals: int) -> None:
        maximum = max(values)
        axis.set_ylim(0, maximum * 1.14 if maximum > 0 else 1)
        offset = maximum * 0.025 if maximum > 0 else 0.02
        if len(axis.patches) != len(values):
            raise RuntimeError("Bar annotation count does not match the plotted values.")
        for patch, value in zip(axis.patches, values):
            axis.text(
                patch.get_x() + patch.get_width() / 2,
                value + offset,
                f"{value:.{decimals}f}",
                ha="center",
                va="bottom",
                fontsize=text_size,
            )

    fig = plt.figure(figsize=(183 * MM, 185 * MM))
    outer = fig.add_gridspec(
        4,
        2,
        width_ratios=[0.255, 0.745],
        height_ratios=[1, 1, 1, 1],
        left=0.055,
        right=0.985,
        top=0.975,
        bottom=0.0385,
        hspace=0.40,
        wspace=0.15,
    )

    # Shared input is deliberately compact; the global box documents the exact
    # spatial support of the local view without repeating the same patch by task.
    shared = outer[:, 0].subgridspec(4, 1, height_ratios=[0.07, 0.34, 0.27, 0.32], hspace=0.09)
    title_axis(shared[0, 0], "a", "Shared dual view input")
    global_axis = fig.add_subplot(shared[1, 0])
    local_axis = fig.add_subplot(shared[2, 0])
    local_axis.imshow(arrays["original_local"], cmap=elevation_cmap, vmin=value_min, vmax=value_max, interpolation="nearest")
    global_axis.imshow(arrays["original_global"], cmap=elevation_cmap, vmin=value_min, vmax=value_max, interpolation="nearest")
    clean_image(local_axis, title="Local view (15 × 15)")
    clean_image(global_axis, title="Global view (31 × 31)")
    offset = (31 - 15) // 2
    global_axis.add_patch(
        Rectangle(
            (offset - 0.5, offset - 0.5),
            15,
            15,
            fill=False,
            edgecolor=local_extent_color,
            linewidth=1.0,
        )
    )
    for global_corner, local_corner in (
        ((offset - 0.5, offset + 14.5), (-0.5, -0.5)),
        ((offset + 14.5, offset + 14.5), (14.5, -0.5)),
    ):
        fig.add_artist(
            ConnectionPatch(
                xyA=global_corner,
                coordsA=global_axis.transData,
                xyB=local_corner,
                coordsB=local_axis.transData,
                color="#9A7818",
                linewidth=0.75,
                linestyle="--",
                clip_on=False,
            )
        )
    # The global grid spans 310 m; place its scale inside the lower central margin.
    scale_width = 100.0 / (31 * 10.0)
    scale_left = (1.0 - scale_width) / 2 - 0.04
    scale_y = 0.06
    for segment, color in enumerate(("black", "white")):
        global_axis.add_patch(Rectangle(
            (scale_left + segment * scale_width / 2, scale_y),
            scale_width / 2, 0.025, transform=global_axis.transAxes,
            facecolor=color, edgecolor="black", linewidth=0.65, clip_on=False,
        ))
    for fraction, label in ((0, "0"), (0.5, "50"), (1, "100")):
        global_axis.text(scale_left + fraction * scale_width, scale_y + 0.045,
                         label, transform=global_axis.transAxes, ha="center",
                         va="bottom", fontsize=text_size, clip_on=False)
    global_axis.text(scale_left + scale_width + 0.065, scale_y + 0.045,
                     "m", transform=global_axis.transAxes, ha="left",
                     va="bottom", fontsize=text_size, clip_on=False)
    shared_note = fig.add_subplot(shared[3, 0])
    shared_note.axis("off")
    shared_cbar_axis = shared_note.inset_axes([0.08, 0.46, 0.84, 0.055])
    shared_cbar = fig.colorbar(
        ScalarMappable(norm=Normalize(value_min, value_max), cmap=elevation_cmap),
        cax=shared_cbar_axis,
        orientation="horizontal",
        ticks=[value_min, 0.5 * (value_min + value_max), value_max],
        format="%.0f",
    )
    shared_cbar_axis.set_title("Elevation (m)", pad=3)
    error_cbar_axis = shared_note.inset_axes([0.08, 0.13, 0.84, 0.055])
    error_cbar = fig.colorbar(
        ScalarMappable(norm=Normalize(0, error_max), cmap="magma"),
        cax=error_cbar_axis,
        orientation="horizontal",
        ticks=[0, 0.5 * error_max, error_max],
        format="%.1f",
    )
    error_cbar_axis.set_title("Absolute error (m)", pad=3)
    shared_note.legend(
        handles=[
            Patch(facecolor=reconstruction_mask_color, edgecolor="#8C9298", linewidth=0.45, label="Reconstruction mask"),
            Patch(facecolor=augmentation_mask_color, edgecolor="#8C8398", linewidth=0.45, label="Augmentation mask"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.08, 0.97),
        ncol=1,
        frameon=False,
        borderaxespad=0,
        handlelength=1.2,
        handletextpad=0.45,
        columnspacing=0.8,
    )

    # (b) Masked reconstruction: accepted image plate plus compact RMSE output.
    masked = outer[0, 1].subgridspec(2, 1, height_ratios=[0.15, 0.85], hspace=0.08)
    title_axis(masked[0, 0], "b", "Masked reconstruction")
    masked_content = masked[1, 0].subgridspec(1, 2, width_ratios=[0.72, 0.28], wspace=0.22)
    image_grid = masked_content[0, 0].subgridspec(2, 3, hspace=0.06, wspace=0.06)
    for row, view in enumerate(("local", "global")):
        for column, (name, title, cmap, vmin, vmax) in enumerate(
            (
                (f"masked_{view}", "Masked input", elevation_cmap, value_min, value_max),
                (f"reconstruction_{view}", "Reconstruction", elevation_cmap, value_min, value_max),
                (f"error_{view}", "Absolute error", "magma", 0, error_max),
            )
        ):
            axis = fig.add_subplot(image_grid[row, column])
            image_values = arrays[name]
            image_cmap = cmap
            if name.startswith("masked_"):
                image_values = np.ma.array(
                    image_values,
                    mask=arrays[f"mask_{view}"] > 0.5,
                )
                image_cmap = reconstruction_elevation_cmap
            axis.imshow(image_values, cmap=image_cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
            clean_image(axis, title=title if row == 0 else None, ylabel=view.capitalize() if column == 0 else None)
    rmse_axis = fig.add_subplot(masked_content[0, 1])
    rmse_values = [
        metric("masked_reconstruction", "local_masked_RMSE"),
        metric("masked_reconstruction", "global_masked_RMSE"),
    ]
    rmse_axis.bar(
        ["Local", "Global"],
        rmse_values,
        color=[COLORS["masked_reconstruction"], "#91B8CF"],
        width=0.62,
    )
    annotate_positive_bars(rmse_axis, rmse_values, decimals=1)
    rmse_axis.set_ylabel("Masked pixel RMSE (m)")
    rmse_axis.spines[["top", "right"]].set_visible(False)

    # (c) SimCLR differs through the real negative instance and similarity bars.
    simclr = outer[1, 1].subgridspec(2, 1, height_ratios=[0.15, 0.85], hspace=0.08)
    title_axis(simclr[0, 0], "c", "SimCLR")
    simclr_content = simclr[1, 0].subgridspec(1, 2, width_ratios=[0.72, 0.28], wspace=0.22)
    plot_dual_columns(
        simclr_content[0, 0],
        [
            ("View 1", "augmented_local_1", "augmented_global_1"),
            ("View 2", "augmented_local_2", "augmented_global_2"),
            ("Negative view", "negative_local_1", "negative_global_1"),
        ],
    )
    simclr_bar = fig.add_subplot(simclr_content[0, 1])
    simclr_values = [
        metric("contrastive_learning", "positive_cosine_similarity"),
        metric("contrastive_learning", "negative_1_cosine_similarity"),
    ]
    simclr_bar.bar(
        ["Positive\npair", "Negative\npair"],
        simclr_values,
        color=[COLORS["contrastive_learning"], "#C86454"],
        width=0.62,
    )
    annotate_positive_bars(simclr_bar, simclr_values, decimals=2)
    simclr_bar.axhline(0, color="#6B7280", linewidth=0.45)
    simclr_bar.set_title("Cosine similarity", fontsize=text_size, pad=2)
    simclr_bar.spines[["top", "right"]].set_visible(False)

    # (d) VICReg is identified by its three validation loss components.
    vicreg = outer[2, 1].subgridspec(2, 1, height_ratios=[0.15, 0.85], hspace=0.08)
    title_axis(vicreg[0, 0], "d", "VICReg")
    vicreg_content = vicreg[1, 0].subgridspec(1, 2, width_ratios=[0.62, 0.38], wspace=0.22)
    plot_dual_columns(
        vicreg_content[0, 0],
        [("View 1", "augmented_local_1", "augmented_global_1"), ("View 2", "augmented_local_2", "augmented_global_2")],
    )
    vicreg_bar = fig.add_subplot(vicreg_content[0, 1])
    vicreg_values = [
        metric("vicreg", "best_val_weighted_invariance"),
        metric("vicreg", "best_val_weighted_variance"),
        metric("vicreg", "best_val_weighted_covariance"),
    ]
    vicreg_bar.bar(
        ["Invariance", "Variance", "Covariance"],
        vicreg_values,
        color=["#5BA89D", "#D2A85D", COLORS["vicreg"]],
        width=0.62,
    )
    annotate_positive_bars(vicreg_bar, vicreg_values, decimals=2)
    vicreg_bar.set_title("Weighted loss component", fontsize=text_size, pad=2)
    vicreg_bar.tick_params(axis="x", labelrotation=25)
    vicreg_bar.spines[["top", "right"]].set_visible(False)

    # (e) SimSiam retains the accepted checkpoint diagnostics without a repeated schematic.
    simsiam = outer[3, 1].subgridspec(2, 1, height_ratios=[0.15, 0.85], hspace=0.08)
    title_axis(simsiam[0, 0], "e", "SimSiam")
    simsiam_content = simsiam[1, 0].subgridspec(1, 2, width_ratios=[0.62, 0.38], wspace=0.22)
    plot_dual_columns(
        simsiam_content[0, 0],
        [("View 1", "augmented_local_1", "augmented_global_1"), ("View 2", "augmented_local_2", "augmented_global_2")],
    )
    simsiam_diagnostics = simsiam_content[0, 1].subgridspec(1, 2, wspace=0.72)
    similarity_value = metric("simsiam", "best_val_predictor_target_similarity")
    spread_value = metric("simsiam", "best_val_embedding_spread")
    projection_dimension = 512
    theoretical_spread_max = 1.0 / np.sqrt(projection_dimension)

    similarity_axis = fig.add_subplot(simsiam_diagnostics[0, 0])
    similarity_axis.bar([0], [similarity_value], color=COLORS["simsiam"], width=0.56)
    similarity_axis.axhline(0, color="#6B7280", linewidth=0.45)
    similarity_axis.set_xlim(-0.55, 0.55)
    similarity_axis.set_ylim(0, 1)
    similarity_axis.set_xticks([])
    similarity_axis.set_yticks([0, 0.5, 1])
    similarity_axis.set_title("Predictor-target\nsimilarity", fontsize=text_size, pad=3)
    similarity_axis.text(
        0,
        similarity_value - 0.10 if similarity_value >= 0 else similarity_value + 0.10,
        f"{similarity_value:.2f}",
        ha="center",
        va="top" if similarity_value >= 0 else "bottom",
        fontsize=text_size,
        color="white",
        fontweight="normal",
    )
    similarity_axis.spines[["top", "right"]].set_visible(False)

    spread_axis = fig.add_subplot(simsiam_diagnostics[0, 1])
    spread_axis.bar([0], [spread_value], color="#8EB8AE", width=0.56)
    spread_axis.set_xlim(-0.55, 0.55)
    spread_axis.set_ylim(0, theoretical_spread_max)
    spread_axis.set_xticks([])
    spread_axis.set_yticks([0, theoretical_spread_max / 2, theoretical_spread_max])
    spread_axis.set_yticklabels(
        ["0", f"{theoretical_spread_max / 2:.3f}", f"{theoretical_spread_max:.3f}"]
    )
    spread_axis.set_title("Normalized\nembedding SD", fontsize=text_size, pad=3)
    spread_axis.text(
        0,
        spread_value - 0.06 * theoretical_spread_max,
        f"{spread_value:.3f}",
        ha="center",
        va="top",
        fontsize=text_size,
        color="white",
        fontweight="normal",
    )
    spread_axis.spines[["top", "right"]].set_visible(False)

    import json
    import pandas as pd
    from matplotlib.text import Text

    qa = paths.output / "figure_QA"
    qa.mkdir(parents=True, exist_ok=True)
    (qa / "Figure_06_caption.txt").write_text(CAPTION + "\n", encoding="utf-8")
    (qa / "Figure_06_contract.json").write_text(json.dumps({
        "core_conclusion": "Illustrate task inputs and outputs, not rank downstream performance.",
        "archetype": "image plate + quant",
        "seed": 42,
        "example_panels": ["b", "c"],
        "validation_diagnostic_panels": ["d", "e"],
        "negative_pair": "View 1 versus displayed augmented negative 1",
        "error_map_scope": "all pixels; RMSE restricted to masked pixels",
        "reviewer_risks": ["Selected high-relief example is not a population estimate",
                           "Weighted losses are not comparable performance scores",
                           "Nonzero embedding spread does not exclude dimensional collapse"],
        "exports": ["png", "pdf", "tiff"],
    }, indent=2), encoding="utf-8")
    displayed_metrics = [
        ("b", "local_masked_RMSE", rmse_values[0], "example"),
        ("b", "global_masked_RMSE", rmse_values[1], "example"),
        ("c", "positive_cosine_similarity", simclr_values[0], "example"),
        ("c", "negative_1_cosine_similarity", simclr_values[1], "example"),
        *[("d", key, value, "validation") for key, value in zip(
            ("weighted_invariance", "weighted_variance", "weighted_covariance"), vicreg_values)],
        ("e", "predictor_target_similarity", similarity_value, "validation"),
        ("e", "mean_normalized_embedding_SD", spread_value, "validation"),
    ]
    pd.DataFrame(displayed_metrics, columns=["panel", "metric", "value", "scope"]).to_csv(
        paths.source_data / "Figure_06_displayed_metrics.csv", index=False)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    rows = []
    for artist in fig.findobj(match=Text):
        if not artist.get_visible() or not artist.get_text().strip():
            continue
        box = artist.get_window_extent(renderer)
        rows.append({"text": artist.get_text(), "font_size": artist.get_fontsize(),
                     "inside_canvas": box.x0 >= 0 and box.y0 >= 0 and
                     box.x1 <= fig.bbox.width and box.y1 <= fig.bbox.height})
    pd.DataFrame(rows).to_csv(qa / "Figure_06_layout_QA.csv", index=False)
    return export_figure(fig, Path(paths.figures) / "Figure_06_ssl_pretext_examples", tight=False)


__all__ = ["plot_figure7_compact"]
