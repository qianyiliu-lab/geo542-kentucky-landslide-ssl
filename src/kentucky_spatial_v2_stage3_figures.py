"""Nature-style Stage 3 figures for the Kentucky spatial-v2 protocol."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.kentucky_spatial_v2_data import SpatialV2Config
from src.kentucky_spatial_v2_manuscript import (
    COLORS,
    MM,
    SpatialV2ManuscriptPaths,
    configure_nature_style,
    export_figure,
    panel_label,
)
from src.kentucky_spatial_v2_cache import SpatialV2MemmapPatchDataset


MODEL_ORDER = [
    "masked_reconstruction",
    "contrastive_learning",
    "vicreg",
    "simsiam",
    "scratch",
]
MODEL_LABELS = {
    "masked_reconstruction": "Masked reconstruction",
    "contrastive_learning": "SimCLR",
    "vicreg": "VICReg",
    "simsiam": "SimSiam",
    "scratch": "Supervised baseline",
}
HEAD_MARKERS = {1e-4: "o", 3e-4: "s", 1e-3: "^"}

FIGURE9_CAPTION = (
    "Fig. 9. Pareto-based model configuration selection: "
    "(a) mean spatial out-of-fold (OOF) AUC and prediction stability across "
    "135 configurations; and (b) individual dominated hypervolume (HV) ranking of the "
    "13 Pareto-optimal configurations. P1\u2013P13 denote configurations in descending HV order."
)


def _publication_lr(value: float) -> str:
    if value == 0:
        return "0"
    exponent = int(np.floor(np.log10(value)))
    coefficient = int(round(value / 10**exponent))
    prefix = "" if coefficient == 1 else rf"{coefficient}\times "
    return rf"${prefix}10^{{{exponent}}}$"

FIGURE8_CAPTION = (
    "Fig. 8. Encoder learning rate response during supervised training: "
    "(a) mean spatial out-of-fold (OOF) AUC; (b) prediction stability; "
    "and (c) mean training-validation AUC gap. Error bars show 95% Student-t "
    "confidence intervals across three seeds in (a) and spatial-block bootstrap "
    "confidence intervals in (b)."
)

FIGURE8_SUPPLEMENT_CAPTION = (
    "Supplementary training diagnostics for the configurations shown in Fig. 8: "
    "(a) validation minus training binary cross-entropy (BCE) at the selected epoch; "
    "and (b) maximum observed minus final-epoch validation AUC, bounded below by zero. "
    "Points show means across 15 training realizations; run-level values and sample "
    "standard deviations are retained in the source data."
)

FIGURE8_COLORS = {
    "masked_reconstruction": "#426B95", "contrastive_learning": "#238879",
    "vicreg": "#80649B", "simsiam": "#C08348", "scratch": "#686765",
}
FIGURE8_LINESTYLES = {
    "masked_reconstruction": (0, (5, 2)),
    "contrastive_learning": (0, (2.5, 1.5)),
    "vicreg": "-",
    "simsiam": (0, (4, 1.5, 1, 1.5)),
    "scratch": (0, (1, 1.5)),
}


def _root(config: SpatialV2Config) -> Path:
    return config.paths.outputs / "stage3_spatial_model_development"


def _setting_data(config: SpatialV2Config) -> pd.DataFrame:
    path = _root(config) / "comparison/stage3_spatial_v2_setting_summary.csv"
    frame = pd.read_csv(path)
    if len(frame) != 135 or not frame["qa_passed"].astype(bool).all():
        raise RuntimeError("Figure 8–9 require 135 QA-passing spatial-v2 settings.")
    return frame


def _profile_head_lr(settings: pd.DataFrame) -> pd.DataFrame:
    ordered = settings.sort_values(
        [
            "model_family", "encoder_lr", "single_model_hv",
            "mean_spatial_oof_auc", "prediction_stability", "head_lr",
        ],
        ascending=[True, True, False, False, False, True],
        kind="stable",
    )
    return ordered.groupby(["model_family", "encoder_lr"], as_index=False).first()


def _stability_ci(config: SpatialV2Config, profiled: pd.DataFrame) -> pd.DataFrame:
    root = _root(config)
    cache_path = root / "comparison/stage3_profiled_stability_spatial_block_CI.csv"
    monitor_dataset = SpatialV2MemmapPatchDataset(
        config.paths.outputs
        / "shared_patch_cache/stage3_stability_monitor_outer_train"
    )
    monitor_hash = str(monitor_dataset.manifest["index_hash"])
    monitor_rows = len(monitor_dataset)
    if cache_path.exists():
        cached = pd.read_csv(cache_path)
        keys = cached[["model_family", "encoder_lr", "head_lr"]].drop_duplicates()
        expected = profiled[["model_family", "encoder_lr", "head_lr"]].drop_duplicates()
        if (
            len(keys) == len(expected)
            and len(cached) == len(profiled)
            and "monitor_support_hash" in cached
            and set(cached["monitor_support_hash"].astype(str)) == {monitor_hash}
            and set(cached["monitor_support_rows"].astype(int)) == {monitor_rows}
            and "bootstrap_estimand" in cached
            and cached["bootstrap_estimand"].eq("sample_weighted_mean_sd").all()
            and keys.merge(expected, on=["model_family", "encoder_lr", "head_lr"]).shape[0] == len(expected)
        ):
            return cached
    manifest = pd.read_csv(root / "stage3_manifest.csv")
    monitor = monitor_dataset.metadata
    block = (
        np.floor(monitor["x"].astype(float) / 2_000).astype(int).astype(str)
        + "_"
        + np.floor(monitor["y"].astype(float) / 2_000).astype(int).astype(str)
    ).to_numpy()
    unique_blocks = np.unique(block)
    block_indices = {value: np.flatnonzero(block == value) for value in unique_blocks}
    rng = np.random.default_rng(42)
    sampled_blocks = rng.integers(0, len(unique_blocks), size=(1_000, len(unique_blocks)))
    rows = []
    for setting in profiled.itertuples(index=False):
        jobs = manifest.loc[
            manifest["model_family"].eq(setting.model_family)
            & np.isclose(manifest["encoder_lr"].astype(float), float(setting.encoder_lr), rtol=1e-9, atol=0)
            & np.isclose(manifest["head_lr"].astype(float), float(setting.head_lr), rtol=1e-9, atol=0)
        ]
        if len(jobs) != 15:
            raise RuntimeError("Profiled Stage 3 setting does not map to 15 jobs.")
        matrix = np.stack(
            [
                np.load(root / "jobs" / job_id / "monitor_predictions.npz")["probability"]
                for job_id in jobs["job_id"]
            ],
            axis=0,
        )
        sample_sd = matrix.std(axis=0, ddof=0)
        block_sum_sd = np.asarray(
            [sample_sd[block_indices[value]].sum(dtype="float64") for value in unique_blocks],
            dtype="float64",
        )
        block_counts = np.asarray([len(block_indices[value]) for value in unique_blocks])
        bootstrap = 1.0 - (block_sum_sd[sampled_blocks].sum(axis=1)
                           / block_counts[sampled_blocks].sum(axis=1))
        rows.append(
            {
                "model_family": setting.model_family,
                "encoder_lr": setting.encoder_lr,
                "head_lr": setting.head_lr,
                "prediction_stability": float(1.0 - sample_sd.mean()),
                "stability_ci_lower": float(np.quantile(bootstrap, 0.025)),
                "stability_ci_upper": float(np.quantile(bootstrap, 0.975)),
                "n_spatial_blocks": len(unique_blocks),
                "n_bootstrap": 1_000,
                "bootstrap_estimand": "sample_weighted_mean_sd",
                "monitor_support_scope": "outer_train_center_partition_no_exclusion",
                "monitor_support_rows": monitor_rows,
                "monitor_support_hash": monitor_hash,
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(cache_path, index=False)
    return result


def _lr_labels(values: list[float]) -> list[str]:
    labels = []
    for value in values:
        if value == 0:
            labels.append("Frozen")
            continue
        exponent = int(np.floor(np.log10(value)))
        coefficient = int(round(value / 10**exponent))
        # Use the original template's full-size caret labels, not tiny math superscripts.
        labels.append(f"10^{exponent}" if coefficient == 1
                      else f"{coefficient} \u00d7 10^{exponent}")
    return labels


def _template_legends(fig, *, pareto: bool = False) -> None:
    """Keep the original separate family and symbol legend blocks."""
    handles = _legend_handles(include_pareto=pareto)
    fig.legend(handles=handles[:5], loc="lower center", bbox_to_anchor=(0.34, 0.005),
               ncol=3, title="Model family", frameon=False, columnspacing=0.85,
               handletextpad=0.4, handlelength=1.3)
    fig.legend(handles=handles[5:], loc="lower center", bbox_to_anchor=(0.80, 0.005),
               ncol=2, title="Head learning rate and selection", frameon=False,
               columnspacing=0.8, handletextpad=0.4, handlelength=1.1)


def _template_title(axis, letter: str, title: str) -> None:
    axis.set_title(f"({letter})  {title}", loc="left", fontweight="bold", pad=5)


def _legend_handles(*, include_pareto: bool = False):
    from matplotlib.lines import Line2D

    family = [
        Line2D([0], [0], color=COLORS[name], lw=1.5, marker="o", ms=3.6, label=MODEL_LABELS[name])
        for name in MODEL_ORDER
    ]
    head = [
        Line2D([0], [0], color="#555555", lw=0, marker=marker, ms=4, label=f"Head LR {lr:.0e}")
        for lr, marker in HEAD_MARKERS.items()
    ]
    selected = Line2D(
        [0], [0], marker="*", color="none", markerfacecolor="#E5B73B",
        markeredgecolor="black", markeredgewidth=0.6, ms=7, label="Selected configuration",
    )
    handles = family + head + [selected]
    if include_pareto:
        handles.append(Line2D([0], [0], color="black", lw=0.7, marker="o", ms=4,
                              markerfacecolor="none", label="Pareto candidate"))
    return handles


def _figure8_data(config: SpatialV2Config):
    from scipy.stats import t

    settings = _setting_data(config)
    profiled = _profile_head_lr(settings)
    fold_metrics = pd.read_csv(_root(config) / "comparison/stage3_spatial_v2_fold_metrics.csv")
    keys = ["model_family", "encoder_lr", "head_lr"]
    selected_runs = fold_metrics.merge(profiled[keys], on=keys, validate="many_to_one")
    diagnostics = {
        "mean_selected_auc_gap": "selected_train_minus_validation_auc_gap",
        "mean_selected_bce_gap": "selected_validation_minus_train_bce_gap",
        "mean_post_best_auc_decline": "post_best_validation_auc_decline",
    }
    grouped = selected_runs.groupby(keys)
    if not grouped.size().eq(15).all() or len(selected_runs) != 45 * 15:
        raise RuntimeError("Figure 8 requires 15 runs for each of 45 profiled settings.")
    for mean_key, raw_key in diagnostics.items():
        stats = grouped[raw_key].agg(["mean", "std"]).reset_index().rename(
            columns={"mean": "checked_mean", "std": mean_key + "_sd"})
        profiled = profiled.merge(stats, on=keys, validate="one_to_one")
        if not np.allclose(profiled[mean_key], profiled["checked_mean"], atol=1e-10):
            raise RuntimeError(f"Summary and run-level values disagree: {mean_key}")
        profiled = profiled.drop(columns="checked_mean")
    stability_ci = _stability_ci(config, profiled)
    profiled = profiled.drop(columns=["prediction_stability"]).merge(
        stability_ci,
        on=["model_family", "encoder_lr", "head_lr"],
        validate="one_to_one",
    )
    profiled["auc_ci_half"] = (
        t.ppf(0.975, 2) * profiled["sd_seed_spatial_oof_auc"] / np.sqrt(3)
    )
    winners = pd.read_csv(_root(config) / "comparison/stage3_spatial_v2_family_winners.csv")
    selected = winners.loc[winners["selected_overall_ssl"].astype(bool)].iloc[0]
    return profiled, selected_runs, selected


def _figure8_curve(axis, profiled, selected, metric: str, *, uncertainty=False,
                   offset=False, selected_marker=False):
    lrs = sorted(profiled["encoder_lr"].unique())
    x_lookup = {value: index for index, value in enumerate(lrs)}
    for family in MODEL_ORDER:
        group = profiled.loc[profiled["model_family"].eq(family)].sort_values("encoder_lr")
        x = np.asarray([x_lookup[value] for value in group["encoder_lr"]], dtype=float)
        if offset:
            x += (MODEL_ORDER.index(family) - 2) * 0.075
        values = group[metric].to_numpy(dtype=float)
        axis.plot(x, values, color=FIGURE8_COLORS[family], lw=1.15, alpha=.95,
                  linestyle=FIGURE8_LINESTYLES[family], zorder=2, gid=f"response_{family}")
        for point_x, (_, row) in zip(x, group.iterrows()):
            yerr = None
            if uncertainty and metric == "mean_spatial_oof_auc":
                yerr = float(row["auc_ci_half"])
            elif uncertainty and metric == "prediction_stability":
                yerr = np.asarray([[row[metric] - row["stability_ci_lower"]],
                                   [row["stability_ci_upper"] - row[metric]]])
            if yerr is not None:
                axis.errorbar(point_x, row[metric], yerr=yerr, color=FIGURE8_COLORS[family],
                              lw=.50 if offset else .55, alpha=.6 if offset else 1,
                              capsize=.8 if offset else 1.5, capthick=.5, zorder=1)
            axis.scatter(point_x, row[metric], marker=HEAD_MARKERS[float(row["head_lr"])],
                         s=25, facecolor=FIGURE8_COLORS[family], edgecolor="white",
                         linewidth=.35, zorder=3, gid=f"head_marker_{family}")
            if (selected_marker and family == selected["model_family"]
                    and np.isclose(row.encoder_lr, selected.encoder_lr, rtol=1e-9, atol=0)
                    and np.isclose(row.head_lr, selected.head_lr, rtol=1e-9, atol=0)):
                axis.scatter(point_x, row[metric], marker="*", s=95, facecolor="#E5B73B",
                             edgecolor="black", linewidth=.65, zorder=5, gid="selected_ssl")
    axis.set_xticks(range(len(lrs)), [_publication_lr(value) for value in lrs],
                    rotation=40, ha="right", rotation_mode="anchor")
    axis.set_xlim(-.5, 8.5)
    axis.grid(axis="y", color="#D7DBDE", lw=.45, alpha=.65)
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_xlabel("Encoder learning rate", labelpad=3)


def _figure8_legends(fig, *, selected=True):
    from matplotlib.lines import Line2D

    height = fig.get_figheight() / MM
    fig.legend(handles=[Line2D([0], [0], color=FIGURE8_COLORS[name], lw=1.5,
                              linestyle=FIGURE8_LINESTYLES[name],
                              label=MODEL_LABELS[name]) for name in MODEL_ORDER],
               loc="lower center", bbox_to_anchor=(.5, 10.5 / height), ncol=5,
               frameon=False, columnspacing=1.05, handlelength=1.8, handletextpad=.45,
               borderaxespad=0, borderpad=0)
    symbol_handles = [Line2D([0], [0], color="#555555", lw=0, marker=marker, ms=4,
                             label=f"Head LR {_publication_lr(lr)}")
                      for lr, marker in HEAD_MARKERS.items()]
    if selected:
        symbol_handles.append(Line2D([0], [0], marker="*", color="none",
                                     markerfacecolor="#E5B73B", markeredgecolor="black",
                                     ms=8, label="Selected SSL configuration"))
    fig.legend(handles=symbol_handles, loc="lower center", bbox_to_anchor=(.5, 2.3 / height),
               ncol=len(symbol_handles), frameon=False, handlelength=1.0, columnspacing=1.2,
               handletextpad=.4, borderaxespad=0, borderpad=0)


def plot_figure8(config: SpatialV2Config, paths: SpatialV2ManuscriptPaths,
                 *, include_supplementary: bool = False) -> list[Path]:
    import json
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.ticker import FormatStrFormatter

    configure_nature_style()
    plt.rcParams.update({key: 11 for key in (
        "font.size", "axes.titlesize", "axes.labelsize", "xtick.labelsize",
        "ytick.labelsize", "legend.fontsize", "legend.title_fontsize")})
    profiled, selected_runs, selected = _figure8_data(config)
    lrs = sorted(profiled.encoder_lr.unique())
    matrix = profiled.pivot(index="model_family", columns="encoder_lr",
                            values="mean_selected_auc_gap").reindex(index=MODEL_ORDER, columns=lrs)
    values = matrix.to_numpy(dtype=float)
    if values.shape != (5, 9) or not np.isfinite(values).all() or (values < 0).any():
        raise RuntimeError("The shared zero-based heatmap requires 45 finite nonnegative AUC gaps.")
    paths.source_data.mkdir(parents=True, exist_ok=True)
    profiled.to_csv(paths.source_data / "Figure_08_source_data.csv", index=False)
    selected_runs.to_csv(paths.source_data / "Figure_08_diagnostic_runs.csv", index=False)
    matrix.to_csv(paths.source_data / "Figure_08_auc_gap_matrix.csv")
    qa = paths.output / "figure_QA"
    qa.mkdir(parents=True, exist_ok=True)
    (qa / "Figure_08_caption.txt").write_text(FIGURE8_CAPTION + "\n", encoding="utf-8")
    if include_supplementary:
        (qa / "Figure_S_training_diagnostics_caption.txt").write_text(
            FIGURE8_SUPPLEMENT_CAPTION + "\n", encoding="utf-8")
    # Evidence contract is saved before rendering; no result or selection is changed.
    (qa / "Figure_08_contract.json").write_text(json.dumps({
        "conclusion": "Learning-rate adaptation balances discrimination and stability; "
                      "Scratch has larger training-validation AUC gaps.",
        "archetype": "quantitative grid", "adaptation": "structural adaptation of original response curves",
        "model_colors": FIGURE8_COLORS, "font": "Arial 11 pt", "master_size_mm": [210, 145],
        "color_accessibility": "family-specific line patterns duplicate the family-color encoding; "
                               "marker shapes still encode head LR",
        "panels": {"a": "mean spatial OOF AUC", "b": "prediction stability",
                   "c": "5 x 9 training-minus-validation AUC gap matrix"},
        "profiled_settings": len(profiled), "diagnostic_runs": len(selected_runs),
        "head_profiling": "maximum single-model HV at each family and encoder LR",
        "monitor_locations": int(profiled.monitor_support_rows.iloc[0]),
        "uncertainty_a": "95% Student-t CI across 3 seed-specific spatial OOF AUCs, df=2",
        "uncertainty_b": "95% spatial-block percentile bootstrap CI, 1000 replicates, "
                         "2 km blocks, sample-weighted mean population prediction SD",
        "heatmap_statistic": "mean selected-epoch training AUC minus validation AUC across 15 runs",
        "heatmap_scale": "one linear scale from zero; no per-row normalization, no interpolation",
        "diagnostic_spread": "sample SD and all 15 run values retained in source CSV; "
                             "heatmap displays means only",
        "supplementary": ("Historical BCE gap and post-best decline diagnostics, explicitly requested export"
                          if include_supplementary else "Not included in the manuscript or appendix"),
        "diagnostic_checks": "run means match setting summaries within 1e-10",
        "source_data": ["Figure_08_source_data.csv", "Figure_08_diagnostic_runs.csv",
                        "Figure_08_auc_gap_matrix.csv"],
        "reviewer_risks": ["Internal model-development metrics, not outer-test results",
                           "Head LR varies along curves; x positions are ordered categories",
                           "Small AUC gap can also reflect underfitting; interpret with panels a-b",
                           "Frozen Scratch is diagnostic only and excluded from selection"],
        "exclusions": "none relative to the original Figure 8",
        "export": ["PNG 300 dpi", "PDF TrueType", "TIFF 600 dpi LZW"],
    }, indent=2), encoding="utf-8")

    fig = plt.figure(figsize=(210 * MM, 145 * MM))
    ax_a = fig.add_axes([17/210, 91/145, 84.5/210, 45/145], label="auc")
    ax_b = fig.add_axes([119.5/210, 91/145, 84.5/210, 45/145], label="stability")
    ax_c = fig.add_axes([46/210, 31/145, 137/210, 31/145], label="gap_heatmap")
    cax = fig.add_axes([187/210, 31/145, 3/210, 31/145], label="gap_colorbar")
    _figure8_curve(ax_a, profiled, selected, "mean_spatial_oof_auc",
                   uncertainty=True, offset=True, selected_marker=True)
    _figure8_curve(ax_b, profiled, selected, "prediction_stability",
                   uncertainty=True, selected_marker=True)
    for axis in (ax_a, ax_b):
        for tick in axis.get_xticklabels():
            tick.set_rotation(38)
    ax_a.set_ylabel("AUC")
    ax_b.set_ylabel("1 - mean prediction SD")
    ax_a.set_title("(a)  Mean spatial OOF AUC", loc="left", fontweight="bold", pad=6)
    ax_b.set_title("(b)  Prediction stability", loc="left", fontweight="bold", pad=6)
    ax_a.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax_b.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    # A common, untransformed color scale preserves between-family gap differences.
    vmax = float(np.ceil(values.max() / .02) * .02)
    norm = Normalize(vmin=0, vmax=vmax)
    mesh = ax_c.pcolormesh(np.arange(10) - .5, np.arange(6) - .5, values,
                          cmap="YlOrRd", norm=norm, edgecolors="white", linewidth=.6,
                          shading="flat", rasterized=False, gid="auc_gap_matrix")
    ax_c.set_ylim(4.5, -.5)
    ax_c.set_xlim(-.5, 8.5)
    ax_c.set_xticks(np.arange(9), [_publication_lr(lr) for lr in lrs])
    ax_c.set_yticks(np.arange(5), [MODEL_LABELS[family] for family in MODEL_ORDER])
    ax_c.tick_params(axis="both", length=0, pad=5)
    ax_c.spines[:].set_visible(False)
    ax_c.set_xlabel("Encoder learning rate", labelpad=5)
    # Align the lower panel heading with the upper panel, including its row-label gutter.
    ax_c.set_title("(c)  Train-validation AUC gap", loc="left", fontweight="bold", pad=6,
                   x=(17 - 46) / 137)
    for (row, col), value in np.ndenumerate(values):
        rgba = mesh.cmap(norm(value))
        rgb = np.asarray(rgba[:3])
        linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
        luminance = float(linear @ [.2126, .7152, .0722])
        text_color = "white" if luminance < .179 else "#202020"
        ax_c.text(col, row, f"{value:.3f}", ha="center", va="center", color=text_color)
    colorbar = fig.colorbar(mesh, cax=cax, ticks=np.unique(np.r_[np.arange(0, vmax, .04), vmax]))
    colorbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    colorbar.set_label("AUC difference", labelpad=4)
    colorbar.outline.set_linewidth(.5)
    _figure8_legends(fig)
    outputs = export_figure(fig, paths.figures / "Figure_08_learning_rate_response_and_overfitting",
                            tight=False)
    plt.close(fig)
    if not include_supplementary:
        return outputs

    supplementary = plt.figure(figsize=(210 * MM, 101 * MM))
    for index, (metric, ylabel, title) in enumerate([
        ("mean_selected_bce_gap", "BCE difference", "Validation-train BCE gap"),
        ("mean_post_best_auc_decline", "AUC decrease", "Post-best validation AUC decline"),
    ]):
        axis = supplementary.add_axes([(17 + 104 * index)/210, 40/101, 83/210, 51/101],
                                       label=f"diagnostic_{index}")
        _figure8_curve(axis, profiled, selected, metric)
        axis.set_title(f"({'ab'[index]})  {title}", loc="left", fontweight="normal", pad=6)
        axis.set_ylabel(ylabel)
        axis.axhline(0, color="#7A7A7A", lw=.6, linestyle="--", zorder=0)
        axis.ticklabel_format(axis="y", style="plain", useOffset=False)
    _figure8_legends(supplementary, selected=False)
    outputs += export_figure(supplementary, paths.figures.parent / "supplementary"
                             / "Figure_S_training_diagnostics", tight=False)
    plt.close(supplementary)
    return outputs


PARETO_CAPTION = ("Fig. 11. Mean spatial OOF AUC and prediction stability across 135 model configurations. "
                  "P1, P2 and P13 denote the first, second and last configurations in the HV ranking "
                  "of the 13 Pareto-optimal configurations.")


def _legacy_hv_ranking(ax_b, pareto, colors, selected_mask, selected, selected_rank):
    from matplotlib.ticker import FormatStrFormatter

    stem_colors = [colors[value] for value in pareto["model_family"]]
    stems = ax_b.hlines(np.arange(len(pareto)), 0, pareto["single_model_hv"],
                       colors=stem_colors, linewidth=1.1, alpha=0.6, zorder=2)
    stems.set_gid("hv_stems")
    for head_lr, group in pareto.loc[~selected_mask].groupby("head_lr"):
        endpoints = ax_b.scatter(group["single_model_hv"], group["rank"] - 1,
                                 s=36, marker=HEAD_MARKERS[float(head_lr)],
                                 c=[colors[family] for family in group["model_family"]],
                                 edgecolor="white", linewidth=0.45, zorder=3)
        endpoints.set_gid(f"hv_endpoints_{head_lr}")
    ax_b.set_ylim(len(pareto) - 0.5, -0.5)
    ax_b.set_yticks(np.arange(len(pareto)), [f"P{r.rank}" for r in pareto.itertuples(index=False)])
    ax_b.set_xlabel("Individual dominated hypervolume")
    ax_b.set_xlim(0, float(pareto["single_model_hv"].max()) * 1.28)
    ax_b.set_xticks([0, 0.05, 0.10, 0.15, 0.20])
    ax_b.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax_b.tick_params(axis="y", length=0)
    for index, value in enumerate(pareto["single_model_hv"]):
        ax_b.annotate(f"{value:.4f}", (value, index),
                      xytext=(7, 0), textcoords="offset points", va="center")
    ax_b.spines[["top", "right"]].set_visible(False)
    ax_b.grid(axis="x", color="#D9D9D9", lw=0.4, alpha=0.6)
    ax_b.set_axisbelow(True)
    selected_endpoint = ax_b.scatter(selected["single_model_hv"], selected_rank - 1,
                                     marker="*", s=65, facecolor="#E5B73B", edgecolor="black",
                                     linewidth=0.6, zorder=5)
    selected_endpoint.set_gid("hv_selected")


def plot_figure9(config: SpatialV2Config, paths: SpatialV2ManuscriptPaths, *, single_panel=None) -> list[Path]:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FormatStrFormatter

    configure_nature_style()
    plt.rcParams.update({key: 11 for key in ("font.size", "axes.titlesize", "axes.labelsize",
                         "xtick.labelsize", "ytick.labelsize", "legend.fontsize")})
    colors = dict(zip(MODEL_ORDER, ["#426B95", "#238879", "#80649B", "#C08348", "#686765"]))
    labels = {**MODEL_LABELS, "contrastive_learning": "SimCLR"}
    settings = _setting_data(config)
    pareto = settings.loc[settings["pareto_global"].astype(bool)].copy()
    pareto = pareto.sort_values("single_model_hv", ascending=False).reset_index(drop=True)
    pareto["rank"] = np.arange(1, len(pareto) + 1)
    winners = pd.read_csv(_root(config) / "comparison/stage3_spatial_v2_family_winners.csv")
    selected = winners.loc[winners["selected_overall_ssl"].astype(bool)].iloc[0]

    metrics = ["mean_spatial_oof_auc", "prediction_stability", "single_model_hv"]
    if not np.isfinite(settings[metrics].to_numpy()).all():
        raise ValueError("Figure 9 requires finite selection metrics for every configuration.")
    selected_mask = (pareto["model_family"].eq(selected["model_family"])
                     & pareto["encoder_lr"].eq(selected["encoder_lr"])
                     & pareto["head_lr"].eq(selected["head_lr"]))
    if selected_mask.sum() != 1:
        raise ValueError("Selected SSL configuration must occur once on the Pareto front.")
    selected_rank = int(pareto.loc[selected_mask, "rank"].iloc[0])

    if single_panel is None:
        single_panel = config.paths.outputs.name == "spatial_v2_random_main_20260929"
    height_mm = 108 if single_panel else 116
    fig = plt.figure(figsize=(183 * MM, height_mm * MM))
    if single_panel:
        ax_a = fig.add_subplot(111)
        fig.subplots_adjust(left=.105, right=.978, top=.965, bottom=.334)
        ax_b = None
    else:
        grid = fig.add_gridspec(1, 2, width_ratios=[1.35, 1], wspace=0.26,
                               left=0.10, right=0.98, top=0.94, bottom=0.32)
        ax_a, ax_b = fig.add_subplot(grid[0]), fig.add_subplot(grid[1])
        for axis, letter, title in zip([ax_a, ax_b], "ab", ["AUC-stability trade-off", "HV ranking"]):
            axis.set_title(f"({letter})  {title}", loc="left", fontweight="bold", pad=6)
    for family in MODEL_ORDER:
        family_frame = settings.loc[settings["model_family"].eq(family)]
        for head_lr, group in family_frame.groupby("head_lr"):
            ax_a.scatter(
                group["mean_spatial_oof_auc"], group["prediction_stability"],
                s=21, marker=HEAD_MARKERS[float(head_lr)], facecolor=colors[family],
                edgecolor="white", linewidth=0.3, alpha=0.85, zorder=3,
            )
    front = pareto.sort_values("mean_spatial_oof_auc")
    ax_a.plot(
        front["mean_spatial_oof_auc"], front["prediction_stability"],
        color="#303030", lw=0.8, zorder=4,
    )
    ax_a.scatter(
        pareto["mean_spatial_oof_auc"], pareto["prediction_stability"],
        s=35, facecolor="none", edgecolor="#303030", linewidth=0.7, zorder=5,
    )
    ax_a.scatter(selected["mean_spatial_oof_auc"], selected["prediction_stability"],
                 marker="*", s=85, facecolor="#E5B73B", edgecolor="black", linewidth=0.65, zorder=6)
    ax_a.set_xlabel("Mean spatial OOF AUC")
    ax_a.set_ylabel("Prediction stability")
    ax_a.set_xlim(float(settings["mean_spatial_oof_auc"].min()) - 0.008,
                  float(settings["mean_spatial_oof_auc"].max()) + (0.043 if single_panel else 0.022))
    ax_a.set_ylim(float(settings["prediction_stability"].min()) - 0.006,
                  float(settings["prediction_stability"].max()) + 0.006)
    ax_a.set_xticks([0.70, 0.75, 0.80, 0.85] + ([0.90] if single_panel else []))
    ax_a.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax_a.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax_a.spines[["top", "right"]].set_visible(False)
    ax_a.grid(color="#D7DBDE", lw=0.4, alpha=0.6)
    ax_a.set_axisbelow(True)
    if single_panel:
        if selected_rank != 1 or len(pareto) < 3:
            raise ValueError("Verify selected and annotated ranks before publication.")
        placements = [(1, .001, .012, "left"), (2, .001, -.011, "left"),
                      (len(pareto), -.006, .0015, "right")]
    else:
        placements = [(1, .0075, .011, "left"), (2, .0075, -.010, "left")]
    for rank, dx, dy, align in placements:
        row = pareto.loc[pareto["rank"].eq(rank)].iloc[0]
        label = f"P{rank}: HV = {row.single_model_hv:.4f}" if single_panel else f"P{rank}"
        ax_a.annotate(label, (row.mean_spatial_oof_auc, row.prediction_stability),
                      xytext=(row.mean_spatial_oof_auc + dx, row.prediction_stability + dy),
                      ha=align, va="center", zorder=7,
                      arrowprops={"arrowstyle": "-", "color": "#555555", "lw": 0.6,
                                  "shrinkA": 2, "shrinkB": 4})

    if ax_b is not None:
        _legacy_hv_ranking(ax_b, pareto, colors, selected_mask, selected, selected_rank)
    fig.legend(handles=[Patch(facecolor=colors[name], label=labels[name]) for name in MODEL_ORDER],
               loc="lower center", bbox_to_anchor=(0.5, 0.11), ncol=5, frameon=False,
               handlelength=0.9, handletextpad=0.4, columnspacing=0.75)
    symbols = [Line2D([0], [0], color="#555555", lw=0, marker=marker, ms=4,
                      label=f"Head LR {_publication_lr(lr)}") for lr, marker in HEAD_MARKERS.items()]
    symbols.extend([
        Line2D([0], [0], marker="*", color="none", markerfacecolor="#E5B73B",
               markeredgecolor="black", ms=7, label="Selected SSL configuration"),
        Line2D([0], [0], color="black", lw=0.7, marker="o", ms=4,
               markerfacecolor="none", label="Pareto front")])
    fig.legend(handles=symbols, loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=5,
               frameon=False, columnspacing=0.65, handletextpad=0.3, handlelength=0.8)
    paths.source_data.mkdir(parents=True, exist_ok=True)
    settings.to_csv(paths.source_data / "Figure_09_all_settings_source_data.csv", index=False)
    pareto.to_csv(paths.source_data / "Figure_09_pareto_source_data.csv", index=False)
    mapping = pareto[["rank", "model_family", "encoder_lr", "head_lr", "single_model_hv"]].copy()
    mapping.insert(0, "configuration_id", "P" + mapping["rank"].astype(str))
    mapping.to_csv(paths.source_data / "Figure_09_configuration_key.csv", index=False)
    supplement = mapping.copy()
    supplement["model"] = pareto["model_family"].map(labels)
    supplement["mean_spatial_oof_auc"] = pareto["mean_spatial_oof_auc"]
    supplement["prediction_stability"] = pareto["prediction_stability"]
    supplement["selected_ssl_configuration"] = selected_mask.to_numpy()
    supplement = supplement[["configuration_id", "model", "encoder_lr", "head_lr",
                             "mean_spatial_oof_auc", "prediction_stability", "single_model_hv",
                             "selected_ssl_configuration"]]
    table_dir = paths.output / "tables/supplementary"
    table_dir.mkdir(parents=True, exist_ok=True)
    supplement.to_csv(table_dir / "Table_S_Pareto_configurations.csv", index=False)
    import json
    from matplotlib.text import Text
    qa = paths.output / "figure_QA"
    qa.mkdir(parents=True, exist_ok=True)
    qa_prefix = "Figure_11" if single_panel else "Figure_09"
    (qa / f"{qa_prefix}_caption.txt").write_text((PARETO_CAPTION if single_panel else FIGURE9_CAPTION) + "\n", encoding="utf-8")
    (qa / f"{qa_prefix}_contract.json").write_text(json.dumps({
        "conclusion": "Pareto trade-offs and HV identify the selected SSL configuration",
        "panels": ["All evaluated configurations and Pareto front"] + ([] if single_panel else ["HV ranking"]),
        "settings": len(settings), "pareto_configurations": len(pareto),
        "reference_point": [0.5, 0.5], "configuration_ids": "Descending HV rank; not model families",
        "reviewer_risk": "Internal model selection metrics are not independent test performance",
        "size_mm": [183, height_mm], "font": "Arial 11 pt",
        "annotated_hv_ranks": [p[0] for p in placements] if single_panel else [],
        "supplementary_table": "tables/supplementary/Table_S_Pareto_configurations.csv",
        "table3_plan": "Retain one selected configuration per family; do not duplicate all Pareto candidates",
    }, indent=2), encoding="utf-8")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    undrawn_ticks = set()
    for ax in fig.axes:
        for coordinate, limits in [(ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())]:
            for tick in coordinate.get_major_ticks() + coordinate.get_minor_ticks():
                if not min(limits) <= tick.get_loc() <= max(limits):
                    undrawn_ticks.update([tick.label1, tick.label2])
    records = []
    for artist in fig.findobj(match=Text):
        if artist in undrawn_ticks or not artist.get_visible() or not artist.get_text().strip():
            continue
        box = artist.get_window_extent(renderer)
        records.append({"text": artist.get_text(), "font_size": artist.get_fontsize(),
                        "inside_canvas": box.x0 >= 0 and box.y0 >= 0 and box.x1 <= fig.bbox.width and box.y1 <= fig.bbox.height})
    pd.DataFrame(records).to_csv(qa / f"{qa_prefix}_layout_QA.csv", index=False)
    return export_figure(fig, paths.figures / f"{qa_prefix}_pareto_and_single_model_hv_selection", tight=False)


def build_stage3_figures(config: SpatialV2Config, paths: SpatialV2ManuscriptPaths) -> list[Path]:
    outputs = plot_figure8(config, paths) + plot_figure9(config, paths)
    pd.DataFrame(
        [{"path": str(path.resolve()), "suffix": path.suffix.lower()} for path in outputs]
    ).to_csv(paths.output / "spatial_v2_stage3_figure_export_manifest.csv", index=False)
    return outputs
