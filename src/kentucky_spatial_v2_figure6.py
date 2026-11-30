"""Complete seed trajectories and validation diagnostics for manuscript Figure 7."""

import hashlib
import json
from itertools import combinations

import numpy as np
import pandas as pd


FONT_PT = 10
FOOTER_EXTRA_MM = 7


CAPTION = (
    "Fig. 7. Pretraining trajectories and SSL validation diagnostics for (a) masked "
    "reconstruction, (b) SimCLR, (c) VICReg and (d) SimSiam. "
    "Colors identify random seeds 42, 43 and 44 throughout. Left: lighter solid "
    "lines show training losses, dashed lines show SSL validation losses, and seed-colored circles "
    "mark the epochs of the selected encoders, chosen by minimum SSL validation loss "
    "for each seed. Each trajectory extends "
    "to its actual training endpoint. Right: local and global masked-pixel MSE; "
    "positive- and negative-pair cosine similarity; weighted VICReg validation "
    "loss components (weights 25, 25 and 1; separate y scales); and SimSiam "
    "embedding spread. Spread is the batch-size-weighted mean of the per-dimension "
    "population standard deviations of L2-normalized 512-dimensional projection "
    "vectors, with upper bound 1/sqrt(512). No confidence bands or epoch truncation "
    "are used. Task losses are not directly comparable across methods."
)


LOSS_CAPTION = ("Fig. 9. Training and SSL validation losses for (a) masked reconstruction, "
                "(b) SimCLR, (c) VICReg, and (d) SimSiam.")


def plot_seed_trajectories(paths, *, loss_only=None):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.text import Text
    from matplotlib.ticker import MaxNLocator
    import yaml
    from src.kentucky_spatial_v2_manuscript import MM, configure_nature_style, export_figure

    if loss_only is None:
        loss_only = paths.output.parent.name == "spatial_v2_random_main_20260929"
    prefix = "Figure_09" if loss_only else "Figure_07"

    configure_nature_style()
    plt.rcParams.update({"font.size": FONT_PT, "axes.labelsize": FONT_PT, "axes.titlesize": FONT_PT,
                         "xtick.labelsize": FONT_PT, "ytick.labelsize": FONT_PT, "legend.fontsize": FONT_PT})
    tasks = [("masked_reconstruction", "Masked reconstruction", "Reconstruction loss"),
             ("contrastive_learning", "SimCLR", "NT-Xent loss"),
             ("vicreg", "VICReg", "Total loss"),
             ("simsiam", "SimSiam", "Negative cosine similarity")]
    seed_colors = {42: "#277F8E", 43: "#B87462", 44: "#8274A8"}
    config_path = paths.root / "Conditioning factor preparation/config/kentucky_modeling_spatial_v2.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    weights = config["ssl"]["vicreg_weights"]
    root = paths.root / "outputs/kentucky_six_county_10m/spatial_v2/stage2_ssl_pretraining"
    qa = paths.output / "figure_QA"
    qa.mkdir(parents=True, exist_ok=True)
    contract = {"core_conclusion": "Pretraining trajectories differ across tasks and seeds; diagnostics describe the corresponding objectives, not downstream ranking.",
                "archetype": "quantitative grid", "backend": "python", "width_mm": 183,
                "font": "Arial", "font_pt": FONT_PT, "height_mm": 198 + FOOTER_EXTRA_MM,
                "revision_scope": "Retain Arial 10 pt, equal-width columns and footer spacing; widen the column gutter to clear the right-hand y-axis labels.",
                "source": "All epochs from 12 completed training logs; no smoothing or truncation.",
                "encoding": "Seed color; training solid/light; validation dashed; selected encoder seed-colored circle without outline.",
                "reviewer_risks": ["Task losses use different scales", "VICReg components have separate y scales",
                                   "Spread is not a complete dimensional-collapse assessment"],
                "exports": ["png", "pdf", "tiff"], "caption": CAPTION}
    if loss_only:
        contract.update(core_conclusion="Across three seeds the four objectives show learning progress; the selected epochs initialize supervised training.",
                        height_mm=120, revision_scope="Four original loss plots in a compact 2 x 2 grid with a single centered legend.",
                        reviewer_risks=["Task losses have different scales and do not rank downstream models."],
                        caption=LOSS_CAPTION)
    (qa / f"{prefix}_contract.json").write_text(json.dumps(contract, indent=2), encoding="utf-8")
    height_mm = contract["height_mm"]
    fig = plt.figure(figsize=(183*MM, height_mm*MM))
    # Retain row heights and a separate footer while clearing axis decorations.
    grid = (fig.add_gridspec(2, 2, left=.109, right=.981, top=.928, bottom=.202,
                             hspace=.55, wspace=.285) if loss_only else
            fig.add_gridspec(4, 2, left=.105, right=.975,
                           top=(.965*198 + FOOTER_EXTRA_MM)/height_mm,
                           bottom=(.115*198 + FOOTER_EXTRA_MM)/height_mm,
                           width_ratios=[1, 1], hspace=.67, wspace=.30))
    source_rows, selected_rows, provenance = [], [], []
    plot_axes, legends, column_pairs = [], [], []

    def setup(ax, end):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(0, end+1)
        step = 10 if end > 30 else 5
        ax.set_xticks(np.arange(0, end+1, step))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.grid(axis="y", color="#E2E6E8", linewidth=.45)
        ax.set_axisbelow(True)
        ax.set_xlabel("Epoch", labelpad=2)
        plot_axes.append(ax)

    for row, (task, title, loss_label) in enumerate(tasks):
        logs = {}
        for seed in seed_colors:
            folder = root / task / f"seed_{seed}"
            log_path = folder / "training_log.csv"
            frame = pd.read_csv(log_path).sort_values("epoch")
            summary = json.loads((folder / "job_summary.json").read_text())
            if frame.epoch.duplicated().any() or list(frame.epoch) != list(range(1, len(frame)+1)):
                raise ValueError(f"Incomplete epoch sequence: {task}, {seed}")
            best_epoch = int(summary["best_epoch"])
            best = frame.loc[frame.epoch.eq(best_epoch)].iloc[0]
            if not np.isclose(best.val_loss, summary["best_val_loss"], atol=1e-8, rtol=0):
                raise ValueError("Selected checkpoint differs from logged validation loss")
            if best.val_loss > frame.val_loss.min()+1e-8:
                raise ValueError("Selected checkpoint is not the best validation loss")
            selected_rows.append(dict(task=task, seed=seed, best_epoch=best_epoch,
                                      best_val_loss=best.val_loss, final_epoch=int(frame.epoch.max())))
            provenance.append(dict(task=task, seed=seed, source=str(log_path),
                                   sha256=hashlib.sha256(log_path.read_bytes()).hexdigest()))
            logs[seed] = (frame, best_epoch)
        end = max(int(f.epoch.max()) for f, _ in logs.values())
        left = fig.add_subplot(grid[divmod(row, 2) if loss_only else (row, 0)])
        setup(left, end)
        left.set_title(f"({'abcd'[row]}) {title}" if loss_only else title, loc="left", pad=8, fontweight="bold")
        left.set_ylabel(loss_label)
        if not loss_only:
            left.text(-.13, 1.10, f"({'abcd'[row]})", transform=left.transAxes, fontsize=FONT_PT, fontweight="bold")

        def draw(ax, metric, style="-", multiplier=1., panel="diagnostic"):
            for seed, (frame, best_epoch) in logs.items():
                values = frame[metric].to_numpy(float)
                if not np.isfinite(values).all():
                    raise ValueError(f"Nonfinite plotted values: {task}/{seed}/{metric}")
                ax.plot(frame.epoch, multiplier*values, color=seed_colors[seed], ls=style,
                        lw=1.05, alpha=.42 if metric == "train_loss" else 1)
                for epoch, value in zip(frame.epoch, values):
                    source_rows.append(dict(task=task, seed=seed, panel=panel, metric=metric,
                                            epoch=int(epoch), raw_value=value, multiplier=multiplier,
                                            plotted_value=multiplier*value,
                                            selected_checkpoint=int(epoch)==best_epoch))
        draw(left, "train_loss", panel="loss")
        draw(left, "val_loss", "--", panel="loss")
        for seed, (frame, epoch) in logs.items():
            value = frame.loc[frame.epoch.eq(epoch), "val_loss"].iloc[0]
            left.plot(epoch, value, "o", ms=4, color=seed_colors[seed], mec="none", mew=0, zorder=6)

        if loss_only:
            if row % 2:
                column_pairs.append((plot_axes[-2], left))
            continue
        if task == "vicreg":
            sub = grid[row, 1].subgridspec(1, 3, wspace=.38)
            for col, (name, label) in enumerate([( "invariance", "Invariance"), ("variance", "Variance"), ("covariance", "Covariance")]):
                ax = fig.add_subplot(sub[0, col]); setup(ax, end)
                weight = float(weights[name])
                draw(ax, f"val_{name}_loss", multiplier=weight)
                ax.set_title(f"{label}\n(weight {weight:g})", fontsize=FONT_PT, pad=7)
                ax.set_ylim(bottom=0)
                ax.set_xticks([0, 10, 20])
                ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
                if col == 0:
                    ax.set_ylabel("Weighted loss")
                    column_pairs.append((left, ax))
            for frame, _ in logs.values():
                reconstruction = sum(float(weights[k])*frame[f"val_{k}_loss"] for k in weights)
                if not np.allclose(reconstruction, frame.val_loss, atol=2e-4, rtol=1e-4):
                    raise ValueError("VICReg weights do not reconstruct logged loss within AMP precision")
        else:
            right = fig.add_subplot(grid[row, 1]); setup(right, end)
            column_pairs.append((left, right))
            if task == "masked_reconstruction":
                right.set_title("Reconstruction by view", loc="left", pad=8)
                right.set_ylabel("Masked-pixel MSE")
                draw(right, "val_local_loss"); draw(right, "val_global_loss", "--")
                labels = ["Local", "Global"]
                right.set_ylim(bottom=0)
            elif task == "contrastive_learning":
                right.set_title("Pair similarity", loc="left", pad=8)
                right.set_ylabel("Cosine similarity")
                draw(right, "val_pos_sim"); draw(right, "val_neg_sim", "--")
                labels = ["Positive pair", "Negative pairs"]
                right.set_ylim(-.04, 1.05)
                right.set_yticks([0, .5, 1])
            else:
                right.set_title("Projection spread", loc="left", pad=8)
                right.set_ylabel("Embedding spread")
                draw(right, "val_embedding_spread")
                bound = 1/np.sqrt(512)
                if any((f.val_embedding_spread > bound+1e-7).any() for f, _ in logs.values()):
                    raise ValueError("Observed spread exceeds normalized projection bound")
                right.set_ylim(0, bound)
                right.set_yticks([0, bound/2, bound], ["0", f"{bound/2:.3f}", f"{bound:.4f}"])
                labels = []
            if labels:
                legends.append(right.legend([Line2D([], [], color="#424A50", ls=s) for s in ["-", "--"]],
                                             labels, loc="lower left" if task == "masked_reconstruction" else "best",
                                             frameon=False, handlelength=1.6))

    seed_handles = [Line2D([], [], color=c, lw=1.5, label=f"Seed {s}") for s, c in seed_colors.items()]
    role_handles = [Line2D([], [], color="#5C666C", alpha=.42, label="Training"),
                    Line2D([], [], color="#5C666C", ls="--", label="SSL validation"),
                    Line2D([], [], color="#5C666C", mfc="#5C666C", mec="none", mew=0,
                           marker="o", ls="none", ms=4, label="Selected encoder")]
    if loss_only:
        role_handles[0].set_label("SSL training loss")
        role_handles[1].set_label("SSL validation loss")
        legends.append(fig.legend(handles=seed_handles + role_handles, loc="lower center",
                                  bbox_to_anchor=(.5,.003), ncol=6, frameon=False,
                                  handlelength=1.25, handletextpad=.35, columnspacing=.78))
    else:
        legends.append(fig.legend(handles=seed_handles, loc="lower center", bbox_to_anchor=(.5,.035*198/height_mm),
                                  ncol=3, frameon=False, columnspacing=2.5))
        legends.append(fig.legend(handles=role_handles, loc="lower center", bbox_to_anchor=(.5,.001*198/height_mm),
                                  ncol=3, frameon=False, columnspacing=1.8))
    paths.source_data.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(source_rows).to_csv(paths.source_data / f"{prefix}_source_data.csv", index=False)
    pd.DataFrame(selected_rows).to_csv(paths.source_data / f"{prefix}_selected_checkpoints.csv", index=False)
    pd.DataFrame(provenance).to_csv(qa / f"{prefix}_source_manifest.csv", index=False)
    (qa / f"{prefix}_caption.txt").write_text(contract["caption"]+"\n", encoding="utf-8")
    catalog_path = paths.output / "spatial_v2_manuscript_figure_catalog.csv"
    if catalog_path.exists():
        catalog = pd.read_csv(catalog_path)
        catalog.loc[catalog.figure_number.eq(9 if loss_only else 7), "caption"] = contract["caption"]
        catalog.to_csv(catalog_path, index=False)
    for ax in plot_axes:
        xlo, xhi = ax.get_xlim()
        ylo, yhi = ax.get_ylim()
        ax.set_xticks([v for v in ax.get_xticks() if xlo <= v <= xhi])
        ax.set_yticks([v for v in ax.get_yticks() if ylo <= v <= yhi])
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = [a for a in fig.findobj(Text) if a.get_visible() and a.get_text().strip()]
    text_qa = []
    for a in texts:
        b = a.get_window_extent(renderer)
        text_qa.append(dict(text=a.get_text(), fontsize=a.get_fontsize(),
                            inside_canvas=b.x0>=0 and b.y0>=0 and b.x1<=fig.bbox.x1 and b.y1<=fig.bbox.y1))
    pd.DataFrame(text_qa).to_csv(qa / f"{prefix}_layout_QA.csv", index=False)
    if not all(r["inside_canvas"] for r in text_qa):
        raise ValueError("Figure 7 text extends outside canvas")
    collisions = [[first.get_text(), second.get_text()] for first, second in combinations(texts, 2)
                  if first.get_window_extent(renderer).overlaps(second.get_window_extent(renderer))]
    if collisions:
        raise ValueError(f"Figure 7 text overlaps: {collisions}")
    column_clearances = [float((right.get_tightbbox(renderer).x0 - left.get_tightbbox(renderer).x1)
                               * 25.4 / fig.dpi) for left, right in column_pairs]
    row_clearances = []
    if loss_only:
        row_clearances = [(a.get_tightbbox(renderer).y0 - b.get_tightbbox(renderer).y1)
                          * 25.4 / fig.dpi for a, b in zip(plot_axes[:2], plot_axes[2:])]
        if min(row_clearances) < 2:
            raise ValueError(f"Figure 9 row clearance too small: {row_clearances}")
        items = legends[0].get_texts()
        box = legends[0].get_window_extent(renderer)
        if (len(items) != 6 or np.ptp([t.get_window_extent(renderer).y0 for t in items]) > .5
                or min(box.x0, fig.bbox.x1-box.x1) * 25.4/fig.dpi < 3):
            raise ValueError("Figure 9 legend must fit on one centered row with clear side margins")
    neighboring_axes_collisions = []
    for owner in plot_axes:
        decorations = [owner.xaxis.label, owner.yaxis.label, *owner.get_xticklabels(),
                       *owner.get_yticklabels(), *owner.texts]
        for text in decorations:
            if not text.get_visible() or not text.get_text().strip():
                continue
            box = text.get_window_extent(renderer)
            for neighbor in plot_axes:
                if neighbor is not owner and box.overlaps(neighbor.bbox):
                    neighboring_axes_collisions.append(text.get_text())
    (qa / f"{prefix}_panel_spacing_QA.json").write_text(json.dumps({
        "column_clearance_mm_by_row": column_clearances,
        "row_clearance_mm_by_column": row_clearances,
        "axis_text_neighbor_collisions": neighboring_axes_collisions,
        "required_column_clearance_mm": 2,
        "passed": min(column_clearances) >= 2 and not neighboring_axes_collisions,
    }, indent=2), encoding="utf-8")
    if min(column_clearances) < 2 or neighboring_axes_collisions:
        raise ValueError(f"Figure 7 panel clearance failure: {column_clearances}; {neighboring_axes_collisions}")
    for first, second in combinations(legends, 2):
        if first.get_window_extent(renderer).overlaps(second.get_window_extent(renderer)):
            raise ValueError("Overlapping Figure 7 legends")
    panel_bottom = min(ax.get_tightbbox(renderer).y0 for ax in plot_axes)
    legend_top = max(legend.get_window_extent(renderer).y1 for legend in fig.legends)
    clearance_mm = float((panel_bottom - legend_top) * 25.4 / fig.dpi)
    (qa / f"{prefix}_legend_spacing_QA.json").write_text(
        json.dumps({"panel_to_legend_clearance_mm": clearance_mm,
                    "required_minimum_mm": 5, "passed": clearance_mm >= 5}, indent=2), encoding="utf-8")
    if clearance_mm < 5:
        raise ValueError(f"Figure 7 legend clearance too small: {clearance_mm:.2f} mm")
    result = export_figure(fig, paths.figures / f"{prefix}_ssl_pretraining_results", tight=False)
    plt.close(fig)
    return result
