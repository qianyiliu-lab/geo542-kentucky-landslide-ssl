"""Random-main spatial partition map with a true-coordinate local enlargement."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.kentucky_spatial_v2_data import pythagorean_assignment


CAPTION = (
    "Spatial partition of the modeling data: (a) Pythagorean spatial partition and "
    "mapped landslide samples, with the allocation of modeling samples shown in the circular inset; "
    "and (b) an enlarged view of the outlined area."
)
CELL_COLORS = {"train": "#E4E9ED", "test": "#F2D5A0"}
POINT_COLORS = {"train": "#6B4C9A", "test": "#E58B2A"}
LABELS = {"train": "Outer training", "test": "Spatially held-out test"}
FONT_SIZE = 11.0
ZOOM_HIGHLIGHT = "#C62828"


def partition_arguments(partition):
    period = float(partition["tile_size_m"])
    return dict(
        tile_size_m=period,
        offset_x_m=period * float(partition["offset_x_fraction"]),
        offset_y_m=period * float(partition["offset_y_fraction"]),
        rotation_deg=float(partition["rotation_deg"]),
        origin=(float(partition["origin_x"]), float(partition["origin_y"])),
        test_area_fraction=float(partition.get("pythagorean_test_area_fraction", .3)),
    )


def tiling_squares(partition, bounds):
    """Return both square families of the same Pythagorean lattice as the sampler."""
    args = partition_arguments(partition)
    fraction, period = args["test_area_fraction"], args["tile_size_m"]
    large, small = period * np.sqrt(1 - fraction), period * np.sqrt(fraction)
    angle = np.deg2rad(args["rotation_deg"])
    rotation = np.array([[np.cos(angle), -np.sin(angle)],
                         [np.sin(angle), np.cos(angle)]])
    origin = np.asarray(args["origin"])
    offset = np.array([args["offset_x_m"], args["offset_y_m"]])
    basis = np.array([[large, -small], [small, large]])
    xmin, ymin, xmax, ymax = bounds
    corners = np.array([[xmin, ymin], [xmin, ymax], [xmax, ymin], [xmax, ymax]])
    lattice = ((corners - origin) @ rotation - offset) @ np.linalg.inv(basis).T
    lower = np.floor(lattice.min(axis=0)).astype(int) - 2
    upper = np.ceil(lattice.max(axis=0)).astype(int) + 2
    cells = []
    for i in range(lower[0], upper[0] + 1):
        for j in range(lower[1], upper[1] + 1):
            base = basis @ np.array([i, j])
            for split, shift, side in (
                ("train", np.zeros(2), large),
                ("test", np.array([-small, large - small]), small),
            ):
                xy = base + shift + np.array([[0, 0], [side, 0], [side, side], [0, side]])
                xy = (xy + offset) @ rotation.T + origin
                if xy[:, 0].max() < xmin or xy[:, 0].min() > xmax:
                    continue
                if xy[:, 1].max() < ymin or xy[:, 1].min() > ymax:
                    continue
                # Interior probes catch shifted/rotated square errors without edge ambiguity.
                fractions = np.array([[.1, .1], [.1, .9], [.9, .1], [.9, .9], [.5, .5]])
                probes = (base + shift + side * fractions + offset) @ rotation.T + origin
                assert np.all(pythagorean_assignment(probes[:, 0], probes[:, 1], **args) == split)
                cells.append({"split": split, "vertices": xy, "side_m": float(side)})
    return cells


def draw_scale(ax, projection, xy, segment_m, *, compass=False,
               bar_fraction=.007, label_fraction=.018, segments=2,
               labeled_ticks=None,
               compass_center_fraction=.115, north_label_fraction=.039):
    """Geodesically calibrated scale; optional true-north compass above it."""
    from matplotlib.patches import Polygon, Rectangle
    from matplotlib.transforms import ScaledTranslation
    from pyproj import Transformer

    inverse = Transformer.from_crs(projection, projection.geodetic_crs, always_xy=True)
    forward = Transformer.from_crs(projection.geodetic_crs, projection, always_xy=True)
    geod = projection.get_geod()
    x, y = xy
    lon0, lat0 = inverse.transform(x, y)
    offsets = [0.0]
    distances = [i * segment_m for i in range(segments + 1)]
    for distance in distances[1:]:
        low, high = 0.0, 2 * distance
        for _ in range(45):
            mid = (low + high) / 2
            lon, lat = inverse.transform(x + mid, y)
            if geod.inv(lon0, lat0, lon, lat)[2] < distance:
                low = mid
            else:
                high = mid
        offsets.append((low + high) / 2)
    span = ax.get_ylim()[1] - ax.get_ylim()[0]
    bar_height = span * bar_fraction
    for i in range(segments):
        color = "black" if i % 2 == 0 else "white"
        ax.add_patch(Rectangle((x + offsets[i], y), offsets[i + 1] - offsets[i],
                               bar_height, facecolor=color, edgecolor="black", lw=.6, zorder=7))
    for i, (offset, distance) in enumerate(zip(offsets, distances)):
        if labeled_ticks is not None and i not in labeled_ticks:
            continue
        label = f"{distance / 1000:g}"
        align = "left" if i == 0 else "right" if i == segments else "center"
        ax.text(x + offset, y + span * label_fraction, label, ha=align, va="bottom", zorder=8)
        if i == segments:
            # Align the terminal number with the bar end, independently of its unit.
            unit_transform = ax.transData + ScaledTranslation(3.5 / 72, 0, ax.figure.dpi_scale_trans)
            ax.text(x + offset, y + span * label_fraction, "km", ha="left", va="bottom",
                    transform=unit_transform, zorder=8)
    if compass:
        center = np.array([x + offsets[-1] / 2, y + span * compass_center_fraction])
        lon, lat = inverse.transform(*center)
        north_lon, north_lat, _ = geod.fwd(lon, lat, 0, 1000)
        nx, ny = forward.transform(north_lon, north_lat)
        angle = np.arctan2(nx - center[0], ny - center[1])
        rotation = np.array([[np.cos(angle), np.sin(angle)],
                             [-np.sin(angle), np.cos(angle)]])
        for vertices, color in (
            ([[0, .026], [-.011, -.026], [0, -.012]], "black"),
            ([[0, .026], [0, -.012], [.011, -.026]], "white"),
        ):
            ax.add_patch(Polygon(np.asarray(vertices) * span @ rotation.T + center,
                                 facecolor=color, edgecolor="black", lw=.6, zorder=8))
        ax.text(*[center[0], center[1] + north_label_fraction * span], "N", ha="center", va="bottom")
    measured = []
    for offset in offsets:
        lon, lat = inverse.transform(x + offset, y)
        measured.append(geod.inv(lon0, lat0, lon, lat)[2])
    assert np.allclose(measured, distances, atol=.01)
    return {"target_m": distances, "measured_m": measured}


def draw_random_partition(paths, partition, positives, train_dataset, test_dataset, valid_path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, HPacker, TextArea, VPacker
    from matplotlib.path import Path as ArtistPath
    from matplotlib.patches import Polygon, Rectangle, ConnectionPatch
    from matplotlib.text import Text
    from matplotlib.textpath import TextPath
    from matplotlib.transforms import Affine2D
    from pyproj import CRS
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds
    from src.kentucky_spatial_v2_manuscript import configure_nature_style, export_figure

    configure_nature_style()
    plt.rcParams.update({"font.size": FONT_SIZE, "axes.titlesize": FONT_SIZE,
                         "legend.fontsize": FONT_SIZE})
    qa = paths.output / "figure_QA/Figure_04_zoom_revision"
    qa.mkdir(parents=True, exist_ok=True)
    paths.source_data.mkdir(parents=True, exist_ok=True)
    contract = {
        "core_conclusion": "Spatially separated training and test cells retain clustered landslide observations and balanced modeling cohorts.",
        "archetype": "asymmetric mixed-modality figure",
        "backend": "Python / Matplotlib",
        "panel_roles": {"a": "Regional coverage and sample allocation", "b": "True-coordinate local tiling and point-to-cell membership"},
        "data_integrity": "All mapped positive centers retained; only the marked zoom window is cropped. No split, sample or model changes.",
        "statistics": "Exact fixed cohort counts; no uncertainty interval applies.",
        "design": "Top-aligned maps; labeled donut upper left; red outlined crop and straight corner connectors; regional navigation stacked in lower-left whitespace; two-column legend below zoom; local scale inside lower left.",
        "palette": {"cells": CELL_COLORS, "landslide_points": POINT_COLORS, "zoom_highlight": ZOOM_HIGHLIGHT},
        "export": f"183 by 89 mm; Arial {FONT_SIZE:g} pt; PNG 300 dpi, editable PDF, 600 dpi LZW TIFF; no SVG.",
        "reviewer_risks": ["Donut describes sample fractions, not land area.", "Zoom is for geometry and visibility, not performance selection.", "The 2.5 km period is not the side length of either square family."],
    }
    (qa / "figure_contract.json").write_text(json.dumps(contract, indent=2), encoding="utf-8")
    args = partition_arguments(partition)
    assert float(partition["boundary_exclusion_m"]) == 0
    checked = pythagorean_assignment(positives.x.to_numpy(), positives.y.to_numpy(), **args)
    assert np.array_equal(checked, positives.outer_split.to_numpy())
    assert positives.sample_id.is_unique and np.isfinite(positives[["x", "y"]]).all().all()
    counts = []
    for split, dataset in (("train", train_dataset), ("test", test_dataset)):
        pos, neg = (int((dataset.label == label).sum()) for label in (1, 0))
        assert pos == neg
        assert pos == int((positives.outer_split == split).sum())
        counts.append(dict(split=split, positive_samples=pos, negative_samples=neg, total=pos + neg))
    counts = pd.DataFrame(counts)
    counts["fraction"] = counts.total / counts.total.sum()
    counts.to_csv(paths.source_data / "Figure_04_sample_counts_source_data.csv", index=False)
    positives.to_csv(paths.source_data / "Figure_04_panel_a_source_data.csv", index=False)

    with rasterio.open(valid_path) as src:
        projection = CRS.from_user_input(src.crs)
        xmin, ymin, xmax, ymax = src.bounds
        width, height = xmax - xmin, ymax - ymin
        h = 1300
        w = int(round(src.width * h / src.height))
        valid = src.read(1, out_shape=(h, w), resampling=Resampling.nearest) == 1
        transform = src.transform * type(src.transform).scale(src.width / w, src.height / h)
        rows, cols = np.indices(valid.shape)
        x = transform.c + transform.a * (cols + .5)
        y = transform.f + transform.e * (rows + .5)
        assigned = pythagorean_assignment(x.ravel(), y.ravel(), **args).reshape(valid.shape)
        partition_image = np.where(valid, (assigned == "test").astype(float), np.nan)
        # Fixed geographic crop, chosen without predictions or model metrics.
        cx, cy, half = xmin + .65 * width, ymin + .60 * height, 5000.0
        zoom_bounds = (cx - half, cy - half, cx + half, cy + half)
        zoom_valid = src.read(1, window=from_bounds(*zoom_bounds, src.transform)) == 1
        assert zoom_valid.all(), "Choose an interior zoom or explicitly mask invalid cells."
    zoom = positives.loc[positives.x.between(zoom_bounds[0], zoom_bounds[2])
                         & positives.y.between(zoom_bounds[1], zoom_bounds[3])].copy()
    assert set(zoom.outer_split) == {"train", "test"}
    zoom.to_csv(paths.source_data / "Figure_04_panel_b_source_data.csv", index=False)
    cells = tiling_squares(partition, zoom_bounds)
    membership = np.zeros(len(zoom), dtype=int)
    for cell in cells:
        member = ArtistPath(cell["vertices"]).contains_points(zoom[["x", "y"]].to_numpy())
        membership += member
        assert zoom.loc[member, "outer_split"].eq(cell["split"]).all()
    assert np.all(membership == 1), "Every plotted center must belong to exactly one drawn cell."
    (qa / "zoom_geometry.json").write_text(json.dumps({
        "bounds": zoom_bounds, "selection": "10 km square at 65% easting and 60% northing of the original study bounding box",
        "counts": zoom.outer_split.value_counts().to_dict(),
        "cells": [{**c, "vertices": c["vertices"].tolist()} for c in cells],
    }, indent=2), encoding="utf-8")

    fig = plt.figure(figsize=(183 / 25.4, 89 / 25.4))

    def place_axes(rect):
        # Reclaim the old bottom legend margin without resizing the map panels.
        left, bottom, width, height = rect
        return fig.add_axes([left, (bottom * 105 - 16) / 89, width, height * 105 / 89])

    ax = place_axes([.015, .175, .65, .77])
    ax.imshow(partition_image, extent=(xmin, xmax, ymin, ymax), origin="upper",
              cmap=ListedColormap(list(CELL_COLORS.values())), vmin=0, vmax=1,
              interpolation="nearest", rasterized=True)
    ax.contour(x, y, valid.astype("uint8"), levels=[.5], colors="#49525A", linewidths=.65)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")
    ax.set_axis_off()
    markers = {"train": "o", "test": "D"}
    for split in ("train", "test"):
        group = positives.loc[positives.outer_split == split]
        ax.scatter(group.x, group.y, s=1.7 if split == "train" else 2.1,
                   marker=markers[split], c=POINT_COLORS[split], alpha=.70,
                   linewidths=0, rasterized=True, zorder=4)
    title_y = (.983 * 105 - 16) / 89
    title_a = fig.text(.016, title_y, "(a) Spatial partition", ha="left", va="top")
    main_scale = draw_scale(
        ax, projection, (xmin, ymin + .005 * height), 10000,
        compass=True, bar_fraction=.0105, label_fraction=.020,
        compass_center_fraction=.095, north_label_fraction=.030,
    )
    navigation_artists = [*ax.texts, *ax.patches]

    # Keep sample counts subordinate to the spatial evidence.
    ring = place_axes([.027, .670, .185, .255])
    wedges, _, numbers = ring.pie(
        counts.total.to_numpy(), colors=list(CELL_COLORS.values()),
        startangle=90, counterclock=False, radius=1.0,
        wedgeprops={"width": .38, "edgecolor": "white", "linewidth": .8},
        autopct=lambda p: f"{p:.0f}%", pctdistance=.82,
        textprops={"fontsize": FONT_SIZE, "fontfamily": "Arial"},
    )
    ring.text(0, 0, f"{int(counts.total.sum()):,}", ha="center", va="center")
    ring.text(0, -1.26, "Modeling samples", ha="center", va="top")
    ring.set_aspect("equal")
    ring.set_axis_off()

    zoom_left, zoom_width = .665, .325
    zoom_height = zoom_width * 183 / 105
    zoom_ax = place_axes([zoom_left, .945 - zoom_height, zoom_width, zoom_height])
    for cell in cells:
        zoom_ax.add_patch(Polygon(cell["vertices"], facecolor=CELL_COLORS[cell["split"]],
                                  edgecolor="white", linewidth=.65, zorder=1))
    for split in ("train", "test"):
        group = zoom.loc[zoom.outer_split == split]
        zoom_ax.scatter(group.x, group.y, s=10 if split == "train" else 13,
                        marker=markers[split], c=POINT_COLORS[split], alpha=.95,
                        edgecolors="white", linewidths=.25, zorder=3)
    zoom_ax.set(xlim=(zoom_bounds[0], zoom_bounds[2]), ylim=(zoom_bounds[1], zoom_bounds[3]),
                xticks=[], yticks=[], aspect="equal")
    for spine in zoom_ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(.7)
        spine.set_color("#49525A")
    title_b = fig.text(zoom_left, title_y, "(b) Local detail", ha="left", va="top")
    zoom_scale = draw_scale(
        zoom_ax, projection, (zoom_bounds[0] + 790, zoom_bounds[1] + 585),
        2500, bar_fraction=.010, label_fraction=.040,
    )

    box = Rectangle((zoom_bounds[0], zoom_bounds[1]), 2 * half, 2 * half,
                    fill=False, edgecolor=ZOOM_HIGHLIGHT, linewidth=.9, linestyle=(0, (4, 2)), zorder=5)
    ax.add_patch(box)
    ax.apply_aspect()
    zoom_ax.apply_aspect()
    connectors = []
    for source_xy, target_xy in (
        ((zoom_bounds[2], zoom_bounds[3]), (0, 1)),
        ((zoom_bounds[2], zoom_bounds[1]), (0, 0)),
    ):
        connector = ConnectionPatch(
            source_xy, target_xy, coordsA=ax.transData, coordsB=zoom_ax.transAxes,
            color=ZOOM_HIGHLIGHT, linewidth=.9, linestyle=(0, (4, 2)),
            connectionstyle="arc3,rad=0", arrowstyle="-", shrinkA=0, shrinkB=0,
            clip_on=False, zorder=3.5,
        )
        ax.add_artist(connector)
        connectors.append((connector, source_xy, target_xy))
    legend_groups = []
    legend_labels = {"train": "Outer training", "test": "Held-out test"}
    for kind, heading in (("cell", "Spatial partition"), ("point", "Landslide samples")):
        entries = [TextArea(heading)]
        for split in ("train", "test"):
            icon = DrawingArea(10, 9, 0, 0)
            if kind == "cell":
                icon.add_artist(Rectangle((0, 1.5), 10, 6, facecolor=CELL_COLORS[split],
                                          edgecolor="#ABB3B8", linewidth=.45))
            else:
                icon.add_artist(Line2D([5], [4.5], linestyle="none", marker=markers[split],
                                       markerfacecolor=POINT_COLORS[split],
                                       markeredgecolor="none", markersize=4))
            entries.append(HPacker(children=[icon, TextArea(legend_labels[split])],
                                   align="center", pad=0, sep=3))
        legend_groups.append(VPacker(children=entries, align="left", pad=0, sep=5))
    legend = AnchoredOffsetbox(
        loc="upper right", child=HPacker(children=legend_groups, align="top", pad=0, sep=11),
        bbox_to_anchor=(zoom_left + zoom_width, .205), bbox_transform=fig.transFigure,
        pad=0, borderpad=0, frameon=False,
    )
    fig.add_artist(legend)
    for artist in fig.findobj(match=Text):
        artist.set_fontsize(FONT_SIZE)
        artist.set_fontweight("normal")
    title_a.set_fontweight("bold")
    title_b.set_fontweight("bold")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    assert np.isclose(ax.get_window_extent().y1, zoom_ax.get_window_extent().y1, atol=.1)
    assert np.isclose(title_a.get_window_extent(renderer).y1,
                      title_b.get_window_extent(renderer).y1, atol=.1)
    legend_text = set(legend.findobj(match=Text))
    navigation_clearance_mm = .75
    navigation_collisions = []
    for artist in navigation_artists:
        box_n = artist.get_window_extent(renderer).padded(navigation_clearance_mm / 25.4 * fig.dpi)
        px, py = np.meshgrid(np.linspace(box_n.x0, box_n.x1, 20),
                             np.linspace(box_n.y0, box_n.y1, 20))
        mapped = ax.transData.inverted().transform(np.column_stack([px.ravel(), py.ravel()]))
        cc = np.floor((mapped[:, 0] - xmin) / width * valid.shape[1]).astype(int)
        rr = np.floor((ymax - mapped[:, 1]) / height * valid.shape[0]).astype(int)
        inside = (rr >= 0) & (rr < valid.shape[0]) & (cc >= 0) & (cc < valid.shape[1])
        if valid[rr[inside], cc[inside]].any():
            navigation_collisions.append(artist.get_text() if isinstance(artist, Text) else "Navigation shape")
    connector_qa = []
    for connector, source_xy, target_xy in connectors:
        vertices = connector.get_transform().transform(connector.get_path().vertices)
        start = ax.transData.transform(source_xy)
        end = zoom_ax.transAxes.transform(target_xy)
        assert np.allclose(vertices[[0, -1]], [start, end], atol=.01)
        direction, relative = end - start, vertices - start
        distance = np.abs(direction[0] * relative[:, 1] - direction[1] * relative[:, 0]) / np.linalg.norm(direction)
        assert distance.max() < .01
        connector_qa.append({"source_xy": source_xy, "zoom_axes_corner": target_xy,
                             "endpoint_error_px": float(np.abs(vertices[[0, -1]] - [start, end]).max()),
                             "straightness_error_px": float(distance.max())})
    scale_observation_collisions = []
    scale_extents = []
    for artist in [*zoom_ax.texts, *zoom_ax.patches[-2:]]:
        extent = artist.get_window_extent(renderer)
        if isinstance(artist, Text):
            # Single-line scale labels: exclude blank line-box descender space.
            prop = artist.get_fontproperties()
            descent = max(renderer.get_text_width_height_descent(s, prop, ismath=False)[2]
                          for s in ("lp", artist.get_text()))
            glyph_transform = Affine2D().scale(renderer.points_to_pixels(1)).translate(
                extent.x0, extent.y0 + descent)
            extent = TextPath((0, 0), artist.get_text(), prop=prop).get_extents(glyph_transform)
        scale_extents.append((artist, extent))
    for split in ("train", "test"):
        centers = zoom_ax.transData.transform(zoom.loc[zoom.outer_split == split, ["x", "y"]])
        radius_px = ((np.sqrt(10 if split == "train" else 13) / 2) + .125) * fig.dpi / 72
        for artist, ink_extent in scale_extents:
            extent = ink_extent.padded(radius_px + .2)
            if any(extent.contains(xp, yp) for xp, yp in centers):
                scale_observation_collisions.append(
                    {"split": split, "artist": artist.get_text() if isinstance(artist, Text) else "Scale segment"})
    visible_text = [a for a in fig.findobj(match=Text)
                    if a.get_visible() and a.get_text().strip()]
    outside, overlaps, map_annotation_collisions = [], [], []
    for text in visible_text:
        box_t = text.get_window_extent(renderer)
        if box_t.x0 < 0 or box_t.y0 < 0 or box_t.x1 > fig.bbox.x1 or box_t.y1 > fig.bbox.y1:
            outside.append(text.get_text())
        if text.axes is ring or text in legend_text or text in navigation_artists:
            px, py = np.meshgrid(np.linspace(box_t.x0, box_t.x1, 12),
                                 np.linspace(box_t.y0, box_t.y1, 6))
            mapped = ax.transData.inverted().transform(np.column_stack([px.ravel(), py.ravel()]))
            cc = ((mapped[:, 0] - xmin) / (xmax - xmin) * valid.shape[1]).astype(int)
            rr = ((ymax - mapped[:, 1]) / (ymax - ymin) * valid.shape[0]).astype(int)
            inside = (rr >= 0) & (rr < valid.shape[0]) & (cc >= 0) & (cc < valid.shape[1])
            if valid[rr[inside], cc[inside]].any():
                map_annotation_collisions.append(text.get_text())
    for i, first in enumerate(visible_text):
        b1 = first.get_window_extent(renderer)
        for second in visible_text[i + 1:]:
            b2 = second.get_window_extent(renderer)
            if min(b1.x1, b2.x1) - max(b1.x0, b2.x0) > .5 and min(b1.y1, b2.y1) - max(b1.y0, b2.y0) > .5:
                overlaps.append([first.get_text(), second.get_text()])
    report = {
        "n_mapped": len(positives), "n_zoom": len(zoom), "counts": counts.to_dict("records"),
        "period_m": partition["tile_size_m"], "all_center_assignments_match": True,
        "all_zoom_square_probes_match": True, "all_zoom_centers_match_drawn_cells": True,
        "font": "Arial", "font_pt": FONT_SIZE,
        "outside_canvas": outside, "text_overlaps": overlaps,
        "map_annotation_collisions": map_annotation_collisions,
        "local_scale_point_collisions": scale_observation_collisions,
        "local_scale_collision_check": "Visible glyph bounds plus marker radius and 0.2 display-pixel clearance; scale rectangles use full bounds.",
        "panel_tops_aligned": True, "panel_titles_aligned": True,
        "legend_layout": "Two titled columns, each with two sample-partition entries, below panel b.",
        "zoom_connectors": connector_qa,
        "navigation_layout": "Lower left of panel a, north arrow above regional scale.",
        "navigation_map_clearance_mm": navigation_clearance_mm,
        "navigation_map_collisions": navigation_collisions,
        "main_scale": main_scale, "zoom_scale": zoom_scale,
        "sample_hash": hashlib.sha256(positives.sample_id.astype(str).str.cat(sep="|").encode()).hexdigest(),
    }
    (qa / "layout_and_data_QA.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    outputs = export_figure(fig, paths.figures / "Figure_04_spatial_partition_and_random_negative_sampling", tight=False)
    plt.close(fig)
    if outside or overlaps or map_annotation_collisions or scale_observation_collisions or navigation_collisions:
        raise RuntimeError(
            f"Figure 4 layout requires correction: {outside}, {overlaps}, "
            f"{map_annotation_collisions}, {scale_observation_collisions}, {navigation_collisions}")
    return outputs
