"""Bivariate terrain maps with matrix or area-proportional bubble summaries."""
from pathlib import Path
import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb, ListedColormap
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.patches import Rectangle, Polygon
from matplotlib.text import Text
import numpy as np
import pandas as pd
from PIL import Image
from pyproj import Transformer, Geod
import rasterio
from rasterio.enums import Resampling

from src.kentucky_mtpi import paths, dump, file_record, MTPI_CLASSES, DELTA_CLASSES


STEM = "Figure_11_mtpi_VICReg_minus_Scratch"
CAPTION = (
    "Fig. 11. Multiscale topographic position and differences between VICReg and Scratch: "
    "(a) difference in ensemble mean landslide susceptibility; and (b) difference in prediction standard deviation (SD). "
    "Differences are calculated as VICReg minus Scratch using 15 training realizations per model. "
    "Bivariate colors combine five classes of the multiscale topographic position index (mTPI) with five signed difference classes. "
    "Matrices show pixel percentages within each mTPI class; each column sums to 100%. "
    "Negative SD differences indicate more stable VICReg predictions."
)
BUBBLE_CAPTION = (
    "Fig. 12. Multiscale topographic position index (mTPI) and prediction differences between VICReg and Scratch: "
    "(a) ensemble mean landslide susceptibility; and (b) prediction standard deviation (SD)."
)
BUBBLE_AREA_PER_PERCENT = 10.4


def publish_manuscript(root, caption=CAPTION):
    from src.kentucky_manuscript_numbering import publication_stem

    p = paths(root)
    output = p["base"] / "manuscript_main"
    figure_dir = p["figures"].parent / "manuscript_main"
    for folder in (figure_dir, output / "source_data", output / "figure_QA"):
        folder.mkdir(parents=True, exist_ok=True)
    published = publication_stem(figure_dir / STEM)
    for extension in ("png", "pdf", "tiff"):
        shutil.copy2(p["figures"] / f"{STEM}.{extension}", published.with_suffix('.' + extension))
    for source in (p["out"] / "source_data").glob("*.csv"):
        shutil.copy2(source, output / "source_data" / f"Figure_11_{source.name}")
    for name in ("figure_contract.json", "figure_export_QA.json"):
        shutil.copy2(p["out"] / name, output / "figure_QA" / f"Figure_11_{name}")
    (output / "figure_QA/Figure_11_caption.txt").write_text(caption + "\n", encoding="utf-8")
    dump(output / "spatial_v2_mtpi_figure_export_manifest.json", {
        "figure_number": int(published.name.split('_')[1]), "analysis_directory": str(p["out"]),
        "exports": [file_record(published.with_suffix('.' + extension)) for extension in ("png", "pdf", "tiff")],
    })


def palette(*, vivid_blue_pink=False):
    # Rows increase with response, columns with mTPI. Keep historical exports reproducible.
    anchors = ([["#CDE8FA", "#8ACBD7", "#169FCD"],
                ["#CF9AC5", "#888FC5", "#4486BE"],
                ["#DE4398", "#A24FAD", "#59469F"]] if vivid_blue_pink else
               [["#d3d3d3", "#97c5c5", "#52b6b6"],
               ["#c098b9", "#898ead", "#4a839f"],
               ["#ad5b9c", "#7c5592", "#434e87"]])
    rgb = np.array([[to_rgb(x) for x in row] for row in anchors])
    original, target = [0, .5, 1], np.linspace(0, 1, 5)
    assert np.all(np.diff(original) > 0)
    horizontal = np.stack([np.stack([np.interp(target, original, row[:, k]) for k in range(3)], axis=1) for row in rgb])
    return np.stack([np.stack([np.interp(target, original, horizontal[:, j, k]) for k in range(3)], axis=1) for j in range(5)], axis=1)


def rose_aqua_violet_palette():
    """Exact 8-bit colors of ballot C, indexed by response row and mTPI column."""
    rows = ("FFF3F8 D3EFEE A8EBE4 76E2D6 44D9C7",
            "FFD8EA E4DEF9 B6D9EA 8AD0DD 5CC6D1",
            "FFBDDB E2C2E5 C5C7EF 9DBDE5 75B3DB",
            "FCA0C4 E4A3D2 CCA7E0 A79EDE 8295DC",
            "FA82AD E784BF D487D1 B180D6 8E78DC")
    return np.array([[to_rgb("#"+cell) for cell in row.split()] for row in rows])


def cartography(ax, bounds, *, separate_unit=False, scale_length_km=20, anchor=(.84,.91),
                scale_drop_m=11500):
    left, bottom, right, top = bounds
    width, height = right-left, top-bottom
    x, y = left+anchor[0]*width, bottom+anchor[1]*height
    to_geo = Transformer.from_crs(3088, 4326, always_xy=True)
    to_map = Transformer.from_crs(4326, 3088, always_xy=True)
    geod = Geod(ellps="GRS80")
    lon, lat = to_geo.transform(x, y)
    lon_n, lat_n, _ = geod.fwd(lon, lat, 0, 1000)
    xn, yn = to_map.transform(lon_n, lat_n)
    angle = np.arctan2(xn-x, yn-y)
    rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    for vertices, color in (([[-1500, -2500], [0, 4500], [0, -800]], "black"),
                            ([[0, 4500], [1500, -2500], [0, -800]], "white")):
        ax.add_patch(Polygon(np.asarray(vertices) @ rotation.T + [x, y], facecolor=color, edgecolor="black", linewidth=.65))
    ax.text(x, y+5700, "N", ha="center", va="bottom")
    scale_length_m = float(scale_length_km)*1000
    if scale_length_m <= 0:
        raise ValueError('Scale length must be positive')
    half_length = scale_length_m/2
    lon0, lat0 = to_geo.transform(x-half_length, y-scale_drop_m+4500)
    positions = [0.0]
    for distance in (half_length, scale_length_m):
        longitude, latitude, _ = geod.fwd(lon0, lat0, 90, distance)
        xx, _ = to_map.transform(longitude, latitude)
        positions.append(xx-(x-half_length))
    x0, y0 = x-half_length, y-scale_drop_m
    for i in range(2):
        ax.add_patch(Rectangle((x0+positions[i], y0), positions[i+1]-positions[i], 1400,
                               facecolor="black" if i == 0 else "white", edgecolor="black", linewidth=.65))
    if separate_unit:
        for pos, label, align in zip(positions, ("0", f"{scale_length_km/2:g}", f"{scale_length_km:g}"), ("left", "center", "right")):
            ax.text(x0+pos, y0+2500, label, ha=align, va="bottom")
        ax.annotate("km", xy=(x0+positions[-1], y0+2500), xytext=(3, 0),
                    textcoords="offset points", ha="left", va="bottom")
    else:
        for pos, label in zip(positions, ("0", f"{scale_length_km/2:g}", f"{scale_length_km:g} km")):
            ax.text(x0+pos, y0+2500, label, ha="center", va="bottom")


def bubble_summary(ax, subset, colors):
    """Encode class-conditional percentages by area on a shared, zero-based scale."""
    assert len(subset) == 25
    assert not subset.duplicated(["response_class_id", "mtpi_class_id"]).any()
    values = subset.within_mtpi_class_percent.to_numpy(float)
    assert np.isfinite(values).all() and ((values >= 0) & (values <= 100)).all()
    np.testing.assert_allclose(subset.groupby("mtpi_class_id").within_mtpi_class_percent.sum(), 100)
    x = subset.mtpi_class_id.to_numpy(int)
    y = subset.response_class_id.to_numpy(int)
    dots = ax.scatter(x+.5, y+.5, s=BUBBLE_AREA_PER_PERCENT*values,
                      c=colors[y, x], marker="o", edgecolors="#555D65",
                      linewidths=.35, zorder=3)
    np.testing.assert_allclose(dots.get_sizes(), BUBBLE_AREA_PER_PERCENT*values)
    return dots


def bubble_size_legend(fig):
    ax = fig.add_axes([0, .003, 1, .066])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    title = ax.text(0, .5, "Pixel proportion within mTPI class (%)", ha="left", va="center")
    values = np.array([5., 25., 50.])
    labels = [ax.text(0, .5, f"{value:g}", ha="left", va="center") for value in values]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width_pt = fig.get_figwidth()*72
    text_widths = np.array([text.get_window_extent(renderer).width*72/fig.dpi
                            for text in [title, *labels]])
    radii = (np.sqrt(BUBBLE_AREA_PER_PERCENT*values)+.35)/2
    label_gap, entry_gap, title_gap = 3.5, 12., 12.
    entry_widths = 2*radii+label_gap+text_widths[1:]
    total_width = text_widths[0]+title_gap+entry_widths.sum()+entry_gap*(len(values)-1)
    # Center the full visible group, including the title and numeric labels.
    left = (width_pt-total_width)/2
    title.set_x(left/width_pt)
    cursor = left+text_widths[0]+title_gap
    x = []
    for radius, label, entry_width in zip(radii, labels, entry_widths):
        x.append((cursor+radius)/width_pt)
        label.set_x((cursor+2*radius+label_gap)/width_pt)
        cursor += entry_width+entry_gap
    ax.scatter(x, np.full(3, .5), s=BUBBLE_AREA_PER_PERCENT*values,
               facecolor="#B5BCC2", edgecolor="#555D65", linewidth=.35)
    return ax


def render(root, *, summary_style="matrix", path_overrides=None, publish=True):
    if summary_style not in {"matrix", "bubbles"}:
        raise ValueError(f"Unknown summary style: {summary_style}")
    p = paths(root)
    if path_overrides:
        p.update(path_overrides)
    qa = json.loads((p["out"] / "analysis_QA.json").read_text())
    if not qa["passed"]:
        raise RuntimeError("Analysis has not passed QA.")
    findfont(FontProperties(family="Arial"), fallback_to_default=False)
    font_size = 10 if summary_style == "bubbles" else 8
    height_mm = 150 if summary_style == "bubbles" else 130
    plt.rcParams.update({"font.family": "Arial", "font.size": font_size, "axes.labelsize": font_size,
                         "xtick.labelsize": font_size, "ytick.labelsize": font_size, "legend.fontsize": font_size,
                         "axes.titlesize": font_size, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
                         "savefig.facecolor": "white", "axes.unicode_minus": True})
    p["figures"].mkdir(parents=True, exist_ok=True)
    colors = palette()
    cmap = ListedColormap(colors.reshape(25, 3))
    cmap.set_bad("white", alpha=0)
    counts = pd.read_csv(p["out"] / "source_data/bivariate_class_counts.csv")
    boundary_path = p["base"] / "manuscript_main/base_geometry/study_boundary_epsg3088.geojson"
    boundary = json.loads(boundary_path.read_text(encoding="utf-8"))
    assert "3088" in boundary["crs"]["properties"]["name"]
    polygons = []
    for feature in boundary["features"]:
        geometry = feature["geometry"]
        if geometry["type"] == "Polygon":
            polygons.append(np.array(geometry["coordinates"][0]))
        elif geometry["type"] == "MultiPolygon":
            polygons.extend(np.array(poly[0]) for poly in geometry["coordinates"])
    fig = plt.figure(figsize=(183/25.4, height_mm/25.4))
    axes = []
    for i, (response, title, ylabel) in enumerate((
        ("delta_mean", "VICReg \u2212 Scratch: mean susceptibility", "Mean susceptibility difference"),
        ("delta_sd", "VICReg \u2212 Scratch: prediction SD", "Prediction SD difference"),
    )):
        ax = fig.add_axes([.012+i*.505, (height_mm-73)/height_mm, .477, 67/height_mm]
                          if summary_style == "bubbles" else [.012+i*.505, .447, .477, .515])
        matrix = fig.add_axes([.188+i*.505, 26/height_mm, .307, 46/height_mm] if summary_style == "bubbles"
                              else [.163+i*.505, .094, .322, .294])
        axes.extend([ax, matrix])
        with rasterio.open(p["out"] / f"rasters/{response}_mtpi_bivariate_classes_10m.tif") as src:
            width = 2300
            height = round(width*src.height/src.width)
            classes = src.read(1, out_shape=(height, width), masked=True, resampling=Resampling.nearest)
            bounds = src.bounds
        ax.imshow(classes, origin="upper", extent=[bounds.left, bounds.right, bounds.bottom, bounds.top],
                  cmap=cmap, vmin=-.5, vmax=24.5, interpolation="nearest", rasterized=True)
        for polygon in polygons:
            ax.plot(polygon[:, 0], polygon[:, 1], color="#333333", linewidth=.4)
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_title(f"({chr(97+i)})  {title}", loc="left", pad=4, fontweight="normal")
        cartography(ax, bounds, separate_unit=summary_style == "bubbles")
        subset = counts.loc[counts.response.eq(response)]
        if summary_style == "bubbles":
            bubble_summary(matrix, subset, colors)
            matrix.set_axisbelow(True)
            matrix.grid(color="#E5E8EB", linewidth=.4)
        else:
            for row in subset.itertuples():
                color = colors[row.response_class_id, row.mtpi_class_id]
                luminance = np.dot(color, [.2126, .7152, .0722])
                matrix.add_patch(Rectangle((row.mtpi_class_id, row.response_class_id), 1, 1, facecolor=color, edgecolor="white", linewidth=.55))
                matrix.text(row.mtpi_class_id+.5, row.response_class_id+.5, f"{row.within_mtpi_class_percent:.1f}",
                            ha="center", va="center", color="white" if luminance < .48 else "#111111")
        matrix.set(xlim=(0, 5), ylim=(0, 5))
        matrix.set_xticks(np.arange(5)+.5)
        matrix.set_xticklabels(["Very\nlow", "Low", "Middle", "High", "Very\nhigh"])
        matrix.set_yticks(np.arange(5)+.5)
        matrix.set_yticklabels(DELTA_CLASSES)
        matrix.set_xlabel("mTPI class", labelpad=3)
        matrix.set_ylabel(ylabel, labelpad=5)
        if summary_style == "matrix":
            matrix.set_title("Pixel proportion within mTPI class (%)", pad=4)
        matrix.tick_params(length=0, pad=3)
        for spine in matrix.spines.values():
            spine.set_visible(False)
    if summary_style == "bubbles":
        axes.append(bubble_size_legend(fig))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox
    clipped = []
    visible_text = []
    for axis in axes:
        visible_text.extend([*axis.texts, axis.title, axis._left_title, axis._right_title])
        if axis.axison:
            visible_text.extend([axis.xaxis.label, axis.yaxis.label,
                                 *axis.get_xticklabels(), *axis.get_yticklabels(),
                                 axis.xaxis.get_offset_text(), axis.yaxis.get_offset_text()])
    for obj in visible_text:
        if not obj.get_visible() or not obj.get_text():
            continue
        box = obj.get_window_extent(renderer)
        if box.x0 < canvas.x0-1 or box.x1 > canvas.x1+1 or box.y0 < canvas.y0-1 or box.y1 > canvas.y1+1:
            clipped.append(obj.get_text())
    if clipped:
        raise RuntimeError(f"Text outside canvas: {clipped}")
    if summary_style == "bubbles":
        for axis in (axes[1], axes[3]):
            point_height = axis.get_window_extent(renderer).height/fig.dpi*72/5
            assert np.sqrt(axis.collections[0].get_sizes().max())+.35 < point_height
        texts = [obj for obj in visible_text if obj.get_visible() and obj.get_text()]
        collisions = []
        for index, a in enumerate(texts):
            for b in texts[index+1:]:
                if a.get_window_extent(renderer).overlaps(b.get_window_extent(renderer)):
                    collisions.append((a.get_text(), b.get_text()))
        if collisions:
            raise RuntimeError(f"Text overlap: {collisions}")
    for scale in (1, 2):
        fig.savefig(p["figures"] / f"preview_{scale}00pct.png", dpi=96*scale)
    fig.savefig(p["figures"] / f"{STEM}.png", dpi=300)
    fig.savefig(p["figures"] / f"{STEM}.pdf", dpi=700)
    fig.savefig(p["figures"] / f"{STEM}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    outputs = [file_record(p["figures"] / f"{STEM}.{extension}") for extension in ("png", "pdf", "tiff")]
    plt.close(fig)
    export = []
    for extension in ("png", "tiff"):
        with Image.open(p["figures"] / f"{STEM}.{extension}") as im:
            row = {"format": extension, "pixels": im.size, "dpi": [float(x) for x in im.info["dpi"]], "compression": im.info.get("compression")}
            if extension == "tiff":
                assert im.info.get("compression") == "tiff_lzw"
            export.append(row)
    caption = CAPTION
    if summary_style == "bubbles":
        caption = BUBBLE_CAPTION
    caption += "\n"
    (p["out"] / "caption.txt").write_text(caption, encoding="utf-8")
    dump(p["out"] / "figure_export_QA.json", {"text_clipping": clipped, "font": "Arial", "font_size_pt": font_size,
         "width_mm": 183, "height_mm": height_mm, "bivariate_palette": "Interpolated DkBlue2 3x3 anchors to 5x5",
         "map_display_resampling": "nearest-neighbor categorical display only; statistics use all original 10 m cells",
         "map_embedded_width_px": 2300, "outputs": outputs, "raster_exports": export,
         "summary_style": summary_style,
         "bubble_area_pt2_per_percent": BUBBLE_AREA_PER_PERCENT if summary_style == "bubbles" else None,
         "visual_review_status": "pending human/model visual inspection", "figure_number": 11})
    if publish:
        publish_manuscript(root, caption.strip())
    print(p["figures"] / f"{STEM}.png", flush=True)
