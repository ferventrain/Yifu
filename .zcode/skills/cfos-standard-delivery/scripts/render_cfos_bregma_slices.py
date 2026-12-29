#!/usr/bin/env python
"""Three-column coronal c-Fos local-density figure at requested bregma
positions (xiong left, ci middle, ci - xiong difference right; ten rows).

Uses the same local c-Fos Voxel Density metric as the 3D previews:
local density = G_{sigma}(cFos-positive tissue volume) /
                G_{sigma}(tissue volume)
on the 25-um atlas grid, sigma=100 um, expressed as percent of local tissue.
Here the density field is whole-brain (not restricted to one ROI), because
each panel is a whole coronal section. Standard magma on black; thin cool-grey
atlas region contours are kept as orientation guides; shared scale 0-1.5%.
The difference column is ci minus xiong in percentage points, shown with a
different, dark-centred cyan-blue <-> black <-> red diverging map,
symmetric limits -0.4 to +0.4 percentage points (clipped). Only voxels with
|difference| > 0.20 percentage points show colour; the rest are black. The
shared colour scales are delivered as a separate compact horizontal-bars
image, not drawn on the tall main figure.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import tifffile
import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
from brainglobe_atlasapi.bg_atlas import BrainGlobeAtlas
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import delivery_paths as dp

REPO_DIR = Path(__file__).resolve().parents[4]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))
PROJECT_DIR = dp.project_dir()
PROJECT_ID = dp.project_id()
from render_cfos_region_density_3d import (  # noqa: E402
    ATLAS_BIN_UM3,
    ATLAS_NAME,
    MIN_TISSUE_SUPPORT,
    SIGNAL_NATIVE_VOXEL_UM3,
    TISSUE_COARSE_VOXEL_UM3,
    load_density_inputs,
)
from pipeline_modules.visualization.atlas_slice import (  # noqa: E402
    DEFAULT_BREGMA_INDEX,
    AtlasSliceSpec,
    coordinate_to_index,
)
from pipeline_modules.visualization.slice_heatmap_render import (  # noqa: E402
    render_continuous_signal_slice_rgb,
)

WORK = dp.work_dir() / "bregma_slices_work"
OUT = dp.out_dir() / "02_bregma_heatmaps_10positions"
SLICES = OUT / "slices"
DIFF_VMAX = 0.4
DIFF_THRESHOLD = 0.20
DIFF_CMAP_NAME = "cfos_diff_cyan_red_threshold020"
# Threshold-aware dark-centred diverging map. Norm is linear over [-0.4,+0.4];
# threshold ±0.20 maps to normalized 0.25 and 0.75. Central black band is
# exactly |difference| <= 0.20 pp. Negative ci<xiong = cyan/blue; positive
# ci>xiong = red. No orange/yellow on the positive side.
DIFF_CMAP_STOPS = [
    (0.0, "#7DE3F4"), (0.035, "#31C7E8"), (0.09, "#13A8CF"), (0.15, "#0C70A8"),
    (0.20, "#0A4E7D"), (0.249, "#07365B"), (0.25, "#000000"),
    (0.75, "#000000"), (0.7501, "#5A0B0B"), (0.81, "#981014"), (0.87, "#CE1B1E"),
    (0.92, "#F32B2F"), (0.97, "#FF4545"), (1.0, "#FF6666"),
]
BREGMAS_ROWS = [
    [2.57, 1.93, 0.97, -0.47, -2.03],
    [-2.27, -3.07, -4.23, -5.63, -6.47],
]
BREGMAS = [v for row in BREGMAS_ROWS for v in row]  # top -> bottom row-major order
ORDER = dp.sample_names()
if len(ORDER) != 2:
    raise RuntimeError("cfos standard bregma figure requires exactly two samples (first = left/middle, second = right).")
FIRST, SECOND = ORDER
DIFF_KEY = f"difference_{SECOND}_minus_{FIRST}"
DIFF_LABEL = f"{SECOND} − {FIRST} difference"
RES = 25.0
SIGMA_UM = 100.0
SIGMA_VOX = SIGMA_UM / RES
VMAX = 1.5
DPI = 150
SCALE = 4
CONTOUR_COLOR = "#EAF0F6"
OUTLINE_COLOR = "#FFFFFF"
CONTOUR_WIDTH = 1.15
OUTLINE_WIDTH = 1.80


def make_diff_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(DIFF_CMAP_NAME, DIFF_CMAP_STOPS)


def fmt_mm(v: float, signed: bool = True) -> str:
    return f"{v:+.2f}".replace("-", "−") if signed else f"{v:.2f}"


def token_mm(v: float) -> str:
    return ("p" if v >= 0 else "m") + f"{abs(v):.2f}"


def global_density(sample: str, atlas: BrainGlobeAtlas) -> tuple[np.ndarray, dict, np.ndarray]:
    """Whole-brain local density %, shape (AP, DV, ML), float32; stats; valid mask."""
    signal, tissue = load_density_inputs(sample)
    signal_frac = signal.astype(np.float64) * (SIGNAL_NATIVE_VOXEL_UM3 / ATLAS_BIN_UM3)
    tissue_frac = tissue.astype(np.float64) * (TISSUE_COARSE_VOXEL_UM3 / ATLAS_BIN_UM3)
    num = gaussian_filter(signal_frac, sigma=SIGMA_VOX, truncate=4.0, mode="constant", cval=0.0)
    den = gaussian_filter(tissue_frac, sigma=SIGMA_VOX, truncate=4.0, mode="constant", cval=0.0)
    density = np.zeros(signal.shape, dtype=np.float32)
    valid = (atlas.annotation > 0) & (den >= MIN_TISSUE_SUPPORT)
    density[valid] = (num[valid] / den[valid] * 100.0).astype(np.float32)
    vals = density[atlas.annotation > 0]
    pos = vals[vals > 0]
    stats = {
        "sample": sample,
        "density_unit": "percent of local tissue volume",
        "sigma_um": SIGMA_UM,
        "signal_native_voxel_volume_um3": SIGNAL_NATIVE_VOXEL_UM3,
        "tissue_coarse_voxel_volume_um3": TISSUE_COARSE_VOXEL_UM3,
        "atlas_bin_volume_um3": ATLAS_BIN_UM3,
        "min_local_tissue_support": MIN_TISSUE_SUPPORT,
        "valid_voxels": int(valid.sum()),
        "annotation_voxels": int((atlas.annotation > 0).sum()),
        "positive_voxels": int(pos.size),
        "weighted_global_ratio_percent": float(signal[atlas.annotation > 0].sum() * SIGNAL_NATIVE_VOXEL_UM3
                                               / (tissue[atlas.annotation > 0].sum() * TISSUE_COARSE_VOXEL_UM3) * 100.0),
        "local_density_positive_percentiles": {
            str(q): float(np.percentile(pos, q)) for q in (0, 1, 5, 25, 50, 75, 90, 95, 99, 99.5, 99.9, 99.99, 100)
        },
    }
    return density, stats, valid


def pane_rgb(density_ap_dv_ml: np.ndarray, labels_dv_ap_ml: np.ndarray, ap_idx: int) -> np.ndarray:
    # Density is (AP, DV, ML); select AP and keep the native (DV, ML) raster.
    signal_slice = np.ascontiguousarray(density_ap_dv_ml[ap_idx, :, :], dtype=np.float32)
    if signal_slice.shape != labels_dv_ap_ml.shape[0:1] + labels_dv_ap_ml.shape[2:3]:
        raise AssertionError("slice shape mismatch")
    label_slice = labels_dv_ap_ml[:, ap_idx, :]
    return render_continuous_signal_slice_rgb(
        signal_slice, label_slice,
        vmin=0.0, vmax=VMAX, cmap_name="magma",
        pixel_scale=SCALE, supersample=2, contour_smooth=2.0,
        line_width=CONTOUR_WIDTH, brain_outline_width=OUTLINE_WIDTH,
        show_region_contours=True, background="black",
        contour_color=CONTOUR_COLOR, brain_outline_color=OUTLINE_COLOR,
    )


def diff_pane_rgb(diff_ap_dv_ml: np.ndarray, labels_dv_ap_ml: np.ndarray, ap_idx: int) -> np.ndarray:
    """Reproducible diverging-colour panel for ci minus xiong (percentage points)."""
    signal_slice = np.ascontiguousarray(diff_ap_dv_ml[ap_idx, :, :], dtype=np.float32)
    label_slice = labels_dv_ap_ml[:, ap_idx, :]
    return render_continuous_signal_slice_rgb(
        signal_slice, label_slice,
        vmin=-DIFF_VMAX, vmax=DIFF_VMAX, cmap_name=DIFF_CMAP_NAME,
        pixel_scale=SCALE, supersample=2, contour_smooth=2.0,
        line_width=CONTOUR_WIDTH, brain_outline_width=OUTLINE_WIDTH,
        show_region_contours=True, background="black",
        contour_color=CONTOUR_COLOR, brain_outline_color=OUTLINE_COLOR,
    )


def write_overview(panels: dict[str, list[np.ndarray]], crop: tuple[int, int, int, int]) -> tuple[Path, Path]:
    """Three columns (xiong, ci, ci−xiong) x ten rows.

    No colorbar is drawn in this tall main panel figure (user request:
    color scales are delivered as a separate compact image, see
    write_color_scales). Colours still follow the shared scales defined by
    VMAX/DIFF_VMAX/DIFF_THRESHOLD.
    """
    import matplotlib.pyplot as plt
    # pixels of cropped native slice image (before final display scaling)
    ph, pw = panels[FIRST][0].shape[:2]
    W, H = 2550, 5450
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor="black")
    left0, panel_w, gap = 230, 690, 42
    top0, row_gap = 100, 18
    panel_h = int(round(panel_w * ph / pw))
    fig.text((left0 - 24) / W, 1 - 45 / H, "Bregma", color="#D7DEE7",
             fontsize=13.2, ha="right", va="center")
    display_columns = [(FIRST, FIRST), (SECOND, SECOND), (DIFF_KEY, DIFF_LABEL)]
    for col, (key, label) in enumerate(display_columns):
        x0 = left0 + col * (panel_w + gap)
        fig.text((x0 + panel_w / 2) / W, 1 - 45 / H, label, color="#F2F5F8",
                 fontsize=18.5, fontweight="bold", ha="center", va="center")
        for row, v in enumerate(BREGMAS):
            y0 = top0 + row * (panel_h + row_gap)
            ax = fig.add_axes([x0 / W, 1 - (y0 + panel_h) / H, panel_w / W, panel_h / H])
            ax.imshow(panels[key][row], interpolation="lanczos")
            ax.set_axis_off(); ax.set_facecolor("black")
            if col == 0:
                fig.text((left0 - 24) / W, 1 - (y0 + panel_h / 2) / H, fmt_mm(v) + " mm",
                         color="#EEF2F6", fontsize=13.2, ha="right", va="center")
    # Fresh filename (noscale) avoids stale image previews cached under the old name.
    png = OUT / f"{PROJECT_ID}_cfos_local_density_bregma_slices_with_difference_3columns_noscale.png"
    pdf = png.with_suffix(".pdf")
    fig.savefig(png, dpi=DPI, facecolor="black", edgecolor="none")
    fig.savefig(pdf, format="pdf", dpi=DPI, facecolor="black", edgecolor="none",
                metadata={"Title": f"{PROJECT_ID} c-Fos local density coronal sections, {FIRST}, {SECOND} and {SECOND}-{FIRST} difference"})
    plt.close(fig)
    return png, pdf


def write_color_scales() -> tuple[Path, Path]:
    """Compact stand-alone colour-scale image: two short HORIZONTAL bars.

    Left: magma local c-Fos density 0-1.5%.
    Right: ci−xiong difference, symmetric ±0.4 pp, central pure-black band
    for |difference|<=0.20 pp, cyan/blue below and red above.
    This keeps both scales off the tall main figure while preserving a
    single shared legend for each colour system.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    W, H = 2100, 600
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor="black")
    bar_top, bar_h, bar_w = 205, 52, 760
    left_x, right_x = 105, 1135
    ink = "#EDF1F5"
    # titles above the two horizontal bars
    lc = left_x + bar_w / 2
    fig.text(lc / W, 1 - 58 / H, "Local c-Fos density", color=ink, fontsize=15.0,
             fontweight="bold", ha="center", va="center")
    fig.text(lc / W, 1 - 96 / H, "(% of local tissue volume)", color="#BCC8D5", fontsize=13.0,
             ha="center", va="center")
    rc = right_x + bar_w / 2
    fig.text(rc / W, 1 - 56 / H, f"{DIFF_LABEL} (percentage points)", color=ink,
             fontsize=15.0, fontweight="bold", ha="center", va="center")
    fig.text(rc / W, 1 - 94 / H, "colour shown only for |Δ| > 0.20 pp; black = |Δ| ≤ 0.20 pp or invalid",
             color="#BCC8D5", fontsize=11.7, ha="center", va="center")
    bottom = (H - (bar_top + bar_h)) / H
    cax1 = fig.add_axes([left_x / W, bottom, bar_w / W, bar_h / H])
    cb1 = fig.colorbar(ScalarMappable(norm=Normalize(0.0, VMAX), cmap="magma"), cax=cax1, orientation="horizontal")
    cb1.set_ticks([0.0, 0.3, 0.6, 0.9, 1.2, 1.5])
    cb1.set_ticklabels(["0.0", "0.3", "0.6", "0.9", "1.2", "1.5"])
    cb1.outline.set_edgecolor("#C5CFD9"); cb1.outline.set_linewidth(0.8)
    cb1.ax.tick_params(colors=ink, labelsize=12.0, width=0.7, length=4, pad=5)
    cax2 = fig.add_axes([right_x / W, bottom, bar_w / W, bar_h / H])
    cb2 = fig.colorbar(ScalarMappable(norm=Normalize(-DIFF_VMAX, DIFF_VMAX), cmap=make_diff_cmap()),
                       cax=cax2, orientation="horizontal")
    cb2.set_ticks([-0.4, -0.2, 0.0, 0.2, 0.4])
    cb2.set_ticklabels(["−0.4", "−0.2", "0.0", "+0.2", "+0.4"])
    cb2.outline.set_edgecolor("#C5CFD9"); cb2.outline.set_linewidth(0.8)
    cb2.ax.tick_params(colors=ink, labelsize=12.0, width=0.7, length=4, pad=5)
    # direction labels below the ticks of the difference bar
    fig.text((right_x + 8) / W, 1 - 352 / H, f"{SECOND} < {FIRST}", color="#31C7E8",
             fontsize=12.3, ha="left", va="center")
    fig.text((right_x + bar_w - 8) / W, 1 - 352 / H, f"{SECOND} > {FIRST}", color="#FF5555",
             fontsize=12.3, ha="right", va="center")
    png = OUT / f"{PROJECT_ID}_bregma_color_scales.png"
    pdf = png.with_suffix(".pdf")
    fig.savefig(png, dpi=DPI, facecolor="black", edgecolor="none")
    fig.savefig(pdf, format="pdf", dpi=DPI, facecolor="black", edgecolor="none",
                metadata={"Title": f"{PROJECT_ID} stand-alone colour scales for bregma coronal heatmaps"})
    plt.close(fig)
    return png, pdf


def main() -> int:
    matplotlib.colormaps.register(make_diff_cmap(), name=DIFF_CMAP_NAME)
    atlas = BrainGlobeAtlas(ATLAS_NAME, check_latest=False)
    labels_dv_ap_ml = np.asarray(atlas.annotation.transpose(1, 0, 2))
    for d in (OUT, SLICES / FIRST, SLICES / SECOND, SLICES / DIFF_KEY, OUT / "source_data"):
        d.mkdir(parents=True, exist_ok=True)
    specs = []
    for row_idx, v in enumerate(BREGMAS, 1):
        sp = AtlasSliceSpec(plane="coronal", coordinate_system="bregma-mm", coordinate=float(v),
                            atlas_resolution_um=RES, bregma_index=tuple(DEFAULT_BREGMA_INDEX))
        idx = int(coordinate_to_index(sp, tuple(labels_dv_ap_ml.shape)))
        realized = float((DEFAULT_BREGMA_INDEX[1] - idx) * RES / 1000.0)
        specs.append({"row": row_idx, "input_list_row": 1 if row_idx <= 5 else 2,
                      "bregma_mm": v, "display": fmt_mm(v) + " mm", "atlas_AP_index": idx,
                      "realized_bregma_mm": realized, "token": token_mm(v)})
    # common crop of the brain silhouette across the 10 selected AP planes
    union = np.zeros(labels_dv_ap_ml.shape[0:1] + labels_dv_ap_ml.shape[2:3], dtype=bool)
    for sp in specs:
        union |= labels_dv_ap_ml[:, sp["atlas_AP_index"], :] > 0
    yy, xx = np.where(union)
    y0, y1 = max(0, int(yy.min()) - 8), min(labels_dv_ap_ml.shape[0], int(yy.max()) + 9)
    x0, x1 = max(0, int(xx.min()) - 8), min(labels_dv_ap_ml.shape[2], int(xx.max()) + 9)
    crop = (y0, y1, x0, x1)
    print("common crop DV rows, ML cols:", crop, "shape", (y1 - y0, x1 - x0))
    panels: dict[str, list[np.ndarray]] = {FIRST: [], SECOND: [], DIFF_KEY: []}
    summaries = {}
    densities: dict[str, np.ndarray] = {}
    valids: dict[str, np.ndarray] = {}
    for sample in ORDER:
        print(f"[{sample}] computing whole-brain local density...", flush=True)
        dens_ap_dv_ml, stats, valid = global_density(sample, atlas)
        densities[sample] = dens_ap_dv_ml
        valids[sample] = valid
        summaries[sample] = stats
        sd = OUT / "source_data"
        (sd / f"{sample}_density_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        for sp in specs:
            rgb = pane_rgb(dens_ap_dv_ml, labels_dv_ap_ml, sp["atlas_AP_index"])
            # crop in native pixels (after SCALE) to the same atlas window for all slices/samples
            rgb_c = np.ascontiguousarray(rgb[y0 * SCALE:y1 * SCALE, x0 * SCALE:x1 * SCALE])
            panels[sample].append(rgb_c)
            path = SLICES / sample / f"{PROJECT_ID}_{sample}_bregma_{sp['token']}mm.png"
            from PIL import Image
            Image.fromarray(rgb_c).save(path, optimize=True)
            print(f"  {sp['display']} APidx={sp['atlas_AP_index']} -> {path.name} {rgb_c.shape[1]}x{rgb_c.shape[0]}", flush=True)
    # ci minus xiong local density (percentage points); both estimates must be valid
    both_valid = valids[FIRST] & valids[SECOND]
    diff_raw = np.zeros_like(densities[FIRST], dtype=np.float32)
    diff_raw[both_valid] = (densities[SECOND][both_valid] - densities[FIRST][both_valid]).astype(np.float32)
    dv = diff_raw[both_valid]
    absdv = np.abs(dv)
    print(f"[difference] {SECOND} − {FIRST}: both-valid voxels={int(both_valid.sum())}; mean={dv.mean():+.5f} pp; SD={dv.std():.5f} pp", flush=True)
    diff_summary = {
        "definition": f"{SECOND} local cFos density minus {FIRST} local cFos density at the same atlas voxel, percentage points",
        "unit": "percentage points (of local tissue volume)",
        "both_valid_voxels": int(both_valid.sum()),
        "invalid_voxels_zero": int((~both_valid).sum()),
        "mean_percentage_points": float(dv.mean()),
        "sd_percentage_points": float(dv.std()),
        "fraction_positive_ci_higher": float((dv > 0).mean()),
        "fraction_negative_xiong_higher": float((dv < 0).mean()),
        "signed_percentiles_percentage_points": {str(q): float(np.percentile(dv, q)) for q in (0, 0.5, 1, 2.5, 5, 10, 25, 50, 75, 90, 95, 97.5, 99, 99.5, 99.9, 100)},
        "abs_percentiles_percentage_points": {str(q): float(np.percentile(absdv, q)) for q in (50, 75, 90, 95, 97.5, 99, 99.5, 99.9, 99.99, 100)},
        "symmetric_display_limit": DIFF_VMAX,
        "fraction_clipped_beyond_display_limit": float((absdv > DIFF_VMAX).mean()),
        "display_threshold_abs_percentage_points": DIFF_THRESHOLD,
        "color_shown_rule": f"only |{SECOND} − {FIRST}| > threshold is coloured; all other voxels are black",
        "fraction_both_valid_above_display_threshold": float((absdv > DIFF_THRESHOLD).mean()),
        "fraction_both_valid_at_or_below_display_threshold": float((absdv <= DIFF_THRESHOLD).mean()),
        "per_slice": [],
    }
    for sp in specs:
        idx = sp["atlas_AP_index"]
        sl_mask = both_valid[idx]
        dd = diff_raw[idx][sl_mask]
        row = {"bregma_mm": sp["bregma_mm"], "atlas_AP_index": idx, "both_valid_voxels": int(sl_mask.sum()),
               "mean_percentage_points": float(dd.mean()), "sd_percentage_points": float(dd.std()),
               "signed_p0.5": float(np.percentile(dd, 0.5)), "signed_p50": float(np.percentile(dd, 50)),
               "signed_p99.5": float(np.percentile(dd, 99.5)),
               "abs_p99": float(np.percentile(np.abs(dd), 99)),
               "abs_max": float(np.abs(dd).max()),
               "fraction_clipped_beyond_display_limit": float((np.abs(dd) > DIFF_VMAX).mean()),
               "fraction_above_display_threshold": float((np.abs(dd) > DIFF_THRESHOLD).mean())}
        diff_summary["per_slice"].append(row)
    (OUT / "source_data" / f"difference_{SECOND}_minus_{FIRST}_stats.json").write_text(json.dumps(diff_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    diff_display = np.zeros_like(diff_raw, dtype=np.float32)
    shown = both_valid & (np.abs(diff_raw) > DIFF_THRESHOLD)
    diff_display[shown] = diff_raw[shown]
    print(f"[difference] threshold |{SECOND} − {FIRST}| > {DIFF_THRESHOLD:.2f} pp: coloured voxels={int(shown.sum())} / both-valid {int(both_valid.sum())} = {shown.sum()/both_valid.sum()*100:.2f}%", flush=True)
    for sp in specs:
        rgb = diff_pane_rgb(diff_display, labels_dv_ap_ml, sp["atlas_AP_index"])
        rgb_c = np.ascontiguousarray(rgb[y0 * SCALE:y1 * SCALE, x0 * SCALE:x1 * SCALE])
        panels[DIFF_KEY].append(rgb_c)
        path = SLICES / DIFF_KEY / f"{PROJECT_ID}_{SECOND}_minus_{FIRST}_bregma_{sp['token']}mm.png"
        from PIL import Image
        Image.fromarray(rgb_c).save(path, optimize=True)
        print(f"  [{SECOND} − {FIRST}] {sp['display']} APidx={sp['atlas_AP_index']} -> {path.name} {rgb_c.shape[1]}x{rgb_c.shape[0]}", flush=True)
    png, pdf = write_overview(panels, crop)
    scales_png, scales_pdf = write_color_scales()
    # index CSV + metadata
    with (OUT / "bregma_slice_index.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(specs[0].keys())); w.writeheader(); w.writerows(specs)
    meta = {
        "figure": png.name, "pdf": pdf.name, "figure_pixels": [2550, 5450],
        "main_figure_contains_colorbars": False,
        "color_scales_figure": scales_png.name,
        "color_scales_pdf": scales_pdf.name,
        "color_scales_figure_pixels": [2100, 600],
        "color_scales_layout": "separate compact image: two short horizontal bars side by side; left magma density 0-1.5%, right symmetric difference -0.4..+0.4 pp with black band for |Δ|<=0.20; extends above and below red/cyan direction labels",
        "columns_left_to_right": [FIRST, SECOND, DIFF_LABEL], "rows_top_to_bottom": BREGMAS,
        "input_rows": BREGMAS_ROWS,
        "atlas": ATLAS_NAME, "atlas_resolution_um": RES, "bregma_reference_DV_AP_ML_index": list(DEFAULT_BREGMA_INDEX),
        "slice_positions": specs,
        "sigma_um": SIGMA_UM, "display_color": "standard magma (unmodified)",
        "display_vmin_percent": 0.0, "display_vmax_percent": VMAX,
        "display_gamma": 1.0, "background": "#000000",
        "difference_column": {
            "key": DIFF_KEY, "definition": f"{SECOND} minus {FIRST} local cFos density, percentage points",
            "vmin_percentage_points": -DIFF_VMAX, "vmax_percentage_points": DIFF_VMAX,
            "clipped_outside_symmetric_limits": True, "cmap_name": DIFF_CMAP_NAME,
            "cmap_stops": [[float(p), c] for p, c in DIFF_CMAP_STOPS],
            "negative_ci_lower": "cyan/blue", "zero": "#000000", "positive_ci_higher": "red",
            "only_voxels_valid_in_both_samples_are_shown": True,
            "display_threshold_abs_percentage_points": DIFF_THRESHOLD,
            "display_rule": f"only both-valid voxels with |{SECOND} − {FIRST}| > {DIFF_THRESHOLD:.2f} percentage points show colour; all other voxels are black",
            "fraction_both_valid_above_threshold": float((absdv > DIFF_THRESHOLD).mean()),
            "fraction_both_valid_at_or_below_threshold": float((absdv <= DIFF_THRESHOLD).mean()),
            "colorbar": "in separate color_scales figure (not in the tall main figure): one shared symmetric horizontal bar for the whole difference column; ticks −0.4,−0.2,0.0,+0.2,+0.4 pp",
        },
        "density_colorbar": f"in separate color_scales figure (not in the tall main figure): one shared horizontal magma bar for {FIRST} and {SECOND} columns; 0–1.5% local tissue volume",
        "metric": "whole-brain local cFos density = Gaussian_sigma(cFos-positive tissue volume)/Gaussian_sigma(local tissue volume), percent of local tissue volume",
        "minimum_local_tissue_support": MIN_TISSUE_SUPPORT,
        "contours": {"show_region_contours": True, "region_contour_color": CONTOUR_COLOR, "region_contour_width": CONTOUR_WIDTH,
                     "brain_outline_color": OUTLINE_COLOR, "brain_outline_width": OUTLINE_WIDTH,
                     "note": "clearly visible light atlas region boundaries (1.15 pt) and bright outer brain outline (1.80 pt) for anatomical orientation; not a whole-brain 3D shell"},
        "native_render_pixel_scale": SCALE, "atlas_crop_rows_DV_y0_y1": [y0, y1], "atlas_crop_cols_ML_x0_x1": [x0, x1],
        "per_slice_raw_png": f"slices/<sample>/{PROJECT_ID}_<sample>_bregma_<p/m value>mm.png; difference slices in slices/{DIFF_KEY}/{PROJECT_ID}_{SECOND}_minus_{FIRST}_bregma_<p/m value>mm.png",
        "per_sample_density_summary": summaries,
        "difference_summary_file": "source_data/difference_ci_minus_xiong_stats.json",
    }
    (OUT / "figure_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", png, png.stat().st_size)
    print("wrote", pdf, pdf.stat().st_size)
    print("wrote", scales_png, scales_png.stat().st_size)
    print("wrote", scales_pdf, scales_pdf.stat().st_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
