#!/usr/bin/env python
"""Compose the 2×11 3D region heatmap matrix.

Rows: two samples, xiong (top) and ci (bottom).
Columns: 11 user-named brain regions, left to right.
Only the region names, the two sample row names and ONE right-side colourbar
shared by both rows are drawn. No figure title, subtitle, per-cell colourbar
or other explanatory text. Both rows use the same absolute density scale.
Each cell is the unannotated standard-magma 3D render (black background,
only that region's translucent outline; no whole-brain outline).
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import delivery_paths as dp

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from PIL import Image


SRC = dp.region_preview_dir()
OUT = dp.out_dir() / "03_region_3D_heatmap_matrix"
SAMPLES = dp.sample_names()
PROJECT_ID = dp.project_id()
REGIONS = [
    ("Isocortex", "Isocortex"),
    ("OLF", "Olfactory areas"),
    ("HPF", "Hippocampal formation"),
    ("CTXsp", "Cortical subplate"),
    ("Striatum", "Striatum"),
    ("Pallidum", "Pallidum"),
    ("TH", "Thalamus"),
    ("HY", "Hypothalamus"),
    ("MB", "Midbrain"),
    ("HB", "Hindbrain"),
    ("CB", "Cerebellum"),
]
DPI = 150
W, H = 5550, 780


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor="black")
    left0, panel_w, gap = 220, 430, 14
    top0, row_gap = 62, 12
    panel_h = panel_w * 1350.0 / 1800.0
    # region names above columns (shared by the two sample rows)
    for col, (key, label) in enumerate(REGIONS):
        x0 = left0 + col * (panel_w + gap)
        fig.text((x0 + panel_w / 2) / W, 1 - 34 / H, label, color="#F1F4F7",
                 fontsize=13.0, ha="center", va="center")
    # xiong top row, ci bottom row
    for row, sample in enumerate(SAMPLES):
        y0 = top0 + row * (panel_h + row_gap)
        fig.text((left0 - 24) / W, 1 - (y0 + panel_h / 2) / H, sample,
                 color="#F2F5F8", fontsize=17.5, fontweight="bold", ha="right", va="center")
        for col, (key, label) in enumerate(REGIONS):
            x0 = left0 + col * (panel_w + gap)
            ax = fig.add_axes([x0 / W, 1 - (y0 + panel_h) / H, panel_w / W, panel_h / H])
            im = Image.open(SRC / f"{sample}_{key}_localdensity_raw.png").convert("RGB")
            ax.imshow(im, interpolation="lanczos")
            ax.set_axis_off()
            ax.set_facecolor("black")
    # ONE shared colour scale for both rows (identical absolute 0-1.5% scale
    # already used when the 22 raw cells were rendered).
    cbar_x, cbar_w, cbar_bottom, cbar_h = 5220, 22, 61, 657
    cax = fig.add_axes([cbar_x / W, cbar_bottom / H, cbar_w / W, cbar_h / H])
    cb = fig.colorbar(ScalarMappable(norm=Normalize(0.0, 1.5), cmap="magma"), cax=cax)
    cb.set_ticks([0.0, 0.3, 0.6, 0.9, 1.2, 1.5])
    cb.set_ticklabels(["0.0", "0.3", "0.6", "0.9", "1.2", "1.5"])
    cb.outline.set_edgecolor("#C5CFD9")
    cb.outline.set_linewidth(0.8)
    cb.ax.tick_params(colors="#EDF1F5", labelsize=12.0, width=0.7, length=4)
    cb.set_label("Local c-Fos density (% of local tissue volume)", color="#EDF1F5",
                 fontsize=12.5, labelpad=12)
    png = OUT / f"{PROJECT_ID}_3D_region_heatmap_matrix_2x11.png"
    pdf = png.with_suffix(".pdf")
    fig.savefig(png, dpi=DPI, facecolor="black", edgecolor="none")
    fig.savefig(pdf, format="pdf", dpi=DPI, facecolor="black", edgecolor="none",
                metadata={"Title": f"{PROJECT_ID} 3D region heatmap matrix 2x11"})
    plt.close(fig)
    with Image.open(png) as im:
        im.convert("RGB").save(png, optimize=True, dpi=(DPI, DPI))
    print("wrote", png, png.stat().st_size, f"({W}, {H})")
    print("wrote", pdf, pdf.stat().st_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
