#!/usr/bin/env python
"""Standard cfos whole-brain 3D triptych: three views + colour legend only.

No title, subtitle, sample count, alpha/footer or any other text is drawn.
The legend maps the 11 translucent region groups / dot colours (Tol muted set).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import delivery_paths as dp

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image


WORK = dp.brainrender_work()
VIEWS = WORK / "final_views"
OUT = dp.out_dir() / "01_wholebrain_3D_triptych"
PROJECT_ID = dp.project_id()
SAMPLES = dp.sample_names()
SUMMARY = json.loads((WORK / "point_sampling_summary.json").read_text(encoding="utf-8"))

W_IN, H_IN, DPI = 24.0, 10.0, 200
BG = "#000000"
WHITE = "#F1F4F7"
VIEW_ORDER = [("top", "Superior"), ("left", "Left"), ("bottom", "Inferior")]
LEGEND_LABELS = {
    "Isocortex (ISO)": "Isocortex (ISO)", "OLF": "OLF", "HPF": "HPF", "CTXsp": "CTXsp",
    "CNU": "CNU", "TH": "TH", "HY": "HY", "MB": "MB", "HB": "HB", "CB": "CB",
    "Other": "Other (fiber tracts + VS)",
}


def compose(sample: str) -> tuple[Path, Path]:
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI, facecolor=BG)
    panel_w = 0.31
    panel_h = panel_w * W_IN * (2400.0 / 3200.0) / H_IN
    bottom = 0.365
    xs = [0.02, 0.345, 0.67]
    for x, (view, _) in zip(xs, VIEW_ORDER):
        ax = fig.add_axes([x, bottom, panel_w, panel_h])
        ax.imshow(Image.open(VIEWS / f"{sample}_{view}.png").convert("RGB"),
                  interpolation="lanczos")
        ax.set_axis_off()
        ax.set_facecolor(BG)
    names = list(LEGEND_LABELS)
    hexes = SUMMARY["group_colors"]
    handles = [
        Line2D([0], [0], linestyle="none", marker="o", markersize=12.5,
               markerfacecolor=hexes[n], markeredgecolor=hexes[n], markeredgewidth=0,
               label=LEGEND_LABELS[n])
        for n in names
    ]
    # Two left-to-right rows: first six, then five (matplotlib fills columns first).
    order = [0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5]
    fig.legend([handles[i] for i in order], [handles[i].get_label() for i in order],
               loc="lower center", bbox_to_anchor=(0.5, 0.095), ncol=6, frameon=False,
               fontsize=14.0, labelcolor=WHITE, handlelength=1.0, handletextpad=0.42,
               columnspacing=1.15, borderaxespad=0.0)
    OUT.mkdir(parents=True, exist_ok=True)
    png = OUT / f"{PROJECT_ID}_{sample}_wholebrain_3D_triptych.png"
    pdf = png.with_suffix(".pdf")
    fig.savefig(png, dpi=DPI, facecolor=BG, edgecolor="none")
    fig.savefig(pdf, format="pdf", dpi=DPI, facecolor=BG, edgecolor="none",
                metadata={"Title": f"{sample} whole-brain cfos 3D triptych: superior, left, inferior"})
    plt.close(fig)
    with Image.open(png) as im:
        rgb = im.convert("RGB")
    rgb.save(png, format="PNG", optimize=True, dpi=(DPI, DPI))
    return png, pdf


def main() -> int:
    for sample in SAMPLES:
        png, pdf = compose(sample)
        print("wrote", png, png.stat().st_size, Image.open(png).size)
        print("wrote", pdf, pdf.stat().st_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
