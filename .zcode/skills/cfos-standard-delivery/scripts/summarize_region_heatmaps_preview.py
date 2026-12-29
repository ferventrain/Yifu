#!/usr/bin/env python
"""Contact sheets + numeric summary for the 2-sample x 11-region preview."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import delivery_paths as dp

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from PIL import Image
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


DIR = dp.region_preview_dir()
PROJECT_ID = dp.project_id()
REGIONS = ["Isocortex", "OLF", "HPF", "CTXsp", "Striatum", "Pallidum", "TH", "HY", "MB", "HB", "CB"]
DISPLAY = {
    "Isocortex": "Isocortex", "OLF": "OLF · Olfactory areas", "HPF": "HPF · Hippocampal formation",
    "CTXsp": "CTXsp · Cortical subplate", "Striatum": "Striatum", "Pallidum": "Pallidum",
    "TH": "TH · Thalamus", "HY": "HY · Hypothalamus", "MB": "MB · Midbrain",
    "HB": "HB · Hindbrain", "CB": "CB · Cerebellum",
}


def contact_sheet(sample: str, files: list[dict]) -> Path:
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"]})
    fig = plt.figure(figsize=(16.0, 10.7), dpi=180, facecolor="black")
    fig.text(0.022, 0.973, f"{sample} · local c-Fos density · 11 brain regions",
             color="white", fontsize=22, fontweight="bold", va="top", ha="left")
    fig.text(0.022, 0.925,
             "Standard magma · shared absolute colour scale 0–1.5% of local tissue volume · 3D Gaussian σ = 100 µm · straight anterior view",
             color="#B8C0C9", fontsize=11.5, va="top", ha="left")
    gs = fig.add_gridspec(nrows=3, ncols=4, left=0.025, right=0.895, top=0.865, bottom=0.04,
                          wspace=0.06, hspace=0.26)
    for i, region in enumerate(REGIONS):
        ax = fig.add_subplot(gs[i // 4, i % 4])
        ax.imshow(Image.open(DIR / f"{sample}_{region}_localdensity_raw.png").convert("RGB"),
                  interpolation="lanczos")
        ax.set_facecolor("black")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"{i + 1:02d}  {DISPLAY[region]}", color="#EDF1F5", fontsize=13.5,
                     pad=6, fontweight="normal")
    spare = fig.add_subplot(gs[2, 3])
    spare.set_axis_off()
    spare.set_facecolor("black")
    spare.text(0.04, 0.55,
               "Same absolute colour scale\nfor all regions and both samples.\n\n"
               "Colour-clipped at 1.5%:\nvery low-density regions (CB)\nappear dark by design.",
               color="#9FADBA", fontsize=11.2, va="center", ha="left", linespacing=1.55)
    cax = fig.add_axes([0.923, 0.105, 0.014, 0.755])
    cb = fig.colorbar(ScalarMappable(norm=Normalize(0.0, 1.5), cmap="magma"), cax=cax)
    cb.outline.set_edgecolor("#AEB7C2"); cb.outline.set_linewidth(0.8)
    cb.ax.tick_params(colors="#E8ECF2", labelsize=11, width=0.7, length=4)
    cb.set_label("Local c-Fos density (% of local tissue volume)", color="#E8ECF2", fontsize=11.5, labelpad=11)
    out = DIR / f"overview_{sample}_11regions.png"
    fig.savefig(out, dpi=180, facecolor="black", edgecolor="none")
    plt.close(fig)
    print("wrote", out)
    return out


def summary_csv_xlsx(files: list[dict]) -> None:
    qs = ["0", "1", "5", "25", "50", "75", "90", "95", "99", "99.5", "99.9", "100"]
    fields = ["sample", "region_user_label", "atlas_structure_name", "atlas_acronym", "atlas_structure_id",
              "atlas_voxels_in_region", "voxels_with_density_estimate", "valid_fraction", "sigma_um",
              "weighted_global_region_density_percent", "local_density_percent_mean"]
    fields += [f"local_density_percent_p{q}" for q in qs]
    rows = []
    for j in files:
        qd = j["local_density_percent_quantiles"]
        r = {**{k: j[k] for k in fields if k in j},
             **{f"local_density_percent_p{p}": qd[p] for p in qs}}
        r["valid_fraction"] = j["voxels_with_density_estimate"] / j["atlas_voxels_in_region"]
        rows.append(r)
    with (DIR / "region_heatmap_density_summary.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(rows)
    wb = Workbook(); ws = wb.active; ws.title = "区域局部密度统计"
    ws.append(fields)
    for r in rows: ws.append([r[k] for k in fields])
    header_fill = PatternFill("solid", fgColor="2F3337")
    for c in ws[1]:
        c.fill = header_fill; c.font = Font(name="Arial", bold=True, color="FFFFFF", size=9)
        c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
    ws.freeze_panes = "A2"; ws.auto_filter.ref = ws.dimensions; ws.row_dimensions[1].height = 34
    for i, wdt in enumerate([9, 15, 22, 12, 10, 18, 19, 13, 10, 25, 22] + [15] * len(qs), 1):
        ws.column_dimensions[get_column_letter(i)].width = wdt
    for row in ws.iter_rows(min_row=2):
        for cell in row: cell.font = Font(name="Arial", size=9)
    for r in range(2, ws.max_row + 1):
        ws.cell(r, 8).number_format = "0.0%"
        for col in [10, 11] + list(range(12, 12 + len(qs))):
            ws.cell(r, col).number_format = "0.0000"
    ws2 = wb.create_sheet("图件与口径")
    ws2.append(["item", "value"])
    for row in [
        ("samples", "xiong (n=1), ci (n=1); 22 annotated preview PNGs + 22 raw PNGs + 22 JSONs"),
        ("rois", "; ".join(f"{i+1}. {DISPLAY[r]}" for i, r in enumerate(REGIONS))),
        ("local cFos density", "Gaussian_sigma(cFos-positive tissue volume inside ROI, only ROI) / Gaussian_sigma(local tissue volume inside ROI); percent of local tissue volume"),
        ("Gaussian sigma", "100 um (4 atlas voxels)"),
        ("tissue volume source", "ch0_brain_mask_dl.zarr (4x-downsampled mask, native grid 7.2x7.2x8.0um) warped with the same registration to atlas: tissue_atlas_count_4x.tiff"),
        ("signal volume source", "warped cFos-positive native voxel counts cfos_atlas_count.tiff (native voxel 1.8x1.8x2.0um)"),
        ("minimum tissue support", "0.05 local tissue volume fraction; excludes very thin boundary slivers only (voxel coverage 96.5-100%)"),
        ("display colour", "standard magma (unmodified), opaque positive volume; black background #000000"),
        ("display colour range", "0 to 1.5 percent local tissue volume for ALL regions and both samples; values above clipped"),
        ("display gamma", "1.0 (RGB linear in density/vmax); no alpha modification"),
        ("volume rendering", "MIP, positive volume alpha 1.0; zero outside ROI transparent"),
        ("outline", "only the selected ROI's BrainGlobe mesh, light cool-grey #C3CBD6, alpha 0.18; NO whole-brain root outline"),
        ("camera", "straight anterior view, dorsal up; perspective FOV 30 deg; frame fitted per ROI bounding sphere margin 1.20"),
        ("output size", "raw and annotated PNG 1800x1350; annotated adds only right-side magma colourbar, no title"),
    ]: ws2.append(list(row))
    for c in ws2[1]: c.fill = header_fill; c.font = Font(name="Arial", bold=True, color="FFFFFF", size=10)
    ws2.column_dimensions["A"].width = 27; ws2.column_dimensions["B"].width = 140
    for row in ws2.iter_rows(min_row=2):
        for c in row: c.font = Font(name="Arial", size=9); c.alignment = Alignment(wrap_text=True, vertical="top")
    wb.save(DIR / "region_heatmap_density_summary.xlsx")
    print("wrote summary csv/xlsx rows", len(rows))


def main() -> int:
    files = []
    for sample in ("xiong", "ci"):
        for region in REGIONS:
            p = DIR / f"{PROJECT_ID}_{sample}_{region}_cfos_local_density_preview.json"
            files.append(json.loads(p.read_text(encoding="utf-8")))
    files.sort(key=lambda j: (["xiong", "ci"].index(j["sample"]), REGIONS.index(j["region_user_label"])))
    summary_csv_xlsx(files)
    for sample in ("xiong", "ci"):
        contact_sheet(sample, [j for j in files if j["sample"] == sample])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
