#!/usr/bin/env python
"""Prepare quantity-proportional cfos point clouds for 3D brainrender.

For each sample:
  * read the standard cfos result workbook (Level_0 root Signal Count);
  * use the same sampling fraction 1/50 for both brains:
        N_points = round(root Signal Count / 50)
    so the number of rendered dots is proportional to the original cfos
    Signal Count, not capped to a fixed number per brain;
  * draw atlas-voxel locations with probability proportional to the
    atlas-space count of cfos-positive native voxels (from the existing
    warp_mask_zarr_to_atlas_points count volume);
  * assign each dot the colour of its top-level atlas division.
"""

from __future__ import annotations

import csv
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import tifffile
from brainglobe_atlasapi.bg_atlas import BrainGlobeAtlas
from openpyxl import load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parent))
import delivery_paths as dp

PROJECT_DIR = dp.project_dir()
WORK_DIR = dp.brainrender_work()
ATLAS_NAME = "allen_mouse_25um"
RESOLUTION_UM = 25.0
SAMPLING_DIVISOR = 50            # same fraction (1/50 = 2%) in xiong and ci
BASE_SEED = 20261222

# 10 grey-matter divisions (the nine user-specified divisions + CB so that
# the whole grey matter is covered) and a neutral Other group for fiber
# tracts / ventricular systems / the few parent-level labels.
GROUP_ORDER = [
    "Isocortex (ISO)", "OLF", "HPF", "CTXsp", "CNU",
    "TH", "HY", "MB", "HB", "CB", "Other",
]
GROUP_COLORS = {
    # Harmonious low-chroma series: Paul Tol's "muted" colour-blind-safe
    # palette, with each colour mixed 25% toward white so the 10 divisions
    # read clearly as small dots on a black background while sharing one
    # quiet, even tonal family. The neutral cool grey is the supplementary
    # Other group (fiber tracts + VS).
    "Isocortex (ISO)": "#A6D9F2",  # Tol muted blue (lightened 25%)
    "OLF": "#E6D999",              # Tol muted sand
    "HPF": "#73BFB2",              # Tol muted teal
    "CTXsp": "#6659A6",            # Tol muted indigo
    "CNU": "#B2B266",              # Tol muted olive
    "TH": "#D98C99",               # Tol muted rose
    "HY": "#A65980",               # Tol muted wine
    "MB": "#4C9966",               # Tol muted green
    "HB": "#BF73B2",               # Tol muted orchid
    "CB": "#E6E6E6",               # Tol muted pale grey
    "Other": "#7F8794",            # neutral cool grey
}
MAJOR_ACRONYMS = {
    "Isocortex (ISO)": ("Isocortex", 315),
    "OLF": ("OLF", 698),
    "HPF": ("HPF", 1089),
    "CTXsp": ("CTXsp", 703),
    "CNU": ("CNU", 623),
    "TH": ("TH", 549),
    "HY": ("HY", 1097),
    "MB": ("MB", 313),
    "HB": ("HB", 1065),
    "CB": ("CB", 512),
}
OTHER_ACRONYMS = ("fiber tracts", "VS")
SAMPLE_NAMES = dp.sample_names()
_SAMPLE_DIRS = dp.sample_dirs()
# Two brains share the same 1/50 sampling fraction. Seeds are pinned so the
# rendered bodies are reproducible; each brain is independent (not paired dots).
SAMPLES = {
    name: {
        "dir": _SAMPLE_DIRS[name],
        "seed": BASE_SEED + i,
    }
    for i, name in enumerate(SAMPLE_NAMES)
}


def find_workbook(sample_dir: Path) -> Path:
    """The standard stats workbook lives under <sample_dir>/results/."""
    results = sample_dir / "results"
    hits = sorted(results.glob("*_brain_distribution_stats.xlsx"))
    if not hits:
        raise FileNotFoundError(
            f"No *_brain_distribution_stats.xlsx in {results}; run the standard cFos analysis first "
            "(or make the workbook available there)."
        )
    if len(hits) > 1:
        # Prefer the canonical single workbook; if multiple, require explicit choice.
        raise RuntimeError(f"Multiple stats workbooks in {results}: {[p.name for p in hits]}; keep one standard workbook.")
    return hits[0]



def make_group_lookup(atlas: BrainGlobeAtlas) -> tuple[np.ndarray, dict[int, int]]:
    """Return code per annotation label (index = label id); codes index GROUP_ORDER."""
    max_label = int(atlas.annotation.max())
    lookup = np.zeros(max_label + 1, dtype=np.uint8)  # 0 = outside atlas label 0
    code_by_group: dict[int, int] = {}
    for i, group in enumerate(GROUP_ORDER, start=1):
        if group == "Other":
            continue
        ac, major_id = MAJOR_ACRONYMS[group]
        hits = [lid for lid, s in atlas.structures.items()
                if major_id in s.get("structure_id_path", []) and lid <= max_label]
        for lid in hits:
            lookup[lid] = i
        code_by_group[i] = i
    other_hits = [lid for lid, s in atlas.structures.items()
                  if lid <= max_label and lid > 0 and lookup[lid] == 0]
    for lid in other_hits:
        lookup[lid] = len(GROUP_ORDER)  # Other
    return lookup, code_by_group


def read_root_counts(workbook_path: Path) -> tuple[int, int, int]:
    wb = load_workbook(workbook_path, read_only=True, data_only=True)
    ws = wb["Level_0"]
    rows = list(ws.iter_rows(values_only=True))
    hdr = list(rows[0])
    ic = hdr.index("Signal Count")
    iv = hdr.index("Signal Voxels")
    it = hdr.index("Total Voxels")
    rec = next(r for r in rows[1:] if str(r[hdr.index("Name")]).strip().lower().startswith("root,"))
    wb.close()
    return int(rec[ic]), int(rec[iv]), int(rec[it])


def sample_one(sample: str, atlas: BrainGlobeAtlas, lookup: np.ndarray) -> dict:
    spec = SAMPLES[sample]
    sample_dir = spec["dir"]
    workbook_path = find_workbook(sample_dir)
    root_signal_count, root_signal_voxels, root_total_voxels = read_root_counts(workbook_path)
    volume_path = sample_dir / "visualization" / "cfos_atlas_count.tiff"
    if not volume_path.is_file():
        raise FileNotFoundError(f"Missing atlas-space c-Fos count volume: {volume_path}")
    volume = tifffile.imread(volume_path)
    if volume.ndim != 3 or tuple(volume.shape) != (320, 528, 456):
        raise AssertionError(f"unexpected atlas count volume shape {volume.shape}")
    # volume is (DV, AP, ML) in BrainGlobe coordinates.
    # annotation is (AP, DV, ML); transpose view to the volume axis order.
    group_codes = lookup[atlas.annotation.transpose(1, 0, 2)]
    weights = volume.astype(np.float64, copy=False)
    label0_weight = float(weights[group_codes == 0].sum())
    weights = np.where(group_codes > 0, weights, 0.0)
    total_weight = float(weights.sum())
    positive_bins = int(np.count_nonzero(weights > 0))
    n_points = int(round(root_signal_count / SAMPLING_DIVISOR))
    if n_points >= positive_bins:
        raise AssertionError("sampling target must be smaller than number of positive atlas bins")

    # Systematic PPS without replacement: every positive bin has inclusion
    # probability proportional to its cfos-positive voxel count. The maximum
    # single-bin weight is much smaller than total_weight / n_points here.
    flat = weights.ravel()
    cumulative = np.cumsum(flat)
    step = total_weight / n_points
    rng = np.random.default_rng(spec["seed"])
    offset = float(rng.uniform(0.0, step))
    positions = offset + step * np.arange(n_points, dtype=np.float64)
    flat_idx = np.searchsorted(cumulative, positions, side="right")
    if flat_idx[-1] >= flat.size:
        raise AssertionError("systematic PPS index out of range")
    # No duplicates expected because max(weight) << step.
    unique_flat = np.unique(flat_idx)
    if len(unique_flat) != len(flat_idx):
        raise AssertionError("systematic PPS produced duplicate bins")
    iz, iy, ix = np.unravel_index(flat_idx, volume.shape)  # DV, AP, ML indices
    codes = group_codes[iz, iy, ix].astype(np.uint8)
    groups = np.array(GROUP_ORDER, dtype=object)[codes - 1]
    colors = np.array([GROUP_COLORS[g] for g in groups])
    # Small sub-bin jitter: each sampled point represents cfos signal within
    # one 25-um atlas voxel; jitter stays inside that voxel.
    jitter_ap = rng.uniform(-0.35, 0.35, n_points) * RESOLUTION_UM
    jitter_dv = rng.uniform(-0.35, 0.35, n_points) * RESOLUTION_UM
    jitter_ml = rng.uniform(-0.35, 0.35, n_points) * RESOLUTION_UM
    ap = (iy.astype(np.float64) + 0.5) * RESOLUTION_UM + jitter_ap
    dv = (iz.astype(np.float64) + 0.5) * RESOLUTION_UM + jitter_dv
    ml = (ix.astype(np.float64) + 0.5) * RESOLUTION_UM + jitter_ml
    points = np.column_stack([ap, dv, ml])

    out_dir = WORK_DIR / sample
    out_dir.mkdir(parents=True, exist_ok=True)
    # Full-precision arrays for rendering.
    np.savez_compressed(out_dir / "points_for_render.npz",
                        points=points, colors=colors, groups=groups,
                        atlas_ap_index=iy, atlas_dv_index=iz, atlas_ml_index=ix)
    # Compressed human-readable table (same rows; no jitter randomness needed to read figures).
    csv_path = out_dir / f"{sample}_points_downsampled.csv.gz"
    with gzip.open(csv_path, "wt", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["x_ap_um", "y_dv_um", "z_ml_um", "atlas_ap_index",
                         "atlas_dv_index", "atlas_ml_index", "group", "color_hex"])
        for i in range(n_points):
            writer.writerow([f"{points[i,0]:.3f}", f"{points[i,1]:.3f}", f"{points[i,2]:.3f}",
                             int(iy[i]), int(iz[i]), int(ix[i]), groups[i], colors[i]])
    counts = Counter(groups.tolist())
    summary = {
        "sample": sample,
        "atlas": ATLAS_NAME,
        "atlas_resolution_um": RESOLUTION_UM,
        "root_signal_count": root_signal_count,
        "root_signal_voxels": root_signal_voxels,
        "root_total_voxels": root_total_voxels,
        "sampling_fraction": 1.0 / SAMPLING_DIVISOR,
        "sampling_divisor": SAMPLING_DIVISOR,
        "n_points": n_points,
        "points_to_root_signal_count": n_points / root_signal_count,
        "xiong_to_ci_npoint_ratio": None,
        "volume_source": str(volume_path),
        "volume_total_weight": float(volume.astype(np.float64).sum()),
        "volume_label0_weight_excluded": label0_weight,
        "sampling_weight_total": total_weight,
        "positive_atlas_bins": positive_bins,
        "max_bin_weight": float(flat.max()),
        "systematic_step_weight": step,
        "seed": spec["seed"],
        "n_points_by_group": {g: int(counts.get(g, 0)) for g in GROUP_ORDER},
        "points_csv_gz": str(csv_path),
        "points_npz": str(out_dir / "points_for_render.npz"),
    }
    return summary


def main() -> int:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    atlas = BrainGlobeAtlas(ATLAS_NAME, check_latest=False)
    lookup, _ = make_group_lookup(atlas)
    summaries = {}
    for sample in SAMPLES:
        summaries[sample] = sample_one(sample, atlas, lookup)
    a, b = SAMPLE_NAMES[0], SAMPLE_NAMES[1]
    r = summaries[a]["n_points"] / summaries[b]["n_points"]
    src = summaries[a]["root_signal_count"] / summaries[b]["root_signal_count"]
    summaries[a]["xiong_to_ci_npoint_ratio"] = r
    summaries[b]["xiong_to_ci_npoint_ratio"] = r
    payload = {
        "method": "common fraction 1/50 of root Signal Count; systematic PPS sampling of atlas bins proportional to warped cfos-positive voxel count; 25-um bin-centre coordinates with uniform sub-bin jitter +/-8.75 um",
        "direction_of_quantity_ratio": f"{a} / {b}",
        "xiong_to_ci_npoint_ratio": r,
        "xiong_to_ci_root_signal_count_ratio": src,
        "sample_order": list(SAMPLE_NAMES),
        "group_order": GROUP_ORDER,
        "group_colors": GROUP_COLORS,
        "major_acronyms": {g: MAJOR_ACRONYMS[g][0] for g in MAJOR_ACRONYMS},
        "other_acronyms": list(OTHER_ACRONYMS),
        "samples": summaries,
    }
    (WORK_DIR / "point_sampling_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
