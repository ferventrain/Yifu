#!/usr/bin/env python
"""Regional 3D local c-Fos density heatmap (brainrender/vedo), preview-capable.

Local density = locally smoothed c-Fos-positive tissue volume fraction:
    numerator   = Gaussian_sigma( warped cFos+ native voxel volume in atlas bin )
    denominator = Gaussian_sigma( warped brain-mask coarse voxel volume in atlas bin )
both restricted to the selected BrainGlobe region (official hierarchy).
Only the selected region's translucent outline and its internal magma
volume heatmap are shown; the whole-brain root shell is never added.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from functools import lru_cache
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import delivery_paths as dp

import numpy as np
import tifffile
from brainglobe_atlasapi.bg_atlas import BrainGlobeAtlas
from scipy.ndimage import gaussian_filter

import matplotlib

matplotlib.use("Agg")
from matplotlib import colormaps


PROJECT_DIR = dp.project_dir()
PROJECT_ID = dp.project_id()
ATLAS_NAME = "allen_mouse_25um"
ATLAS_VOXEL_UM = 25.0
ATLAS_BIN_UM3 = ATLAS_VOXEL_UM ** 3
SIGNAL_NATIVE_VOXEL_UM3 = 1.8 * 1.8 * 2.0      # 6.48 um3
TISSUE_COARSE_VOXEL_UM3 = 7.2 * 7.2 * 8.0       # 414.72 um3
RAW_WORK = dp.work_dir() / "region_heatmap_work"
PREVIEW_DIR = dp.region_preview_dir()
# Initial-preview style: standard magma RGB colormap, opaque positive volume,
# on a black background. Zero/non-region stays transparent; no custom alpha
# modification of magma is applied.
MAGMA_ALPHA_STOPS = [(0.0, 0.0), (1e-5, 1.0), (1.0, 1.0)]
MIN_TISSUE_SUPPORT = 0.05  # require >=5% local tissue support for a density estimate

# Exact user-facing names -> BrainGlobe Allen structure names.
REGION_NAMES = {
    "Isocortex": "Isocortex",
    "OLF": "Olfactory areas",
    "HPF": "Hippocampal formation",
    "CTXsp": "Cortical subplate",
    "Striatum": "Striatum",
    "Pallidum": "Pallidum",
    "TH": "Thalamus",
    "HY": "Hypothalamus",
    "MB": "Midbrain",
    "HB": "Hindbrain",
    "CB": "Cerebellum",
}


def region_mask(atlas: BrainGlobeAtlas, user_region: str) -> tuple[np.ndarray, int, str]:
    name = REGION_NAMES[user_region]
    hits = [k for k, s in atlas.structures.items()
            if isinstance(k, int) and s.get("name") == name]
    if len(hits) != 1:
        raise KeyError(f"expected one atlas structure named {name!r}, got {hits}")
    rid = int(hits[0])
    acronym = atlas.structures[rid]["acronym"]
    # get_structure_descendants returns acronyms in this atlas version.
    desc = atlas.get_structure_descendants(rid)
    ids = [rid] + [int(atlas.structures[a]["id"]) for a in desc]
    mask = np.isin(atlas.annotation, ids)
    return mask, rid, acronym


@lru_cache(maxsize=4)
def load_density_inputs(sample: str) -> tuple[np.ndarray, np.ndarray]:
    """Cached atlas-space (AP, SI, LR) signal-count and tissue-count volumes."""
    sample_dir = dp.sample_dirs()[sample]
    signal_path = sample_dir / "visualization" / "cfos_atlas_count.tiff"
    tissue_path = sample_dir / "visualization" / "tissue_atlas_count_4x.tiff"
    if not signal_path.is_file():
        raise FileNotFoundError(f"Missing atlas-space c-Fos count volume: {signal_path}")
    if not tissue_path.is_file():
        raise FileNotFoundError(f"Missing atlas-space tissue volume: {tissue_path}")
    signal = tifffile.imread(signal_path).astype(np.float32)     # SI, AP, LR
    tissue = tifffile.imread(tissue_path).astype(np.float32)
    if signal.shape != tissue.shape or signal.shape != (320, 528, 456):
        raise ValueError(f"unexpected volumes: signal {signal.shape}, tissue {tissue.shape}")
    # Convert to the BrainGlobe (AP, SI, LR) grid used by the mesh.
    signal = np.transpose(signal, (1, 0, 2))
    tissue = np.transpose(tissue, (1, 0, 2))
    return signal, tissue


def compute_local_density(atlas: BrainGlobeAtlas, sample: str, region: str,
                          sigma_um: float = 100.0):
    mask, rid, acr = region_mask(atlas, region)
    signal, tissue = load_density_inputs(sample)
    sigma_vox = float(sigma_um) / ATLAS_VOXEL_UM
    pad = int(np.ceil(4.0 * sigma_vox)) + 1
    idx = np.where(mask)
    sl = tuple(slice(max(0, int(axis.min()) - pad), min(mask.shape[j], int(axis.max()) + pad + 1))
               for j, axis in enumerate(idx))
    m = mask[sl]
    sig_frac = signal[sl].astype(np.float64) * (SIGNAL_NATIVE_VOXEL_UM3 / ATLAS_BIN_UM3)
    tis_frac = tissue[sl].astype(np.float64) * (TISSUE_COARSE_VOXEL_UM3 / ATLAS_BIN_UM3)
    # Normalized local convolution: both numerator and denominator see only
    # tissue inside this region. Their ratio is the local positive-volume
    # fraction, comparable to the workbook's regional Voxel Density.
    num = gaussian_filter(sig_frac * m, sigma=sigma_vox, mode="constant", cval=0.0)
    den = gaussian_filter(tis_frac * m, sigma=sigma_vox, mode="constant", cval=0.0)
    ratio_crop = np.zeros_like(num, dtype=np.float32)
    # Guard the ratio near the mask surface: if the smoothed local tissue
    # support is tiny, a tiny interpolated signal count would create spurious
    # "hot" boundary speckles. Require >=5% local tissue support.
    valid = m & (den >= MIN_TISSUE_SUPPORT)
    ratio_crop[valid] = (num[valid] / den[valid]).astype(np.float32)
    # IMPORTANT: re-embed the cropped calculation into the full atlas grid
    # at its original (AP, SI, LR) location so the vedo volume and the
    # BrainGlobe region mesh share the exact same world coordinates.
    ratio_full = np.zeros(mask.shape, dtype=np.float32)
    ratio_full[sl] = ratio_crop
    density_percent = ratio_full * 100.0
    vals = ratio_crop[m] * 100.0
    stats = {
        "sample": sample,
        "region_user_label": region,
        "atlas_structure_name": atlas.structures[rid]["name"],
        "atlas_acronym": acr,
        "atlas_structure_id": rid,
        "atlas_voxels_in_region": int(mask.sum()),
        "sigma_um": float(sigma_um),
        "sigma_atlas_voxels": sigma_vox,
        "density_definition": "local c-Fos-positive tissue volume fraction = Gaussian_sigma(warped Signal-Voxel volume, only inside region) / Gaussian_sigma(warped tissue-mask volume, only inside region)",
        "units": "percent of local tissue volume",
        "signal_native_voxel_volume_um3": SIGNAL_NATIVE_VOXEL_UM3,
        "tissue_coarse_voxel_volume_um3": TISSUE_COARSE_VOXEL_UM3,
        "atlas_bin_volume_um3": ATLAS_BIN_UM3,
        "weighted_global_region_density_percent": float(signal[mask].sum() * SIGNAL_NATIVE_VOXEL_UM3
                                                       / (tissue[mask].sum() * TISSUE_COARSE_VOXEL_UM3) * 100.0),
        "local_density_percent_quantiles": {
            q: float(np.percentile(vals, q)) for q in (0, 1, 5, 25, 50, 75, 90, 95, 99, 99.5, 99.9, 100)
        },
        "local_density_percent_mean": float(vals.mean()),
        "valid_positive_fraction": float((vals > 0).mean()),
        "min_local_tissue_support_for_density": MIN_TISSUE_SUPPORT,
        "voxels_inside_region": int(m.sum()),
        "voxels_with_density_estimate": int(valid.sum()),
    }
    return density_percent, mask, rid, acr, stats


def region_shell_mesh(atlas: BrainGlobeAtlas, rid: int, color: str = "#C3CBD6", alpha: float = 0.18):
    """Smooth BrainGlobe mesh of the selected structure only (no root mesh)."""
    import vedo
    meshio_mesh = atlas.mesh_from_structure(str(rid))
    verts = np.asarray(meshio_mesh.points, dtype=np.float32)
    faces = np.vstack([c.data for c in meshio_mesh.cells if c.type == "triangle"]).astype(np.int64)
    mesh = vedo.Mesh([verts, faces])
    mesh.color(color)
    mesh.alpha(float(alpha))
    return mesh, verts


def camera_for(verts: np.ndarray, az_hint: float = 180.0, el_hint: float = 0.0,
               fov_deg: float = 30.0, margin: float = 1.20):
    """Perspective camera framing the region's bounding sphere.

    Default az=180, el=0: straight anterior-to-posterior view (front view),
    camera on the anterior side (+AP points posterior in BrainGlobe), dorsal
    up; no oblique rotation.
    """
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    center = (lo + hi) / 2.0
    # use actual vertex-radius around bbox center; robust for the clipped mesh.
    radius = float(np.linalg.norm(verts - center, axis=1).max())
    dist = radius * margin / np.sin(np.radians(fov_deg / 2.0))
    az, el = np.radians(az_hint), np.radians(el_hint)
    direction = np.array([np.cos(el) * np.cos(az), -np.sin(el), np.cos(el) * np.sin(az)])
    pos = center + dist * direction
    viewup = (0.0, -1.0, 0.0)
    return tuple(float(x) for x in pos), tuple(float(x) for x in center), viewup, dict(
        az_deg=az_hint, el_deg=el_hint, bbox_center_xyz_um=[float(x) for x in center],
        bounding_sphere_radius_um=radius, distance_um=float(dist), fov_deg=fov_deg,
        camera_xyz_um=list(map(float, pos)), viewup=list(viewup),
    )


def render_density(density_percent, atlas: BrainGlobeAtlas, rid: int, output: Path,
                   *, vmax_percent: float, power: float = 1.0,
                   window=(1800, 1350), outline_alpha: float = 0.18,
                   az_deg: float = 180.0, el_deg: float = 0.0):
    import vedo
    # Same volume-rendering recipe as repo volume_heatmap_3d.render_heatmap.
    normalized = np.clip(density_percent / float(vmax_percent), 0.0, 1.0) ** float(power)
    volume = vedo.Volume(np.ascontiguousarray(normalized, dtype=np.float32), spacing=(ATLAS_VOXEL_UM,) * 3)
    cmap = colormaps["magma"]
    anchors = [(round(float(x), 3), tuple(float(v) for v in cmap(x)[:3])) for x in np.linspace(0.0, 1.0, 9)]
    volume.color(anchors)
    # Standard (unmodified) magma colours, full opacity for the selected
    # region's positive volume, black background. Zero outside the selected
    # region stays transparent; no whole-brain/root mesh.
    volume.alpha(MAGMA_ALPHA_STOPS)
    volume.mode(1)  # maximum intensity projection = local density along rays
    # Initial-preview light cool-grey outline: only the selected region shape.
    shell, verts = region_shell_mesh(atlas, rid, color="#C3CBD6", alpha=outline_alpha)
    pos, focal, viewup, cam_meta = camera_for(verts, az_deg, el_deg)
    plt = vedo.Plotter(offscreen=True, size=window, bg="black")
    plt.show(volume, shell, "", interactive=False, axes=0,
             camera=dict(pos=pos, focalPoint=focal, viewup=viewup))
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.screenshot(str(output))
    return cam_meta


def annotate_preview(raw_png: Path, out_png: Path, vmax_percent: float):
    """Add only a magma colourbar (no title, no region label inside pixels)."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    from PIL import Image
    img = Image.open(raw_png).convert("RGB")
    w, h = img.size
    fig = plt.figure(figsize=(w / 200.0, h / 200.0), dpi=200, facecolor="black")
    # image occupies the left part; a slim colourbar on the right with labels.
    ax = fig.add_axes([0.0, 0.0, 0.87, 1.0])
    ax.imshow(np.asarray(img), interpolation="lanczos")
    ax.set_axis_off()
    cax = fig.add_axes([0.895, 0.18, 0.018, 0.64])
    sm = ScalarMappable(norm=Normalize(vmin=0.0, vmax=float(vmax_percent)), cmap="magma")
    cb = fig.colorbar(sm, cax=cax, orientation="vertical")
    cb.outline.set_edgecolor("#AEB7C2")
    cb.outline.set_linewidth(0.8)
    cb.ax.tick_params(colors="#E3E8EF", labelsize=12, width=0.7, length=4)
    cb.set_label("Local c-Fos density  (% of local tissue volume)", color="#E8ECF2", fontsize=13, labelpad=12)
    fig.savefig(out_png, dpi=200, facecolor="black", edgecolor="none")
    plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--sample", default="xiong")
    p.add_argument("--region", default="Striatum",
                   help="Region key from the user's 11-region list, or 'all'.")
    p.add_argument("--sigma_um", type=float, default=100.0)
    p.add_argument("--vmax_percent", type=float, default=1.5)
    p.add_argument("--power", type=float, default=1.0)
    p.add_argument("--out_dir", default=str(PREVIEW_DIR))
    p.add_argument("--raw_name", default="")
    p.add_argument("--final_name", default="")
    p.add_argument("--az_deg", type=float, default=180.0)
    p.add_argument("--el_deg", type=float, default=0.0)
    p.add_argument("--outline_alpha", type=float, default=0.18)
    p.add_argument("--window", default="1800,1350")
    p.add_argument("--no_colorbar", action="store_true")
    args = p.parse_args()
    atlas = BrainGlobeAtlas(ATLAS_NAME, check_latest=False)
    batch = args.region.lower() == "all"
    if batch:
        regions = list(REGION_NAMES)
        if args.final_name or args.raw_name:
            p.error("--final_name/--raw_name can only be used for a single region")
    else:
        if args.region not in REGION_NAMES:
            p.error(f"unknown region {args.region!r}; choose one of {list(REGION_NAMES)} or 'all'")
        regions = [args.region]
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    win = tuple(int(x) for x in args.window.split(","))
    all_stats = []
    for region in regions:
        print(f"[{args.sample} · {region}] computing local density sigma={args.sigma_um} um ...", flush=True)
        density, mask, rid, acr, stats = compute_local_density(atlas, args.sample, region, args.sigma_um)
        label = region if batch else acr
        base = args.final_name or f"{PROJECT_ID}_{args.sample}_{label}_cfos_local_density_preview"
        raw_stem = args.raw_name or f"{args.sample}_{label}_localdensity_raw"
        raw = out_dir / f"{raw_stem}.png"
        final = out_dir / f"{base}.png"
        cam_meta = render_density(density, atlas, rid, raw, vmax_percent=args.vmax_percent,
                                  power=args.power, window=win, outline_alpha=args.outline_alpha,
                                  az_deg=args.az_deg, el_deg=args.el_deg)
        if args.no_colorbar:
            raw.replace(final)
        else:
            annotate_preview(raw, final, args.vmax_percent)
        stats.update({
            "rendered_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "display_vmax_percent": args.vmax_percent,
            "display_power": args.power,
            "display_color_clip": f"values > {args.vmax_percent}% are clipped to the magma maximum",
            "colorbar": "magma, 0 to display_vmax_percent",
            "background": "#000000",
            "whole_brain_root_shown": False,
            "outline_only": "selected BrainGlobe region mesh; light cool-grey #C3CBD6 translucent shell (initial preview style)",
            "outline_alpha": args.outline_alpha,
            "colormap": "standard magma (unmodified RGB); opaque positive volume; black background",
            "volume_mode": "mip with standard magma colours",
            "volume_alpha_stops": [list(x) for x in MAGMA_ALPHA_STOPS],
            "camera": dict(cam_meta, view="straight anterior (front) view; dorsal up; no oblique tilt"),
            "raw_render": str(raw) if raw.exists() else None,
            "final_preview": str(final),
        })
        (out_dir / f"{base}.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        all_stats.append(stats)
        print(json.dumps({k: stats[k] for k in ("atlas_structure_name", "atlas_acronym", "weighted_global_region_density_percent", "display_vmax_percent")}, ensure_ascii=False), flush=True)
        print("wrote", final, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
