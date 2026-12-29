#!/usr/bin/env python
"""Render the proportional-downsampled cfos point clouds in brainrender.

One scene per sample is constructed (11 translucent atlas region groups +
per-point colours matching their region), then exported from three cameras:
superior/top, left lateral, and inferior/bottom. Black background, no axes.
This is a project-local wrapper around the existing brainrender helpers;
the repository modules are imported, not modified.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import delivery_paths as dp

REPO_DIR = Path(__file__).resolve().parents[4]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from brainrender import settings  # noqa: E402
from brainglobe_atlasapi.bg_atlas import BrainGlobeAtlas  # noqa: E402

from pipeline_modules.visualization.render_points_brainrender import (  # noqa: E402
    RegionGroup,
    apply_camera_params,
    configure_brainrender,
    install_lighting_controls,
    load_region_groups,
    render_points_scene,
    save_scene_screenshot,
)


WORK_DIR = dp.brainrender_work()
DEFAULT_OUT = WORK_DIR / "final_views"
ATLAS_NAME = "allen_mouse_25um"
FOV_DEG = 30.0
ASPECT = 1600.0 / 1200.0  # brainrender offscreen plotter is 1600 x 1200


def camera_dict(center: np.ndarray, direction: np.ndarray, viewup: tuple[float, ...],
                distance: float, label: str) -> dict:
    direction = np.asarray(direction, dtype=np.float64)
    direction = direction / np.linalg.norm(direction)
    pos = center + direction * distance
    return {
        "name": label,
        "pos": [float(v) for v in pos],
        "focal_point": [float(v) for v in center],
        "viewup": [float(v) for v in viewup],
        "distance": float(distance),
        "clipping_range": [100.0, 100000.0],
        "view_angle": FOV_DEG,
    }


def fit_distance(horizontal_extent: float, vertical_extent: float, margin: float = 1.08) -> float:
    """Minimum perspective distance so both screen extents fit 1600x1200."""
    tan_half = np.tan(np.radians(FOV_DEG) / 2.0)
    visible_v_over_d = 2.0 * tan_half
    visible_h_over_d = visible_v_over_d * ASPECT
    return float(max(vertical_extent * margin / visible_v_over_d,
                     horizontal_extent * margin / visible_h_over_d))


def build_cameras(atlas: BrainGlobeAtlas) -> dict[str, dict]:
    root = atlas.root_mesh().points
    lo, hi = root.min(axis=0), root.max(axis=0)
    raw_center = (lo + hi) / 2.0
    # brainrender applies diag(1, 1, -1, 1) to every actor mesh when it is
    # added (brainglobe-atlasapi axis-orientation correction), including the
    # Points actor. Cameras therefore live in this transformed world frame:
    # raw ML (z) is sign-flipped; AP (x) and DV (y) are unchanged.
    center = np.array([raw_center[0], raw_center[1], -raw_center[2]], dtype=np.float64)
    ext = hi - lo  # AP(x), DV(y), ML(z)
    cams = {}
    # Superior/top: camera above dorsal surface (DV negative side), looking
    # along +DV; view-up points anterior (negative AP): anterior at image top.
    cams["top"] = camera_dict(center, (0.0, -1.0, 0.0), (-1.0, 0.0, 0.0),
                              fit_distance(ext[2], ext[0], margin=1.16), "top_superior")
    # Left lateral: raw atlas ML high = anatomical left; after brainrender's
    # z sign flip the left side is at negative world z. Camera on that side
    # looking toward the midline; dorsal (world -DV/y) is up.
    cams["left"] = camera_dict(center, (0.0, 0.0, -1.0), (0.0, -1.0, 0.0),
                               fit_distance(ext[0], ext[1], margin=1.22), "left_lateral")
    # Inferior/bottom: camera below the ventral surface (DV positive side)
    # looking along -DV; anterior remains at image top.
    cams["bottom"] = camera_dict(center, (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0),
                                 fit_distance(ext[2], ext[0], margin=1.20), "bottom_inferior")
    for cam in cams.values():
        cam["window_size"] = [1600, 1200]
        cam["projection"] = "perspective"
        cam["fov_deg"] = FOV_DEG
        cam["world_frame"] = "brainrender-transformed (AP=x, DV=y, ML=-z; atlas z sign flipped on actor addition)"
    return cams


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--samples", default="xiong,ci")
    p.add_argument("--views", default="top,left,bottom")
    p.add_argument("--out_dir", default=str(DEFAULT_OUT))
    p.add_argument("--point_radius", type=float, default=30.0)
    p.add_argument("--point_alpha", type=float, default=0.98)
    p.add_argument("--region_alpha", type=float, default=0.14)
    p.add_argument("--shader_style", default="glossy")
    p.add_argument("--light_intensity", type=float, default=1.05)
    p.add_argument("--ambient", type=float, default=0.24)
    p.add_argument("--screenshot_scale", type=int, default=2)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    samples = [s.strip() for s in args.samples.split(",") if s.strip()]
    views = [v.strip() for v in args.views.split(",") if v.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    atlas = BrainGlobeAtlas(ATLAS_NAME, check_latest=False)
    cameras = build_cameras(atlas)
    asset = Path(__file__).resolve().parent.parent / "assets" / "region_groups_cfos_3d.json"
    target = WORK_DIR / "region_groups_cfos_3d.json"
    target.write_text(asset.read_text(encoding="utf-8"), encoding="utf-8")
    groups_by_name = load_region_groups(target)
    groups = list(groups_by_name.values())

    configure_brainrender(
        background="black", root_alpha=0.04, show_axes=False, offscreen=True,
        shader_style=args.shader_style, root_color=[0.55, 0.57, 0.62],
    )
    settings.SCREENSHOT_SCALE = args.screenshot_scale

    metadata = {
        "rendered_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "renderer": "brainrender / vedo offscreen",
        "python": sys.version.split()[0],
        "frozen_palette": True,
        "atlas": ATLAS_NAME,
        "background": "#000000",
        "show_axes": False,
        "root_mesh_visible": False,
        "region_alpha": args.region_alpha,
        "point_alpha": args.point_alpha,
        "point_radius_um": args.point_radius,
        "point_resolution": 10,
        "shader_style": args.shader_style,
        "light_intensity": args.light_intensity,
        "ambient": args.ambient,
        "screenshot_scale": args.screenshot_scale,
        "group_order": [g.name for g in groups],
        "group_colors": {g.name: g.color for g in groups},
        "cameras": cameras,
        "outputs": {},
    }
    for sample in samples:
        print(f"[render] loading downsample cloud for {sample}", flush=True)
        data = np.load(WORK_DIR / sample / "points_for_render.npz", allow_pickle=True)
        points = np.asarray(data["points"], dtype=np.float64)
        colors = [str(c) for c in data["colors"].tolist()]
        if len(points) != len(colors):
            raise AssertionError("points/colors length mismatch")
        print(f"[render] building brainrender scene: {len(points)} spheres, {len(groups)} translucent region groups", flush=True)
        scene = render_points_scene(
            points,
            atlas_name=ATLAS_NAME,
            point_radius=args.point_radius,
            point_color=colors,
            point_alpha=args.point_alpha,
            root_alpha=0.0,
            title=None,
            background="black",
            show_axes=False,
            root=False,
            whole_brain_silhouette=False,
            region_mesh="",
            region_mesh_id=None,
            region_alpha=args.region_alpha,
            region_color="#FFFFFF",
            region_silhouette=False,
            hemisphere="both",
            region_groups=groups,
        )
        install_lighting_controls(scene, light_intensity=args.light_intensity, ambient=args.ambient)
        metadata["outputs"][sample] = {}
        for view in views:
            camera = cameras[view]
            out_path = out_dir / f"{sample}_{view}.png"
            saved = save_scene_screenshot(
                scene, out_path, camera=camera, screenshot_scale=args.screenshot_scale,
            )
            with Image.open(saved) as im:
                print(f"[render] saved {saved} size={im.size} mode={im.mode}", flush=True)
                metadata["outputs"][sample][view] = {
                    "path": str(saved), "size_px": list(im.size), "mode": im.mode,
                }
        scene.close()
    (out_dir / "render_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[render] metadata -> {out_dir / 'render_metadata.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
