# -*- coding: utf-8 -*-
"""Last-resort helper: approximate Semi3D tar/sub markers from saved contours.

This is NOT Semi3D's native marker-generation routine.  It saves a candidate set
for an isolated test only.  Do not overwrite an existing production marker set.

Method
------
For regions 0..9, randomly sample target vertices from <r>c.obj and pair each
with its nearest point in the same region's <r>f.pcd.  Region counts must be
supplied explicitly (Semi3D prints per-region candidate counts as
``i=<r>;result number:<n>`` in its console after loading contours).

Outputs: tar.marker, sub.marker, manifest.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HEADER = "##x,y,z,radius,shape,name,comment, color_r,color_g,color_b"


def read_obj_vertices(path: Path) -> np.ndarray:
    rows = []
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("v "):
                s = line.split()
                rows.append((float(s[1]), float(s[2]), float(s[3])))
    return np.asarray(rows, dtype=np.float64)


def read_pcd_xyz(path: Path) -> np.ndarray:
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        lines = fh.readlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("DATA"))
    return np.loadtxt(lines[start + 1 :], usecols=(0, 1, 2), dtype=np.float64)


def marker_line(xyz: np.ndarray) -> str:
    x, y, z = xyz
    return f"{x:.3f}, {y:.3f}, {z:.3f}, 5, 1, , , 255,255,255"


def parse_counts(text: str) -> list[int]:
    parts = [p.strip() for p in text.replace(";", ",").split(",") if p.strip()]
    counts = [int(p) for p in parts]
    if len(counts) != 10 or any(c < 0 for c in counts):
        raise ValueError("--counts needs exactly 10 non-negative integers (regions 0..9)")
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Approximate Semi3D tar/sub markers from save_contours. Candidate only."
    )
    ap.add_argument("--save-contours", required=True, type=Path)
    ap.add_argument(
        "--counts",
        required=True,
        help="Comma or semicolon separated 10 region counts, e.g. 647,142,323,387,104,576,137,46,140,104",
    )
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=20261230)
    args = ap.parse_args()

    save = args.save_contours
    out = args.out
    counts = parse_counts(args.counts)
    if out.exists():
        raise FileExistsError(f"Output already exists: {out}")
    out.mkdir(parents=True)

    rng = np.random.default_rng(args.seed)
    tar_lines = [HEADER]
    sub_lines = [HEADER]
    manifest = {
        "official": False,
        "warning": (
            "Candidate reconstruction from saved contours, not Semi3D's native "
            "marker generation. Target points are random c.obj samples; source "
            "points are same-region f.pcd nearest neighbours. Verify before use."
        ),
        "source_save_contours": str(save),
        "seed": args.seed,
        "method": "per-region random c.obj target + nearest f.pcd point",
        "regions": [],
    }
    total = 0
    for r in range(10):
        t0 = time.time()
        cpath = save / f"{r}c.obj"
        fpath = save / f"{r}f.pcd"
        if not cpath.exists() or not fpath.exists():
            raise FileNotFoundError(f"missing region {r} contour: {cpath} / {fpath}")
        c = read_obj_vertices(cpath)
        f = read_pcd_xyz(fpath)
        n = counts[r]
        if n > len(c):
            raise ValueError(f"region {r}: requested {n} > c vertices {len(c)}")
        chosen = rng.choice(len(c), size=n, replace=False)
        tgt = c[chosen]
        dist, idx = cKDTree(f).query(tgt, k=1, workers=-1)
        sub = f[idx]
        tar_lines.extend(marker_line(p) for p in tgt)
        sub_lines.extend(marker_line(p) for p in sub)
        total += n
        reg = {
            "region": r,
            "count": n,
            "c_vertices": int(len(c)),
            "f_points": int(len(f)),
            "unique_subject_points": int(len(np.unique(idx))),
            "nearest_distance_median": round(float(np.median(dist)), 3),
            "nearest_distance_p95": round(float(np.percentile(dist, 95)), 3),
            "nearest_distance_max": round(float(dist.max()), 3),
            "seconds": round(time.time() - t0, 1),
        }
        manifest["regions"].append(reg)
        print(json.dumps(reg), flush=True)

    (out / "tar.marker").write_text("\n".join(tar_lines) + "\n", encoding="utf-8")
    (out / "sub.marker").write_text("\n".join(sub_lines) + "\n", encoding="utf-8")
    manifest["total"] = total
    manifest["tar_rows"] = len(tar_lines) - 1
    manifest["sub_rows"] = len(sub_lines) - 1
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"WROTE {out} total={total}", flush=True)


if __name__ == "__main__":
    main()
