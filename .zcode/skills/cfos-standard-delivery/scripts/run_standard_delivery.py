#!/usr/bin/env python
"""Reproduce the three c-Fos standard delivery figures from atlas-space inputs.

This is the ONLY supported entry point for the standard figures. Do not call
the repository's generic heatmap / volume_heatmap_3d scripts for these outputs;
they use different geometry, colour maps and rendering settings.

Example (from the Yifu repository root, in the yifu/Conda environment):

  python .zcode/skills/cfos-standard-delivery/scripts/run_standard_delivery.py ^
    --project-dir S:/Arivis_Analysis/_active/<PROJECT> ^
    --sample xiong=S:/Arivis_Analysis/_active/<PROJECT>/<SAMPLE_DIR_X> ^
    --sample ci=S:/Arivis_Analysis/_active/<PROJECT>/<SAMPLE_DIR_C> ^
    --out-dir S:/Arivis_Analysis/_active/<PROJECT>/_archive/cfos_standard_figures_delivery

Inputs per sample (inside <sample dir>):
  results/*_brain_distribution_stats.xlsx     standard cFos workbook, Level_0 root
  visualization/cfos_atlas_count.tiff         atlas-space c-Fos positive native-voxel counts
  visualization/tissue_atlas_count_4x.tiff    atlas-space 4x-downsampled tissue mask counts

Outputs under --out-dir:
  01_wholebrain_3D_triptych/                  per-sample 4800x2000 PNG/PDF, no title
  02_bregma_heatmaps_10positions/             2550x5450 main PNG/PDF + separate 2100x600 colour scales,
                                              per-slice PNGs for first, second and difference
  03_region_3D_heatmap_matrix/                5550x780 2x11 PNG/PDF + numeric summary xlsx

The first two sample names given are used everywhere as "first/second" (the
representative project uses xiong first and ci second). The difference column
is always second minus first.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
DEFAULT_STAGES = "triptych,bregma,matrix"


def parse_sample_arg(text: str) -> tuple[str, Path]:
    if "=" not in text:
        raise argparse.ArgumentTypeError("--sample must be NAME=SAMPLE_DIR")
    name, raw = text.split("=", 1)
    name = name.strip()
    if not name or not raw.strip():
        raise argparse.ArgumentTypeError("--sample must be NAME=SAMPLE_DIR")
    return name, Path(raw).expanduser().resolve()


def run(script: str, args: list[str], env: dict[str, str]) -> None:
    cmd = [sys.executable, str(HERE / script), *args]
    print("RUN", " ".join(f'"{a}"' if " " in a else a for a in cmd), flush=True)
    subprocess.run(cmd, env=env, cwd=str(REPO_ROOT), check=True)


def require_inputs(samples: list[tuple[str, Path]], stages: set[str]) -> None:
    if len(samples) != 2:
        raise SystemExit("Exactly two --sample NAME=DIR arguments are required: first=left/top, second=right/bottom.")
    if samples[0][0] == samples[1][0]:
        raise SystemExit("Sample names must be distinct.")
    for name, directory in samples:
        if not directory.is_dir():
            raise SystemExit(f"Sample directory not found for {name}: {directory}")
        signal = directory / "visualization" / "cfos_atlas_count.tiff"
        tissue = directory / "visualization" / "tissue_atlas_count_4x.tiff"
        if {"triptych", "bregma", "matrix"} & stages and not signal.is_file():
            raise SystemExit(f"Missing {signal}")
        if {"bregma", "matrix"} & stages and not tissue.is_file():
            raise SystemExit(
                f"Missing {tissue}. Generate the atlas-space tissue denominator from the 4x-downsampled "
                "DL brain mask using the same inverse transform as cfos_atlas_count.tiff; see SKILL.md."
            )
        if "triptych" in stages:
            workbooks = sorted((directory / "results").glob("*_brain_distribution_stats.xlsx"))
            if len(workbooks) != 1:
                raise SystemExit(
                    f"Expected exactly one results/*_brain_distribution_stats.xlsx under {directory}, found {len(workbooks)}."
                )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project-dir", required=True)
    parser.add_argument("--project-id", default=None, help="filename prefix; default = basename of --project-dir")
    parser.add_argument("--sample", action="append", type=parse_sample_arg, required=True, metavar="NAME=DIR",
                        help="sample directory; repeat exactly twice in left/top then right/bottom order")
    parser.add_argument("--work-dir", default=None,
                        help="intermediates root; default <project-dir>/_archive/cfos_delivery_work")
    parser.add_argument("--out-dir", default=None,
                        help="generated standard-figure root; default <project-dir>/_archive/cfos_standard_figures_delivery")
    parser.add_argument("--stages", default=DEFAULT_STAGES,
                        help="comma list of triptych,bregma,matrix,verify or all")
    args = parser.parse_args(argv)

    project_dir = Path(args.project_dir).expanduser().resolve()
    if not project_dir.is_dir():
        raise SystemExit(f"Project directory not found: {project_dir}")
    samples = args.sample
    project_id = args.project_id or project_dir.name
    work_dir = (Path(args.work_dir).expanduser().resolve() if args.work_dir
                else project_dir / "_archive" / "cfos_delivery_work")
    out_dir = (Path(args.out_dir).expanduser().resolve() if args.out_dir
               else project_dir / "_archive" / "cfos_standard_figures_delivery")
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env.update({
        "CFOS_PROJECT_DIR": str(project_dir),
        "CFOS_PROJECT_ID": project_id,
        "CFOS_SAMPLE_NAMES": ",".join(n for n, _ in samples),
        "CFOS_SAMPLE_DIRS": json.dumps({n: str(d) for n, d in samples}),
        "CFOS_WORK_DIR": str(work_dir),
        "CFOS_OUT_DIR": str(out_dir),
        "MPLBACKEND": "Agg",
    })
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    if "all" in stages:
        stages = ["triptych", "bregma", "matrix", "verify"]
    allowed = {"triptych", "bregma", "matrix", "verify"}
    bad = set(stages) - allowed
    if bad:
        raise SystemExit(f"Unknown stage(s): {sorted(bad)}; choose from {sorted(allowed)} or all")
    require_inputs(samples, set(stages))
    names = [n for n, _ in samples]

    if "triptych" in stages:
        print("=== 01 whole-brain 3D triptych ===", flush=True)
        run("prepare_cfos_3d_points.py", [], env)
        run("render_cfos_3d_brainrender.py", ["--samples", ",".join(names), "--out_dir",
            str(work_dir / "brainrender_work" / "final_views")], env)
        run("compose_cfos_standard_triptych.py", [], env)

    if "bregma" in stages:
        print("=== 02 bregma heatmaps + difference + separate colour scales ===", flush=True)
        run("render_cfos_bregma_slices.py", [], env)

    if "matrix" in stages:
        print("=== 03 region 3D heatmaps + 2x11 matrix ===", flush=True)
        preview_dir = work_dir / "region_heatmaps" / "all_11_v1"
        preview_dir.mkdir(parents=True, exist_ok=True)
        for name in names:
            run("render_cfos_region_density_3d.py", ["--sample", name, "--region", "all",
                "--sigma_um", "100", "--vmax_percent", "1.5", "--power", "1.0",
                "--az_deg", "180", "--el_deg", "0", "--outline_alpha", "0.18", "--out_dir", str(preview_dir)], env)
        run("summarize_region_heatmaps_preview.py", [], env)
        run("compose_cfos_region_heatmap_matrix.py", [], env)
        src = preview_dir / "region_heatmap_density_summary.xlsx"
        dst = out_dir / "03_region_3D_heatmap_matrix" / "region_heatmap_density_summary.xlsx"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(src.read_bytes())

    if "verify" in stages:
        print("=== verify generated standard figures ===", flush=True)
        run("verify_standard_figures.py", ["--out-dir", str(out_dir), "--project-id", project_id,
            "--samples", ",".join(names)], env)
    print(f"DONE. Generated outputs: {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
