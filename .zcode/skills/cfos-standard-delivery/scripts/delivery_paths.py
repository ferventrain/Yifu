"""Shared path/sample resolution for the cfos standard-delivery scripts.

All configuration comes from environment variables set by the top-level
run_standard_delivery.py driver (or manually for single-stage runs):

  CFOS_PROJECT_DIR     active analysis project folder (required)
  CFOS_PROJECT_ID      filename prefix; default = basename of project folder
  CFOS_SAMPLE_NAMES    comma list, order matters: left/top first, second next
  CFOS_SAMPLE_DIRS     JSON {"name": "/abs/sample/dir", ...}
  CFOS_WORK_DIR        intermediates root (default <project>/_archive/cfos_delivery_work)
  CFOS_OUT_DIR         three-item standard-figure output root

This module has no project-specific hard-coded disk paths.
"""

from __future__ import annotations

import json
import os
from pathlib import Path


def project_dir() -> Path:
    raw = os.environ.get("CFOS_PROJECT_DIR")
    if not raw:
        raise RuntimeError(
            "CFOS_PROJECT_DIR is not set. Use run_standard_delivery.py --project-dir <project> "
            "or set CFOS_PROJECT_DIR before running a single stage."
        )
    return Path(raw).expanduser().resolve()


def project_id() -> str:
    return os.environ.get("CFOS_PROJECT_ID") or project_dir().name


def work_dir() -> Path:
    raw = os.environ.get("CFOS_WORK_DIR")
    return Path(raw).expanduser().resolve() if raw else project_dir() / "_archive" / "cfos_delivery_work"


def out_dir() -> Path:
    raw = os.environ.get("CFOS_OUT_DIR")
    return Path(raw).expanduser().resolve() if raw else project_dir() / "_archive" / "cfos_standard_figures_delivery"


def sample_names() -> list[str]:
    names = [s.strip() for s in os.environ.get("CFOS_SAMPLE_NAMES", "xiong,ci").split(",") if s.strip()]
    if not names:
        raise RuntimeError("CFOS_SAMPLE_NAMES is empty")
    return names


def sample_dirs() -> dict[str, Path]:
    raw = os.environ.get("CFOS_SAMPLE_DIRS")
    if raw:
        payload = json.loads(raw)
        return {str(k): Path(v).expanduser().resolve() for k, v in payload.items()}
    # Convenience fallback: project/<project>_SD_nao_<sample> or project/<...>_<sample>
    found: dict[str, Path] = {}
    for name in sample_names():
        candidates = [
            project_dir() / f"{project_id()}_SD_nao_{name}",
            project_dir() / f"{project_id()}_{name}",
            project_dir() / name,
        ]
        for cand in candidates:
            if (cand / "visualization" / "cfos_atlas_count.tiff").is_file():
                found[name] = cand.resolve()
                break
        if name not in found:
            raise RuntimeError(
                f"Cannot locate sample {name!r}. Pass --sample {name}=<sample_dir> to "
                "run_standard_delivery.py (or set CFOS_SAMPLE_DIRS JSON)."
            )
    return found


def brainrender_work() -> Path:
    return work_dir() / "brainrender_work"


def region_preview_dir() -> Path:
    return work_dir() / "region_heatmaps" / "all_11_v1"
