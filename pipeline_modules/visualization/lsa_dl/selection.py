"""Deterministic tissue-rich, spatially dispersed ROI selection for lsa_dl.

Reuses the project's block grid and optional low-resolution overview; never
scans the full-resolution sample.  Returns stable block IDs; no canvas slots
or data are written here.
"""
from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import zarr

from ..lsa.core import GridConfig, bbox_shape, parse_block_id, spec_for_indices


def _block_id(bz: int, by: int, bx: int) -> str:
    return f"z{bz:04d}_y{by:04d}_x{bx:04d}"


def _center_um(grid: GridConfig, bounds: Sequence[Sequence[int]]) -> np.ndarray:
    sp = np.asarray(grid.spacing_zyx_um, dtype=np.float64)
    return np.array([(bounds[i][0] + bounds[i][1]) * 0.5 * sp[i] for i in range(3)], dtype=np.float64)


def _overview_score(ov, grid: GridConfig, bounds: Sequence[Sequence[int]], full_shape: Sequence[int], threshold: float | None) -> tuple[float | None, float | None]:
    """Fraction above threshold over the whole core block (projected in overview)."""
    try:
        pz, py, px = (int(v) for v in ov.shape)
        fz, fy, fx = (int(v) for v in full_shape)
        (z0, z1), (y0, y1), (x0, x1) = bounds
        oz0 = max(0, int(np.floor(z0 * pz / max(1, fz))))
        oz1 = min(pz, max(oz0 + 1, int(np.ceil(z1 * pz / max(1, fz)))))
        oy0 = max(0, int(np.floor(y0 * py / max(1, fy))))
        oy1 = min(py, max(oy0 + 1, int(np.ceil(y1 * py / max(1, fy)))))
        ox0 = max(0, int(np.floor(x0 * px / max(1, fx))))
        ox1 = min(px, max(ox0 + 1, int(np.ceil(x1 * px / max(1, fx)))))
        sl = ov[oz0:oz1, oy0:oy1, ox0:ox1]
        vals = np.asarray(sl, dtype=np.float32).reshape(-1)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            return None, None
        mean = float(vals.mean())
        if threshold is None:
            return mean, None
        return mean, float((vals > float(threshold)).mean())
    except Exception:
        return None, None


_SCORED_POOL_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}
_SCORED_POOL_LOCK = threading.RLock()


def _scored_candidate_pool(
    grid: GridConfig, preview_root: str | Path | None, channel: str, candidate_limit: int,
) -> dict[str, Any]:
    """Build the expensive overview-scored candidate pool once per process."""
    key = (
        str(preview_root or ""), str(channel), int(candidate_limit),
        tuple(grid.full_shape_zyx), tuple(grid.block_shape_zyx), tuple(grid.grid_shape),
    )
    with _SCORED_POOL_LOCK:
        cached = _SCORED_POOL_CACHE.get(key)
        if cached is not None:
            return cached
        nz, ny, nx = (int(v) for v in grid.grid_shape)
        total = nz * ny * nx
        candidates: list[dict[str, Any]] = []
        seen: set[str] = set()

        def _two_positions(items: list[int]) -> list[int]:
            if not items:
                return []
            if len(items) == 1:
                return [items[0]]
            return sorted(set([items[len(items) // 4], items[(3 * len(items)) // 4]]))

        for iz in range(4):
            zs = list(range((iz * nz) // 4, max((iz * nz) // 4 + 1, ((iz + 1) * nz) // 4)))
            for iy in range(4):
                ys = list(range((iy * ny) // 4, max((iy * ny) // 4 + 1, ((iy + 1) * ny) // 4)))
                for ix in range(4):
                    xs = list(range((ix * nx) // 4, max((ix * nx) // 4 + 1, ((ix + 1) * nx) // 4)))
                    for bz in _two_positions(zs):
                        for by in _two_positions(ys):
                            for bx in _two_positions(xs):
                                bid = _block_id(bz, by, bx)
                                if bid in seen:
                                    continue
                                sp = spec_for_indices(grid, (bz, by, bx))
                                if sp is None:
                                    continue
                                seen.add(bid)
                                candidates.append({
                                    "block_id": bid, "bounds": sp["core_bbox_zyx"],
                                    "tissue_confirmed": False, "tissue_fraction": None, "tissue_mean": None,
                                })
        if len(candidates) < min(candidate_limit, total):
            for bz in range(nz):
                for by in range(ny):
                    for bx in range(nx):
                        bid = _block_id(bz, by, bx)
                        if bid in seen:
                            continue
                        seen.add(bid)
                        sp = spec_for_indices(grid, (bz, by, bx))
                        if sp is not None:
                            candidates.append({
                                "block_id": bid, "bounds": sp["core_bbox_zyx"],
                                "tissue_confirmed": False, "tissue_fraction": None, "tissue_mean": None,
                            })
                        if len(candidates) >= candidate_limit:
                            break
                    if len(candidates) >= candidate_limit:
                        break
                if len(candidates) >= candidate_limit:
                    break
        ov = None
        if preview_root:
            path = Path(preview_root) / f"{channel}.zarr" / "0"
            try:
                ov = zarr.open_array(str(path), mode="r")
            except Exception:
                ov = None
        if ov is None:
            candidates = candidates[: max(1, min(int(candidate_limit), 36))]
        else:
            candidates = candidates[: max(candidate_limit, 1)]
        if ov is not None:
            try:
                s = np.asarray(
                    ov[::max(1, ov.shape[0] // 8), ::max(1, ov.shape[1] // 32), ::max(1, ov.shape[2] // 32)],
                    dtype=np.float32,
                ).reshape(-1)
                s = s[np.isfinite(s)]
                threshold = float(np.percentile(s, 95)) if s.size else None
            except Exception:
                threshold = None
            for c in candidates:
                mean, frac = _overview_score(ov, grid, c["bounds"], grid.full_shape_zyx, threshold)
                c["tissue_mean"] = mean
                c["tissue_fraction"] = frac
                if frac is not None:
                    c["tissue_confirmed"] = True
        reliable = [c for c in candidates if c["tissue_confirmed"] and c["tissue_fraction"] is not None]
        pool = {"candidates": candidates, "reliable": reliable}
        _SCORED_POOL_CACHE[key] = pool
        return pool


def warm_selection_pool(
    grid: GridConfig, preview_root: str | Path | None = None,
    channel: str = "ch0", candidate_limit: int = 512,
) -> None:
    """Populate the in-memory overview score cache (safe to call from a thread)."""
    _scored_candidate_pool(grid, preview_root, channel, candidate_limit)


def select_dispersed_rois(
    grid: GridConfig,
    preview_root: str | Path | None = None,
    channel: str = "ch0",
    count: int = 3,
    *,
    candidate_limit: int = 512,
    tissue_fraction_min: float = 0.50,
    exclude: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Pick up to ``count`` tissue-rich, spatially dispersed valid blocks.

    With a low-res overview: read a small window around a spatially stratified
    candidate set, rank tissue fraction/mean, then greedy farthest-point in µm.
    Without an overview: pure XYZ-stratified deterministic candidates, marked
    ``tissue_confirmed=False``.  Never fills slots with duplicate IDs.  Any
    block IDs in ``exclude`` are removed before ranking/selection so callers
    can rotate through fresh candidates instead of alternating two batches.
    """
    nz, ny, nx = (int(v) for v in grid.grid_shape)
    total = nz * ny * nx
    count = max(0, min(int(count), total))
    pool = _scored_candidate_pool(grid, preview_root, channel, candidate_limit)
    candidates = list(pool["candidates"])
    reliable = list(pool["reliable"])
    excluded = {str(v) for v in (exclude or [])}
    if excluded:
        candidates = [c for c in candidates if c["block_id"] not in excluded]
        reliable = [c for c in reliable if c["block_id"] not in excluded]
    # Rank candidates by tissue evidence (when available); fallback remains
    # ordered by spatial bin rather than model score.
    if reliable:
        reliable = sorted(reliable, key=lambda c: (-(c["tissue_fraction"] or 0.0), -(c["tissue_mean"] or 0.0), c["block_id"]))
        preferred = [c for c in reliable if (c["tissue_fraction"] or 0.0) >= float(tissue_fraction_min)]
        fallback = [c for c in reliable if c not in preferred] + [c for c in candidates if not c["tissue_confirmed"]]
        groups = [preferred, fallback] if preferred else [reliable, fallback]
    else:
        groups = [candidates]
    selected: list[dict[str, Any]] = []
    for group in groups:
        remaining = [c for c in group if c not in selected]
        while remaining and len(selected) < count:
            if not selected:
                chosen = remaining[0]
            else:
                centers = [_center_um(grid, s["bounds"]) for s in selected]
                def key(c: dict[str, Any]):
                    d = min(float(np.linalg.norm(_center_um(grid, c["bounds"]) - ce)) for ce in centers)
                    # Stay within tissue-preferred group until exhausted;
                    # distance in µm first, tie by tissue evidence.
                    return (round(d, 6), float(c.get("tissue_fraction") or 0.0), float(c.get("tissue_mean") or 0.0))
                chosen = max(remaining, key=key)
            selected.append(chosen)
            remaining.remove(chosen)
    return {
        "selected": selected,
        "tissue_confirmed": bool(selected) and all(bool(c["tissue_confirmed"]) for c in selected),
        "candidate_count": len(candidates),
        "note": "组织概览候选" if reliable else "未确认组织（空间分层候选）",
    }
