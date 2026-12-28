"""Smart Next helpers: spatial candidate coverage and preview-only sampling.

Spatial candidate selection reads no raw voxels, never invokes a model and
keeps no more than ``budget`` block IDs (default 32).  Preview helpers only
return recommendation values; they never create formal masks or statistics.
"""
from __future__ import annotations

from collections import defaultdict, deque
from typing import Any, Mapping, Sequence
import hashlib
import math

import numpy as np

from .core import parse_block_id
from .ranking import (
    CLASSIFICATION_THRESHOLD,
    SORT_DISAGREEMENT,
    SORT_UNCERTAINTY,
    UNCERTAINTY_BAND,
    unavailable,
)


SMART_SORT_SPACE = "space"
SMART_SORT_MODES = (SMART_SORT_SPACE, SORT_UNCERTAINTY, SORT_DISAGREEMENT)
SMART_BUDGET = 32
SMART_PAGE_SIZE = 16
PREVIEW_SAMPLE_FRACTION = 0.01
PREVIEW_NOTICE = "抽样推荐，非完整分割"


def _block_bin(grid: Any, block_id: str) -> tuple[int, int, int] | None:
    parsed = parse_block_id(block_id)
    if parsed is None:
        return None
    bz, by, bx = parsed
    nz, ny, nx = (int(v) for v in grid.grid_shape)
    if not (0 <= bz < nz and 0 <= by < ny and 0 <= bx < nx):
        return None
    return (min(3, (4 * bz) // nz), min(3, (4 * by) // ny), min(3, (4 * bx) // nx))


def spatial_candidate_pool(
    grid: Any,
    *,
    exclude_ids: Sequence[str] | set[str] | None = None,
    covered_ids: Sequence[str] | set[str] | None = None,
    valid_ids: Sequence[str] | None = None,
    budget: int = SMART_BUDGET,
    rotation: int = 0,
) -> list[str]:
    """Return at most ``budget`` unexcluded block IDs, uncovered bins first.

    Physical XYZ range is split into 4 parts per axis.  Bins that already have
    a covered block are still eligible, but only after candidates from
    uncovered bins.  Within each priority group bins are visited round-robin,
    rotated deterministically by ``rotation``.  No pixel data is inspected.
    """
    budget = max(0, int(budget))
    if budget == 0:
        return []
    exclude = {str(v) for v in (exclude_ids or ())}
    covered = {
        b for b in (_block_bin(grid, str(v)) for v in (covered_ids or ()))
        if b is not None
    }
    if valid_ids is None:
        nz, ny, nx = (int(v) for v in grid.grid_shape)
        candidates = [f"z{bz:04d}_y{by:04d}_x{bx:04d}" for bz in range(nz) for by in range(ny) for bx in range(nx)]
    else:
        candidates = []
        seen: set[str] = set()
        for raw in valid_ids:
            bid = str(raw)
            if bid in seen:
                continue
            if _block_bin(grid, bid) is not None:
                seen.add(bid)
                candidates.append(bid)
    groups: dict[tuple[int, int, int], list[str]] = defaultdict(list)
    for bid in candidates:
        if bid in exclude:
            continue
        b = _block_bin(grid, bid)
        if b is not None:
            groups[b].append(bid)
    if not groups:
        return []
    rot = int(rotation) % 4
    # Rotate each bin's candidate ring without changing spatial-bin grouping.
    rings: dict[tuple[int, int, int], deque[str]] = {}
    for b, ids in groups.items():
        shift = int(rotation) % max(1, len(ids))
        ordered = ids[shift:] + ids[:shift]
        rings[b] = deque(ordered)
    all_bins = sorted(rings)
    uncovered = [b for b in all_bins if b not in covered]
    covered_bins = [b for b in all_bins if b in covered]
    selected: list[str] = []

    def _visit(bin_keys: list[tuple[int, int, int]]) -> None:
        if not bin_keys:
            return
        _ = rot
        keys = deque(bin_keys)
        # Rotate round-robin start by physical bin coordinate to avoid always
        # starting in a corner.
        keys.rotate(-(rot * len(keys) // 4))
        while len(selected) < budget and keys:
            b = keys.popleft()
            ring = rings[b]
            if not ring:
                continue
            selected.append(ring.popleft())
            if ring and len(selected) < budget:
                keys.append(b)

    _visit(uncovered)
    if len(selected) < budget:
        _visit(covered_bins)
    return selected[:budget]


def stable_preview_seed(
    sample_id: str,
    block_id: str,
    *,
    sample_fraction: float = PREVIEW_SAMPLE_FRACTION,
    strata: tuple[int, int, int] = (4, 4, 4),
) -> int:
    """Seed shared by both channels and by different model versions."""
    blob = (
        f"lsa-preview-v1|{sample_id}|{block_id}|"
        f"{float(sample_fraction):.8f}|{tuple(int(v) for v in strata)}"
    )
    return int.from_bytes(hashlib.sha256(blob.encode("utf-8")).digest()[:8], "little", signed=False)


def preview_coordinates(
    core_shape_zyx: tuple[int, int, int],
    *,
    sample_id: str,
    block_id: str,
    sample_fraction: float = PREVIEW_SAMPLE_FRACTION,
    strata: tuple[int, int, int] = (4, 4, 4),
) -> np.ndarray:
    """Stable stratified random flat core coordinates (~1% by default).

    Returned indices address a C-order ``(Z, Y, X)`` core array.  Sampling
    happens on the full core grid; this helper is independent of channels,
    model versions and voxel values.
    """
    shape = tuple(int(v) for v in core_shape_zyx)
    if len(shape) != 3 or any(v <= 0 for v in shape):
        raise ValueError(f"invalid core shape: {core_shape_zyx!r}")
    frac = float(sample_fraction)
    if not (0.0 < frac <= 1.0) or not math.isfinite(frac):
        raise ValueError("sample_fraction must be in (0, 1]")
    requested = tuple(max(1, min(int(n), int(s), int(s) * int(n))) for n, s in zip(strata, shape))
    sz, sy, sx = requested
    Z, Y, X = shape
    z_edges = [(i * Z) // sz for i in range(sz + 1)]
    y_edges = [(i * Y) // sy for i in range(sy + 1)]
    x_edges = [(i * X) // sx for i in range(sx + 1)]
    cells: list[tuple[int, int, int, int, int, int, int]] = []
    for iz in range(sz):
        z0, z1 = z_edges[iz], z_edges[iz + 1]
        for iy in range(sy):
            y0, y1 = y_edges[iy], y_edges[iy + 1]
            for ix in range(sx):
                x0, x1 = x_edges[ix], x_edges[ix + 1]
                size = (z1 - z0) * (y1 - y0) * (x1 - x0)
                if size > 0:
                    cells.append((size, z0, z1, y0, y1, x0, x1))
    total_voxels = Z * Y * X
    target = max(1, min(total_voxels, int(round(total_voxels * frac))))
    quotas = [size * frac for size, *_ in cells]
    counts = [min(size, int(math.floor(q))) for (size, *_), q in zip(cells, quotas)]
    remaining = target - sum(counts)
    order = sorted(
        range(len(cells)),
        key=lambda i: (-(quotas[i] - math.floor(quotas[i])), i),
    )
    # Distribute remaining points to largest fractional remainders; if a cell
    # is full continue scanning deterministically.
    cursor = 0
    while remaining > 0 and cursor < len(order) * 2:
        placed = False
        for i in order:
            size = cells[i][0]
            if counts[i] < size:
                counts[i] += 1
                remaining -= 1
                placed = True
                if remaining == 0:
                    break
        if not placed:
            break
        cursor += 1
    seed = stable_preview_seed(
        sample_id, block_id, sample_fraction=frac, strata=(sz, sy, sx)
    )
    rng = np.random.default_rng(seed)
    chunks: list[np.ndarray] = []
    for (size, z0, z1, y0, y1, x0, x1), count in zip(cells, counts):
        if count <= 0:
            continue
        dz_n, dy_n, dx_n = z1 - z0, y1 - y0, x1 - x0
        local = rng.choice(size, size=int(count), replace=False).astype(np.int64)
        dz = local // (dy_n * dx_n)
        rem = local % (dy_n * dx_n)
        dy = rem // dx_n
        dx = rem % dx_n
        flat = (z0 + dz) * (Y * X) + (y0 + dy) * X + (x0 + dx)
        chunks.append(flat)
    if not chunks:
        return np.zeros((0,), dtype=np.int64)
    return np.sort(np.concatenate(chunks).astype(np.int64))


def preview_uncertainty(
    sampled_probabilities: np.ndarray,
    *,
    threshold: float | None = CLASSIFICATION_THRESHOLD,
    band: float = UNCERTAINTY_BAND,
) -> dict[str, Any]:
    """Uncertainty score from sampled [0,1] probabilities only."""
    if threshold is None:
        return unavailable("缺分类阈值")
    p = np.asarray(sampled_probabilities, dtype=np.float64).reshape(-1)
    if p.size == 0:
        return unavailable("无有效抽样点")
    if not np.all(np.isfinite(p)) or float(p.min()) < 0.0 or float(p.max()) > 1.0:
        return unavailable("概率不在[0,1]或含非有限值")
    if not (0.0 <= band <= 1.0) or not math.isfinite(float(threshold)):
        return unavailable("不确定性参数无效")
    uncertain = np.abs(p - float(threshold)) <= float(band) + 1e-6
    count = int(uncertain.sum())
    return {
        "available": True,
        "mode": "preview",
        "value": float(count / p.size),
        "threshold": float(threshold),
        "band": float(band),
        "n_sampled": int(p.size),
        "n_uncertain": count,
        "reason": "",
    }


def preview_disagreement(
    old_auto: np.ndarray | None,
    new_auto: np.ndarray | None,
    indices: np.ndarray | None = None,
) -> dict[str, Any]:
    """Sample-only XOR disagreement; never runs an old model for missing masks."""
    if old_auto is None or new_auto is None:
        return unavailable("缺旧或新的历史自动 Mask")
    old = np.asarray(old_auto)
    new = np.asarray(new_auto)
    if old.shape != new.shape or old.size == 0:
        return unavailable("新旧自动 Mask 形状不符或为空")
    if indices is None:
        old_vals = old.reshape(-1) > 0
        new_vals = new.reshape(-1) > 0
    else:
        idx = np.asarray(indices, dtype=np.int64).reshape(-1)
        if idx.size == 0 or np.any(idx < 0) or np.any(idx >= old.size):
            return unavailable("抽样坐标越界或为空")
        old_vals = old.reshape(-1)[idx] > 0
        new_vals = new.reshape(-1)[idx] > 0
    changed = old_vals != new_vals
    return {
        "available": True,
        "mode": "preview",
        "value": float(changed.mean()),
        "n_sampled": int(old_vals.size),
        "n_disagree": int(changed.sum()),
        "reason": "",
    }


def order_smart_rows(rows: Sequence[Mapping[str, Any]], mode: str) -> list[dict[str, Any]]:
    """Available preview scores descending; missing last; ties keep pool order."""
    copied = [dict(r) for r in rows]
    if mode == SMART_SORT_SPACE:
        return copied
    if mode not in (SORT_UNCERTAINTY, SORT_DISAGREEMENT):
        raise ValueError(f"unsupported smart sort mode: {mode!r}")
    indexed = list(enumerate(copied))

    def key(pair: tuple[int, dict[str, Any]]):
        index, row = pair
        metric = row.get("preview") or {}
        score = metric.get(mode) if isinstance(metric, Mapping) else None
        if isinstance(score, Mapping):
            if not score.get("available"):
                return (1, 0.0, index)
            try:
                value = float(score.get("value"))
            except (TypeError, ValueError):
                return (1, 0.0, index)
            if not math.isfinite(value):
                return (1, 0.0, index)
            return (0, -value, index)
        try:
            value = float(score)
        except (TypeError, ValueError):
            return (1, 0.0, index)
        if not math.isfinite(value):
            return (1, 0.0, index)
        return (0, -value, index)

    return [row for _i, row in sorted(indexed, key=key)]
