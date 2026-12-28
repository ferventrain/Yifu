"""P1 review-list metrics: Uncertainty, Disagreement and High Impact.

Only compact summaries are persisted, so sorting the list never rescans the
sample.  Missing scores/thresholds/baselines return an explicit "unavailable"
state; they are never coerced to zero.  Every metric is over core voxels only.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from .core import colocalization_counts, mask_counts


CLASSIFICATION_THRESHOLD = 0.5
UNCERTAINTY_BAND = 0.1
SORT_ORIGINAL = "original"
SORT_UNCERTAINTY = "uncertainty"
SORT_DISAGREEMENT = "disagreement"
SORT_HIGH_IMPACT = "high_impact"
SORT_MODES = (SORT_ORIGINAL, SORT_UNCERTAINTY, SORT_DISAGREEMENT, SORT_HIGH_IMPACT)
IMPACT_POSITIVE = "positive"
IMPACT_COLOCALIZED = "colocalized"
IMPACT_METRICS = (IMPACT_POSITIVE, IMPACT_COLOCALIZED)


def unavailable(reason: str) -> dict[str, Any]:
    return {"available": False, "reason": str(reason)}


def _valid_mask(shape: tuple[int, ...], valid: np.ndarray | None) -> np.ndarray:
    if valid is None:
        return np.ones(shape, dtype=bool)
    arr = np.asarray(valid)
    if tuple(arr.shape) != tuple(shape):
        raise ValueError(f"valid mask shape {arr.shape} != {shape}")
    return arr.astype(bool, copy=False)


def uncertainty_summary(
    score: np.ndarray | None,
    *,
    threshold: float | None = CLASSIFICATION_THRESHOLD,
    band: float = UNCERTAINTY_BAND,
    valid: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fraction of valid core voxels with ``|p - threshold| <= band``.

    ``score`` must already be a [0,1] foreground probability; no inference is
    performed here.  Wrong shape/scale, non-finite values or a missing
    threshold return unavailable rather than a misleading fraction.
    """
    if score is None:
        return unavailable("no_score")
    arr = np.asarray(score)
    if arr.ndim != 3 or arr.size == 0 or not np.issubdtype(arr.dtype, np.number):
        return unavailable("score_format_mismatch")
    if threshold is None or not math.isfinite(float(threshold)):
        return unavailable("no_threshold")
    threshold = float(threshold)
    if not (0.0 <= threshold <= 1.0):
        return unavailable("threshold_out_of_range")
    if not math.isfinite(float(band)) or float(band) < 0.0:
        return unavailable("invalid_band")
    try:
        mask = _valid_mask(tuple(arr.shape), valid)
    except ValueError:
        return unavailable("valid_shape_mismatch")
    denominator = int(np.count_nonzero(mask))
    if denominator == 0:
        return unavailable("empty_valid")
    values = arr[mask].astype(np.float64, copy=False)
    if not np.all(np.isfinite(values)):
        return unavailable("score_not_finite")
    if float(values.min()) < -1e-4 or float(values.max()) > 1.0 + 1e-4:
        return unavailable("score_scale_mismatch")
    values = np.clip(values, 0.0, 1.0)
    # Stored scores are float16 (a ~1e-4 quantisation near 0.5); without a
    # small tolerance a stored 0.6001 would spuriously fall out of |p-0.5|<=0.1.
    numerator = int(np.count_nonzero(np.abs(values - threshold) <= float(band) + 1e-3))
    return {
        "available": True,
        "numerator": numerator,
        "denominator": denominator,
        "fraction": float(numerator) / float(denominator),
        "threshold": threshold,
        "band": float(band),
        "units": "probability_class_1_[0,1]",
    }


def disagreement_summary(
    previous_auto: np.ndarray | None,
    current_auto: np.ndarray | None,
    *,
    valid: np.ndarray | None = None,
) -> dict[str, Any]:
    """XOR voxel fraction of old/new automatic masks, with add/remove split."""
    if previous_auto is None:
        return unavailable("no_previous_auto")
    if current_auto is None:
        return unavailable("no_current_auto")
    prev, curr = np.asarray(previous_auto), np.asarray(current_auto)
    if prev.shape != curr.shape or prev.ndim != 3:
        return unavailable("mask_shape_mismatch")
    try:
        mask = _valid_mask(tuple(prev.shape), valid)
    except ValueError:
        return unavailable("valid_shape_mismatch")
    denominator = int(np.count_nonzero(mask))
    if denominator == 0:
        return unavailable("empty_valid")
    p = (prev > 0) & mask
    c = (curr > 0) & mask
    added = c & ~p
    removed = ~c & p
    n_added = int(np.count_nonzero(added))
    n_removed = int(np.count_nonzero(removed))
    numerator = n_added + n_removed
    return {
        "available": True,
        "numerator": numerator,
        "denominator": denominator,
        "fraction": float(numerator) / float(denominator),
        "added_voxels": n_added,
        "removed_voxels": n_removed,
        "added_fraction": float(n_added) / float(denominator),
        "removed_fraction": float(n_removed) / float(denominator),
        "units": "xor_voxel_fraction",
    }


def summary_from_finals(finals: Mapping[str, np.ndarray | None]) -> dict[str, Any] | None:
    """Compact per-block summary of final masks (counts only)."""
    if not finals:
        return None
    channels: dict[str, dict[str, Any]] = {}
    arrays: dict[str, np.ndarray] = {}
    for ch, mask in finals.items():
        if mask is None:
            channels[ch] = {"positive_voxels": None, "voxels": None}
            continue
        arr = np.asarray(mask)
        counts = mask_counts(arr)
        channels[ch] = {
            "positive_voxels": int(counts["positive_voxels"]),
            "voxels": int(counts["voxels"]),
        }
        arrays[ch] = arr
    coloc = None
    if len(arrays) == len(finals) and len(arrays) >= 2:
        coloc = int(colocalization_counts(arrays)["colocalized_voxels"])
    voxels = next((v["voxels"] for v in channels.values() if v.get("voxels") is not None), None)
    return {"channels": channels, "colocalized_voxels": coloc, "voxels": voxels}


def impact_denominator(
    state: Mapping[str, Any], metric: str
) -> tuple[float | None, str]:
    """Return configured full-sample denominator or ``(None, 'missing')``.

    ``state["density_denominator_voxels"]`` may be a positive scalar or a
    mapping with ``positive``/``colocalized`` keys.  Missing is different from
    an explicit zero: missing falls back to reporting changed volume, zero is
    an empty denominator and therefore unavailable.
    """
    raw = state.get("density_denominator_voxels")
    if raw is None:
        return None, "missing"
    value: Any
    if isinstance(raw, Mapping):
        value = raw.get(metric)
    else:
        value = raw
    if value is None:
        return None, "missing"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None, "invalid"
    if not math.isfinite(v):
        return None, "invalid"
    if v <= 0:
        return 0.0, "empty"
    return v, "ok"


def high_impact_metric(
    record: Mapping[str, Any],
    channel: str,
    metric: str,
    *,
    denominator: float | None = None,
    denominator_state: str = "missing",
    current_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Signed contribution of one block vs its last reviewed final masks."""
    if metric not in IMPACT_METRICS:
        return unavailable("invalid_metric")
    baseline = record.get("baseline_summary")
    current = current_summary if current_summary is not None else record.get("current_summary")
    if not isinstance(baseline, Mapping) or not isinstance(current, Mapping):
        return unavailable("no_saved_baseline")
    if metric == IMPACT_POSITIVE:
        b = ((baseline.get("channels") or {}).get(channel) or {}).get("positive_voxels")
        c = ((current.get("channels") or {}).get(channel) or {}).get("positive_voxels")
    else:
        b = baseline.get("colocalized_voxels")
        c = current.get("colocalized_voxels")
    if b is None or c is None:
        return unavailable(
            "no_positive_summary" if metric == IMPACT_POSITIVE else "no_colocalization_summary"
        )
    delta = float(c) - float(b)
    result: dict[str, Any] = {
        "available": True,
        "metric": metric,
        "delta_voxels": int(round(delta)),
        "baseline_voxels": int(b),
        "current_voxels": int(c),
        "units": "changed_voxels",
        "density": False,
        "sort_value": abs(delta),
    }
    if denominator_state == "invalid" or (denominator is not None and (
        not math.isfinite(float(denominator)) or float(denominator) < 0
    )):
        return unavailable("invalid_denominator")
    if denominator_state == "empty" or (denominator is not None and float(denominator) == 0.0):
        return unavailable("empty_denominator")
    if denominator is not None and denominator_state == "ok" and float(denominator) > 0:
        denom = float(denominator)
        result.update(
            {
                "density": True,
                "units": "fraction",
                "denominator_voxels": denom,
                "delta_density": delta / denom,
                "sort_value": abs(delta) / denom,
            }
        )
    return result


def sort_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Available descending, unavailable last, ties by original block order.

    Each row must provide ``available``, optional ``sort_value`` and
    ``order_key``.  Unavailable rows are retained (never excluded).
    """
    def key(row: Mapping[str, Any]):
        available = bool(row.get("available"))
        value = float(row.get("sort_value", 0.0)) if available else 0.0
        return (0 if available else 1, -value if available else 0.0, row.get("order_key") or ())

    return sorted(rows, key=key)
