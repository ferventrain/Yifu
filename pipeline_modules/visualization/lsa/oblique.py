"""Read-only oblique / thick-slice resampling for the visible ROI.

Napari's native plane cannot provide physical total thickness with MIP/Mean
and occupancy-outline labels for anisotropic voxels, so this module resamples
only the current ROI on demand.  Raw channels use linear interpolation;
discrete masks use nearest neighbour.  A thick mask is displayed as an
occupancy outline and is never written back to the 3D labels.  Mean divides by
the number of valid samples, not by a zero-padded thickness.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.ndimage import binary_erosion, map_coordinates

from .core import LsaError


class ObliqueCancelled(Exception):
    """Raised when a newer drag/parameter request supersedes this render."""


PROJECTION_SINGLE = "single"
PROJECTION_MIP = "mip"
PROJECTION_MEAN = "mean"
PROJECTIONS = (PROJECTION_SINGLE, PROJECTION_MIP, PROJECTION_MEAN)
PROJECTION_LABELS = {PROJECTION_SINGLE: "单层", PROJECTION_MIP: "MIP", PROJECTION_MEAN: "Mean"}


def _vec(value: Sequence[float]) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise LsaError("invalid_direction", f"方向向量无效：{value!r}")
    return arr / norm


def normal_from_angles(azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    """Unit plane normal in physical (z,y,x) µm coordinates.

    elevation=0 gives a normal along +Z (the raw XY slice plane).
    azimuth rotates around the Z axis; values are unrestricted degrees.
    """
    az = math.radians(float(azimuth_deg))
    el = math.radians(float(elevation_deg))
    n = np.array(
        [math.cos(el), math.sin(el) * math.cos(az), math.sin(el) * math.sin(az)],
        dtype=np.float64,
    )
    return n / np.linalg.norm(n)


def angles_from_normal(normal: Sequence[float]) -> tuple[float, float]:
    n = _vec(normal)
    elevation = math.degrees(math.acos(float(np.clip(n[0], -1.0, 1.0))))
    sin_el = math.sin(math.radians(elevation))
    if sin_el < 1e-9:
        azimuth = 0.0
    else:
        azimuth = math.degrees(math.atan2(n[2], n[1])) % 360.0
    return azimuth, elevation


@dataclass(frozen=True)
class PlaneBasis:
    normal: np.ndarray
    u: np.ndarray  # image columns, physical µm direction
    v: np.ndarray  # image rows, physical µm direction


def plane_basis(normal: Sequence[float], roll_deg: float = 0.0) -> PlaneBasis:
    n = _vec(normal)
    hint = np.array([0.0, 1.0, 0.0])  # +Y down, matching raw XY image rows
    if abs(float(np.dot(n, hint))) > 0.97:
        hint = np.array([1.0, 0.0, 0.0])
    u0 = np.cross(hint, n)
    u0 = _vec(u0)
    v0 = _vec(np.cross(n, u0))
    roll = math.radians(float(roll_deg))
    c, s = math.cos(roll), math.sin(roll)
    u = _vec(c * u0 + s * v0)
    v = _vec(-s * u0 + c * v0)
    return PlaneBasis(normal=n, u=u, v=v)


def normal_interval_um(
    center_um: Sequence[float],
    normal: Sequence[float],
    roi_shape_zyx: Sequence[int],
    spacing_zyx_um: Sequence[float],
) -> tuple[float, float] | None:
    """Interval of t for which center + t*normal stays inside the loaded ROI."""
    c = np.asarray(center_um, dtype=np.float64).reshape(3)
    n = _vec(normal)
    shape = np.asarray(roi_shape_zyx, dtype=np.int64).reshape(3)
    spacing = np.asarray(spacing_zyx_um, dtype=np.float64).reshape(3)
    lo = np.zeros(3, dtype=np.float64)
    hi = (shape - 1).astype(np.float64) * spacing
    tmin, tmax = -math.inf, math.inf
    for axis in range(3):
        if abs(n[axis]) < 1e-12:
            if c[axis] < lo[axis] - 1e-9 or c[axis] > hi[axis] + 1e-9:
                return None
            continue
        t1 = (lo[axis] - c[axis]) / n[axis]
        t2 = (hi[axis] - c[axis]) / n[axis]
        if t1 > t2:
            t1, t2 = t2, t1
        tmin = max(tmin, t1)
        tmax = min(tmax, t2)
    if tmin > tmax:
        return None
    return float(tmin), float(tmax)


def available_centered_thickness_um(
    center_um: Sequence[float],
    normal: Sequence[float],
    roi_shape_zyx: Sequence[int],
    spacing_zyx_um: Sequence[float],
) -> float:
    interval = normal_interval_um(center_um, normal, roi_shape_zyx, spacing_zyx_um)
    if interval is None:
        return 0.0
    tmin, tmax = interval
    negative_side = tmin  # <= 0
    positive_side = tmax  # >= 0
    return float(max(0.0, 2.0 * min(-negative_side, positive_side)))


def clip_thickness_um(
    requested_um: float,
    center_um: Sequence[float],
    normal: Sequence[float],
    roi_shape_zyx: Sequence[int],
    spacing_zyx_um: Sequence[float],
) -> tuple[float, float, bool]:
    """Return (effective, available, clipped) for a centered footprint."""
    requested = max(0.0, float(requested_um or 0.0))
    available = available_centered_thickness_um(center_um, normal, roi_shape_zyx, spacing_zyx_um)
    if requested <= available + 1e-9:
        return requested, available, False
    return float(available), float(available), True


def clamp_center_to_data(
    center_um: Sequence[float],
    roi_shape_zyx: Sequence[int],
    spacing_zyx_um: Sequence[float],
) -> tuple[np.ndarray, bool]:
    c = np.asarray(center_um, dtype=np.float64).reshape(3).copy()
    hi = (np.asarray(roi_shape_zyx, dtype=np.float64).reshape(3) - 1.0) * np.asarray(
        spacing_zyx_um, dtype=np.float64
    ).reshape(3)
    clamped = np.clip(c, 0.0, np.maximum(hi, 0.0))
    return clamped, bool(np.any(np.abs(clamped - c) > 1e-9))


def plane_extents_um(
    roi_shape_zyx: Sequence[int],
    spacing_zyx_um: Sequence[float],
    basis: PlaneBasis,
) -> tuple[float, float]:
    extents = (np.asarray(roi_shape_zyx, dtype=np.float64).reshape(3) - 1.0) * np.asarray(
        spacing_zyx_um, dtype=np.float64
    ).reshape(3)
    u_extent = float(np.sum(np.abs(basis.u) * extents))
    v_extent = float(np.sum(np.abs(basis.v) * extents))
    return max(u_extent, 0.0), max(v_extent, 0.0)


def _transforms_for_arrays(
    channels: Sequence[str],
    transforms: Mapping[str, Sequence[Sequence[float]]],
    spacing_zyx_um: Sequence[float],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for ch in channels:
        mat = np.asarray(transforms[ch], dtype=np.float64)
        if mat.shape != (4, 4) or not np.all(np.isfinite(mat)):
            raise LsaError("invalid_channel_transform", f"通道 {ch} 的 transform 无效")
        inv3 = np.linalg.inv(mat[:3, :3])
        shift = mat[:3, 3]
        out[ch] = (inv3, shift)
    return out


def _world_to_local_indices(
    points_um: np.ndarray, inv3: np.ndarray, shift: np.ndarray
) -> np.ndarray:
    """points_um shape (...,3) -> local channel voxel-index coordinates."""
    rel = points_um - shift
    # inv3 maps physical delta to voxel index.  Contract the last axis.
    return np.einsum("ij,...j->...i", inv3, rel)


def _sample_count_and_offsets(
    thickness_um: float,
    normal: np.ndarray,
    projection: str,
    spacing_zyx_um: Sequence[float],
) -> tuple[np.ndarray, str]:
    projection = str(projection).lower()
    if projection not in PROJECTIONS:
        raise LsaError("invalid_projection", f"不支持的厚层投影：{projection!r}")
    if thickness_um <= 1e-9 or projection == PROJECTION_SINGLE:
        return np.zeros(1, dtype=np.float64), PROJECTION_SINGLE
    min_spacing = float(min(spacing_zyx_um))
    step = max(min_spacing * 0.5, thickness_um / 64.0)
    count = max(2, min(64, int(math.ceil(thickness_um / max(step, 1e-9))) + 1))
    return np.linspace(-float(thickness_um) / 2.0, float(thickness_um) / 2.0, count), projection


def occupancy_outline(occupancy: np.ndarray) -> np.ndarray:
    """2-D boundary pixels of a binary occupancy footprint."""
    mask = np.asarray(occupancy, dtype=bool)
    if not mask.any():
        return np.zeros(mask.shape, dtype=bool)
    structure = np.ones((3, 3), dtype=bool)
    eroded = binary_erosion(np.pad(mask, 1, mode="constant"), structure=structure)
    eroded = eroded[1:-1, 1:-1]
    return mask & ~eroded


@dataclass
class ObliqueResult:
    rows: int
    cols: int
    step_um: float
    center_um: np.ndarray
    basis: PlaneBasis
    requested_thickness_um: float
    effective_thickness_um: float
    available_thickness_um: float
    thickness_clipped: bool
    projection: str
    raw: dict[str, np.ndarray]
    masks: dict[str, np.ndarray]  # binary occupancy (0/1), invalid = 0
    corrections: dict[str, np.ndarray]  # signed nearest sample(s), invalid/unset = 0
    outlines: dict[str, np.ndarray]  # bool occupancy boundary
    valid: np.ndarray  # bool, any loaded voxel sampled at pixel

    @property
    def normal_offsets_um(self) -> tuple[float, float]:
        if self.effective_thickness_um <= 1e-9 or self.projection == PROJECTION_SINGLE:
            return 0.0, 0.0
        half = float(self.effective_thickness_um) / 2.0
        return -half, half

    def normal_depth_range_z_um(self) -> tuple[float, float]:
        lo, hi = self.normal_offsets_um
        vals = [self.center_um[0] + lo * self.basis.normal[0], self.center_um[0] + hi * self.basis.normal[0]]
        return float(min(vals)), float(max(vals))


def resample_oblique(
    *,
    raw_channels: Mapping[str, np.ndarray],
    transforms: Mapping[str, Sequence[Sequence[float]]],
    spacing_zyx_um: Sequence[float],
    center_um: Sequence[float],
    azimuth_deg: float,
    elevation_deg: float,
    roll_deg: float,
    requested_thickness_um: float,
    projection: str,
    max_dim: int = 512,
    masks: Mapping[str, np.ndarray] | None = None,
    corrections: Mapping[str, np.ndarray] | None = None,
    clip: bool = True,
    cancel_check: Any = None,
) -> ObliqueResult:
    """Resample raw channels + final Mask occupancy on one physical plane.

    All layers share the same ``center_um``, normal/basis, thickness and
    output grid.  ``max_dim`` changes display sharpness only; low-res drag
    requests can be superseded without touching any stored 3D labels.
    """
    if not raw_channels:
        raise LsaError("no_channels", "没有可重采样的原图通道")
    first = next(iter(raw_channels.values()))
    if np.asarray(first).ndim != 3:
        raise LsaError("raw_shape_invalid", "斜切重采样只接受 3D ROI (z,y,x) 原图")
    shape = tuple(int(v) for v in np.asarray(first).shape)
    for ch, arr in raw_channels.items():
        if tuple(int(v) for v in np.asarray(arr).shape) != shape:
            raise LsaError("raw_shape_mismatch", f"通道 {ch} 形状与主通道不一致")
    spacing = np.asarray(spacing_zyx_um, dtype=np.float64).reshape(3)
    center = np.asarray(center_um, dtype=np.float64).reshape(3).copy()
    clamped = False
    if clip:
        center, clamped = clamp_center_to_data(center, shape, spacing)
    normal = normal_from_angles(azimuth_deg, elevation_deg)
    basis = plane_basis(normal, roll_deg)
    requested = max(0.0, float(requested_thickness_um or 0.0))
    if clip:
        effective, available, clipped = clip_thickness_um(
            requested, center, basis.normal, shape, spacing
        )
    else:
        available = available_centered_thickness_um(center, basis.normal, shape, spacing)
        effective, clipped = requested, False
    effective = max(0.0, float(effective))
    # A zero available thickness still allows the center layer.
    if effective <= 1e-9:
        effective = 0.0
    u_extent, v_extent = plane_extents_um(shape, spacing, basis)
    max_dim = max(8, int(max_dim))
    extent = max(u_extent, v_extent, float(min(spacing)) * 1.5)
    step = float(extent / float(max_dim - 1))
    cols = max(2, int(math.floor(u_extent / step + 1e-9)) + 1)
    rows = max(2, int(math.floor(v_extent / step + 1e-9)) + 1)
    cols = min(cols, max_dim * 2)
    rows = min(rows, max_dim * 2)
    du = (np.arange(cols, dtype=np.float64) - (cols - 1) / 2.0) * step
    dv = (np.arange(rows, dtype=np.float64) - (rows - 1) / 2.0) * step
    # base[r,c,:] physical points on the center plane
    base = (
        center[None, None, :]
        + dv[:, None, None] * basis.v[None, None, :]
        + du[None, :, None] * basis.u[None, None, :]
    )
    offsets, used_projection = _sample_count_and_offsets(effective, basis.normal, projection, spacing)
    normalized_transforms = _transforms_for_arrays(list(raw_channels), transforms, spacing)

    raw_out: dict[str, np.ndarray] = {}
    valid_any = np.zeros((rows, cols), dtype=bool)
    for ch, raw_arr in raw_channels.items():
        if cancel_check is not None and cancel_check():
            raise ObliqueCancelled()
        raw = np.asarray(raw_arr)
        inv3, shift = normalized_transforms[ch]
        shape_ch = raw.shape
        sum_arr = np.zeros((rows, cols), dtype=np.float64)
        count_arr = np.zeros((rows, cols), dtype=np.int32)
        max_arr = np.full((rows, cols), -np.inf, dtype=np.float64)
        for t in offsets:
            if cancel_check is not None and cancel_check():
                raise ObliqueCancelled()
            points = base + float(t) * basis.normal[None, None, :]
            idx = _world_to_local_indices(points, inv3, shift)
            valid = (
                np.isfinite(idx).all(axis=-1)
                & (idx[..., 0] >= -1e-9)
                & (idx[..., 0] <= shape_ch[0] - 1 + 1e-9)
                & (idx[..., 1] >= -1e-9)
                & (idx[..., 1] <= shape_ch[1] - 1 + 1e-9)
                & (idx[..., 2] >= -1e-9)
                & (idx[..., 2] <= shape_ch[2] - 1 + 1e-9)
            )
            if not np.any(valid):
                continue
            clip_idx = [
                np.clip(idx[..., 0], 0.0, shape_ch[0] - 1.0),
                np.clip(idx[..., 1], 0.0, shape_ch[1] - 1.0),
                np.clip(idx[..., 2], 0.0, shape_ch[2] - 1.0),
            ]
            # Sample with NaN cval so zero padding is never averaged.
            sampled = map_coordinates(
                raw.astype(np.float32, copy=False),
                clip_idx,
                order=1,
                mode="constant",
                cval=np.nan,
                prefilter=False,
            ).astype(np.float64, copy=False)
            valid_any |= valid
            sum_arr[valid] += sampled[valid]
            count_arr[valid] += 1
            np.maximum(max_arr, np.where(valid, sampled, -np.inf), out=max_arr)
        image = np.full((rows, cols), np.nan, dtype=np.float32)
        if used_projection == PROJECTION_MEAN:
            good = count_arr > 0
            image[good] = (sum_arr[good] / count_arr[good]).astype(np.float32)
        elif used_projection == PROJECTION_MIP:
            good = np.isfinite(max_arr) & (count_arr > 0)
            image[good] = max_arr[good].astype(np.float32)
        else:
            good = (count_arr > 0) & np.isfinite(sum_arr)
            image[good] = sum_arr[good].astype(np.float32)
        raw_out[ch] = image

    masks_out: dict[str, np.ndarray] = {}
    outlines: dict[str, np.ndarray] = {}
    corrections_out: dict[str, np.ndarray] = {}
    masks = masks or {}
    corrections = corrections or {}
    for ch in raw_channels:
        if cancel_check is not None and cancel_check():
            raise ObliqueCancelled()
        inv3, shift = normalized_transforms[ch]
        mask = masks.get(ch)
        occ = np.zeros((rows, cols), dtype=bool)
        corr_out = np.zeros((rows, cols), dtype=np.int8)
        if mask is not None:
            mask_arr = np.asarray(mask)
            if tuple(mask_arr.shape[:3]) != shape:
                raise LsaError("mask_shape_mismatch", f"通道 {ch} 的 Mask 路径/形状 {mask_arr.shape} 与 ROI {shape} 不一致")
            mask_shape = mask_arr.shape
            for t in offsets:
                if cancel_check is not None and cancel_check():
                    raise ObliqueCancelled()
                points = base + float(t) * basis.normal[None, None, :]
                idx = _world_to_local_indices(points, inv3, shift)
                valid = (
                    np.isfinite(idx).all(axis=-1)
                    & (idx[..., 0] >= -1e-9)
                    & (idx[..., 0] <= mask_shape[0] - 1 + 1e-9)
                    & (idx[..., 1] >= -1e-9)
                    & (idx[..., 1] <= mask_shape[1] - 1 + 1e-9)
                    & (idx[..., 2] >= -1e-9)
                    & (idx[..., 2] <= mask_shape[2] - 1 + 1e-9)
                )
                if not np.any(valid):
                    continue
                clip_idx = [
                    np.clip(idx[..., 0], 0.0, mask_shape[0] - 1.0),
                    np.clip(idx[..., 1], 0.0, mask_shape[1] - 1.0),
                    np.clip(idx[..., 2], 0.0, mask_shape[2] - 1.0),
                ]
                sampled = map_coordinates(
                    mask_arr.astype(np.uint8, copy=False),
                    clip_idx,
                    order=0,
                    mode="constant",
                    cval=0,
                    prefilter=False,
                )
                occ |= valid & (sampled > 0)
        masks_out[ch] = occ.astype(np.uint8)
        outlines[ch] = occupancy_outline(occ)
        corr = corrections.get(ch)
        if corr is not None:
            corr_arr = np.asarray(corr, dtype=np.int8)
            if tuple(corr_arr.shape) != shape:
                raise LsaError("mask_shape_mismatch", f"通道 {ch} 的修正层形状 {corr_arr.shape} 与 ROI {shape} 不一致")
            # Correction overlay is a center-plane nearest lookup; thick views
            # show final-mask occupancy as the authoritative outline.
            idx = _world_to_local_indices(base, inv3, shift)
            valid = (
                np.isfinite(idx).all(axis=-1)
                & (idx[..., 0] >= -1e-9)
                & (idx[..., 0] <= shape[0] - 1 + 1e-9)
                & (idx[..., 1] >= -1e-9)
                & (idx[..., 1] <= shape[1] - 1 + 1e-9)
                & (idx[..., 2] >= -1e-9)
                & (idx[..., 2] <= shape[2] - 1 + 1e-9)
            )
            if np.any(valid):
                clip_idx = [
                    np.clip(idx[..., 0], 0.0, shape[0] - 1.0),
                    np.clip(idx[..., 1], 0.0, shape[1] - 1.0),
                    np.clip(idx[..., 2], 0.0, shape[2] - 1.0),
                ]
                sampled = map_coordinates(
                    corr_arr,
                    clip_idx,
                    order=0,
                    mode="constant",
                    cval=0,
                    prefilter=False,
                )
                corr_out[valid] = sampled[valid].astype(np.int8)
        corrections_out[ch] = corr_out

    return ObliqueResult(
        rows=rows,
        cols=cols,
        step_um=step,
        center_um=center,
        basis=basis,
        requested_thickness_um=requested,
        effective_thickness_um=effective,
        available_thickness_um=available,
        thickness_clipped=bool(clipped or clamped),
        projection=used_projection,
        raw=raw_out,
        masks=masks_out,
        corrections=corrections_out,
        outlines=outlines,
        valid=valid_any,
    )


def plane_point_to_world_um(
    result: ObliqueResult, row: float, col: float
) -> np.ndarray:
    """Map an oblique image pixel (row,col) back to physical ROI µm."""
    dr = (float(row) - (result.rows - 1) / 2.0) * float(result.step_um)
    dc = (float(col) - (result.cols - 1) / 2.0) * float(result.step_um)
    return result.center_um + dr * result.basis.v + dc * result.basis.u


def view_direction_to_angles(view_direction_zyx: Sequence[float]) -> tuple[float, float]:
    """Convert a camera view direction (napari world dims z,y,x) to plane angles."""
    return angles_from_normal(view_direction_zyx)
