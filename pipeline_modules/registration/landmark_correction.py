"""Landmark-based manual correction of an atlas-to-sample registration.

A damaged sample can leave part of the warped atlas in the wrong place while
every registration setting (SyN strength, clip, mask, even affine-only) lands on
the same pose. This module lets the operator mark pairs of points — where a
labelled structure currently sits, and where it sits in the tissue — and turns
the pairs into a correction:

* ``rigid`` / ``similarity`` / ``affine``: one global linear transform;
* ``local``: each pair moves only its neighbourhood (Gaussian weight, radius in
  mm); far from every landmark nothing moves at all.

The correction is merged into the stored transform files themselves (no file
is added or renamed), so every transform consumer (labels, hemisphere labels,
bregma mapping, plots) follows. The originals are backed up under ``Temp/`` and
``undo`` restores them. A numeric gate on real points must pass before any
label product is regenerated.

Atlas regions listed in ``registration.atlas_exclude_keywords`` of the sample
config (e.g. an olfactory bulb the sample does not have) are dropped from every
label built here, exactly as the registration itself does.

Coordinates are (z, y, x) voxel indices of the registration NIfTI
(``ch0_downsample/volume.nii.gz``), the same numbers napari shows.

CLI
---
python -m pipeline_modules.registration.landmark_correction fit   --sample-dir S --landmarks pairs.json [--model rigid|similarity|affine|local] [--radius-mm 0.5]
python -m pipeline_modules.registration.landmark_correction apply --sample-dir S --landmarks pairs.json [--model ...] [--radius-mm 0.5]
python -m pipeline_modules.registration.landmark_correction undo  --sample-dir S
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

LINEAR_MODELS = ("rigid", "similarity", "affine")
MODELS = (*LINEAR_MODELS, "local")
MIN_POINTS = {"rigid": 3, "similarity": 3, "affine": 4, "local": 1}
DEFAULT_RADIUS_MM = 0.5
VOXEL_UM = 25.0
BASE_LABEL = Path("qc") / "label_25um_base.zarr"
BASE_LABEL_META = Path("qc") / "label_25um_base.json"
LABEL_PRODUCTS = ("upsampled_atlas_label.zarr", "atlas_label_hemisphere.zarr", "upsampled_atlas_label_ds_brain_mask.zarr")
# voxels: the stored field is float32 and linearly interpolated between nodes
LIMITS = {"inverse_vox": 0.1, "forward_vox": 0.5, "round_trip_vox": 0.75}


def _as_points(points: Sequence[Sequence[float]]) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"expected an (n, 3) array of (z, y, x) points, got shape {arr.shape}")
    return arr


# ---------------------------------------------------------------------------
# corrections: a forward map (current position -> wanted position) and its backward map
# ---------------------------------------------------------------------------

class LinearCorrection:
    """4x4 affine in the coordinate order of the points it is given."""

    def __init__(self, matrix: np.ndarray):
        self.matrix = np.asarray(matrix, dtype=np.float64)

    def forward(self, pts, _z_range=None) -> np.ndarray:
        pts = _as_points(np.atleast_2d(pts))
        return pts @ self.matrix[:3, :3].T + self.matrix[:3, 3]

    def backward(self, pts, _z_range=None) -> np.ndarray:
        pts = _as_points(np.atleast_2d(pts))
        return np.linalg.solve(self.matrix[:3, :3], (pts - self.matrix[:3, 3]).T).T

    def in_xyz(self) -> "LinearCorrection":
        perm = [2, 1, 0]
        out = np.eye(4)
        out[:3, :3] = self.matrix[:3, :3][perm][:, perm]
        out[:3, 3] = self.matrix[:3, 3][perm]
        return LinearCorrection(out)


class LocalCorrection:
    """Compact-support correction: each landmark pair pushes its neighbourhood only.

    The displacement at ``r`` is the sum of Gaussians ``v_i exp(-|r - s_i|^2 / 2 sigma^2)``
    around each source point: exactly ``v_i`` at the landmark, and it fades to
    zero with distance (13% of ``v_i`` at the radius, ~1% at 1.5 radii).
    ``sigma`` (half the radius) is never smaller than ``max|v|`` (a Gaussian of
    width sigma has slope at most ``0.61 v / sigma``, so the map cannot fold);
    the radius is widened when a move is too large for it. Whether the map
    really is invertible is checked on points, see ``max_step()``.
    """

    def __init__(self, pairs, radius_vox: float, z_axis: int = 0):
        src = _as_points([p[0] for p in pairs])
        dst = _as_points([p[1] for p in pairs])
        self.sources, self.vectors = src, dst - src
        self.radius_vox = float(radius_vox)
        self.z_axis = int(z_axis)
        largest = float(np.linalg.norm(self.vectors, axis=1).max()) if len(src) else 0.0
        self.sigma = max(0.5 * self.radius_vox, largest, 0.5)             # sigma = half the radius
        # per-landmark amplitudes so every landmark moves by exactly its own
        # vector even when neighbourhoods overlap (sum of Gaussians otherwise
        # adds the neighbours' contribution at the landmark)
        w = np.exp(-((self.sources[:, None, :] - self.sources[None, :, :]) ** 2).sum(-1) / (2.0 * self.sigma ** 2))
        ridge = 0.01                                                        # tiny: keeps near-coincident landmarks stable
        self.amp = np.linalg.lstsq(np.vstack([w, ridge * np.eye(len(src))]), np.vstack([self.vectors, np.zeros((len(src), 3))]),
                                   rcond=None)[0]

    def _active(self, z_range):
        """Landmarks that can influence the z-range: the others weigh < e^-8 there."""
        if z_range is None or not len(self.sources):
            return self.sources, self.amp
        z = self.sources[:, self.z_axis]
        keep = (z > z_range[0] - 4 * self.sigma) & (z < z_range[1] - 1 + 4 * self.sigma)
        return self.sources[keep], self.amp[keep]

    def displacement(self, pts: np.ndarray, z_range=None) -> np.ndarray:
        src, amp = self._active(z_range)
        if not len(src):
            return np.zeros_like(pts)
        d2 = ((pts[:, None, :] - src[None, :, :]) ** 2).sum(-1)
        return np.exp(-d2 / (2.0 * self.sigma ** 2)) @ amp

    def forward(self, pts, z_range=None) -> np.ndarray:
        pts = _as_points(np.atleast_2d(pts))
        return pts + self.displacement(pts, z_range)

    def backward(self, pts, z_range=None, iterations: int = 40) -> np.ndarray:
        """Solve ``s + d(s) = r`` for ``s`` by fixed-point iteration.

        The iteration contracts wherever the slope of ``d`` is below 1; the
        last step size is kept in ``self.last_step`` so a fold (slope >= 1,
        landmarks too close for the radius) is detectable rather than silent."""
        pts = _as_points(np.atleast_2d(pts))
        s = pts.copy()
        self.last_step = 0.0
        for _ in range(iterations):
            step = pts - self.displacement(s, z_range)
            self.last_step = float(np.abs(step - s).max()) if len(s) else 0.0
            s = step
            if self.last_step < 1e-5:
                break
        return s

    def max_step(self) -> float:
        """Largest unsolved remainder of the backward map on the landmarks, the
        midpoints between them and random points in between: ~0 when the map is
        invertible everywhere it matters."""
        pts = np.vstack([self.sources, self.sources + self.vectors])
        if len(self.sources) > 1:
            mid = [(a + b) / 2 for i, a in enumerate(self.sources) for b in self.sources[i + 1:]]
            pts = np.vstack([pts, np.asarray(mid)])
            lo, hi = self.sources.min(0) - self.sigma, self.sources.max(0) + self.sigma
            pts = np.vstack([pts, np.random.default_rng(0).uniform(lo, hi, (400, 3))])
        self.backward(pts)
        return float(self.last_step)

    def in_xyz(self) -> "LocalCorrection":
        pairs = [(s[::-1].tolist(), (s + v)[::-1].tolist()) for s, v in zip(self.sources, self.vectors)]
        return LocalCorrection(pairs, self.radius_vox, z_axis=2)


# ---------------------------------------------------------------------------
# fitting
# ---------------------------------------------------------------------------

def fit_linear_correction(src_zyx, dst_zyx, model: str) -> np.ndarray:
    """Least-squares 4x4 mapping ``src`` (current label position) onto ``dst``
    (true tissue position), in the same (z, y, x) voxel coordinates as the input."""
    if model not in LINEAR_MODELS:
        raise ValueError(f"model must be one of {LINEAR_MODELS}, got {model!r}")
    src, dst = _as_points(src_zyx), _as_points(dst_zyx)
    if len(src) != len(dst):
        raise ValueError("source and target point counts differ")
    if len(src) < MIN_POINTS[model]:
        raise ValueError(f"{model} needs at least {MIN_POINTS[model]} landmark pairs, got {len(src)}")
    cs, cd = src.mean(0), dst.mean(0)
    s, d = src - cs, dst - cd
    if model == "affine":
        # solve s @ M = d, i.e. M^T maps each centred source onto its target
        mat, _, rank, _ = np.linalg.lstsq(s, d, rcond=None)
        if rank < 3:
            raise ValueError("affine needs at least 4 landmarks that are not all on one plane")
        mat = mat.T
    else:
        u, sv, vt = np.linalg.svd(d.T @ s)
        rot = u @ vt
        if np.linalg.det(rot) < 0:
            vt[-1] *= -1
            rot = u @ vt
        scale = 1.0 if model == "rigid" else float(sv.sum() / max(float(np.sum(s * s)), 1e-12))
        mat = scale * rot
    corr = np.eye(4)
    corr[:3, :3] = mat
    corr[:3, 3] = cd - mat @ cs
    return corr


def corr_apply(corr: np.ndarray, pts_zyx) -> np.ndarray:
    pts = _as_points(np.atleast_2d(pts_zyx))
    return pts @ corr[:3, :3].T + corr[:3, 3]


def correction_summary(src_zyx, dst_zyx, model: str, radius_vox: float | None = None) -> dict[str, Any]:
    """Fit plus per-landmark residuals and a leave-one-out check.

    ``residual_vox[i]`` is the distance between the corrected source point and
    its target. ``loo_vox[i]`` refits without landmark ``i`` and predicts it: a
    small residual with a large ``loo`` means the pair is merely being fitted.
    ``model="none"`` reports the raw mismatch without fitting anything. The
    fitted map itself is returned under ``correction`` (forward / backward).
    ``model="local"`` is exact at the landmarks by construction, so its
    residual only measures the backward-map solver and ``loo`` is undefined."""
    src = _as_points(src_zyx) if len(src_zyx) else np.zeros((0, 3))
    dst = _as_points(dst_zyx) if len(dst_zyx) else np.zeros((0, 3))
    raw = np.linalg.norm(src - dst, axis=1)
    out: dict[str, Any] = {"model": model, "n": int(len(src)), "ok": False,
                           "identity_rms_vox": float(np.sqrt(np.mean(raw ** 2))) if len(src) else float("nan")}
    identity = LinearCorrection(np.eye(4))
    if not len(src):
        out.update(ok=True, residual_vox=[], loo_vox=[], rms_vox=float("nan"), max_vox=float("nan"),
                   loo_rms_vox=float("nan"), correction=identity, matrix=np.eye(4).tolist())
        return out
    if model == "none":
        out.update(ok=True, residual_vox=raw.tolist(), loo_vox=[float("nan")] * len(src),
                   rms_vox=out["identity_rms_vox"], max_vox=float(raw.max()),
                   loo_rms_vox=float("nan"), correction=identity, matrix=np.eye(4).tolist())
        return out
    if model == "local":
        local = LocalCorrection(list(zip(src.tolist(), dst.tolist())),
                                radius_vox or DEFAULT_RADIUS_MM * 1000 / VOXEL_UM)
        remainder = local.max_step()
        if remainder > 1e-3:
            out["error"] = (f"the local map folds (unsolved remainder {remainder:.3f} vox): landmarks push against "
                            "each other too close for the radius; increase the radius or move them apart")
            return out
        res = np.linalg.norm(local.backward(dst) - src, axis=1)
        out.update(ok=True, correction=local, residual_vox=res.tolist(), loo_vox=[float("nan")] * len(src),
                   rms_vox=float(np.sqrt(np.mean(res ** 2))), max_vox=float(res.max()), loo_rms_vox=float("nan"),
                   radius_vox=local.radius_vox, sigma_vox=local.sigma,
                   move_vox=np.linalg.norm(local.vectors, axis=1).tolist())
        return out
    try:
        corr = fit_linear_correction(src, dst, model)
    except ValueError as exc:
        out["error"] = str(exc)
        return out
    res = np.linalg.norm(corr_apply(corr, src) - dst, axis=1)
    loo = np.full(len(src), np.nan)
    for i in range(len(src)):
        keep = np.arange(len(src)) != i
        if keep.sum() < MIN_POINTS[model]:
            continue
        try:
            loo[i] = np.linalg.norm(corr_apply(fit_linear_correction(src[keep], dst[keep], model), src[i:i + 1])[0] - dst[i])
        except ValueError:
            continue
    out.update(ok=True, correction=LinearCorrection(corr), matrix=corr.tolist(), residual_vox=res.tolist(),
               loo_vox=loo.tolist(), rms_vox=float(np.sqrt(np.mean(res ** 2))), max_vox=float(res.max()),
               loo_rms_vox=float(np.sqrt(np.nanmean(loo ** 2))) if np.isfinite(loo).any() else float("nan"))
    return out


def report_lines(summary: dict[str, Any], voxel_um: float = VOXEL_UM) -> list[str]:
    """Human-readable fit report, one line per landmark plus a header."""
    if not summary.get("ok"):
        return [f"cannot fit: {summary.get('error')}"]
    res, loo = summary["residual_vox"], summary["loo_vox"]
    fmt = lambda v: "-" if not np.isfinite(v) else f"{v * voxel_um:.3f}"  # noqa: E731
    if not res:
        return ["no landmarks yet: click where a label is, then where it should be"]
    head = (f"{summary['model']}: {summary['n']} landmarks | RMS residual {fmt(summary['rms_vox'])} um"
            f" (before correction {fmt(summary['identity_rms_vox'])} um) | max {fmt(summary.get('max_vox', float('nan')))} um")
    if summary["model"] == "local":
        head += f" | radius {summary['radius_vox'] * voxel_um:.0f} um"
        if 2 * summary["sigma_vox"] > summary["radius_vox"] * 1.01:
            largest = max(summary["move_vox"]) * voxel_um
            head += (f", widened to {2 * summary['sigma_vox'] * voxel_um:.0f} um"
                     f" (the radius must be at least 2 x the largest move, {largest:.0f} um)")
        head += " | the influence fades within about the radius"
        return [head] + [f"  pair {i + 1:2d}: moves {m * voxel_um:.3f} um   solver residual {fmt(r)} um"
                         for i, (m, r) in enumerate(zip(summary["move_vox"], res))]
    head += f" | leave-one-out RMS {fmt(summary.get('loo_rms_vox', float('nan')))} um"
    return [head] + [f"  pair {i + 1:2d}: residual {fmt(r)} um   leave-one-out {fmt(lo)} um"
                     for i, (r, lo) in enumerate(zip(res, loo))]


# ---------------------------------------------------------------------------
# preview resampling
# ---------------------------------------------------------------------------

def _resample_block(base, corr, z0, z1, y0, y1, x0, x1) -> np.ndarray:
    """out[r] = base[backward(r)] (nearest) for the block [z0:z1, y0:y1, x0:x1].

    ``corr`` is a correction object (``.backward``) or a plain 4x4 matrix."""
    from scipy import ndimage

    backward = corr.backward if hasattr(corr, "backward") else LinearCorrection(corr).backward
    zz, yy, xx = np.meshgrid(np.arange(z0, z1), np.arange(y0, y1), np.arange(x0, x1), indexing="ij")
    pts = np.stack([zz.ravel(), yy.ravel(), xx.ravel()], axis=1).astype(np.float64)
    src = np.asarray(backward(pts, (z0, z1)))
    lo = np.maximum(np.floor(src.min(axis=0)).astype(int) - 1, 0)
    hi = np.minimum(np.ceil(src.max(axis=0)).astype(int) + 2, base.shape)
    block = np.asarray(base[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]])       # only the needed source window
    out = ndimage.map_coordinates(block, (src - lo).T, order=0, mode="constant", cval=0)
    return out.reshape(z1 - z0, y1 - y0, x1 - x0).astype(np.uint16)


class CorrectedLabel:
    """Array-like view of a (z, y, x) label with a correction applied.

    Slices are resampled on demand (nearest neighbour), so a viewer only pays
    for what it displays and changing the correction is instant at any size.
    Supports basic indexing (ints, unit-step slices, Ellipsis)."""

    def __init__(self, base, corr):
        self.base = base
        self.corr = LinearCorrection(corr) if isinstance(corr, np.ndarray) else corr
        self.shape = tuple(int(v) for v in base.shape)
        self.dtype = np.dtype(np.uint16)
        self.ndim = 3

    def __getitem__(self, idx):
        if not isinstance(idx, tuple):
            idx = (idx,)
        if Ellipsis in idx:
            at = idx.index(Ellipsis)
            idx = idx[:at] + (slice(None),) * (3 - (len(idx) - 1)) + idx[at + 1:]
        axes = list(idx) + [slice(None)] * (3 - len(idx))
        if len(axes) != 3:
            raise IndexError(f"too many indices for a 3D label: {idx}")
        bounds, squeezes = [], []
        for ax, (size, item) in enumerate(zip(self.shape, axes)):
            if isinstance(item, (int, np.integer)):
                at = int(item) % size
                bounds.append((at, at + 1))
                squeezes.append(ax)
            elif isinstance(item, slice):
                start, stop, step = item.indices(size)
                if step != 1:
                    raise NotImplementedError("strided slices are not supported")
                bounds.append((start, stop))
            else:
                raise NotImplementedError(f"indexing with {type(item).__name__} is not supported")
        (z0, z1), (y0, y1), (x0, x1) = bounds
        out = _resample_block(self.base, self.corr, z0, z1, y0, y1, x0, x1)
        return out.squeeze(axis=tuple(squeezes)) if squeezes else out


# ---------------------------------------------------------------------------
# excluded atlas regions (the same config key the registration honours)
# ---------------------------------------------------------------------------

def excluded_keywords(sample_dir: Path) -> list[str]:
    try:
        reg = json.loads((Path(sample_dir) / "config.json").read_text(encoding="utf-8")).get("registration", {})
    except (OSError, json.JSONDecodeError):
        return []
    return [str(p).strip() for p in (reg.get("atlas_exclude_keywords") or []) if str(p).strip()]


def _region_csv_path(sample_dir: Path) -> Path:
    from pipeline_modules.utils.data_paths import expand_config_path

    try:
        cfg = json.loads((Path(sample_dir) / "config.json").read_text(encoding="utf-8"))
        return Path(expand_config_path(cfg["analysis"]["density_config"]))
    except (KeyError, TypeError, RuntimeError, OSError, json.JSONDecodeError):
        return Path(__file__).with_name("Region_Csv_Rev2_updated.CSV")


def drop_excluded(label_zyx: np.ndarray, sample_dir: Path) -> tuple[np.ndarray, list[int]]:
    """Background inside the excluded atlas regions; returns (label, ids dropped)."""
    from pipeline_modules.registration.label_codec import atlas_ids_matching

    keywords = excluded_keywords(sample_dir)
    if not keywords:
        return label_zyx, []
    ids = atlas_ids_matching(keywords, _region_csv_path(sample_dir), np.unique(label_zyx))
    return np.where(np.isin(label_zyx, ids), 0, label_zyx), ids.tolist()


# ---------------------------------------------------------------------------
# transforms on disk
# ---------------------------------------------------------------------------

def transform_chain_files(sample_dir: Path) -> list[Path]:
    """Forward transform files in chain order. Measured meaning (ANTs, on disk):
    the chain maps a *sample* point to the atlas — ``A(W(p))``: warp field
    first, then the affine file as written. It is the pull map used to
    resample the atlas into the sample."""
    files = [p for p in (Path(sample_dir) / "transforms").glob("fwd_*")]
    return sorted(files, key=lambda p: int(p.name.split("_")[1]))


def inverse_chain_files(sample_dir: Path) -> list[Path]:
    """Atlas -> sample chain: ``Wi(A^-1(q))`` with the *same* affine file."""
    files = [p for p in (Path(sample_dir) / "transforms").glob("inv_*")]
    return sorted(files, key=lambda p: int(p.name.split("_")[1]))


def transform_fingerprint(sample_dir: Path) -> list[str]:
    files = transform_chain_files(sample_dir) + inverse_chain_files(sample_dir)
    return [f"{p.name}:{p.stat().st_size}:{int(p.stat().st_mtime)}" for p in sorted(files)]


def _warp_files(sample_dir: Path) -> tuple[Path, Path] | None:
    tdir = Path(sample_dir) / "transforms"
    fwd = [p for p in tdir.glob("fwd_*Warp.nii.gz") if "InverseWarp" not in p.name]
    inv = list(tdir.glob("inv_*InverseWarp.nii.gz"))
    if len(fwd) == 1 and len(inv) == 1:
        return fwd[0], inv[0]
    if fwd or inv:
        raise RuntimeError(f"expected one forward and one inverse warp field, found {[p.name for p in fwd + inv]}")
    return None


def _affine_files(sample_dir: Path) -> tuple[Path, Path]:
    tdir = Path(sample_dir) / "transforms"
    fwd, inv = list(tdir.glob("fwd_*GenericAffine.mat")), list(tdir.glob("inv_*GenericAffine.mat"))
    if len(fwd) != 1 or len(inv) != 1:
        raise RuntimeError(f"expected one forward and one inverse affine file, found {[p.name for p in fwd + inv]}")
    return fwd[0], inv[0]


def _write_matrix(path: Path, matrix: np.ndarray) -> None:
    import ants

    transform = ants.new_ants_transform()
    transform.set_fixed_parameters([0.0, 0.0, 0.0])
    transform.set_parameters(np.concatenate([matrix[:3, :3].ravel(), matrix[:3, 3]]))
    ants.write_transform(transform, str(path))


def _read_matrix(path: Path) -> np.ndarray:
    """Stored affine as a plain 4x4 (ITK stores M, t and a centre c: M (p - c) + c + t)."""
    import ants

    transform = ants.read_transform(str(path))
    params = np.asarray(transform.parameters, dtype=np.float64)
    centre = np.asarray(transform.fixed_parameters, dtype=np.float64)[:3]
    mat, shift = params[:9].reshape(3, 3), params[9:12]
    out = np.eye(4)
    out[:3, :3] = mat
    out[:3, 3] = centre + shift - mat @ centre
    return out


def bake_correction(sample_dir: Path, correction, log=print) -> dict[str, Any]:
    """Merge a correction into the stored transforms, in place. The caller backs up first.

    No file is added or renamed, so every consumer sees the same chain shape.
    ``correction`` works in (z, y, x) voxel index order; coordinates are
    permuted here, the transform files are (x, y, z).

    * warp fields present: the inverse field becomes ``C(p + e(p))`` (exact,
      pointwise) and the forward field ``W(C^-1(r))`` (the smooth displacement
      field is trilinearly resampled: sub-voxel error, checked by
      :func:`check_correction`);
    * affine only: both affine files get ``A o C^-1`` (exact, linear corrections only)."""
    import ants

    corr = correction.in_xyz()
    warps = _warp_files(sample_dir)
    if warps is None:
        if not isinstance(corr, LinearCorrection):
            raise RuntimeError("a 'local' correction needs warp fields; this registration only has an affine transform")
        fwd_aff, inv_aff = _affine_files(sample_dir)
        new = _read_matrix(fwd_aff) @ np.linalg.inv(corr.matrix)
        _write_matrix(fwd_aff, new)
        _write_matrix(inv_aff, new)
        log(f"merged the correction into {fwd_aff.name} and {inv_aff.name}")
        return {"mode": "affine", "files": [fwd_aff.name, inv_aff.name]}

    from scipy import ndimage

    fwd_warp, inv_warp = warps

    inverse = ants.image_read(str(inv_warp))
    e = inverse.numpy()                                          # (X, Y, Z, 3) displacement in voxel units
    grid = np.indices(e.shape[:3], dtype=np.float64).reshape(3, -1).T
    landed = corr.forward(grid + e.reshape(-1, 3))
    ants.image_write(inverse.new_image_like((landed - grid).reshape(e.shape).astype(np.float32)), str(inv_warp))
    del e, grid, landed

    forward = ants.image_read(str(fwd_warp))
    d = forward.numpy()
    new_d = np.empty_like(d)
    nx, ny, nz = d.shape[:3]
    step = 16
    for z0 in range(0, nz, step):                                # slab-wise to bound memory
        z1 = min(z0 + step, nz)
        target = np.stack(np.broadcast_arrays(np.arange(nx)[:, None, None], np.arange(ny)[None, :, None],
                                              np.arange(z0, z1)[None, None, :]), axis=-1).reshape(-1, 3).astype(np.float64)
        source = corr.backward(target, (z0, z1))
        sampled = np.stack([ndimage.map_coordinates(d[..., k], source.T, order=1, mode="nearest") for k in range(3)], axis=1)
        new_d[:, :, z0:z1, :] = (source + sampled - target).reshape(nx, ny, z1 - z0, 3)
    ants.image_write(forward.new_image_like(new_d), str(fwd_warp))
    log(f"merged the correction into {fwd_warp.name} and {inv_warp.name}")
    return {"mode": "warp_fields", "files": [fwd_warp.name, inv_warp.name]}


def _map_points(points_xyz: np.ndarray, files: list[Path]) -> np.ndarray:
    import ants
    import pandas as pd

    return np.asarray(ants.apply_transforms_to_points(
        3, pd.DataFrame(np.asarray(points_xyz, dtype=np.float64), columns=["x", "y", "z"]), [str(p) for p in files]))


def _probe_points(label_zyx: np.ndarray, n: int = 400, seed: int = 0) -> np.ndarray:
    """Random voxel centres (x, y, z) inside the labelled volume, eroded away
    from the surface when the volume is big enough to allow it."""
    from scipy import ndimage

    for iterations in (5, 3, 2, 1, 0):
        inner = np.asarray(label_zyx) > 0
        if iterations:
            inner = ndimage.binary_erosion(inner, iterations=iterations)
        zz, yy, xx = np.nonzero(inner[::2, ::2, ::2])
        if len(zz) >= 20:
            break
    if not len(zz):
        raise RuntimeError("the registered label is empty: nothing to probe the transforms with")
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(zz), size=min(n, len(zz)), replace=False)
    return np.stack([xx[pick] * 2.0, yy[pick] * 2.0, zz[pick] * 2.0], axis=1) + 0.5


def check_correction(sample_dir: Path, probe_xyz: np.ndarray, g_old: np.ndarray, correction) -> dict[str, float]:
    """Numeric acceptance of a merged correction: real points through the real files.

    * ``inverse``: atlas points must land exactly on ``C`` of their old sample
      position (the inverse field is merged pointwise);
    * ``forward``: ``G_new(C(p))`` must reproduce ``G_old(p)`` (the forward
      field is resampled, hence sub-voxel error);
    * ``round_trip``: the two chains must still invert each other.
    Each must stay under :data:`LIMITS`."""
    corr = correction.in_xyz()
    moved = corr.forward(probe_xyz)
    g_new = _map_points(moved, transform_chain_files(sample_dir))
    h_new = _map_points(g_old, inverse_chain_files(sample_dir))
    back = _map_points(g_new, inverse_chain_files(sample_dir))
    return {
        "inverse_vox": float(np.abs(h_new - moved).max()),
        "forward_vox": float(np.linalg.norm(g_new - g_old, axis=1).max()),
        "round_trip_vox": float(np.linalg.norm(back - moved, axis=1).max()),
    }


def correction_record(sample_dir: Path) -> dict[str, Any] | None:
    """The applied-correction record, or None when absent or the transforms changed since."""
    path = Path(sample_dir) / "landmark_correction.json"
    if not path.exists():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("fingerprint_after") != transform_fingerprint(sample_dir):
        return None
    return record


# ---------------------------------------------------------------------------
# 25 um label
# ---------------------------------------------------------------------------

def resolve_atlas_paths(sample_dir: Path, atlas_image: Path | None, atlas_label: Path | None) -> tuple[Path, Path]:
    """Atlas image / annotation actually used for the registration: explicit
    arguments, else the sample config, else the v2 reference defaults."""
    from pipeline_modules.utils.data_paths import expand_config_path, reference_dir

    sample_dir = Path(sample_dir)
    image, label = atlas_image, atlas_label
    config = sample_dir / "config.json"
    if config.exists() and (image is None or label is None):
        try:
            reg = json.loads(config.read_text(encoding="utf-8")).get("registration", {})
            image = image or Path(expand_config_path(reg["atlas_path"]))
            label = label or Path(expand_config_path(reg["annotation_path"]))
        except (KeyError, RuntimeError, OSError, json.JSONDecodeError):
            pass
    image = image or reference_dir() / "atlas.tiff"
    label = label or reference_dir() / "atlas_label_v2_uint16.tiff"
    return Path(image), Path(label)


def ensure_base_label_25um(sample_dir: Path, atlas_image: Path | None = None, atlas_label: Path | None = None,
                           log=print) -> tuple[Any, bool]:
    """(zarr array of the registered atlas label on the 25 um grid, rebuilt?).

    Cached under ``qc/label_25um_base.zarr`` with a fingerprint of the transform
    files and the exclusion list, so it is rebuilt whenever either changes.
    Regions in ``registration.atlas_exclude_keywords`` are background."""
    import ants
    import zarr

    from pipeline_modules.registration.ANTs_registration import _ants_image_read
    from pipeline_modules.registration.label_codec import atlas_ids_matching, load_label_array_preserving_ids
    from pipeline_modules.utils.zarr_io import create_output_zarr, mark_ngff_label

    sample_dir = Path(sample_dir)
    path, meta = sample_dir / BASE_LABEL, sample_dir / BASE_LABEL_META
    fingerprint = transform_fingerprint(sample_dir)
    keywords = excluded_keywords(sample_dir)
    if path.exists() and meta.exists():
        saved = json.loads(meta.read_text(encoding="utf-8"))
        if saved.get("fingerprint") == fingerprint and saved.get("exclude_keywords", []) == keywords:
            return zarr.open_group(str(path), mode="r")["0"], False
    if not fingerprint:
        raise FileNotFoundError(f"no fwd_* transforms under {sample_dir / 'transforms'}")
    atlas_image, atlas_label = resolve_atlas_paths(sample_dir, atlas_image, atlas_label)
    fixed = _ants_image_read(sample_dir / "ch0_downsample" / "volume.nii.gz")
    atlas = _ants_image_read(atlas_image)
    atlas.set_direction(np.eye(3))
    moving = ants.from_numpy(load_label_array_preserving_ids(str(atlas_label)), spacing=atlas.spacing,
                             origin=atlas.origin, direction=atlas.direction)
    log(f"building the 25 um label from {len(fingerprint)} transform file(s)")
    warped = ants.apply_transforms(fixed=fixed, moving=moving, transformlist=[str(p) for p in transform_chain_files(sample_dir)],
                                   interpolator="nearestNeighbor")
    vol = np.transpose(warped.numpy(), (2, 1, 0)).astype(np.uint16)
    vol, dropped = drop_excluded(vol, sample_dir)
    if dropped:
        log(f"dropped {len(dropped)} atlas region id(s) excluded by the sample config: {dropped}")
    create_output_zarr(path, vol.shape, (64, 256, 256), np.uint16, data=vol)
    mark_ngff_label(path)
    meta.write_text(json.dumps({"fingerprint": fingerprint, "shape_zyx": list(vol.shape),
                                "atlas_label": str(atlas_label), "exclude_keywords": keywords}, indent=1), encoding="utf-8")
    return zarr.open_group(str(path), mode="r")["0"], True


# ---------------------------------------------------------------------------
# apply / undo
# ---------------------------------------------------------------------------

def _ants_label_image(vol_zyx: np.ndarray, fixed) -> "Any":
    """The 25 um label as the ANTs (x, y, z) image the pipeline's label writers expect."""
    import ants

    return ants.from_numpy(np.transpose(vol_zyx.astype(np.float32), (2, 1, 0)), spacing=fixed.spacing,
                           origin=fixed.origin, direction=fixed.direction)


def apply_correction(sample_dir: Path, pairs, model: str, radius_vox: float | None = None, atlas_image: Path | None = None,
                     atlas_label: Path | None = None, log=print) -> dict[str, Any]:
    """Merge the landmark correction into the stored transforms and regenerate every label product.

    Order: probe the existing chain -> back up -> merge the correction into the
    transform files -> numeric gate on real points (restores the backup and
    raises if it fails) -> rebuild the 25 um label from disk (this also
    exercises the merged chain) -> full-resolution label -> hemisphere label ->
    factor-4 brain-mask cache -> record. Landmarks are (z, y, x) voxel indices."""
    from pipeline_modules.registration.ANTs_registration import BidirectionalRegistration, _ants_image_read
    from pipeline_modules.registration.atlas_label_to_hemisphere import convert_hemisphere_from_transform
    from pipeline_modules.registration.brain_mask_ds import brain_mask_ds_path
    from pipeline_modules.registration.orientation import axes_from_flip
    from pipeline_modules.utils.zarr_io import mark_ngff_label

    sample_dir = Path(sample_dir)
    summary = correction_summary([p[0] for p in pairs], [p[1] for p in pairs], model, radius_vox)
    if not summary.get("ok"):
        raise ValueError(summary.get("error", "correction could not be fitted"))
    correction = summary["correction"]
    original_shape = tuple(json.loads((sample_dir / "original_shape.json").read_text(encoding="utf-8"))["original_shape"])

    vol_old = np.asarray(ensure_base_label_25um(sample_dir, atlas_image, atlas_label, log=log)[0])
    probe = _probe_points(vol_old)
    g_old = _map_points(probe, transform_chain_files(sample_dir))
    pre = float(np.abs(_map_points(g_old, inverse_chain_files(sample_dir)) - probe).max())
    if pre > LIMITS["round_trip_vox"]:
        raise RuntimeError(f"existing transforms do not invert each other (round trip error {pre:.2f} vox); nothing was changed")

    backup = sample_dir / "Temp" / f"before_landmark_correction_{time.strftime('%Y%m%d-%H%M%S')}"
    backup.mkdir(parents=True, exist_ok=True)
    for p in sorted((sample_dir / "transforms").iterdir()):
        if p.is_file():
            shutil.copy2(p, backup / p.name)
    moved = []
    for rel in LABEL_PRODUCTS:
        if (sample_dir / rel).exists():
            shutil.move(str(sample_dir / rel), str(backup / rel))
            moved.append(rel)

    baked = bake_correction(sample_dir, correction, log=log)
    checks = check_correction(sample_dir, probe, g_old, correction)
    failed = {k: v for k, v in checks.items() if v > LIMITS[k]}
    if failed:
        for p in backup.iterdir():
            if p.is_file():
                shutil.copy2(p, sample_dir / "transforms" / p.name)
        raise RuntimeError(f"merged correction failed its numeric gate {failed} (limits {LIMITS}); transforms restored, nothing else changed")
    log("numeric gate: " + ", ".join(f"{k}={v:.4f} vox" for k, v in checks.items()))

    vol25 = np.asarray(ensure_base_label_25um(sample_dir, atlas_image, atlas_label, log=log)[0])
    fixed = _ants_image_read(sample_dir / "ch0_downsample" / "volume.nii.gz")
    reg = BidirectionalRegistration.__new__(BidirectionalRegistration)
    reg.sample_dir = sample_dir
    reg.original_shape = original_shape
    reg.zarr_chunk_size = (256, 256, 256)
    reg.upsample_label_chunked(_ants_label_image(vol25, fixed), str(sample_dir / "Temp" / "unused"),
                               zarr_output=sample_dir / "upsampled_atlas_label.zarr")
    mark_ngff_label(sample_dir / "upsampled_atlas_label.zarr")
    log("full-resolution label written")

    if "atlas_label_hemisphere.zarr" in moved:
        flip_axes = ()
        orientation = sample_dir / "qc" / "orientation_check.json"
        if orientation.exists():
            flip_axes = axes_from_flip(json.loads(orientation.read_text(encoding="utf-8")).get("applied_flip", [False] * 3))
        atlas_img, atlas_lab = resolve_atlas_paths(sample_dir, atlas_image, atlas_label)
        fixed_dir = _ants_image_read(sample_dir / "ch0_downsample" / "volume.nii.gz")
        fixed_dir.set_direction(np.eye(3))
        convert_hemisphere_from_transform(sample_dir, sample_dir / "atlas_label_hemisphere.zarr", atlas_lab,
                                          fixed_image=fixed_dir, target_shape=original_shape, flip_axes=flip_axes,
                                          label_zyx=vol25)
        log("hemisphere label written")

    reg._write_ds_brain_mask_cache(_ants_label_image(vol25, fixed), brain_mask_ds_path(sample_dir / "upsampled_atlas_label.zarr"))
    log("brain-mask cache written")

    record = {
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "sample_dir": str(sample_dir),
        "model": model,
        "radius_vox": summary.get("radius_vox"),
        "sigma_vox": summary.get("sigma_vox"),
        "pairs_zyx": [[list(map(float, a)), list(map(float, b))] for a, b in pairs],
        "matrix_zyx": summary.get("matrix"),
        "residual_vox": summary["residual_vox"],
        "loo_vox": summary["loo_vox"],
        "rms_vox": summary["rms_vox"],
        "identity_rms_vox": summary["identity_rms_vox"],
        "merged_into": baked,
        "chain_checks_vox": checks,
        "backup": str(backup),
        "regenerated_products": moved,
        "fingerprint_after": transform_fingerprint(sample_dir),
    }
    (sample_dir / "landmark_correction.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def undo_correction(sample_dir: Path, log=print) -> dict[str, Any]:
    """Put back the transforms and label products from the backup of the last applied correction.

    The corrected label products are not deleted: they are parked under
    ``Temp/landmark_correction_undo_<stamp>/``."""
    sample_dir = Path(sample_dir)
    record = json.loads((sample_dir / "landmark_correction.json").read_text(encoding="utf-8"))
    backup = Path(record["backup"])
    if not backup.is_dir():
        raise FileNotFoundError(f"backup folder is gone: {backup}")
    for p in backup.iterdir():
        if p.is_file():
            shutil.copy2(p, sample_dir / "transforms" / p.name)
    park = sample_dir / "Temp" / f"landmark_correction_undo_{time.strftime('%Y%m%d-%H%M%S')}"
    park.mkdir(parents=True, exist_ok=True)
    restored = []
    for rel in record.get("regenerated_products", []):
        if (sample_dir / rel).exists():
            shutil.move(str(sample_dir / rel), str(park / rel))
        if (backup / rel).exists():
            shutil.move(str(backup / rel), str(sample_dir / rel))
            restored.append(rel)
    (sample_dir / "landmark_correction.json").rename(park / "landmark_correction.json")
    log(f"transforms restored from {backup.name}; label products restored: {restored or 'none (they will be rebuilt from the restored transforms)'}")
    return {"backup": str(backup), "parked": str(park), "restored_products": restored}


def harness_environment(sample_dir: Path, base_env: dict | None = None) -> dict:
    """Environment for launching ``pipeline_modules.harness`` on this sample.

    The harness resolves its queue and log folders from ``YIFU_ANALYSIS_ROOT``
    / ``YIFU_ACTIVE_DIR`` and falls back to ``H:\arivis-analysis``, which does
    not exist on every machine. When the variables are not set they are derived
    from the sample path (``<root>/_active/<batch>/<sample>``), and the repo
    goes onto ``PYTHONPATH`` because the harness starts children in the sample
    folder."""
    import os

    env = dict(os.environ if base_env is None else base_env)
    sample_dir = Path(sample_dir).resolve()
    if "YIFU_ANALYSIS_ROOT" not in env:
        for parent in sample_dir.parents:
            if parent.name == "_active":
                env["YIFU_ANALYSIS_ROOT"] = str(parent.parent)
                env.setdefault("YIFU_ACTIVE_DIR", str(parent))
                break
    repo = Path(__file__).resolve().parents[2]
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(repo) + (os.pathsep + existing if existing else "")
    return env


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Landmark-based manual correction of a registration.")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("fit", "apply"):
        p = sub.add_parser(name)
        p.add_argument("--sample-dir", required=True)
        p.add_argument("--landmarks", required=True,
                       help="JSON file: [[src_zyx, dst_zyx], ...] or {\"pairs\": [...], \"model\": ..., \"radius_mm\": ...}")
        p.add_argument("--model", default="", choices=["", *MODELS])
        p.add_argument("--radius-mm", type=float, default=None, help="neighbourhood radius of the local model")
        p.add_argument("--atlas-image", default="")
        p.add_argument("--atlas-label", default="")
    sub.add_parser("undo").add_argument("--sample-dir", required=True)
    return parser.parse_args(argv)


def load_landmarks(path: Path) -> tuple[list, str, float]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        return payload["pairs"], payload.get("model", ""), float(payload.get("radius_mm") or DEFAULT_RADIUS_MM)
    return payload, "", DEFAULT_RADIUS_MM


def main(argv=None) -> int:
    args = _parse_args(argv)
    sample_dir = Path(args.sample_dir)
    if args.command == "undo":
        if correction_record(sample_dir) is None and not (sample_dir / "landmark_correction.json").exists():
            print("no applied landmark correction to undo")
            return 1
        print(undo_correction(sample_dir, log=lambda m: print(m, flush=True)))
        return 0
    pairs, model_in_file, radius_mm = load_landmarks(Path(args.landmarks))
    model = args.model or model_in_file or "affine"
    radius_mm = args.radius_mm if args.radius_mm is not None else radius_mm
    atlas_image = Path(args.atlas_image) if args.atlas_image else None
    atlas_label = Path(args.atlas_label) if args.atlas_label else None
    summary = correction_summary([p[0] for p in pairs], [p[1] for p in pairs], model, radius_mm * 1000 / VOXEL_UM)
    print("\n".join(report_lines(summary)))
    if not summary.get("ok"):
        return 1
    if args.command == "apply":
        apply_correction(sample_dir, pairs, model, radius_mm * 1000 / VOXEL_UM, atlas_image, atlas_label,
                         log=lambda m: print(m, flush=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
