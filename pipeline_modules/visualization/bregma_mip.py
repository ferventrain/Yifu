"""Render slab-MIP screenshots from a brain Zarr at bregma-anchored atlas coordinates.

``--plane`` picks the slab normal (default ``coronal``, the original behaviour).
All planes follow the axis contract of ``atlas_slice.py`` (PLANE_TO_FIXED_AXIS /
PLANE_TO_OUTPUT_AXES) and keep atlas index order in the image (row 0 top, col 0
left):

* ``coronal``: normal = atlas AP. Rows DV, cols ML; slab at ``--bregma-mm``.
* ``sagittal``: normal = atlas ML. Rows DV (dorsal up), cols AP (anterior on
  the LEFT). ``--bregma-mm`` is the ML offset from the atlas midline (atlas ML
  index 228); 0 = midline.
* ``horizontal``: normal = atlas DV. Rows AP (anterior at the TOP), cols ML in
  the coronal columns' left/right direction. ``--bregma-mm`` is the DV offset
  from the bregma DV level (atlas DV index 18); 0 = bregma level, positive
  ventral.

``--thickness-mm`` is always the slab thickness along the normal; positive
``--bregma-mm`` lowers the AP index on coronal and raises the index on the
other two axes (same ``bregma-mm`` convention as ``atlas_slice.py``). The
planes are supported by ``--space atlas-band`` and ``--space atlas``;
``--space native`` cuts the slab on the sample's own AP axis with a manual
bregma anchor, which has no midline/DV reference, so it is coronal-only.
Non-coronal PNGs carry A/P/D/V orientation letters just outside the image.

The tool intentionally avoids re-running registration. Two spaces:

* **atlas (default, ``--space atlas``)**: the slab is cut in standard atlas
  space (AP window around the bregma coordinate), every atlas-grid point of
  the slab is mapped back to native image space with the stored pipeline
  ``transforms/`` (fwd, atlas->downsample grid, then the same index rescale
  the pipeline used to write ``upsampled_atlas_label.zarr``), the full-res
  signal Zarr is sampled at those points, and the MIP is taken along the
  atlas AP axis -- an orthogonal camera view down the atlas AP axis. The
  transform convention is cross-validated against ``upsampled_atlas_label.zarr``
  on an interior atlas landmark before any sampling. Several same-sample
  signal zarrs render as an additive false-color composite (``--cmap`` per
  channel); atlas region boundaries draw as thin smooth dashed vector lines
  (``--boundary-color/-linewidth/-style``).
* **native (``--space native``)**: slab taken directly on the sample AP axis
  with a manual bregma anchor (``--bregma-index`` or ``--bregma-offset-mm`` +
  ``--anterior``) and optional ``--tilt-deg`` angle correction; transforms
  only serve as an anchor. Works on any Zarr without registration outputs.
* **atlas-band (``--space atlas-band``)**: the same atlas-space slab as
  ``atlas`` (bregma-anchored, boundaries warped into native space), but the
  MIP maxes native voxels inside each pixel's own curved AP window instead of
  resampling a fine atlas grid -- full native resolution (e.g. 1.8/1.8/2.0 um)
  at a fraction of the memory and time. The projection direction is the
  native AP axis within the band, a first-order approximation of the
  atlas-orthogonal camera. ``--zarr`` may point at an Imaris ``.ims`` file:
  the signal is then streamed straight from that file's pyramid level
  (``--ims-level``, default 0 = full resolution, no L0 zarr needed), clipped
  to the registered grid from ``original_shape.json``.

Sample Zarr convention (same as the rest of the repo): arrays are ``(z, y, x)``
with z = DV (the TIFF stack axis), y = AP, x = ML. A coronal MIP therefore has
rows = DV and cols = ML, matching atlas coronal slices in ``atlas_slice.py``.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

from pipeline_modules.segmentation.zarr_utils import open_zarr_dataset  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_VOXEL_XYZ_UM = (1.8, 1.8, 2.0)
# Same approximate Allen CCF 25 um bregma voxel as atlas_slice.py.
DEFAULT_BREGMA_DV_AP_ML = (18, 216, 228)
AXIS_NAMES_DV_AP_ML = ("DV", "AP", "ML")


# ---------------------------------------------------------------------------
# Imaging planes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlaneSpec:
    """Which atlas axis is the slab normal and which are the image rows/cols.

    ``axes`` is ``(rows, normal, cols)`` as indices into the atlas (DV, AP, ML)
    triplet; native arrays are (z, y, x) = (DV, AP, ML), so the same indices
    apply to both. The image keeps atlas index order (row 0 top, col 0 left);
    atlas DV and AP indices increase ventral and posterior, so every plane is
    already in its anatomical display orientation.
    """

    name: str
    axes: tuple[int, int, int]  # (rows, normal, cols) into (DV, AP, ML) == (z, y, x)
    offset_ref: str  # what --bregma-mm is measured from, e.g. "from midline"

    @property
    def normal(self) -> str:
        """Slab-normal atlas axis name: "AP", "ML" or "DV"."""
        return AXIS_NAMES_DV_AP_ML[self.axes[1]]

    @property
    def row_tag(self) -> str:
        """Axis name for logs: z / ap / ml."""
        return ("z", "ap", "ml")[self.axes[0]]

    @property
    def normal_tag(self) -> str:
        return ("z", "ap", "ml")[self.axes[1]]

    @property
    def col_tag(self) -> str:
        return ("z", "ap", "ml")[self.axes[2]]


PLANES = {
    "coronal": PlaneSpec("coronal", (0, 1, 2), "bregma AP"),
    "sagittal": PlaneSpec("sagittal", (0, 2, 1), "from midline"),
    "horizontal": PlaneSpec("horizontal", (1, 0, 2), "from bregma DV level"),
}
# plane -> (top, bottom, left, right) orientation letters; None = not labelled.
# Anatomical left/right is left off: the annotation carries no hemisphere ids.
ORIENTATION_LETTERS = {
    "sagittal": ("D", "V", "A", "P"),
    "horizontal": ("A", "P", None, None),
}


def resolve_plane(plane: str | PlaneSpec) -> PlaneSpec:
    if isinstance(plane, PlaneSpec):
        return plane
    try:
        return PLANES[str(plane).strip().lower()]
    except KeyError:
        raise ValueError(f"plane must be one of {sorted(PLANES)}, got {plane!r}") from None


def plane_slab_center(spec: PlaneSpec, coordinate_mm: float, *, atlas_res_um: float = 25.0) -> float:
    """Atlas index of the slab centre along the plane normal.

    ``bregma-mm`` convention of ``atlas_slice.py``: anterior positive (lower AP
    index) for coronal; for the other planes the offset from the atlas anchor
    on the normal axis (sagittal ML index 228 = midline, horizontal DV index 18
    = bregma DV level) with positive = higher index.
    """
    sign = -1.0 if spec.axes[1] == 1 else 1.0
    return DEFAULT_BREGMA_DV_AP_ML[spec.axes[1]] + sign * float(coordinate_mm) * 1000.0 / atlas_res_um


def plane_label_slice(volume: np.ndarray, plane: str | PlaneSpec, index: int) -> np.ndarray:
    """Atlas (DV, AP, ML) label volume cut at ``index`` on the plane normal.

    Returns ``(rows, cols)`` for that plane. Rows are always the lower of the
    two in-plane axes (see ``PLANES``), so dropping the normal axis already
    gives the image orientation.
    """
    rows_axis, normal_axis, cols_axis = resolve_plane(plane).axes
    if not rows_axis < cols_axis:
        raise ValueError(f"{plane} does not keep atlas axis order in its image")
    key: list[slice | int] = [slice(None)] * 3
    key[normal_axis] = int(index)
    return np.asarray(volume[tuple(key)])


class AnchorError(RuntimeError):
    """Raised when no usable bregma anchor could be resolved."""


@dataclass
class ApAnchor:
    """Resolved position of bregma on the sample AP (zarr axis 1) grid.

    ``index`` is always expressed on the level-0 (full resolution) grid;
    ``index_for`` converts to the grid actually being rendered.
    """

    index: float  # continuous AP index of bregma at level 0
    anterior: str  # "low" | "high": which end of axis 1 is anterior
    source: str  # "bregma-index" | "bregma-offset" | "transforms"
    bregma_dv: float | None = None  # optional bregma DV row (level 0)
    bregma_ml: float | None = None  # optional bregma ML col (level 0)
    label_check: str = "skipped"

    def index_for(self, bregma_mm: float, ap_vox_um: float, *, level: int = 0) -> float:
        """AP index (on the rendered level grid) of a mm coordinate; anterior positive."""
        scale = 2**level
        sign = 1.0 if self.anterior == "high" else -1.0
        return self.index / scale + sign * bregma_mm * 1000.0 / (ap_vox_um * scale)


# ---------------------------------------------------------------------------
# Voxel-size resolution
# ---------------------------------------------------------------------------


def _multiscale_scale_zyx(group) -> tuple[float, float, float] | None:
    """Best-effort (z, y, x) micron scale from NGFF multiscales attrs."""
    try:
        multi = group.attrs.get("multiscales")
        if not multi:
            return None
        entry = multi[0]
        scale = entry.get("base_scale_zyx") or entry.get("scale")
        if scale:
            values = [float(v) for v in scale]
            if len(values) == 3:
                return tuple(values)  # type: ignore[return-value]
        for ds in entry.get("datasets") or []:
            ds_scale = ds.get("scale") or ds.get("coordinateTransformations")
            if isinstance(ds_scale, list):  # coordinateTransformations form
                for tf in ds_scale:
                    if isinstance(tf, dict) and tf.get("type") == "scale":
                        ds_scale = tf.get("scale")
                        break
            if ds_scale and len(ds_scale) == 3:
                return tuple(float(v) for v in ds_scale)  # type: ignore[return-value]
    except Exception:
        return None
    return None


def resolve_voxel_xyz_um(
    zarr_path: str | Path,
    *,
    explicit: str = "",
    config_path: str | Path | None = None,
    sample_dir: str | Path | None = None,
) -> tuple[tuple[float, float, float], str]:
    """Resolve native (x=ML, y=AP, z=DV) voxel size in microns.

    Priority: explicit flag > NGFF multiscales attrs > config.json
    ``input.resolution_xyz`` > repo default (with a warning).
    """
    if explicit.strip():
        parts = [float(p) for p in explicit.split(",")]
        if len(parts) != 3 or any(p <= 0 for p in parts):
            raise ValueError(f"--voxel-xyz-um must be three positive numbers, got: {explicit}")
        return (parts[0], parts[1], parts[2]), "flag"

    import zarr

    try:
        group = zarr.open_group(str(zarr_path), mode="r")
        scale_zyx = _multiscale_scale_zyx(group)
    except Exception:
        scale_zyx = None
    if scale_zyx:
        z_um, y_um, x_um = scale_zyx
        return (x_um, y_um, z_um), "zarr-multiscales"

    if config_path is None and sample_dir is not None:
        candidate = Path(sample_dir).parent / "config.json"
        if candidate.exists():
            config_path = candidate
    if config_path is not None and Path(config_path).exists():
        with open(config_path, encoding="utf-8-sig") as handle:
            cfg = json.load(handle)
        values = cfg.get("input", {}).get("resolution_xyz")
        if values and len(values) == 3:
            return (float(values[0]), float(values[1]), float(values[2])), f"config:{config_path}"

    logger.warning(
        "Voxel size not found in zarr attrs or config; using repo default %s um (x,y,z). "
        "Pass --voxel-xyz-um to override.",
        DEFAULT_VOXEL_XYZ_UM,
    )
    return DEFAULT_VOXEL_XYZ_UM, "default"


# ---------------------------------------------------------------------------
# Imaris (.ims) signal sources -- full L0 resolution without an L0 zarr
# ---------------------------------------------------------------------------


class ImsLevelView:
    """Read-only lazy view of one IMS pyramid level clipped to the registered grid.

    ``band_mip_per_pixel`` only touches ``.shape``/``.dtype`` and slicing, so an
    h5py dataset can serve as the signal array directly -- except that the IMS
    level is padded up to chunk multiples while the registration transforms
    (and the upsampled label zarr) live on the smaller ``original_shape`` grid:
    expose the registered shape and forward slices untouched.
    """

    def __init__(self, dataset, shape_zyx):
        self._ds = dataset
        self.shape = tuple(int(v) for v in shape_zyx)
        self.dtype = dataset.dtype
        self.ndim = 3

    def __getitem__(self, key):
        return self._ds[key]


def open_ims_signal(
    path: str | Path,
    *,
    resolution_level: int = 0,
    channel: int = 0,
    timepoint: int = 0,
    hdf_cache_mb: int = 1024,
):
    """Open one IMS channel as ``(h5py_dataset, info, file_handle)``.

    The caller owns the handle and must close it. An exclusive HDF5 chunk
    cache is configured: the L0 data is gzip-compressed and a shared default
    cache re-decompresses the same chunks on every tile.
    """
    import h5py

    from pipeline_modules.qc.ims_io import resolve_ims_dataset

    handle = h5py.File(
        str(path), "r",
        rdcc_nbytes=max(int(hdf_cache_mb), 64) * 1024 * 1024, rdcc_nslots=52000,
    )
    try:
        dataset, info = resolve_ims_dataset(
            handle, resolution_level=resolution_level, channel=channel, timepoint=timepoint
        )
    except Exception:
        handle.close()
        raise
    return dataset, info, handle


def registered_grid_shape_zyx(sample_dir: str | Path, level_shape_zyx) -> tuple[int, int, int]:
    """Grid the registration transforms refer to, for an IMS pyramid level.

    ``original_shape.json`` (written next to the registration NIfTI) when it
    fits inside the level, else the level shape itself: the IMS pyramid pads
    the last block up to chunk multiples, and the two grids share index 0.
    """
    path = Path(sample_dir) / "original_shape.json"
    if path.exists():
        try:
            shape = tuple(int(v) for v in json.loads(path.read_text(encoding="utf-8"))["original_shape"])
        except (OSError, ValueError, KeyError):
            shape = None
        if shape and len(shape) == 3 and all(0 < s <= n for s, n in zip(shape, level_shape_zyx)):
            return shape
    return tuple(int(v) for v in level_shape_zyx)


# ---------------------------------------------------------------------------
# Region subtree resolution (for single-region boundary overlays)
# ---------------------------------------------------------------------------

DEFAULT_REGION_CSV = Path(__file__).resolve().parents[1] / "registration" / "Region_Csv_Rev2_updated.CSV"


def region_subtree_ids(acronyms: list[str], *, region_csv: str | Path = DEFAULT_REGION_CSV) -> dict[str, set[int]]:
    """Map each acronym to the set of its own + descendant structure ids.

    Uses the registration region csv (same id space as the atlas labels):
    acronym column holds python-repr lists like "['CA1']", structure_id_path
    holds the full ancestor chain, so subtree membership is plain path
    containment.
    """
    import ast

    want = [a.strip() for a in acronyms if a.strip()]
    acr_map: dict[str, int] = {}
    paths: dict[int, list[int]] = {}
    with open(region_csv, encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            try:
                p = json.loads(row["structure_id_path"])
            except Exception:
                continue
            i = int(row["id"])
            paths[i] = p
            raw = row.get("acronym") or ""
            acr = raw
            for parse in (json.loads, ast.literal_eval):
                try:
                    if raw.startswith("["):
                        acr = parse(raw)[0]
                    break
                except Exception:
                    continue
            acr_map.setdefault(str(acr), i)
    out: dict[str, set[int]] = {}
    for name in want:
        root = acr_map.get(name)
        if root is None:
            raise ValueError(f"Region acronym {name!r} not found in {region_csv}")
        out[name] = {i for i, p in paths.items() if root in p}
    return out


def _region_contour_lines_mm(
    mask: np.ndarray,
    *,
    row_vox_um: float,
    col_vox_um: float,
    smoothing: float = 2.0,
    downsample: int = 8,
) -> list[np.ndarray]:
    """Smooth outlines of a binary region mask, in mm (x=col, y=row) from corner.

    ``smoothing`` is in atlas-voxel units (25 um), matching the stock boundary
    overlay's physical smoothing (~50 um at the default 2.0). The mask is
    block-averaged ``downsample``x first, gaussian-smoothed at that physical
    scale, and contoured at 0.5 — staircase-free on the native grid.
    """
    from scipy import ndimage as ndi
    from skimage import measure

    from pipeline_modules.visualization.atlas_slice import _smooth_contour

    m = np.asarray(mask, dtype=np.float32)
    if downsample > 1:
        r, c = m.shape
        r8, c8 = r - r % downsample, c - c % downsample
        m = m[:r8, :c8].reshape(r8 // downsample, downsample, c8 // downsample, downsample).mean(axis=(1, 3))
    if smoothing > 0:
        sigma = max(0.0, smoothing * 25.0 / (row_vox_um * downsample))
        m = ndi.gaussian_filter(m, sigma=sigma)
    lines: list[np.ndarray] = []
    for contour in measure.find_contours(m, 0.5):
        if len(contour) < 12:
            continue
        path = np.asarray(contour, dtype=np.float64)
        path = _smooth_contour(path, 2.0)
        path[:, 0] *= downsample
        path[:, 1] *= downsample
        lines.append(path[:, ::-1] * (np.array([col_vox_um, row_vox_um]) / 1000.0))
    return lines


# ---------------------------------------------------------------------------
# Anchors
# ---------------------------------------------------------------------------


def resolve_manual_anchor(
    *,
    n_ap_level: int,
    n_ap_level0: int,
    level: int,
    ap_vox_um: float,
    bregma_index: float | None,
    bregma_offset_mm: float | None,
    anterior: str,
) -> ApAnchor:
    if anterior not in ("low", "high"):
        raise ValueError("--anterior must be 'low' or 'high'")
    scale = 2**level
    if bregma_index is not None:
        idx_level = float(bregma_index)
        if not 0 <= idx_level < n_ap_level:
            raise AnchorError(
                f"--bregma-index {bregma_index} outside AP axis 0..{n_ap_level - 1} at level {level}"
            )
        return ApAnchor(index=idx_level * scale, anterior=anterior, source="bregma-index")
    if bregma_offset_mm is not None:
        offset_vox = abs(float(bregma_offset_mm)) * 1000.0 / ap_vox_um
        edge = 0.0 if anterior == "low" else float(n_ap_level0) - 1.0
        index0 = edge + offset_vox if anterior == "low" else edge - offset_vox
        if not 0 <= index0 < n_ap_level0:
            raise AnchorError(
                f"bregma offset {bregma_offset_mm} mm lands at AP index {index0:.1f}, "
                f"outside AP axis 0..{n_ap_level0 - 1}"
            )
        return ApAnchor(index=index0, anterior=anterior, source="bregma-offset")
    raise AnchorError(
        "No bregma anchor: pass --bregma-index, or --bregma-offset-mm (with --anterior), "
        "or point --transforms-dir at stored pipeline transforms."
    )


def _mirror_atlas_voxel(ml, ap, dv, *, atlas_shape_xyz, flip_atlas):
    """Mirror unflipped atlas voxel indices into the frame the transforms used.

    The registration mirrors the atlas before estimating transforms
    (``registration.flip_atlas``), so stored transforms expect coordinates in
    the mirrored atlas index frame.
    """
    flip_ml, flip_ap, flip_dv = (bool(v) for v in flip_atlas)
    n_ml, n_ap, n_dv = atlas_shape_xyz[:3]
    ml = np.asarray(ml, dtype=np.float64)
    ap = np.asarray(ap, dtype=np.float64)
    dv = np.asarray(dv, dtype=np.float64)
    if flip_ml:
        ml = (n_ml - 1.0) - ml
    if flip_ap:
        ap = (n_ap - 1.0) - ap
    if flip_dv:
        dv = (n_dv - 1.0) - dv
    return ml, ap, dv


def map_bregma_through_transforms(
    *,
    transforms_dir: str | Path,
    atlas_image_path: str | Path,
    voxel_xyz_um: tuple[float, float, float],
    native_shape_zyx: tuple[int, int, int],
    bregma_dv_ap_ml: tuple[int, int, int] = DEFAULT_BREGMA_DV_AP_ML,
    label_zarr_path: str | Path | None = None,
    atlas_label_path: str | Path | None = None,
    flip_atlas: str | list[bool] | tuple[bool, ...] = "",
) -> ApAnchor:
    """Map the atlas bregma voxel into native sample space with stored fwd transforms.

    The pipeline registers with fixed=downsampled sample, moving=atlas
    (``atlas2image``), so the ``fwd_*`` files map atlas physical points to
    sample physical points. The downsample NIfTI physical space is microns with
    origin 0, hence native index = physical microns / native voxel microns.
    """
    import ants
    import pandas as pd

    transforms_dir = Path(transforms_dir)
    fwd = sorted(transforms_dir.glob("fwd_*"), key=lambda p: p.name)
    inv = sorted(transforms_dir.glob("inv_*"), key=lambda p: p.name)
    if not fwd:
        raise AnchorError(f"No fwd_* transforms in {transforms_dir}")

    label_arr = None
    if label_zarr_path and Path(label_zarr_path).exists():
        candidate = open_zarr_dataset(label_zarr_path)
        if tuple(int(v) for v in candidate.shape) == tuple(native_shape_zyx):
            label_arr = candidate
    if label_arr is None:
        raise AnchorError(
            "Transforms anchor requires a shape-matching upsampled_atlas_label.zarr "
            "for validation; pass a manual anchor (--bregma-index / --bregma-offset-mm)."
        )

    # Bregma sits at the cortical surface where the atlas label is empty, so
    # validate on a deep interior landmark instead.
    landmark = _atlas_interior_landmark(atlas_label_path) if atlas_label_path else None
    if landmark is None:
        raise AnchorError(
            "Could not pick an interior atlas landmark for validation; pass a manual anchor."
        )
    (l_dv, l_ap, l_ml), expected = landmark

    atlas = ants.image_read(str(atlas_image_path))
    atlas.set_direction(np.eye(3))
    vox_ml, vox_ap, vox_dv = voxel_xyz_um
    from pipeline_modules.visualization.warp_mask_zarr_to_atlas_points import resolve_flip_atlas

    resolved_flip = resolve_flip_atlas(Path(transforms_dir).parent, flip_atlas)
    atlas_shape_xyz = tuple(int(v) for v in atlas.shape)

    def atlas_point(dv_ap_ml_point: tuple[float, float, float]) -> pd.DataFrame:
        p_dv, p_ap, p_ml = dv_ap_ml_point
        # ANTs numpy order for both spaces is (x=ML, y=AP, z=DV).
        p_ml, p_ap, p_dv = _mirror_atlas_voxel(
            p_ml, p_ap, p_dv, atlas_shape_xyz=atlas_shape_xyz, flip_atlas=resolved_flip
        )
        numpy_idx = np.array([p_ml, p_ap, p_dv], dtype=np.float64)
        phys = (
            np.asarray(atlas.origin, dtype=np.float64)
            + np.asarray(atlas.spacing, dtype=np.float64) * numpy_idx
        )
        return pd.DataFrame({"x": [phys[0]], "y": [phys[1]], "z": [phys[2]]})

    def map_um(dv_ap_ml_point, transformlist) -> tuple[float, float, float]:
        out = ants.apply_transforms_to_points(
            3, atlas_point(dv_ap_ml_point), [str(p) for p in transformlist]
        )
        # ANTs physical components are (x=ML, y=AP, z=DV) microns.
        return float(out["z"][0]), float(out["y"][0]), float(out["x"][0])  # -> (dv, ap, ml) um

    def landmark_agrees(transformlist) -> bool:
        m_dv_um, m_ap_um, m_ml_um = map_um((l_dv, l_ap, l_ml), transformlist)
        z = int(round(m_dv_um / vox_dv))
        y = int(round(m_ap_um / vox_ap))
        x = int(round(m_ml_um / vox_ml))
        n_dv, n_ap, n_ml = native_shape_zyx
        if not (0 <= z < n_dv and 0 <= y < n_ap and 0 <= x < n_ml):
            return False
        # Tolerance of roughly one 25 um downsample voxel in each axis.
        r, c, k = (max(1, int(round(25.0 / v))) for v in (vox_dv, vox_ap, vox_ml))
        box = np.asarray(
            label_arr[max(0, z - r) : z + r + 1, max(0, y - c) : y + c + 1, max(0, x - k) : x + k + 1]
        )
        return bool(np.any(box == expected))

    # apply_transforms_to_points semantics differ across antspyx versions for
    # deformation fields, so adopt the list convention that actually maps the
    # interior atlas landmark onto its own warped label.
    candidates: list[tuple[str, list[Path]]] = [("fwd", fwd)]
    if inv:
        candidates.append(("inv", inv))
    candidates.extend([("fwd-reversed", fwd[::-1]), ("inv-reversed", inv[::-1])])
    chosen = next(((name, tl) for name, tl in candidates if tl and landmark_agrees(tl)), None)
    if chosen is None:
        raise AnchorError(
            "Stored transforms failed the interior-landmark label check under every "
            "transform-list convention; pass --bregma-index or --bregma-offset-mm instead."
        )
    convention, transformlist = chosen

    dv_i, ap_i, ml_i = (float(v) for v in bregma_dv_ap_ml)
    b_dv_um, b_ap_um, b_ml_um = map_um((dv_i, ap_i, ml_i), transformlist)
    anchor = ApAnchor(
        index=b_ap_um / vox_ap,
        anterior="low",
        source="transforms",
        bregma_dv=b_dv_um / vox_dv,
        bregma_ml=b_ml_um / vox_ml,
    )
    n_dv, n_ap, n_ml = native_shape_zyx
    if not (
        0 <= anchor.index < n_ap and 0 <= anchor.bregma_dv < n_dv and 0 <= anchor.bregma_ml < n_ml
    ):
        raise AnchorError(
            "Transform-mapped bregma point lands outside the zarr grid "
            f"(dv {anchor.bregma_dv:.0f}, ap {anchor.index:.0f}, ml {anchor.bregma_ml:.0f} "
            f"vs shape {native_shape_zyx}); transforms may not match this zarr."
        )

    # Resolve AP orientation: map a point 1 mm anterior of bregma (atlas AP:
    # anterior = lower index; atlas voxels are 25 um) and see which way the
    # sample AP index moves.
    _pd, p_ap_um, _pm = map_um((dv_i, ap_i - 1000.0 / 25.0, ml_i), transformlist)
    anchor.anterior = "high" if p_ap_um / vox_ap > anchor.index else "low"
    anchor.label_check = (
        f"ok via interior landmark (region {expected}, convention {convention}, "
        f"atlas flip {list(resolved_flip)})"
    )
    return anchor


def _atlas_interior_landmark(atlas_label_path: str | Path) -> tuple[tuple[int, int, int], int] | None:
    """A labeled atlas voxel near the volume middle, for transform cross-checks."""
    try:
        import tifffile

        with tifffile.TiffFile(str(atlas_label_path)) as tif:
            n_pages = len(tif.pages)
            page_shape = tuple(int(v) for v in tif.pages[0].shape)
        if n_pages < 8 or len(page_shape) != 2:
            return None
        cy, cx = page_shape[0] / 2.0, page_shape[1] / 2.0
        for dv in range(int(n_pages * 0.35), int(n_pages * 0.65), max(1, n_pages // 24)):
            page = np.asarray(tifffile.imread(str(atlas_label_path), key=dv))
            ys, xs = np.nonzero(page)
            if ys.size == 0:
                continue
            best = int(np.argmin((ys - cy) ** 2 + (xs - cx) ** 2))
            return (int(dv), int(ys[best]), int(xs[best])), int(page[ys[best], xs[best]])
    except Exception as exc:  # noqa: BLE001 - diagnostic only
        logger.warning("Interior landmark lookup failed: %s", exc)
    return None


# ---------------------------------------------------------------------------
# Slab MIP
# ---------------------------------------------------------------------------


def coronal_row_ap_centers(
    *,
    n_dv: int,
    base_ap_index: float,
    anterior: str,
    tilt_deg: float,
    dv_vox_um: float,
    ap_vox_um: float,
    tilt_ref_row: float | None = None,
) -> np.ndarray:
    """Per-DV-row AP slab center; positive tilt samples more anterior tissue ventrally."""
    rows = np.arange(n_dv, dtype=np.float64)
    if tilt_deg == 0.0:
        return np.full(n_dv, float(base_ap_index))
    if tilt_ref_row is None:
        tilt_ref_row = (n_dv - 1) / 2.0
    dv_delta_mm = (rows - float(tilt_ref_row)) * dv_vox_um / 1000.0
    ap_delta_mm = math.tan(math.radians(float(tilt_deg))) * dv_delta_mm
    sign = 1.0 if anterior == "high" else -1.0
    return base_ap_index + sign * ap_delta_mm * 1000.0 / ap_vox_um


def compute_coronal_slab_mip(
    arr,
    *,
    row_ap_centers: np.ndarray,
    half_window_vox: float,
    dv_block: int = 128,
) -> np.ndarray:
    """Slab MIP with rows = DV, cols = ML; each row maxes its own (tilted) AP window."""
    n_dv, n_ap, n_ml = arr.shape
    if half_window_vox <= 0:
        centers = np.rint(row_ap_centers).astype(np.int64)
        lo = np.clip(centers, 0, n_ap - 1)
        hi = lo + 1
    else:
        lo = np.clip(np.floor(row_ap_centers - half_window_vox).astype(np.int64), 0, n_ap - 1)
        hi = np.clip(np.ceil(row_ap_centers + half_window_vox).astype(np.int64) + 1, 1, n_ap)  # exclusive
    out_dtype = np.result_type(arr.dtype, np.uint16)
    out = np.zeros((n_dv, n_ml), dtype=out_dtype)
    for r0 in range(0, n_dv, int(dv_block)):
        r1 = min(r0 + int(dv_block), n_dv)
        c_lo = int(lo[r0:r1].min())
        c_hi = int(hi[r0:r1].max())
        block = np.asarray(arr[r0:r1, c_lo:c_hi, :])
        for i, r in enumerate(range(r0, r1)):
            out[r] = block[i, lo[r] - c_lo : hi[r] - c_lo].max(axis=0)
    return out


def _max_pool(image: np.ndarray, factor: int) -> np.ndarray:
    if factor <= 1:
        return image
    rows, cols = image.shape
    rows, cols = rows - rows % factor, cols - cols % factor
    trimmed = image[:rows, :cols]
    return trimmed.reshape(rows // factor, factor, cols // factor, factor).max(axis=(1, 3))


def stretch_dv_to_isotropic(
    mip: np.ndarray, vox_dv_um: float, vox_ml_um: float, *, slab_cols: int = 2048
) -> np.ndarray:
    """Resample the DV (row) axis so rows and columns are ``vox_ml_um`` apart.

    For a native-grid band MIP drawn one-pixel-per-voxel with anisotropic
    voxels (e.g. 0.71 x 0.71 x 2.0 um), the DV axis comes out squashed by
    ``vox_dv / vox_ml``. Linear interpolation, no pooling: column samples are
    untouched and the physical DV extent is preserved
    (``n_rows * vox_dv == n_new * vox_ml``). Columns run in slabs to bound
    memory; slab coordinates are relative to the slab.
    """
    from scipy import ndimage as ndi

    vox_dv_um, vox_ml_um = float(vox_dv_um), float(vox_ml_um)
    if vox_dv_um <= 0 or vox_ml_um <= 0:
        raise ValueError(f"voxel sizes must be positive, got dv={vox_dv_um}, ml={vox_ml_um}")
    n_new = int(round(mip.shape[0] * vox_dv_um / vox_ml_um))
    # output pixel i spans source rows [i*r - 0.5, (i+1)*r - 0.5], r = ml/dv,
    # so its centre is i*r - 0.5 + r/2: the stretched image covers exactly the
    # source extent. The first/last centres sit just outside the pixel-centre
    # range, hence "nearest" there (a 0 fill would dim the edge rows).
    ratio = vox_ml_um / vox_dv_um
    rows = np.arange(n_new, dtype=np.float64) * ratio - 0.5 + 0.5 * ratio
    out = np.empty((n_new, mip.shape[1]), dtype=np.float32)
    for c0 in range(0, mip.shape[1], int(slab_cols)):
        cols = np.arange(min(int(slab_cols), mip.shape[1] - c0), dtype=np.float64)
        coords = np.meshgrid(rows, cols, indexing="ij")
        out[:, c0:c0 + cols.size] = ndi.map_coordinates(
            np.asarray(mip[:, c0:c0 + cols.size], dtype=np.float32), coords,
            order=1, mode="nearest",
        )
    return out


def label_boundary_mask(label_slice: np.ndarray) -> np.ndarray:
    """White-pixel boundary mask between differing atlas regions on a coronal slice."""
    labels = np.asarray(label_slice)
    mask = np.zeros(labels.shape, dtype=bool)
    diff_rows = labels[:-1, :] != labels[1:, :]
    mask[:-1, :] |= diff_rows
    mask[1:, :] |= diff_rows
    diff_cols = labels[:, :-1] != labels[:, 1:]
    mask[:, :-1] |= diff_cols
    mask[:, 1:] |= diff_cols
    return mask


def _label_border_chains(labels: np.ndarray) -> list[np.ndarray]:
    """Chain inter-pixel border edges of a label slice into polylines.

    Every unit edge between two differing neighboring labels belongs to exactly
    one physical border, so chaining the edges yields exactly one line per
    shared border (no per-region double draw). Chains break only at junction
    corners (where 3+ regions meet on one pixel corner) or at the slice edge,
    and every junction corner is one exact coordinate shared by all incident
    chains -- pinning chain endpoints there makes the network meet in a point.
    Coordinates are (row, col) on the pixel-corner lattice.
    """
    adjacency: dict[tuple[int, int], set[tuple[int, int]]] = {}

    def add_edge(a: tuple[int, int], b: tuple[int, int]) -> None:
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)

    for r, c in np.argwhere(labels[:, :-1] != labels[:, 1:]):
        add_edge((int(r), int(c) + 1), (int(r) + 1, int(c) + 1))
    for r, c in np.argwhere(labels[:-1, :] != labels[1:, :]):
        add_edge((int(r) + 1, int(c)), (int(r) + 1, int(c) + 1))

    used: set[frozenset] = set()

    def walk(start: tuple[int, int], first: tuple[int, int]) -> list[tuple[int, int]]:
        chain = [start, first]
        used.add(frozenset((start, first)))
        prev, cur = start, first
        while True:
            candidates = [q for q in adjacency[cur] if frozenset((cur, q)) not in used]
            if not candidates or cur == start:
                break
            nxt = candidates[0]
            used.add(frozenset((cur, nxt)))
            prev, cur = cur, nxt
            chain.append(cur)
            if len(adjacency[cur]) != 2:
                break
        return chain

    chains: list[list[tuple[int, int]]] = []
    for corner in sorted(c for c, nb in adjacency.items() if len(nb) != 2):
        for nxt in sorted(adjacency[corner]):
            if frozenset((corner, nxt)) not in used:
                chains.append(walk(corner, nxt))
    all_edges = {
        frozenset((a, b)) for a, neighbors in adjacency.items() for b in neighbors
    }
    while all_edges - used:  # pure cycles: island regions with no junction
        edge = next(iter(all_edges - used))
        a, b = tuple(edge)
        chains.append(walk(a, b))
    return [np.asarray(chain, dtype=np.float64) for chain in chains if len(chain) >= 2]


def label_boundary_lines_mm(
    label_slice: np.ndarray,
    *,
    row_vox_um: float,
    col_vox_um: float,
    upsample: int = 5,
    smoothing: float = 1.6,
    min_area_mm2: float = 0.5,
) -> list[np.ndarray]:
    """Smooth region-boundary polylines of a coronal label slice, in display mm.

    Rows are DV and cols are ML on the slice; the returned (N, 2) arrays hold
    (x=ML mm, y=DV mm) with the origin at the slice corner, ready to draw on an
    imshow with extent (0, W, H, 0).

    One clean solid line per border: the label slice is decluttered
    (:func:`coarsen_label_slice`), upsampled linearly onto the fine grid, and
    its inter-pixel borders chained (:func:`_label_border_chains`) -- each
    shared border exists exactly once and junction corners are exact shared
    endpoints. A gaussian (``smoothing``, in label voxels; 0 disables) then
    rounds the fine-grid staircase, with open-chain endpoints pinned so every
    junction still meets in one point.
    """
    from scipy import ndimage as ndi

    from pipeline_modules.visualization.atlas_slice import _smooth_contour

    labels = coarsen_label_slice(
        np.asarray(label_slice),
        row_vox_um=row_vox_um,
        col_vox_um=col_vox_um,
        min_area_mm2=min_area_mm2,
    )
    if upsample > 1:
        # Nearest-neighbor: linear interpolation would fabricate intermediate
        # label values along every border, which the crack chains would then
        # treat as real nested regions.
        fine = ndi.zoom(labels, float(upsample), order=0)
        labels = fine.astype(labels.dtype, copy=False)

    sigma_fine = float(smoothing) * float(upsample)
    min_pts = max(8, 2 * upsample)
    x_mm = col_vox_um / (1000.0 * upsample)
    y_mm = row_vox_um / (1000.0 * upsample)
    lines = []
    for chain in _label_border_chains(labels):
        if len(chain) < min_pts:
            continue
        closed = float(np.linalg.norm(chain[0] - chain[-1])) < 1.5
        if sigma_fine > 0:
            smoothed = _smooth_contour(chain, sigma_fine)
            if not closed:
                # Pin the shared junction/slice-edge endpoints.
                smoothed[0], smoothed[-1] = chain[0], chain[-1]
            chain = smoothed
        lines.append(np.column_stack([chain[:, 1], chain[:, 0]]) * (x_mm, y_mm))
    max_x = labels.shape[1] * col_vox_um / 1000.0
    max_y = labels.shape[0] * row_vox_um / 1000.0
    # Smoothing can push edge-running chains a fraction of a fine voxel outside
    # the slice; clamp so every line stays drawable in-extent.
    return [np.clip(ln, (0.0, 0.0), (max_x, max_y)) for ln in lines]


MULTI_CHANNEL_PALETTE = ("green", "magenta", "cyan", "yellow", "red", "blue", "orange")


@dataclass(frozen=True)
class _StructureTree:
    parents: dict[int, int]
    known_ids: frozenset[int]


_STRUCTURE_TREE_CACHE: _StructureTree | None = None


def _structure_tree() -> _StructureTree:
    """Allen structure parent map from the repo's structures csv (cached)."""
    global _STRUCTURE_TREE_CACHE
    if _STRUCTURE_TREE_CACHE is None:
        import csv

        parents: dict[int, int] = {}
        known: set[int] = set()
        csv_path = Path(__file__).resolve().parents[2] / "allen_mouse_25um_structures.csv"
        if csv_path.exists():
            with open(csv_path, encoding="utf-8-sig") as handle:
                for row in csv.DictReader(handle):
                    sid = int(row["id"])
                    known.add(sid)
                    raw = row.get("parent_structure_id") or ""
                    if raw:
                        parents[sid] = int(float(raw))
        known -= {987, 997}  # Rev2 (987) and legacy Rev1 (997) root nodes are not drawable regions
        _STRUCTURE_TREE_CACHE = _StructureTree(parents=parents, known_ids=frozenset(known))
    return _STRUCTURE_TREE_CACHE


def coarsen_label_slice(
    label_slice: np.ndarray,
    *,
    row_vox_um: float,
    col_vox_um: float,
    min_area_mm2: float = 0.5,
) -> np.ndarray:
    """Declutter a label slice before boundary extraction.

    Two cleanups, both needed for a readable atlas cross-section:

    * The Allen annotation carries scattered "unassigned"/root labels (thin
      slivers fragmenting e.g. the corpus callosum). Every id outside the
      structure csv is replaced by the nearest structured label.
    * Regions smaller than ``min_area_mm2`` merge into their parent structure
      (iteratively up the tree), so tiny parcels stop slicing large tracts into
      ribbons; 0 disables the merge.
    """
    from collections import Counter

    from scipy import ndimage as ndi

    labels = np.asarray(label_slice)
    tree = _structure_tree()
    if tree.known_ids:
        valid = np.isin(labels, sorted(tree.known_ids))
        unassigned = (labels != 0) & ~valid
        if unassigned.any() and valid.any():
            # EDT indices of the nearest valid (zero-valued) pixel fill each sliver.
            _, (ri, ci) = ndi.distance_transform_edt(~valid, return_indices=True)
            labels = np.where(unassigned, labels[ri, ci], labels)
    if min_area_mm2 <= 0:
        return labels

    vox_mm2 = row_vox_um * col_vox_um / 1.0e6
    min_vox = min_area_mm2 / max(vox_mm2, 1e-12)
    uniq = [int(v) for v in np.unique(labels) if v != 0]
    base_area = {v: int(np.count_nonzero(labels == v)) for v in uniq}
    mapping = {v: v for v in uniq}
    while True:
        areas: Counter[int] = Counter()
        for v, area in base_area.items():
            areas[mapping[v]] += area
        changed = False
        for v in list(mapping):
            merged = mapping[v]
            if areas.get(merged, 0) < min_vox:
                parent = tree.parents.get(merged, 0)
                if parent and parent not in (987, 997):  # never merge up into the root node
                    mapping[v] = parent
                    changed = True
        if not changed:
            break
    uniq2, inverse = np.unique(labels, return_inverse=True)
    remap = np.array([mapping.get(int(v), int(v)) for v in uniq2], dtype=labels.dtype)
    return remap[inverse].reshape(labels.shape)


def resolve_channel_cmaps(n_channels: int, cmaps: list[str] | str | None) -> list[str]:
    """Per-channel colormap list; defaults to gray, or a palette for composites."""
    if cmaps is None:
        return ["gray"] if n_channels == 1 else [
            MULTI_CHANNEL_PALETTE[i % len(MULTI_CHANNEL_PALETTE)] for i in range(n_channels)
        ]
    if isinstance(cmaps, str):
        cmaps = [p.strip() for p in cmaps.split(",") if p.strip()]
    if len(cmaps) == 1 and n_channels > 1:
        cmaps = cmaps * n_channels
    if len(cmaps) != n_channels:
        raise ValueError(
            f"{n_channels} channel(s) need {n_channels} colormaps, got: {cmaps}"
        )
    return list(cmaps)


def _channel_colormap(name: str):
    """Matplotlib colormap, or a black->color ramp when ``name`` is a plain color.

    Lets ``--cmap green`` / ``magenta`` work as false-color channels while real
    colormaps (gray, viridis, ...) pass through unchanged.
    """
    try:
        return plt.get_cmap(name)
    except ValueError:
        from matplotlib import colors as mcolors
        from matplotlib.colors import LinearSegmentedColormap

        if not mcolors.is_color_like(name):
            raise
        rgb = np.asarray(mcolors.to_rgb(name), dtype=np.float64)
        peak = float(rgb.max())
        if peak > 0:
            rgb = rgb / peak  # CSS names like 'green' are half-brightness; saturate
        return LinearSegmentedColormap.from_list(name, [(0.0, 0.0, 0.0), tuple(rgb)])


def _nucleus_group_map() -> dict[int, int]:
    """Label id -> nucleus-level group id, the cfos standard report parcellation.

    Mirrors ``build_default_parcellation``'s tree walk: descend until children
    would be cortical layers or nucleus parts (those fold into their parent),
    keep cortical areas and _PART_SPLIT_ACRO parts divided. Above the ``grey``
    node everything divides by child. Cached after the first call.
    """
    import functools

    from pipeline_modules.visualization.top_level7_density_ratio import (
        _GREY_ACRONYM,
        _ISOCORTEX_ACRONYM,
        _PART_SPLIT_ACRO,
        DEFAULT_PARCELLATION_CSV,
        is_layer_child_name,
        is_part_of_parent,
        load_structure_tree,
    )

    @functools.lru_cache(maxsize=1)
    def build() -> dict[int, int]:
        nodes, root_id = load_structure_tree(DEFAULT_PARCELLATION_CSV)
        mapping: dict[int, int] = {}

        def subtree_ids(node: dict) -> list[int]:
            out = [node["id"]]
            for child in node["children"]:
                out.extend(subtree_ids(child))
            return out

        def walk(node: dict, under_grey: bool, under_isocortex: bool) -> None:
            children = node["children"]
            if not children:
                mapping[node["id"]] = node["id"]
                return
            next_iso = under_isocortex or node["acronym"] == _ISOCORTEX_ACRONYM
            if not under_grey:
                for child in children:
                    walk(child, under_grey or node["acronym"] == _GREY_ACRONYM, next_iso)
                mapping[node["id"]] = node["id"]
                return
            layer_flags = [is_layer_child_name(child["name"]) for child in children]
            if all(layer_flags):
                for sid in subtree_ids(node):
                    mapping[sid] = node["id"]
                return
            non_layer = [c for c, f in zip(children, layer_flags) if not f]
            part_allowed = under_isocortex or node["acronym"] in _PART_SPLIT_ACRO
            if non_layer and not part_allowed and all(
                is_part_of_parent(node["name"], child["name"]) for child in non_layer
            ):
                for sid in subtree_ids(node):
                    mapping[sid] = node["id"]
                return
            for child in non_layer:
                walk(child, under_grey, next_iso)
            mapping[node["id"]] = node["id"]
            for child, flag in zip(children, layer_flags):
                if flag:
                    for sid in subtree_ids(child):
                        mapping[sid] = node["id"]

        walk(nodes[root_id], False, False)
        return mapping

    return build()


def nucleus_contour_lines_mm(
    label_slice: np.ndarray,
    *,
    vox_um: float = 25.0,
    smoothing: float = 1.2,
) -> list[np.ndarray]:
    """Per-region smooth contour outlines of a label slice, in mm.

    Companion to the nucleus-level parcellation: every distinct label is
    outlined by marching-squares contours and gaussian-smoothed in voxel
    units. Shared borders of adjacent regions coincide (both traces sit on
    the interface midline), so overlapping draws are harmless in a raster.
    Returns (N, 2) arrays of (x=ML mm, y=DV mm) from the slice corner -- the
    ``label_boundary_lines_mm`` convention.
    """
    from skimage import measure

    from pipeline_modules.visualization.atlas_slice import _smooth_contour

    sigma_vox = max(0.0, smoothing)
    lines: list[np.ndarray] = []
    labels = np.asarray(label_slice)
    for val in np.unique(labels):
        if val == 0:
            continue
        for contour in measure.find_contours(labels == val, 0.5):
            if len(contour) < 8:
                continue
            path = (
                np.asarray(contour, dtype=np.float64)
                if sigma_vox <= 0
                else _smooth_contour(np.asarray(contour, dtype=np.float64), sigma_vox)
            )
            lines.append(path[:, ::-1] * (vox_um / 1000.0))
    return lines


def _compose_rgb(
    mips: list[np.ndarray],
    cmaps: list[str],
    vmaxs: list[float],
    zero_color: tuple[float, float, float] | None = None,
) -> np.ndarray:
    """Additive false-color composite of per-channel MIPs, clipped to [0, 1].

    With ``zero_color``, pixels where every channel is exactly zero (outside
    the specimen) paint in that color instead of the colormaps' zero entry.
    """
    rgb = None
    zero_mask = np.ones(mips[0].shape, dtype=bool)
    for mip, cmap_name, vmax in zip(mips, cmaps, vmaxs):
        cmap = _channel_colormap(cmap_name)
        normed = np.clip(mip.astype(np.float32) / max(float(vmax), 1e-6), 0.0, 1.0)
        layer = np.asarray(cmap(normed), dtype=np.float32)[..., :3]
        rgb = layer if rgb is None else rgb + layer
        zero_mask &= mip == 0
    rgb = np.clip(rgb, 0.0, 1.0)
    if zero_color is not None:
        rgb[zero_mask] = np.asarray(zero_color, dtype=np.float32)
    return rgb


def _draw_boundary_lines(
    ax,
    lines: list[np.ndarray] | None,
    *,
    extent_ml_mm: float,
    extent_dv_mm: float,
    color: str,
    linewidth: float,
    style: str,
    flip_dv: bool = False,
    flip_ml: bool = False,
) -> None:
    if not lines or linewidth <= 0:
        return
    segments = []
    for line in lines:
        x = extent_ml_mm - line[:, 0] if flip_ml else line[:, 0]
        y = extent_dv_mm - line[:, 1] if flip_dv else line[:, 1]
        segments.append(np.column_stack([x, y]))
    collection = LineCollection(
        segments,
        colors=color,
        linewidths=linewidth,
        linestyles=(0, (3.0, 2.4)) if style == "dashed" else "solid",
        capstyle="round",
        joinstyle="round",
        antialiaseds=True,
    )
    ax.add_collection(collection)


def _clip_polylines_x(lines: list[np.ndarray], x_max: float) -> list[np.ndarray]:
    """Keep the x <= x_max part of each polyline, splitting segments at the cut."""
    result: list[np.ndarray] = []
    for line in lines:
        pts: list[tuple[float, float]] = []

        def flush() -> None:
            if len(pts) >= 2:
                result.append(np.asarray(pts, dtype=np.float64))
            pts.clear()

        prev = None
        for p in line:
            if p[0] <= x_max:
                if prev is not None and prev[0] > x_max:
                    t = (x_max - prev[0]) / (p[0] - prev[0])
                    pts.append((x_max, prev[1] + t * (p[1] - prev[1])))
                pts.append((float(p[0]), float(p[1])))
            elif prev is not None and prev[0] <= x_max:
                t = (x_max - prev[0]) / (p[0] - prev[0])
                pts.append((x_max, prev[1] + t * (p[1] - prev[1])))
                flush()
            prev = p
        flush()
    return result


def resolve_display_vmax(mip: np.ndarray, *, percentile: float, explicit: float | None) -> float:
    if explicit is not None:
        return float(explicit)
    values = mip[mip > 0]
    if values.size == 0:
        return 1.0
    vmax = float(np.percentile(values, percentile))
    return vmax if vmax > 0 else 1.0


# ---------------------------------------------------------------------------
# Atlas-space slab MIP (slab cut in atlas space, sampled back in native space)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AtlasSlabGeometry:
    """Fine sampling grid of an atlas-space slab, in atlas voxel units.

    Field names are roles: ``rows``/``cols`` are the image axes of the plane
    (DV/ML for coronal, DV/AP sagittal, AP/ML horizontal) and ``normal`` the
    slab-normal axis (AP, ML or DV).
    """

    rows: np.ndarray  # (n_rows,) atlas positions on the plane's row axis, 0..n-1
    cols: np.ndarray  # (n_cols,) atlas positions on the plane's column axis
    normal: np.ndarray  # (n_planes,) atlas positions spanning the slab thickness
    coarse_normal: np.ndarray  # integer atlas planes mapped through the transforms
    normal_center: float


def atlas_slab_geometry(
    *,
    bregma_mm: float,
    thickness_mm: float,
    pitch_um: float,
    atlas_shape_dv_ap_ml: tuple[int, int, int],
    atlas_res_um: float = 25.0,
    plane: str | PlaneSpec = "coronal",
) -> AtlasSlabGeometry:
    spec = resolve_plane(plane)
    rows_axis, normal_axis, cols_axis = spec.axes
    if thickness_mm <= 0:
        raise ValueError(f"--thickness-mm must be positive, got {thickness_mm}")
    if pitch_um <= 0:
        raise ValueError(f"pitch must be positive, got {pitch_um}")
    normal_center = plane_slab_center(spec, bregma_mm, atlas_res_um=atlas_res_um)
    half_vox = thickness_mm * 1000.0 / 2.0 / atlas_res_um
    n_lo, n_hi = normal_center - half_vox, normal_center + half_vox
    n_normal = atlas_shape_dv_ap_ml[normal_axis]
    if n_hi < 0 or n_lo > n_normal - 1:
        raise AnchorError(
            f"Bregma {bregma_mm:+.2f} mm maps to atlas {spec.normal} index {normal_center:.1f}, "
            f"outside 0..{n_normal - 1}"
        )
    if n_lo < 0 or n_hi > n_normal - 1:
        logger.warning("Slab extends past the atlas %s axis for bregma %+.2f; clipping.", spec.normal, bregma_mm)
    n_rows_a, n_cols_a = atlas_shape_dv_ap_ml[rows_axis], atlas_shape_dv_ap_ml[cols_axis]
    n_rows = int(math.floor((n_rows_a - 1) * atlas_res_um / pitch_um)) + 1
    n_cols = int(math.floor((n_cols_a - 1) * atlas_res_um / pitch_um)) + 1
    thickness_um = thickness_mm * 1000.0
    n_planes = max(2, int(math.ceil(thickness_um / pitch_um)) + 1)
    rows = np.arange(n_rows, dtype=np.float64) * pitch_um / atlas_res_um
    cols = np.arange(n_cols, dtype=np.float64) * pitch_um / atlas_res_um
    normal = np.linspace(n_lo, n_hi, n_planes)
    coarse_normal = np.unique(np.clip(np.rint(normal), 0, n_normal - 1).astype(np.int64))
    return AtlasSlabGeometry(
        rows=rows, cols=cols, normal=normal, coarse_normal=coarse_normal, normal_center=normal_center
    )


def interp_coarse_to_fine(
    coarse: np.ndarray,
    *,
    coarse_normal: np.ndarray,
    geometry: AtlasSlabGeometry,
) -> np.ndarray:
    """Upsample a per-plane quantity from the coarse atlas grid to the fine slab grid.

    ``coarse`` has shape ``(n_rows, len(coarse_normal), n_cols)`` -- axis order
    (rows, normal, cols), matching ``meshgrid(geometry.rows, normal_coord,
    geometry.cols, indexing="ij")``; the result has shape ``(n_rows, n_planes,
    n_cols)``. Linear interpolation is exact here because the SyN deformation is
    smooth far below the 25 um coarse spacing.
    """
    from scipy import ndimage as ndi

    normal_coord = np.interp(geometry.normal, coarse_normal, np.arange(len(coarse_normal), dtype=np.float64))
    row_g, normal_g, col_g = np.meshgrid(geometry.rows, normal_coord, geometry.cols, indexing="ij")
    coords = [np.asarray(c, dtype=np.float32) for c in (row_g, normal_g, col_g)]
    return ndi.map_coordinates(np.asarray(coarse, dtype=np.float32), coords, order=1, mode="nearest")


def sample_mip_from_native_coords(
    arrays,
    *,
    z: np.ndarray,
    y: np.ndarray,
    x: np.ndarray,
    tile_z: int = 32,
    tile_x: int = 256,
) -> tuple[list[np.ndarray], dict[str, float]]:
    """Max-project native-space samples of a slab into atlas-aligned MIPs.

    ``z/y/x`` are continuous native indices with shape ``(n_rows, n_planes,
    n_cols)``; ``arrays`` is one signal zarr per channel (same shape), each
    yielding its own MIP. Points are grouped into tiles aligned to the zarr
    chunk grid so each tile's bounding box is read once and shared across
    channels; every MIP maxes over the plane (slab-thickness) axis.
    """
    from scipy import ndimage as ndi

    if not arrays:
        raise ValueError("sample_mip_from_native_coords needs at least one channel array")
    shape0 = tuple(int(v) for v in arrays[0].shape)
    for a in arrays[1:]:
        if tuple(int(v) for v in a.shape) != shape0:
            raise ValueError("All channel zarrs must share the same (z, y, x) shape")
    n_z, n_y, n_x = shape0
    n_rows, n_planes, n_cols = z.shape
    z_f = z.ravel()
    y_f = y.ravel()
    x_f = x.ravel()
    valid = (z_f >= 0) & (z_f <= n_z - 1) & (y_f >= 0) & (y_f <= n_y - 1) & (x_f >= 0) & (x_f <= n_x - 1)
    keep = np.nonzero(valid)[0]
    z_k, y_k, x_k = z_f[keep], y_f[keep], x_f[keep]
    row_stride = n_planes * n_cols
    rows_k = keep // row_stride
    rem = keep % row_stride
    planes_k = rem // n_cols
    cols_k = rem % n_cols

    zr = np.rint(z_k).astype(np.int64)
    xr = np.rint(x_k).astype(np.int64)
    n_tx = n_x // tile_x + 2
    keys = (zr // tile_z) * n_tx + (xr // tile_x)
    order = np.argsort(keys, kind="stable")
    z_s, y_s, x_s = z_k[order], y_k[order], x_k[order]
    rows_s, planes_s, cols_s = rows_k[order], planes_k[order], cols_k[order]
    uniq, starts = np.unique(keys[order], return_index=True)
    bounds = list(starts) + [len(keep)]

    outs = [
        np.zeros((n_rows, n_cols), dtype=np.result_type(a.dtype, np.uint16)) for a in arrays
    ]
    for key, i0, i1 in zip(uniq, bounds[:-1], bounds[1:]):
        tz, tx = int(key) // n_tx, int(key) % n_tx
        zg, yg, xg = z_s[i0:i1], y_s[i0:i1], x_s[i0:i1]
        zs = max(0, tz * tile_z - 2)
        ze = min(n_z, (tz + 1) * tile_z + 3)
        xs = max(0, tx * tile_x - 2)
        xe = min(n_x, (tx + 1) * tile_x + 3)
        ys = max(0, int(math.floor(yg.min())) - 2)
        ye = min(n_y, int(math.ceil(yg.max())) + 3)
        regions = [np.asarray(a[zs:ze, ys:ye, xs:xe]) for a in arrays]
        for plane in np.unique(planes_s[i0:i1]):
            m = planes_s[i0:i1] == plane
            rz, ry, rx = zg[m] - zs, yg[m] - ys, xg[m] - xs
            r, c = rows_s[i0:i1][m], cols_s[i0:i1][m]
            for ci, region in enumerate(regions):
                vals = ndi.map_coordinates(
                    region, [rz, ry, rx], order=1, mode="constant", cval=0, prefilter=False
                )
                outs[ci][r, c] = np.maximum(outs[ci][r, c], vals)

    stats = {
        "valid_fraction": float(keep.size) / float(z_f.size),
        "tiles": int(uniq.size),
    }
    return outs, stats


@dataclass
class AtlasNativeMapper:
    """Maps atlas voxel coordinates (DV, AP, ML) to native zarr indices.

    The pipeline registers with fixed = downsampled sample and moving = atlas
    in an index-unit physical space (both NIfTIs carry spacing/origin as
    written on disk). fwd transforms therefore map atlas voxel coordinates to
    downsample-grid indices; the rescale to native indices mirrors exactly how
    ``upsampled_atlas_label.zarr`` was produced (linspace endpoints on the DV
    axis, (i + 0.5) * T/S - 0.5 on AP/ML).
    """

    transformlist: list[Path]
    convention: str
    atlas_origin_xyz: tuple[float, float, float]  # ANTs components (x=ML, y=AP, z=DV)
    atlas_spacing_xyz: tuple[float, float, float]
    fixed_origin_xyz: tuple[float, float, float]
    fixed_spacing_xyz: tuple[float, float, float]
    fixed_shape_xyz: tuple[int, int, int]  # (ML, AP, DV) downsample grid
    native_shape_zyx: tuple[int, int, int]
    flip_atlas: tuple[bool, bool, bool] = (False, False, False)  # (ML, AP, DV)
    atlas_shape_xyz: tuple[int, int, int] = (0, 0, 0)  # ANTs order (ML, AP, DV)
    label_check: str = "skipped"
    chunk_points: int = 250_000

    def _native_scales(self) -> tuple[float, float, float]:
        """Per-axis factors (DV, AP, ML) mapping downsample indices to native."""
        t_z, t_y, t_x = self.native_shape_zyx
        s_x, s_y, s_z = self.fixed_shape_xyz
        f_z = (t_z - 1.0) / (s_z - 1.0) if s_z > 1 else float(t_z)
        return f_z, t_y / s_y, t_x / s_x

    def map(self, dv: np.ndarray, ap: np.ndarray, ml: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Map atlas coordinates (any shape, broadcast together) to native (z, y, x)."""
        import ants
        import pandas as pd

        dv = np.broadcast_to(np.asarray(dv, dtype=np.float64), np.broadcast_shapes(dv.shape, ap.shape, ml.shape))
        ap = np.broadcast_to(np.asarray(ap, dtype=np.float64), dv.shape)
        ml = np.broadcast_to(np.asarray(ml, dtype=np.float64), dv.shape)
        flat_dv, flat_ap, flat_ml = dv.ravel(), ap.ravel(), ml.ravel()
        flat_ml, flat_ap, flat_dv = _mirror_atlas_voxel(
            flat_ml,
            flat_ap,
            flat_dv,
            atlas_shape_xyz=self.atlas_shape_xyz,
            flip_atlas=self.flip_atlas,
        )
        out = np.empty((3, flat_dv.size), dtype=np.float64)
        ao_x, ao_y, ao_z = self.atlas_origin_xyz
        as_x, as_y, as_z = self.atlas_spacing_xyz
        fo_x, fo_y, fo_z = self.fixed_origin_xyz
        fs_x, fs_y, fs_z = self.fixed_spacing_xyz
        f_z, f_y, f_x = self._native_scales()
        for i0 in range(0, flat_dv.size, self.chunk_points):
            i1 = min(i0 + self.chunk_points, flat_dv.size)
            points = pd.DataFrame(
                {
                    "x": ao_x + as_x * flat_ml[i0:i1],
                    "y": ao_y + as_y * flat_ap[i0:i1],
                    "z": ao_z + as_z * flat_dv[i0:i1],
                }
            )
            res = ants.apply_transforms_to_points(
                3, points, [str(p) for p in self.transformlist]
            )
            down_ml = (res["x"].to_numpy(dtype=np.float64) - fo_x) / fs_x
            down_ap = (res["y"].to_numpy(dtype=np.float64) - fo_y) / fs_y
            down_dv = (res["z"].to_numpy(dtype=np.float64) - fo_z) / fs_z
            out[0, i0:i1] = down_dv * f_z
            out[1, i0:i1] = (down_ap + 0.5) * f_y - 0.5
            out[2, i0:i1] = (down_ml + 0.5) * f_x - 0.5
        return out[0].reshape(dv.shape), out[1].reshape(dv.shape), out[2].reshape(dv.shape)


def _read_fixed_grid_nii(path: Path) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[int, int, int]]:
    import ants

    img = ants.image_read(str(path))
    img.set_direction(np.eye(3))
    return tuple(float(v) for v in img.origin), tuple(float(v) for v in img.spacing), tuple(int(v) for v in img.shape)


def resolve_atlas_native_mapper(
    *,
    sample_dir: str | Path,
    transforms_dir: str | Path,
    atlas_image_path: str | Path,
    atlas_label_path: str | Path,
    label_zarr_path: str | Path,
    native_shape_zyx: tuple[int, int, int],
    fixed_nii: str | Path | None = None,
    chunk_points: int = 250_000,
    flip_atlas: str | list[bool] | tuple[bool, ...] = "",
) -> AtlasNativeMapper:
    """Build an atlas->native point mapper validated on an interior landmark."""
    import ants

    from pipeline_modules.visualization.warp_mask_zarr_to_atlas_points import resolve_flip_atlas

    transforms_dir = Path(transforms_dir)
    fwd = sorted(transforms_dir.glob("fwd_*"), key=lambda p: p.name)
    inv = sorted(transforms_dir.glob("inv_*"), key=lambda p: p.name)
    if not fwd:
        raise AnchorError(f"No fwd_* transforms in {transforms_dir}")

    label_arr = None
    if label_zarr_path and Path(label_zarr_path).exists():
        candidate = open_zarr_dataset(Path(label_zarr_path))
        if tuple(int(v) for v in candidate.shape) == tuple(native_shape_zyx):
            label_arr = candidate
    if label_arr is None:
        raise AnchorError(
            "Atlas-space rendering requires a shape-matching upsampled_atlas_label.zarr "
            "for validation; re-run registration or use --space native."
        )

    landmark = _atlas_interior_landmark(atlas_label_path)
    if landmark is None:
        raise AnchorError("Could not pick an interior atlas landmark for validation; use --space native.")
    (l_dv, l_ap, l_ml), expected = landmark

    if fixed_nii is not None:
        fixed_path = Path(fixed_nii)
    else:
        sample_dir = Path(sample_dir)
        candidates = sorted(sample_dir.glob("*_downsample/volume.nii.gz"))
        if not candidates:
            candidates = sorted(transforms_dir.glob("fwd_*Warp.nii.gz"))
        if not candidates:
            raise AnchorError(
                "No fixed-grid NIfTI found (expected <sample>/*_downsample/volume.nii.gz); "
                "pass --fixed-nii or use --space native."
            )
        fixed_path = candidates[0]
    fixed_origin, fixed_spacing, fixed_shape = _read_fixed_grid_nii(fixed_path)

    atlas = ants.image_read(str(atlas_image_path))
    atlas.set_direction(np.eye(3))
    atlas_origin = tuple(float(v) for v in atlas.origin)
    atlas_spacing = tuple(float(v) for v in atlas.spacing)
    atlas_shape_xyz = tuple(int(v) for v in atlas.shape)
    resolved_flip = tuple(bool(v) for v in resolve_flip_atlas(sample_dir, flip_atlas))

    def make(transformlist: list[Path]) -> AtlasNativeMapper:
        return AtlasNativeMapper(
            transformlist=transformlist,
            convention="",
            atlas_origin_xyz=atlas_origin,
            atlas_spacing_xyz=atlas_spacing,
            fixed_origin_xyz=fixed_origin,
            fixed_spacing_xyz=fixed_spacing,
            fixed_shape_xyz=fixed_shape,
            native_shape_zyx=native_shape_zyx,
            flip_atlas=resolved_flip,
            atlas_shape_xyz=atlas_shape_xyz,
            chunk_points=chunk_points,
        )

    def landmark_agrees(mapper: AtlasNativeMapper) -> bool:
        m_z, m_y, m_x = mapper.map(np.array([l_dv]), np.array([l_ap]), np.array([l_ml]))
        z, y, x = int(round(float(m_z[0]))), int(round(float(m_y[0]))), int(round(float(m_x[0])))
        n_dv, n_ap, n_ml = native_shape_zyx
        if not (0 <= z < n_dv and 0 <= y < n_ap and 0 <= x < n_ml):
            return False
        # Tolerance of roughly one 25 um downsample voxel per axis.
        f_z, f_y, f_x = mapper._native_scales()
        r, c, k = (max(1, int(round(f))) for f in (f_z, f_y, f_x))
        box = np.asarray(
            label_arr[max(0, z - r) : z + r + 1, max(0, y - c) : y + c + 1, max(0, x - k) : x + k + 1]
        )
        return bool(np.any(box == expected))

    candidates: list[tuple[str, list[Path]]] = [("fwd", fwd)]
    if inv:
        candidates.append(("inv", inv))
    candidates.extend([("fwd-reversed", fwd[::-1]), ("inv-reversed", inv[::-1])])
    chosen = next(((name, tl) for name, tl in candidates if tl and landmark_agrees(make(tl))), None)
    if chosen is None:
        raise AnchorError(
            "Stored transforms failed the interior-landmark label check under every "
            "transform-list convention; use --space native with a manual anchor."
        )
    convention, transformlist = chosen
    mapper = make(transformlist)
    mapper.convention = convention
    mapper.label_check = (
        f"ok via interior landmark (region {expected}, convention {convention}, "
        f"fixed grid {fixed_path.name}, atlas flip {list(resolved_flip)})"
    )
    return mapper


# ---------------------------------------------------------------------------
# Atlas-space thin-slab band MIP (native-resolution curved windows)
# ---------------------------------------------------------------------------


def plane_surface_grid(
    mapper: AtlasNativeMapper,
    plane: str | PlaneSpec,
    *,
    atlas_shape_dv_ap_ml: tuple[int, int, int],
    normal_index: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Native (z, y, x) coordinates of one in-plane atlas grid of ``plane``.

    The grid spans the plane's row and column atlas axes at ``normal_index`` on
    its normal axis (a coronal surface is the (DV, ML) grid at one AP index);
    each returned array has shape ``(n_rows_atlas, n_cols_atlas)``.
    """
    rows_axis, normal_axis, cols_axis = resolve_plane(plane).axes
    row_g, col_g = np.meshgrid(
        np.arange(atlas_shape_dv_ap_ml[rows_axis], dtype=np.float64),
        np.arange(atlas_shape_dv_ap_ml[cols_axis], dtype=np.float64),
        indexing="ij",
    )
    coords: list[np.ndarray] = [None, None, None]  # type: ignore[list-item]
    coords[rows_axis] = row_g
    coords[normal_axis] = np.full(row_g.shape, float(normal_index))
    coords[cols_axis] = col_g
    return mapper.map(coords[0], coords[1], coords[2])


def plane_normal_field(
    mapper: AtlasNativeMapper,
    plane: str | PlaneSpec,
    *,
    atlas_shape_dv_ap_ml: tuple[int, int, int],
    normal_index: float,
    native_shape_zyx: tuple[int, int, int],
    subsample: int = 8,
) -> np.ndarray:
    """Native height field of one warped atlas surface along the plane normal.

    Maps the in-plane atlas grid at ``normal_index`` through the transforms and
    interpolates the resulting native normal-axis coordinate (AP -> y, ML -> x,
    DV -> z) onto the native pixel grid spanned by the other two axes: scattered
    linear interpolation on a decimated grid (the deformation is smooth far
    below ``subsample`` voxels), refined bilinearly to full resolution. NaN
    marks pixels outside the mapped atlas footprint.
    """
    from scipy import ndimage as ndi
    from scipy.interpolate import griddata

    spec = resolve_plane(plane)
    rows_axis, normal_axis, cols_axis = spec.axes
    native_xyz = plane_surface_grid(
        mapper, spec, atlas_shape_dv_ap_ml=atlas_shape_dv_ap_ml, normal_index=normal_index
    )
    points = np.column_stack([native_xyz[rows_axis].ravel(), native_xyz[cols_axis].ravel()])
    values = native_xyz[normal_axis].ravel()

    n_row, n_col = native_shape_zyx[rows_axis], native_shape_zyx[cols_axis]
    t_row = (np.arange(int(np.ceil(n_row / subsample)), dtype=np.float64) + 0.5) * subsample - 0.5
    t_col = (np.arange(int(np.ceil(n_col / subsample)), dtype=np.float64) + 0.5) * subsample - 0.5
    tr_g, tc_g = np.meshgrid(t_row, t_col, indexing="ij")
    coarse = griddata(points, values, (tr_g, tc_g), method="linear")
    if coarse is None or np.isnan(coarse).all():
        raise AnchorError(
            f"Atlas surface at {spec.normal} index {normal_index:.1f} maps entirely outside the zarr grid"
        )
    valid_c = ~np.isnan(coarse)
    filled = np.where(valid_c, coarse, griddata(points, values, (tr_g, tc_g), method="nearest"))

    fine_row = ((np.arange(n_row, dtype=np.float32) + 0.5) / subsample - 0.5).astype(np.float32)
    fine_col = ((np.arange(n_col, dtype=np.float32) + 0.5) / subsample - 0.5).astype(np.float32)
    fr_g, fc_g = np.meshgrid(fine_row, fine_col, indexing="ij")
    coords = np.stack([fr_g, fc_g])
    field = ndi.map_coordinates(filled.astype(np.float32), coords, order=1, mode="nearest")
    inside = ndi.map_coordinates(
        valid_c.astype(np.float32), coords, order=1, mode="constant", cval=0.0
    ) > 0.999
    field[~inside] = np.nan
    return field


def band_mip_window_max(
    arrays,
    *,
    win_lo: np.ndarray,
    win_hi: np.ndarray,
    plane: str | PlaneSpec = "coronal",
    row_block: int = 256,
    col_block: int = 1536,
) -> list[np.ndarray]:
    """Band MIP over per-pixel curved windows along the plane's native normal.

    ``win_lo``/``win_hi`` bound each output pixel's own window on the native
    normal axis (NaN = no window); rows/cols are the plane's other two native
    axes (coronal: DV x ML with windows on AP). The image is processed in
    (rows, cols) tiles aligned to the zarr chunk grid; each tile reads the one
    normal-axis band covering all its windows, zeroes outside-window voxels in
    place and maxes every pixel over its own window -- native voxels throughout,
    no resampling. Tiles run serially: zarr's sync API funnels concurrent
    getitems through one global loop, so a thread pool only serializes (and
    defeats zarr's internal chunk parallelism).
    """
    import time

    spec = resolve_plane(plane)
    rows_axis, normal_axis, cols_axis = spec.axes
    shape0 = tuple(int(v) for v in arrays[0].shape)
    n_row, n_norm, n_col = shape0[rows_axis], shape0[normal_axis], shape0[cols_axis]

    def block_key(r0, r1, p0, p1, c0, c1) -> tuple[slice, slice, slice]:
        """(z, y, x) index of one tile's full normal band, in native axis order."""
        key: list[slice] = [slice(None)] * 3
        key[rows_axis] = slice(r0, r1)
        key[normal_axis] = slice(p0, p1)
        key[cols_axis] = slice(c0, c1)
        return tuple(key)

    outs = [np.zeros((n_row, n_col), dtype=np.result_type(a.dtype, np.uint16)) for a in arrays]
    tiles = [
        (r0, min(r0 + int(row_block), n_row), c0, min(c0 + int(col_block), n_col))
        for r0 in range(0, n_row, int(row_block))
        for c0 in range(0, n_col, int(col_block))
    ]
    t_start = time.perf_counter()
    for n_done, (r0, r1, c0, c1) in enumerate(tiles):
        lo_f = win_lo[r0:r1, c0:c1]
        hi_f = win_hi[r0:r1, c0:c1]
        if np.isfinite(lo_f).any():
            blo = max(0, int(np.floor(np.nanmin(lo_f))) - 1)
            bhi = min(n_norm, int(np.ceil(np.nanmax(hi_f))) + 2)
            if bhi > blo:
                pp = np.arange(blo, bhi, dtype=np.float32)[None, :, None]
                with np.errstate(invalid="ignore"):
                    mask = (pp >= lo_f[:, None, :]) & (pp <= hi_f[:, None, :])
                off = ~mask
                for out, arr in zip(outs, arrays):
                    block = np.asarray(arr[block_key(r0, r1, blo, bhi, c0, c1)])
                    if normal_axis != 1:
                        block = np.moveaxis(block, normal_axis, 1)  # -> (rows, normal, cols)
                    block[off] = 0
                    out[r0:r1, c0:c1] = block.max(axis=1)
        if n_done % 10 == 9 or n_done == len(tiles) - 1:
            logger.info(
                "band MIP tile %d/%d (%s %d, %s %d) after %.1fs",
                n_done + 1, len(tiles), spec.row_tag, r0, spec.col_tag, c0, time.perf_counter() - t_start,
            )
    return outs


def band_mip_per_pixel(
    arrays,
    *,
    y_win_lo: np.ndarray,
    y_win_hi: np.ndarray,
    dv_block: int = 256,
    ml_block: int = 1536,
) -> list[np.ndarray]:
    """Coronal band MIP: rows = DV, cols = ML; each row maxes its own (tilted) AP window."""
    return band_mip_window_max(
        arrays, win_lo=y_win_lo, win_hi=y_win_hi, plane="coronal",
        row_block=dv_block, col_block=ml_block,
    )


def atlas_lines_to_native_mm(
    lines: list[np.ndarray],
    row_surface: np.ndarray,
    col_surface: np.ndarray,
    *,
    plane: str | PlaneSpec = "coronal",
    atlas_res_um: float,
    row_vox_um: float,
    col_vox_um: float,
) -> list[np.ndarray]:
    """Map atlas-space boundary lines (mm) onto the native grid via the surface map.

    ``row_surface``/``col_surface`` are the native coordinates of the atlas
    in-plane grid on the slab's mid-surface (:func:`plane_surface_grid`); line
    points (x = col mm, y = row mm from the slice corner) are converted back to
    atlas voxel coordinates, bilinearly resampled onto the native grid, and
    expressed in mm from the native slice corner -- the same convention as
    ``label_boundary_lines_mm`` output, ready for ``render_bregma_png``.
    """
    from scipy import ndimage as ndi

    vox_mm = atlas_res_um / 1000.0
    n_rows_a, n_cols_a = row_surface.shape
    out: list[np.ndarray] = []
    for ln in lines:
        row_vox = np.clip(ln[:, 1] / vox_mm, 0.0, n_rows_a - 1.0)
        col_vox = np.clip(ln[:, 0] / vox_mm, 0.0, n_cols_a - 1.0)
        row_i = ndi.map_coordinates(row_surface, [row_vox, col_vox], order=1, mode="nearest")
        col_i = ndi.map_coordinates(col_surface, [row_vox, col_vox], order=1, mode="nearest")
        out.append(np.column_stack([col_i * col_vox_um / 1000.0, row_i * row_vox_um / 1000.0]))
    return out


def regrid_band_mip_to_atlas(
    mip: np.ndarray,
    row_surface: np.ndarray,
    col_surface: np.ndarray,
    *,
    atlas_shape_dv_ap_ml: tuple[int, int, int],
    atlas_res_um: float,
    pitch_um: float,
    plane: str | PlaneSpec = "coronal",
) -> np.ndarray:
    """Regrid a native-grid band MIP onto the standard atlas grid of its plane.

    Project first, regrid after: the band MIP already holds native-resolution
    detail, so moving it into upright atlas space is a single 2D bilinear
    resampling -- every atlas-grid pixel looks up its native (row, col) position
    on the warped mid-surface (``row_surface``/``col_surface`` on the atlas
    in-plane grid) and samples the MIP there. Isotropic ``pitch_um`` output;
    pixels mapping outside the native grid are zero.
    """
    from scipy import ndimage as ndi

    rows_axis, _normal_axis, cols_axis = resolve_plane(plane).axes
    n_rows_a, n_cols_a = atlas_shape_dv_ap_ml[rows_axis], atlas_shape_dv_ap_ml[cols_axis]
    n_rows = int(np.floor((n_rows_a - 1) * atlas_res_um / pitch_um)) + 1
    n_cols = int(np.floor((n_cols_a - 1) * atlas_res_um / pitch_um)) + 1
    row_f = np.arange(n_rows, dtype=np.float32) * (pitch_um / atlas_res_um)
    col_f = np.arange(n_cols, dtype=np.float32) * (pitch_um / atlas_res_um)
    row_g, col_g = np.meshgrid(row_f, col_f, indexing="ij")
    row_i = ndi.map_coordinates(
        np.asarray(row_surface, dtype=np.float32), [row_g, col_g], order=1, mode="nearest"
    )
    col_i = ndi.map_coordinates(
        np.asarray(col_surface, dtype=np.float32), [row_g, col_g], order=1, mode="nearest"
    )
    n_row, n_col = mip.shape
    valid = (row_i >= 0) & (row_i <= n_row - 1) & (col_i >= 0) & (col_i <= n_col - 1)
    row_c = np.clip(row_i, 0, n_row - 1)
    col_c = np.clip(col_i, 0, n_col - 1)
    out = ndi.map_coordinates(
        np.asarray(mip, dtype=np.float32), [row_c, col_c], order=1, mode="constant", cval=0.0
    )
    out[~valid] = 0.0
    return out.astype(np.result_type(mip.dtype, np.uint16))


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


@dataclass
class RenderMeta:
    bregma_mm: float
    thickness_mm: float
    tilt_deg: float
    anchor: ApAnchor
    voxel_xyz_um: tuple[float, float, float]
    voxel_source: str
    ap_lo: int
    ap_hi: int
    vmax: float
    zarr_path: Path
    level: int
    atlas_panel: str = ""
    plane: str = "coronal"  # non-coronal planes retitle the PNG and add A/P/D/V letters


def _draw_orientation_labels(ax, plane: str, *, fontsize: float, gap_pt: float = 6.0) -> None:
    """A/P/D/V letters just outside the image edges of a non-coronal plane."""
    top, bottom, left, right = ORIENTATION_LETTERS.get(plane, (None, None, None, None))
    for text, xy, xytext, ha, va in (
        (top, (0.0, 1.0), (0.0, gap_pt), "left", "bottom"),
        (bottom, (0.0, 0.0), (0.0, -gap_pt), "left", "top"),
        (left, (0.0, 0.5), (-gap_pt, 0.0), "right", "center"),
        (right, (1.0, 0.5), (gap_pt, 0.0), "left", "center"),
    ):
        if text:
            ax.annotate(
                text, xy=xy, xycoords="axes fraction", xytext=xytext, textcoords="offset points",
                ha=ha, va=va, color="white", fontsize=fontsize, fontweight="bold", annotation_clip=False,
            )


def render_bregma_png(
    mip: np.ndarray,
    *,
    output_path: Path,
    meta: RenderMeta,
    flip_dv: bool = False,
    flip_ml: bool = False,
    cmap: str = "gray",
    boundary_lines: list[np.ndarray] | None = None,
    boundary_color: str = "white",
    boundary_linewidth: float = 0.8,
    boundary_style: str = "dashed",
    atlas_slice_image: np.ndarray | None = None,
    pool_factor: int = 1,
    dpi: int = 200,
    full_scale: bool = False,
    boundary_groups: list[tuple[str, list[np.ndarray]]] | None = None,
    boundary_group_colors: list[str] | None = None,
    boundary_group_linewidth: float = 1.2,
    boundary_group_style: str = "solid",
) -> Path:
    if pool_factor > 1:
        mip = _max_pool(mip, pool_factor)
    image = np.flipud(mip) if flip_dv else mip
    image = np.fliplr(image) if flip_ml else image

    scale = 2**meta.level
    # extent must stay in full-res physical mm: image is pool_factor-pooled
    extent_ml_mm = image.shape[1] * meta.voxel_xyz_um[0] * scale * pool_factor / 1000.0
    extent_dv_mm = image.shape[0] * meta.voxel_xyz_um[2] * scale * pool_factor / 1000.0

    n_panels = 2 if atlas_slice_image is not None else 1
    aspect = extent_ml_mm / max(extent_dv_mm, 1e-6)
    if full_scale and n_panels == 1:
        # Canvas = the image: one display pixel per data pixel, no downsampling.
        # A margin around the full-bleed axes keeps titles drawable; tight bbox
        # crops it back so the saved axes span exactly image.shape pixels.
        panel_w = image.shape[1] / float(dpi)
        panel_h = image.shape[0] / float(dpi)
        margin_in = 1.0
        fig_w = panel_w + 2.0 * margin_in
        fig_h = panel_h + 2.0 * margin_in
        fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi)
        ax = fig.add_axes([margin_in / fig_w, margin_in / fig_h, panel_w / fig_w, panel_h / fig_h])
        axes = np.atleast_1d(ax)
        font_scale = max(1.0, panel_h / 8.0)
    else:
        panel_h = 8.0
        panel_w = panel_h * aspect
        fig_w = panel_w * n_panels + max(panel_w * 0.35, 2.5)
        fig, axes = plt.subplots(1, n_panels, figsize=(fig_w, panel_h), dpi=dpi)
        axes = np.atleast_1d(axes)
        font_scale = 1.0
    for ax in axes:
        ax.set_facecolor("black")

    ax = axes[0]
    if image.ndim == 3:
        ax.imshow(
            image, extent=(0, extent_ml_mm, extent_dv_mm, 0), interpolation="nearest",
            aspect="auto" if full_scale else "equal",
        )
    else:
        # Single channel: a plain colour name (--cmap green) must give the same
        # black->colour ramp the multi-channel composer builds, not reach imshow raw.
        ax.imshow(
            image, cmap=_channel_colormap(cmap), vmin=0.0, vmax=meta.vmax,
            extent=(0, extent_ml_mm, extent_dv_mm, 0), interpolation="nearest",
            aspect="auto" if full_scale else "equal",
        )
    _draw_boundary_lines(
        ax,
        boundary_lines,
        extent_ml_mm=extent_ml_mm,
        extent_dv_mm=extent_dv_mm,
        color=boundary_color,
        linewidth=boundary_linewidth,
        style=boundary_style,
        flip_dv=flip_dv,
        flip_ml=flip_ml,
    )
    if boundary_groups:
        colors = boundary_group_colors or ["white"] * len(boundary_groups)
        for (name, lines), color in zip(boundary_groups, colors):
            _draw_boundary_lines(
                ax, lines,
                extent_ml_mm=extent_ml_mm,
                extent_dv_mm=extent_dv_mm,
                color=color,
                linewidth=boundary_group_linewidth,
                style=boundary_group_style,
                flip_dv=flip_dv,
                flip_ml=flip_ml,
            )
            if lines:
                ax.text(
                    0.02, 0.02 + 0.03 * list(boundary_groups).index((name, lines)),
                    name, transform=ax.transAxes, color=color, fontsize=9 * max(1.0, (extent_ml_mm / 20.0)),
                )
    _draw_scale_bar(ax, extent_ml_mm, extent_dv_mm)

    if meta.plane == "coronal":
        title = f"Bregma AP {meta.bregma_mm:+.2f} mm  |  slab {meta.thickness_mm:.2f} mm"
        anchor_line = (
            f"anchor: {meta.anchor.source} (AP idx {meta.anchor.index / scale:.0f}, "
            f"anterior={meta.anchor.anterior})  tilt {meta.tilt_deg:+.1f} deg  "
            f"window AP [{meta.ap_lo}, {meta.ap_hi}]"
        )
    else:
        spec = resolve_plane(meta.plane)
        title = (
            f"{spec.name.capitalize()}  |  {spec.normal} {meta.bregma_mm:+.2f} mm {spec.offset_ref}"
            f"  |  slab {meta.thickness_mm:.2f} mm"
        )
        anchor_line = (
            f"anchor: {meta.anchor.source}  window {spec.normal} [{meta.ap_lo}, {meta.ap_hi}] "
            f"(native {spec.normal_tag} index)"
        )
    ax.set_title(title, color="white", fontsize=11 * font_scale)
    ax.text(
        0.5, -0.04,
        (
            anchor_line + "\n"
            f"voxel {meta.voxel_xyz_um} um ({meta.voxel_source})  level {meta.level}  "
            f"vmax={meta.vmax:.0f}  {meta.zarr_path.name}"
        ),
        transform=ax.transAxes, ha="center", va="top", color="0.75", fontsize=7 * font_scale,
    )
    _draw_orientation_labels(ax, meta.plane, fontsize=9 * font_scale)

    if atlas_slice_image is not None:
        from pipeline_modules.visualization.atlas_slice import _add_lines, _label_contour_lines

        atlas_ax = axes[1]
        atlas_ax.imshow(
            np.zeros(atlas_slice_image.shape, dtype=np.uint8), cmap="gray", vmin=0, vmax=1,
            interpolation="nearest",
        )
        lines = _label_contour_lines(atlas_slice_image, smoothing=1.2)
        _add_lines(atlas_ax, lines, linewidth=0.25)
        atlas_ax.set_xlim(-0.5, atlas_slice_image.shape[1] - 0.5)
        atlas_ax.set_ylim(atlas_slice_image.shape[0] - 0.5, -0.5)
        atlas_ax.set_title(f"Allen atlas {meta.atlas_panel}", color="white", fontsize=10)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("0.4")
    fig.patch.set_facecolor("black")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, facecolor="black", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return output_path


def _draw_scale_bar(ax, extent_ml_mm: float, extent_dv_mm: float, color: str = "white") -> None:
    bar_mm = 1.0 if extent_ml_mm >= 2.0 else 0.5
    x1 = extent_ml_mm * 0.96
    x0 = x1 - bar_mm
    y = extent_dv_mm * 0.95
    ax.plot([x0, x1], [y, y], color=color, linewidth=2.5)
    ax.text((x0 + x1) / 2.0, y - extent_dv_mm * 0.02, f"{bar_mm:g} mm", color=color,
            ha="center", va="bottom", fontsize=8)


def render_atlas_slab_png(
    mips: list[np.ndarray],
    *,
    output_path: Path,
    bregma_mm: float,
    thickness_mm: float,
    pitch_um: float,
    atlas_shape_dv_ap_ml: tuple[int, int, int],
    atlas_res_um: float,
    vmaxs: list[float],
    cmaps: list[str],
    zarr_paths: list[Path],
    mapper_info: str,
    boundary_lines: list[np.ndarray] | None = None,
    boundary_color: str = "white",
    boundary_linewidth: float = 0.8,
    boundary_style: str = "dashed",
    bilateral: bool = False,
    flip_dv: bool = False,
    flip_ml: bool = False,
    pool_factor: int = 1,
    dpi: int = 200,
    plane: str = "coronal",
) -> Path:
    spec = PLANES[resolve_plane(plane).name]
    if pool_factor > 1:
        mips = [_max_pool(m, pool_factor) for m in mips]
    image = _compose_rgb(mips, cmaps, vmaxs)
    image = np.flipud(image) if flip_dv else image
    image = np.fliplr(image) if flip_ml else image
    if bilateral:
        # Left half is a pure atlas-division schematic: blank the signal so only
        # the white boundary lines remain; the right half keeps the raw MIP.
        image[:, : image.shape[1] // 2] = 0.0

    bg = "black"
    fg = "white"
    n_dv, n_ap, n_ml = atlas_shape_dv_ap_ml
    # image extents: columns then rows (ML x DV for coronal)
    extent_ml_mm = atlas_shape_dv_ap_ml[spec.axes[2]] * atlas_res_um / 1000.0
    extent_dv_mm = atlas_shape_dv_ap_ml[spec.axes[0]] * atlas_res_um / 1000.0
    aspect = extent_ml_mm / max(extent_dv_mm, 1e-6)
    panel_h = 8.0
    fig_w = panel_h * aspect + max(panel_h * aspect * 0.35, 2.5)
    fig, ax = plt.subplots(1, 1, figsize=(fig_w, panel_h), dpi=dpi)
    ax.set_facecolor(bg)

    ax.imshow(
        image, extent=(0, extent_ml_mm, extent_dv_mm, 0), interpolation="nearest",
    )
    half_lines = boundary_lines
    if bilateral and boundary_lines:
        # Annotate the display-left hemisphere only; the other half stays raw.
        if flip_ml:
            mirrored = [np.column_stack([extent_ml_mm - ln[:, 0], ln[:, 1]]) for ln in boundary_lines]
            half_lines = [
                np.column_stack([extent_ml_mm - ln[:, 0], ln[:, 1]])
                for ln in _clip_polylines_x(mirrored, extent_ml_mm / 2.0)
            ]
        else:
            half_lines = _clip_polylines_x(boundary_lines, extent_ml_mm / 2.0)
    _draw_boundary_lines(
        ax,
        half_lines,
        extent_ml_mm=extent_ml_mm,
        extent_dv_mm=extent_dv_mm,
        color=boundary_color,
        linewidth=boundary_linewidth,
        style=boundary_style,
        flip_dv=flip_dv,
        flip_ml=flip_ml,
    )
    _draw_scale_bar(ax, extent_ml_mm, extent_dv_mm, color=fg)

    channel_summary = " + ".join(
        f"{p.stem}[{cmap}] vmax {vmax:.0f}"
        for p, cmap, vmax in zip(zarr_paths, cmaps, vmaxs)
    )
    mode_note = "  |  bilateral: left atlas divisions, right raw MIP" if bilateral else ""
    position = (
        f"bregma AP {bregma_mm:+.2f} mm" if spec.name == "coronal"
        else f"{spec.normal} {bregma_mm:+.2f} mm {spec.offset_ref}"
    )
    # non-coronal: lift the title above the top orientation letter
    title_pad = {} if spec.name == "coronal" else {"pad": 20}
    ax.set_title(
        f"Atlas-space slab MIP  |  {position}  |  slab {thickness_mm:.2f} mm{mode_note}",
        color=fg, fontsize=11, **title_pad,
    )
    ax.text(
        0.5, -0.04,
        (
            f"orthogonal projection along atlas {spec.normal}  |  pitch {pitch_um:g} um  "
            f"atlas {n_dv}x{n_ap}x{n_ml} @ {atlas_res_um:g} um\n"
            f"{mapper_info}\n{channel_summary}"
        ),
        transform=ax.transAxes, ha="center", va="top", color="0.75",
        fontsize=7,
    )
    _draw_orientation_labels(ax, spec.name, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("0.4")
    fig.patch.set_facecolor(bg)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, facecolor=bg, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return output_path


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def render_bregma_mips(
    *,
    zarr_path: str | Path,
    bregma_mm: list[float],
    thickness_mm: float,
    space: str = "atlas-band",
    plane: str = "coronal",
    pitch_um: float = 5.0,
    cmaps: list[str] | str | None = None,
    boundary_color: str = "white",
    boundary_linewidth: float = 0.8,
    boundary_style: str = "dashed",
    boundary_smooth: float = 2.0,
    boundary_min_area_mm2: float = 0.5,
    bilateral: bool = False,
    no_boundary: bool = False,
    gamma: float | list[float] = 1.0,
    auto_symmetry: bool = False,
    ims_level: int = 0,
    ims_channel: int = 0,
    ims_timepoint: int = 0,
    ims_hdf_cache_mb: int = 1024,
    fixed_nii: str | Path | None = None,
    chunk_points: int = 250_000,
    bregma_index: float | None = None,
    bregma_offset_mm: float | None = None,
    anterior: str = "low",
    tilt_deg: float = 0.0,
    tilt_ref_row: float | None = None,
    voxel_xyz_um: str = "",
    config_path: str | Path | None = None,
    level: int = 0,
    dataset: str = "0",
    transforms_dir: str | Path | None = None,
    atlas_image_path: str | Path | None = None,
    atlas_label_path: str | Path | None = None,
    label_zarr_path: str | Path | None = None,
    use_transforms: bool = True,
    overlay_labels: bool = True,
    atlas_panel: bool = False,
    percentile: float = 99.5,
    vmax: float | None = None,
    flip_dv: bool = False,
    flip_ml: bool = False,
    output_dir: str | Path | None = None,
    max_pixels: int = 3000,
    dv_block: int = 128,
    atlas_grid: bool = True,
    atlas_grid_pitch_um: float | None = None,
    split_atlas: bool = False,
    overlay_atlas: bool = False,
    split_nucleus_merge: bool = False,
    boundary_region: list[str] | None = None,
    boundary_region_colors: list[str] | None = None,
    ap_window_from_regions: list[str] | None = None,
    ap_window_margin_mm: float = 0.25,
    region_csv: str | Path | None = None,
    channel_windows: list[tuple[float, float]] | None = None,
) -> dict[str, object]:
    plane = resolve_plane(plane).name
    if space == "atlas-band":
        return render_atlas_band_mips(
            zarr_path=zarr_path,
            bregma_mm=bregma_mm,
            thickness_mm=thickness_mm,
            plane=plane,
            cmaps=cmaps,
            transforms_dir=transforms_dir,
            atlas_image_path=atlas_image_path,
            atlas_label_path=atlas_label_path,
            label_zarr_path=label_zarr_path,
            fixed_nii=fixed_nii,
            chunk_points=chunk_points,
            overlay_labels=overlay_labels,
            boundary_color=boundary_color,
            boundary_linewidth=boundary_linewidth,
            boundary_style=boundary_style,
            boundary_smooth=boundary_smooth,
            percentile=percentile,
            vmax=vmax,
            flip_dv=flip_dv,
            flip_ml=flip_ml,
            output_dir=output_dir,
            max_pixels=max_pixels,
            dv_block=dv_block,
            atlas_grid=atlas_grid,
            atlas_grid_pitch_um=atlas_grid_pitch_um,
            split_atlas=split_atlas,
            overlay_atlas=overlay_atlas,
            split_nucleus_merge=split_nucleus_merge,
            boundary_region=boundary_region,
            boundary_region_colors=boundary_region_colors,
            no_boundary=no_boundary,
            region_csv=region_csv,
            channel_windows=channel_windows,
            gamma=gamma,
            auto_symmetry=auto_symmetry,
            ims_level=ims_level,
            ims_channel=ims_channel,
            ims_timepoint=ims_timepoint,
            ims_hdf_cache_mb=ims_hdf_cache_mb,
        )
    if space == "atlas":
        return render_atlas_space_mips(
            zarr_path=zarr_path,
            bregma_mm=bregma_mm,
            thickness_mm=thickness_mm,
            plane=plane,
            pitch_um=pitch_um,
            cmaps=cmaps,
            transforms_dir=transforms_dir,
            atlas_image_path=atlas_image_path,
            atlas_label_path=atlas_label_path,
            label_zarr_path=label_zarr_path,
            fixed_nii=fixed_nii,
            chunk_points=chunk_points,
            overlay_labels=overlay_labels,
            boundary_color=boundary_color,
            boundary_linewidth=boundary_linewidth,
            boundary_style=boundary_style,
            boundary_smooth=boundary_smooth,
            boundary_min_area_mm2=boundary_min_area_mm2,
            bilateral=bilateral,
            percentile=percentile,
            vmax=vmax,
            flip_dv=flip_dv,
            flip_ml=flip_ml,
            output_dir=output_dir,
            max_pixels=max_pixels,
        )
    if plane != "coronal":
        raise ValueError(
            f"--plane {plane} is supported with --space atlas-band and --space atlas only: "
            "--space native cuts the slab on the sample's own AP axis from a manual bregma "
            "anchor, which carries no midline or DV-level reference for the other planes."
        )
    if space != "native":
        raise ValueError(f"space must be 'atlas' or 'native', got {space}")
    zarr_paths = [Path(p.strip()) for p in str(zarr_path).split(",") if p.strip()]
    if not zarr_paths:
        raise ValueError("At least one signal zarr is required")
    sample_dir = zarr_paths[0].parent
    arrays = [open_zarr_dataset(p, dataset_name=dataset) for p in zarr_paths]
    for a in arrays:
        if a.ndim != 3:
            raise ValueError(f"Expected a 3D (z, y, x) zarr, got shape {a.shape}")
    native_shape = tuple(int(v) for v in arrays[0].shape)
    if any(tuple(int(v) for v in a.shape) != native_shape for a in arrays):
        raise ValueError(f"Multi-channel zarrs must share one shape, got {[a.shape for a in arrays]}")
    if level:
        try:
            arrays = [open_zarr_dataset(p, dataset_name=str(level)) for p in zarr_paths]
        except Exception as exc:
            raise ValueError(f"Pyramid level {level} not found: {exc}") from exc
        scale = 2**level
    else:
        scale = 1
    n_dv, n_ap, n_ml = (int(v) for v in arrays[0].shape)
    cmaps_resolved = resolve_channel_cmaps(len(arrays), cmaps)

    voxel, voxel_source = resolve_voxel_xyz_um(
        zarr_paths[0], explicit=voxel_xyz_um, config_path=config_path, sample_dir=sample_dir
    )
    vox_ml, vox_ap, vox_dv = voxel

    transforms_dir = Path(transforms_dir) if transforms_dir else sample_dir / "transforms"
    label_zarr = Path(label_zarr_path) if label_zarr_path else sample_dir / "upsampled_atlas_label.zarr"
    if label_zarr_path is None and not label_zarr.exists():
        label_zarr = None

    if atlas_image_path is None or atlas_label_path is None:
        try:
            from pipeline_modules.utils.data_paths import reference_dir

            ref_dir = reference_dir()
            atlas_image_path = atlas_image_path or ref_dir / "atlas.tiff"
            atlas_label_path = atlas_label_path or ref_dir / "atlas_label.tiff"
        except Exception as exc:  # noqa: BLE001 - optional conveniences
            logger.warning("Reference dir unavailable: %s", exc)

    label_arr = None
    if label_zarr is not None and label_zarr.exists() and level == 0:
        candidate = open_zarr_dataset(label_zarr, dataset_name=dataset)
        if tuple(int(v) for v in candidate.shape) == (n_dv, n_ap, n_ml):
            label_arr = candidate
        else:
            logger.warning(
                "Label zarr shape %s differs from signal %s; skipping label overlay.",
                candidate.shape, (n_dv, n_ap, n_ml),
            )

    anchor: ApAnchor | None = None
    if ap_window_from_regions:
        if label_arr is None:
            raise AnchorError(
                "--ap-window-from-regions needs a shape-matching label zarr "
                "(--label-zarr); the label defines the AP window without transforms."
            )
        subtree = region_subtree_ids(ap_window_from_regions, region_csv=region_csv or DEFAULT_REGION_CSV)
        ids_union = sorted(set().union(*subtree.values()))

        def plane_has(ap: int) -> bool:
            return bool(np.isin(np.asarray(label_arr[:, ap, :]), ids_union).any())

        # Two-stage scan: coarse sweep every 32nd plane, then walk in from the
        # first/last hit (each plane read is ~300 MB, keep plane reads low).
        coarse = [ap for ap in range(0, n_ap, 32) if plane_has(ap)]
        if not coarse:
            raise AnchorError(
                f"Region acronyms {ap_window_from_regions} have no voxels in the label zarr"
            )
        lo_idx = coarse[0]
        while lo_idx > 0 and plane_has(lo_idx - 1):
            lo_idx -= 1
        hi_idx = coarse[-1]
        while hi_idx < n_ap - 1 and plane_has(hi_idx + 1):
            hi_idx += 1
        margin = int(round(ap_window_margin_mm * 1000.0 / vox_ap))
        ap_lo_idx = max(0, lo_idx - margin)
        ap_hi_idx = min(n_ap - 1, hi_idx + margin)
        logger.info(
            "AP window from regions %s: label planes [%d, %d], with margin [%d, %d]",
            ap_window_from_regions, lo_idx, hi_idx, ap_lo_idx, ap_hi_idx,
        )
        anchor = ApAnchor(
            index=(ap_lo_idx + ap_hi_idx) / 2.0, anterior="low", source="label-window"
        )
    else:
        if bregma_index is None and bregma_offset_mm is None and use_transforms and transforms_dir.exists():
            try:
                anchor = map_bregma_through_transforms(
                    transforms_dir=transforms_dir,
                    atlas_image_path=atlas_image_path,
                    voxel_xyz_um=voxel,
                    native_shape_zyx=native_shape,
                    label_zarr_path=label_zarr,
                    atlas_label_path=atlas_label_path,
                )
                logger.info(
                    "Transform-anchored bregma at AP index %.1f (anterior=%s, label check: %s)",
                    anchor.index, anchor.anterior, anchor.label_check,
                )
            except Exception as exc:  # noqa: BLE001 - anchor is an enhancement, fall back
                logger.warning("Transform anchor unavailable (%s); a manual anchor is required.", exc)
                anchor = None
        if anchor is None:
            anchor = resolve_manual_anchor(
                n_ap_level=n_ap,
                n_ap_level0=native_shape[1],
                level=level,
                ap_vox_um=vox_ap,
                bregma_index=bregma_index,
                bregma_offset_mm=bregma_offset_mm,
                anterior=anterior,
            )

    out_dir = Path(output_dir) if output_dir else sample_dir / "visualization" / "bregma_mip"

    outputs: list[dict[str, object]] = []
    for bregma in bregma_mm:
        if ap_window_from_regions:
            base_index = (ap_lo_idx + ap_hi_idx) / 2.0
            half_window_vox = (ap_hi_idx - ap_lo_idx) / 2.0
            centers = np.full(n_dv, base_index, dtype=np.float64)
        else:
            base_index = anchor.index_for(bregma, vox_ap, level=level)
            half_window_vox = (thickness_mm / 2.0) * 1000.0 / (vox_ap * scale)
            centers = coronal_row_ap_centers(
                n_dv=n_dv,
                base_ap_index=base_index,
                anterior=anchor.anterior,
                tilt_deg=tilt_deg,
                dv_vox_um=vox_dv * scale,
                ap_vox_um=vox_ap * scale,
                tilt_ref_row=tilt_ref_row,
            )
        if centers.max() < 0 or centers.min() > n_ap - 1:
            raise AnchorError(
                f"Bregma {bregma:+.2f} mm maps to AP index {base_index:.1f}, outside 0..{n_ap - 1}"
            )
        if centers.min() < 0 or centers.max() > n_ap - 1:
            logger.warning("Tilted window extends past the AP axis for bregma %+.2f; clipping.", bregma)
        mips = [
            compute_coronal_slab_mip(a, row_ap_centers=centers, half_window_vox=half_window_vox, dv_block=dv_block)
            for a in arrays
        ]
        lo = int(np.clip(np.floor(centers.min() - half_window_vox), 0, n_ap - 1))
        hi = int(np.clip(np.ceil(centers.max() + half_window_vox), 0, n_ap - 1))

        boundary = None
        boundary_groups = None
        if label_arr is not None and not no_boundary:
            # Same single-center-plane convention as the stock overlay: one
            # plane's contours only, never stacked across the slab.
            center_row = int(np.clip(round((n_dv - 1) / 2.0), 0, n_dv - 1))
            center_ap = int(np.clip(round(centers[center_row]), 0, n_ap - 1))
            lab_plane = np.asarray(label_arr[:, center_ap, :])
            if boundary_region:
                subtree = region_subtree_ids(boundary_region, region_csv=region_csv or DEFAULT_REGION_CSV)
                group_colors = boundary_region_colors or ["white", "yellow", "cyan", "orange"][: len(boundary_region)]
                lines_by: dict[str, list[np.ndarray]] = {}
                for r in boundary_region:
                    ids_r = np.fromiter(subtree[r], dtype=np.int64)
                    mask = np.isin(lab_plane, ids_r).astype(np.uint8)
                    lines_by[r] = _region_contour_lines_mm(
                        mask, row_vox_um=vox_dv * scale, col_vox_um=vox_ml * scale,
                        smoothing=boundary_smooth,
                    ) if mask.any() else []
                boundary_groups = [(r, lines_by[r]) for r in boundary_region]
            else:
                boundary = label_boundary_lines_mm(
                    lab_plane,
                    row_vox_um=vox_dv,
                    col_vox_um=vox_ml,
                    smoothing=boundary_smooth,
                    min_area_mm2=boundary_min_area_mm2,
                )

        if len(mips) > 1:
            vmaxs = [resolve_display_vmax(m, percentile=percentile, explicit=vmax) for m in mips]
            mip = _compose_rgb(mips, cmaps_resolved, vmaxs)
            vmax_used = vmaxs[-1]
        else:
            mip = mips[0]
            vmax_used = resolve_display_vmax(mip, percentile=percentile, explicit=vmax)

        atlas_image = None
        if atlas_panel:
            atlas_image = _atlas_coronal_image(bregma, atlas_label_path)
            if atlas_image is not None:
                meta_atlas_panel = f"coronal AP {bregma:+.2f} mm"
        else:
            meta_atlas_panel = ""

        pool_factor = 1
        if max_pixels > 0 and mip.shape[0] * mip.shape[1] > max_pixels * max_pixels:
            pool_factor = int(math.ceil(math.sqrt(mip.shape[0] * mip.shape[1]) / max_pixels))
        stem = "+".join(p.stem for p in zarr_paths)
        out_path = out_dir / (
            f"{sample_dir.name}_{stem}_bregma{bregma:+.2f}mm_thick{thickness_mm:.2f}mm_{boundary_style}.png"
        )
        meta = RenderMeta(
            bregma_mm=bregma,
            thickness_mm=thickness_mm,
            tilt_deg=tilt_deg,
            anchor=anchor,
            voxel_xyz_um=voxel,
            voxel_source=voxel_source,
            ap_lo=lo,
            ap_hi=hi,
            vmax=vmax_used,
            zarr_path=zarr_paths[0],
            level=level,
        )
        render_bregma_png(
            mip,
            output_path=out_path,
            meta=meta,
            flip_dv=flip_dv,
            flip_ml=flip_ml,
            cmap=cmaps_resolved[0],
            boundary_lines=boundary,
            boundary_color=boundary_color,
            boundary_linewidth=boundary_linewidth,
            boundary_style=boundary_style,
            atlas_slice_image=atlas_image,
            pool_factor=pool_factor,
            boundary_groups=boundary_groups,
            boundary_group_colors=group_colors if boundary_groups else None,
            boundary_group_linewidth=boundary_linewidth,
            boundary_group_style=boundary_style,
        )
        outputs.append(
            {
                "bregma_mm": bregma,
                "ap_index_center": round(base_index, 1),
                "ap_window": [lo, hi],
                "output": str(out_path),
                "boundary_overlay": bool(boundary),
                "boundary_regions": list(boundary_region) if boundary_groups else [],
                "atlas_panel": atlas_image is not None,
                "pool_factor": pool_factor,
            }
        )
        logger.info("Rendered %s", out_path)

    return {
        "zarr": [str(p) for p in zarr_paths],
        "level": level,
        "dataset": dataset,
        "voxel_xyz_um": list(voxel),
        "voxel_source": voxel_source,
        "shape_zyx": [n_dv, n_ap, n_ml],
        "anchor_source": anchor.source,
        "anchor_index_level0": round(anchor.index, 1),
        "anterior": anchor.anterior,
        "label_check": anchor.label_check,
        "thickness_mm": thickness_mm,
        "tilt_deg": tilt_deg,
        "outputs": outputs,
    }


def _atlas_label_shape_dv_ap_ml(atlas_label_path: str | Path) -> tuple[int, int, int]:
    import tifffile

    with tifffile.TiffFile(str(atlas_label_path)) as tif:
        n_pages = len(tif.pages)
        page_shape = tuple(int(v) for v in tif.pages[0].shape)
    if len(page_shape) != 2:
        raise ValueError(f"Atlas label pages must be 2D, got {page_shape}")
    n_ap, n_ml = page_shape
    return n_pages, n_ap, n_ml


def render_atlas_space_mips(
    *,
    zarr_path: str | Path | list[str | Path],
    bregma_mm: list[float],
    thickness_mm: float,
    plane: str = "coronal",
    pitch_um: float = 5.0,
    cmaps: list[str] | str | None = None,
    transforms_dir: str | Path | None = None,
    atlas_image_path: str | Path | None = None,
    atlas_label_path: str | Path | None = None,
    label_zarr_path: str | Path | None = None,
    fixed_nii: str | Path | None = None,
    chunk_points: int = 250_000,
    overlay_labels: bool = True,
    boundary_color: str = "white",
    boundary_linewidth: float = 0.8,
    boundary_style: str = "dashed",
    boundary_smooth: float = 2.0,
    boundary_min_area_mm2: float = 0.5,
    bilateral: bool = False,
    percentile: float = 99.5,
    vmax: float | None = None,
    flip_dv: bool = False,
    flip_ml: bool = False,
    output_dir: str | Path | None = None,
    max_pixels: int = 3000,
    tile_z: int = 32,
    tile_x: int = 256,
) -> dict[str, object]:
    """Slab cut in atlas space, sampled back into native space, orthogonal MIP.

    The slab normal is the plane's atlas axis (``--plane``; AP for coronal) and
    the MIP is the orthogonal projection along it. ``zarr_path`` accepts one
    signal zarr or several (comma-separated string or list) for a false-color
    multi-channel composite; all channels must be zarrs of the same sample (same
    registration outputs and shape), each drawn with its own colormap from
    ``cmaps``.
    """
    plane = resolve_plane(plane).name
    spec = PLANES[plane]
    rows_axis, normal_axis, cols_axis = spec.axes
    if bilateral and plane != "coronal":
        raise ValueError("--bilateral splits at the ML midline and is coronal-only")
    if isinstance(zarr_path, str):
        zarr_paths = [Path(p.strip()) for p in zarr_path.split(",") if p.strip()]
    elif isinstance(zarr_path, Path):
        zarr_paths = [zarr_path]
    else:
        zarr_paths = [Path(p) for p in zarr_path]
    if not zarr_paths:
        raise ValueError("At least one signal zarr is required")
    sample_dir = zarr_paths[0].parent
    if any(p.parent != sample_dir for p in zarr_paths):
        raise ValueError(
            "Multi-channel rendering needs zarrs of the same sample directory "
            f"(got parents: {sorted({str(p.parent) for p in zarr_paths})})"
        )
    cmaps = resolve_channel_cmaps(len(zarr_paths), cmaps)

    arrays = [open_zarr_dataset(p) for p in zarr_paths]
    for p, arr in zip(zarr_paths, arrays):
        if arr.ndim != 3:
            raise ValueError(f"Expected a 3D (z, y, x) zarr, got shape {arr.shape} for {p}")
    native_shape = tuple(int(v) for v in arrays[0].shape)

    transforms_dir = Path(transforms_dir) if transforms_dir else sample_dir / "transforms"
    label_zarr = Path(label_zarr_path) if label_zarr_path else sample_dir / "upsampled_atlas_label.zarr"

    if atlas_image_path is None or atlas_label_path is None:
        from pipeline_modules.utils.data_paths import reference_dir

        ref_dir = reference_dir()
        atlas_image_path = atlas_image_path or ref_dir / "atlas.tiff"
        atlas_label_path = atlas_label_path or ref_dir / "atlas_label.tiff"
    atlas_image_path, atlas_label_path = Path(atlas_image_path), Path(atlas_label_path)

    atlas_shape = _atlas_label_shape_dv_ap_ml(atlas_label_path)
    atlas_res_um = 25.0
    mapper = resolve_atlas_native_mapper(
        sample_dir=sample_dir,
        transforms_dir=transforms_dir,
        atlas_image_path=atlas_image_path,
        atlas_label_path=atlas_label_path,
        label_zarr_path=label_zarr,
        native_shape_zyx=native_shape,
        fixed_nii=fixed_nii,
        chunk_points=chunk_points,
    )
    logger.info(
        "Atlas->native mapper ready (%s; bregma at atlas AP index %.1f)",
        mapper.label_check,
        DEFAULT_BREGMA_DV_AP_ML[1],
    )

    out_dir = Path(output_dir) if output_dir else sample_dir / "visualization" / "bregma_mip"
    atlas_label_volume = None
    if overlay_labels:
        import tifffile

        atlas_label_volume = tifffile.imread(str(atlas_label_path))
    boundary_upsample = int(min(8, max(2, round(atlas_res_um / pitch_um))))

    outputs: list[dict[str, object]] = []
    for bregma in bregma_mm:
        geometry = atlas_slab_geometry(
            bregma_mm=bregma,
            thickness_mm=thickness_mm,
            pitch_um=pitch_um,
            atlas_shape_dv_ap_ml=atlas_shape,
            plane=spec,
        )
        logger.info(
            "Mapping %d coarse atlas planes (%s %s) through transforms...",
            geometry.coarse_normal.size, spec.normal, list(geometry.coarse_normal),
        )
        # Coarse sampling grid in (rows, normal, cols) order -- what
        # interp_coarse_to_fine expects -- then handed to the mapper in (DV, AP, ML) order.
        row_g, normal_g, col_g = np.meshgrid(
            np.arange(atlas_shape[rows_axis], dtype=np.float64),
            geometry.coarse_normal.astype(np.float64),
            np.arange(atlas_shape[cols_axis], dtype=np.float64),
            indexing="ij",
        )
        coords: list[np.ndarray] = [None, None, None]  # type: ignore[list-item]
        coords[rows_axis], coords[normal_axis], coords[cols_axis] = row_g, normal_g, col_g
        c_z, c_y, c_x = mapper.map(coords[0], coords[1], coords[2])
        fine_z = interp_coarse_to_fine(c_z, coarse_normal=geometry.coarse_normal, geometry=geometry)
        fine_y = interp_coarse_to_fine(c_y, coarse_normal=geometry.coarse_normal, geometry=geometry)
        fine_x = interp_coarse_to_fine(c_x, coarse_normal=geometry.coarse_normal, geometry=geometry)
        del c_z, c_y, c_x
        mips, sample_stats = sample_mip_from_native_coords(
            arrays, z=fine_z, y=fine_y, x=fine_x, tile_z=tile_z, tile_x=tile_x
        )
        del fine_z, fine_y, fine_x

        channel_infos = []
        vmaxs = []
        for mip, cmap_name, path in zip(mips, cmaps, zarr_paths):
            nonzero_fraction = float(np.count_nonzero(mip)) / float(mip.size)
            eff_vmax = resolve_display_vmax(mip, percentile=percentile, explicit=vmax)
            vmaxs.append(eff_vmax)
            channel_infos.append(
                {
                    "zarr": path.name,
                    "cmap": cmap_name,
                    "vmax": round(eff_vmax, 1),
                    "nonzero_fraction": round(nonzero_fraction, 4),
                }
            )

        boundary = None
        if atlas_label_volume is not None:
            center_idx = int(np.clip(round(geometry.normal_center), 0, atlas_shape[normal_axis] - 1))
            boundary = label_boundary_lines_mm(
                plane_label_slice(atlas_label_volume, spec, center_idx),
                row_vox_um=atlas_res_um,
                col_vox_um=atlas_res_um,
                upsample=boundary_upsample,
                smoothing=boundary_smooth,
                min_area_mm2=boundary_min_area_mm2,
            )

        pool_factor = 1
        if max_pixels > 0 and mips[0].shape[0] * mips[0].shape[1] > max_pixels * max_pixels:
            pool_factor = int(math.ceil(math.sqrt(mips[0].shape[0] * mips[0].shape[1]) / max_pixels))
        stem = "+".join(p.stem for p in zarr_paths)
        position_tag = (
            f"bregma{bregma:+.2f}mm" if plane == "coronal"
            else f"{plane}_{spec.normal.lower()}{bregma:+.2f}mm"
        )
        out_path = out_dir / (
            f"{sample_dir.name}_{stem}_atlas_{position_tag}_"
            f"thick{thickness_mm:.2f}mm_pitch{pitch_um:g}um_{boundary_style}"
            f"{'_bilateral' if bilateral else ''}.png"
        )
        render_atlas_slab_png(
            mips,
            output_path=out_path,
            bregma_mm=bregma,
            thickness_mm=thickness_mm,
            pitch_um=pitch_um,
            atlas_shape_dv_ap_ml=atlas_shape,
            atlas_res_um=atlas_res_um,
            vmaxs=vmaxs,
            cmaps=cmaps,
            zarr_paths=zarr_paths,
            mapper_info=mapper.label_check,
            boundary_lines=boundary,
            boundary_color=boundary_color,
            boundary_linewidth=boundary_linewidth,
            boundary_style=boundary_style,
            bilateral=bilateral,
            flip_dv=flip_dv,
            flip_ml=flip_ml,
            pool_factor=pool_factor,
            plane=plane,
        )
        normal_key = f"atlas_{spec.normal.lower()}"
        record: dict[str, object] = {"bregma_mm": bregma}
        if plane != "coronal":
            record["plane"] = plane
        record.update(
            {
                f"{normal_key}_center_index": round(geometry.normal_center, 1),
                f"{normal_key}_window": [round(float(geometry.normal.min()), 1), round(float(geometry.normal.max()), 1)],
                "planes": int(geometry.normal.size),
                "grid_rows_cols": [int(mips[0].shape[0]), int(mips[0].shape[1])],
                "valid_sample_fraction": round(sample_stats["valid_fraction"], 4),
                "tiles": int(sample_stats["tiles"]),
                "channels": channel_infos,
                "pool_factor": pool_factor,
                "boundary_overlay": bool(boundary),
                "bilateral": bilateral,
                "output": str(out_path),
            }
        )
        outputs.append(record)
        logger.info("Rendered %s", out_path)

    result: dict[str, object] = {
        "zarr": [str(p) for p in zarr_paths],
        "space": "atlas",
        "shape_zyx": list(native_shape),
        "atlas_shape_dv_ap_ml": list(atlas_shape),
        "atlas_res_um": atlas_res_um,
        "pitch_um": pitch_um,
        "thickness_mm": thickness_mm,
        "cmaps": cmaps,
        "transform_convention": mapper.convention,
        "label_check": mapper.label_check,
        "outputs": outputs,
    }
    if plane != "coronal":
        result["plane"] = plane
    return result


def _atlas_coronal_image(bregma_mm: float, atlas_label_path: str | Path | None) -> np.ndarray | None:
    if not atlas_label_path or not Path(atlas_label_path).exists():
        logger.warning("Atlas label not found (%s); skipping atlas panel.", atlas_label_path)
        return None
    try:
        from pipeline_modules.visualization.atlas_slice import AtlasSliceSpec, extract_atlas_slice

        spec = AtlasSliceSpec(plane="coronal", coordinate_system="bregma-mm", coordinate=bregma_mm)
        return extract_atlas_slice(atlas_label_path, spec).image
    except Exception as exc:  # noqa: BLE001 - panel is optional decoration
        logger.warning("Atlas panel failed: %s", exc)
        return None


def render_atlas_band_mips(
    *,
    zarr_path: str | Path,
    bregma_mm: list[float],
    thickness_mm: float,
    plane: str = "coronal",
    cmaps: list[str] | str | None = None,
    transforms_dir: str | Path | None = None,
    atlas_image_path: str | Path | None = None,
    atlas_label_path: str | Path | None = None,
    label_zarr_path: str | Path | None = None,
    fixed_nii: str | Path | None = None,
    chunk_points: int = 250_000,
    overlay_labels: bool = True,
    boundary_color: str = "white",
    boundary_linewidth: float = 0.35,
    boundary_style: str = "dashed",
    boundary_smooth: float = 2.0,
    percentile: float = 99.5,
    vmax: float | None = None,
    flip_dv: bool = False,
    flip_ml: bool = False,
    output_dir: str | Path | None = None,
    max_pixels: int = 3000,
    dv_block: int = 256,
    height_subsample: int = 8,
    atlas_grid: bool = True,
    atlas_grid_pitch_um: float | None = None,
    split_atlas: bool = False,
    overlay_atlas: bool = False,
    split_min_line_px: int = 100,
    split_nucleus_merge: bool = False,
    boundary_region: list[str] | None = None,
    boundary_region_colors: list[str] | None = None,
    no_boundary: bool = False,
    region_csv: str | Path | None = None,
    channel_windows: list[tuple[float, float]] | None = None,
    gamma: float | list[float] = 1.0,
    auto_symmetry: bool = False,
    ims_level: int = 0,
    ims_channel: int = 0,
    ims_timepoint: int = 0,
    ims_hdf_cache_mb: int = 1024,
) -> dict[str, object]:
    """Atlas-space slab with per-pixel curved windows, native-voxel band MIP.

    Same slab definition as ``--space atlas`` (bregma-anchored in atlas space,
    boundary surfaces warped into native space), but the MIP maxes the native
    voxels inside each pixel's own curved window along the plane normal (AP for
    coronal): the output is exactly the native voxel grid (no resampling) and
    only the slab's boundary surfaces go through the transforms (~0.5M points
    instead of a fine-grid point cloud). The projection direction is the native
    normal axis within the band -- a first-order approximation of the
    atlas-orthogonal camera.

    ``zarr_path`` accepts one signal zarr or several (comma-separated string or
    list) for a false-color multi-channel composite; all channels must be zarrs
    of the same sample (same registration outputs and shape), each drawn with
    its own colormap from ``cmaps``. A path ending in ``.ims`` is read straight
    from that Imaris file's ``ims_level`` (default 0 = full resolution, no L0
    zarr needed), clipped to the registered grid from ``original_shape.json``;
    every ims input reads the same ``ims_channel``.

    ``boundary_region`` (acronyms) draws ONLY those regions' outlines (subtree =
    region + children), traced from the atlas-space label slice at the slab
    center so they stay upright on the atlas grid.
    """
    plane = resolve_plane(plane).name
    spec = PLANES[plane]
    rows_axis, normal_axis, cols_axis = spec.axes
    coronal_only = [name for name, on in (
        ("--split-atlas", split_atlas), ("--overlay-atlas", overlay_atlas), ("--auto-symmetry", auto_symmetry),
    ) if on]
    if coronal_only and plane != "coronal":
        raise ValueError(
            f"{' and '.join(coronal_only)} split or roll about the ML midline and are coronal-only; "
            f"--plane {plane} supports the boundary overlays, --atlas-grid, --channel-windows and flips."
        )
    zarr_paths = (
        [Path(p.strip()) for p in str(zarr_path).split(",") if p.strip()]
        if isinstance(zarr_path, str)
        else [Path(zarr_path)]
    )
    if not zarr_paths:
        raise ValueError("At least one signal zarr is required")
    if split_atlas and len(zarr_paths) > 1:
        raise ValueError("--split-atlas renders one signal zarr per image")
    if overlay_atlas and len(zarr_paths) > 1:
        raise ValueError("--overlay-atlas renders one signal zarr per image")
    sample_dir = zarr_paths[0].parent
    if any(p.parent != sample_dir for p in zarr_paths):
        raise ValueError(
            "Multi-channel rendering needs zarrs of the same sample directory "
            f"(got parents: {sorted({str(p.parent) for p in zarr_paths})})"
        )
    ims_handles = []
    arrays = []
    for p in zarr_paths:
        if p.suffix.lower() == ".ims":
            dataset, info, handle = open_ims_signal(
                p, resolution_level=ims_level, channel=ims_channel,
                timepoint=ims_timepoint, hdf_cache_mb=ims_hdf_cache_mb,
            )
            ims_handles.append(handle)
            arrays.append(ImsLevelView(dataset, registered_grid_shape_zyx(sample_dir, info.shape_zyx)))
        else:
            arrays.append(open_zarr_dataset(p))
    for p, arr in zip(zarr_paths, arrays):
        if arr.ndim != 3:
            raise ValueError(f"Expected a 3D (z, y, x) zarr, got shape {arr.shape} for {p}")
    if len(arrays) > 1 and any(
        tuple(int(v) for v in a.shape) != tuple(int(v) for v in arrays[0].shape) for a in arrays
    ):
        raise ValueError("Multi-channel zarrs must share one shape")
    zarr_path = zarr_paths[0]
    arr = arrays[0]
    native_shape = tuple(int(v) for v in arrays[0].shape)
    cmaps = resolve_channel_cmaps(len(zarr_paths), cmaps)
    voxel, voxel_source = resolve_voxel_xyz_um(
        zarr_path, config_path=sample_dir / "config.json", sample_dir=sample_dir
    )
    vox_ml, _vox_ap, vox_dv = voxel

    transforms_dir = Path(transforms_dir) if transforms_dir else sample_dir / "transforms"
    label_zarr = Path(label_zarr_path) if label_zarr_path else sample_dir / "upsampled_atlas_label.zarr"

    if atlas_image_path is None or atlas_label_path is None:
        from pipeline_modules.utils.data_paths import reference_dir

        ref_dir = reference_dir()
        atlas_image_path = atlas_image_path or ref_dir / "atlas.tiff"
        atlas_label_path = atlas_label_path or ref_dir / "atlas_label.tiff"
    atlas_image_path, atlas_label_path = Path(atlas_image_path), Path(atlas_label_path)

    atlas_shape = _atlas_label_shape_dv_ap_ml(atlas_label_path)
    atlas_res_um = 25.0
    mapper = resolve_atlas_native_mapper(
        sample_dir=sample_dir,
        transforms_dir=transforms_dir,
        atlas_image_path=atlas_image_path,
        atlas_label_path=atlas_label_path,
        label_zarr_path=label_zarr,
        native_shape_zyx=native_shape,
        fixed_nii=fixed_nii,
        chunk_points=chunk_points,
    )
    logger.info("Atlas->native mapper ready (%s)", mapper.label_check)

    atlas_label_volume = None
    if overlay_labels or split_atlas or overlay_atlas or boundary_region:
        import tifffile

        atlas_label_volume = tifffile.imread(str(atlas_label_path))

    out_dir = Path(output_dir) if output_dir else sample_dir / "visualization" / "bregma_mip"
    n_normal_a = atlas_shape[normal_axis]
    outputs: list[dict[str, object]] = []
    for bregma in bregma_mm:
        normal_center = plane_slab_center(spec, bregma, atlas_res_um=atlas_res_um)
        half_vox = thickness_mm * 1000.0 / 2.0 / atlas_res_um
        if normal_center + half_vox < 0 or normal_center - half_vox > n_normal_a - 1:
            raise AnchorError(
                f"Bregma {bregma:+.2f} mm maps to atlas {spec.normal} index {normal_center:.1f}, "
                f"outside 0..{n_normal_a - 1}"
            )
        import time

        t0 = time.perf_counter()
        logger.info(
            "Bregma %+.2f mm: warping boundary surfaces at atlas %s %.1f / %.1f",
            bregma, spec.normal, normal_center - half_vox, normal_center + half_vox,
        )
        n_a = plane_normal_field(
            mapper, spec, atlas_shape_dv_ap_ml=atlas_shape, normal_index=normal_center - half_vox,
            native_shape_zyx=native_shape, subsample=height_subsample,
        )
        n_b = plane_normal_field(
            mapper, spec, atlas_shape_dv_ap_ml=atlas_shape, normal_index=normal_center + half_vox,
            native_shape_zyx=native_shape, subsample=height_subsample,
        )
        logger.info("boundary surfaces ready after %.1fs", time.perf_counter() - t0)
        win_lo = np.fmin(n_a, n_b)
        win_hi = np.fmax(n_a, n_b)
        del n_a, n_b
        mips = band_mip_window_max(
            arrays, win_lo=win_lo, win_hi=win_hi, plane=spec, row_block=dv_block
        )

        boundary = None
        atlas_lines = None
        row_mid = col_mid = None
        if atlas_label_volume is not None or atlas_grid:
            t1 = time.perf_counter()
            center_idx = int(np.clip(round(normal_center), 0, n_normal_a - 1))
            if atlas_label_volume is not None:
                atlas_lines = label_boundary_lines_mm(
                    plane_label_slice(atlas_label_volume, spec, center_idx),
                    row_vox_um=atlas_res_um,
                    col_vox_um=atlas_res_um,
                    smoothing=boundary_smooth,
                )
            surface = plane_surface_grid(
                mapper, spec, atlas_shape_dv_ap_ml=atlas_shape, normal_index=float(center_idx)
            )
            row_mid, col_mid = surface[rows_axis], surface[cols_axis]
            del surface
            logger.info(
                "mid-surface grid + atlas lines (%s) after %.1fs",
                f"{len(atlas_lines)} paths" if atlas_lines else "none",
                time.perf_counter() - t1,
            )

        mip = mips[0]
        finite = np.isfinite(win_lo)
        if not finite.any():
            raise AnchorError(
                f"Bregma {bregma:+.2f} mm: warped slab does not intersect the zarr grid"
            )
        # voxel sizes indexed like the axes: (z, y, x) == (DV, AP, ML)
        vox_zyx = (vox_dv, _vox_ap, vox_ml)
        grid_pitch_um = None
        if atlas_grid:
            grid_pitch_um = float(atlas_grid_pitch_um) if atlas_grid_pitch_um else float(vox_ml)
            t1 = time.perf_counter()
            mips = [
                regrid_band_mip_to_atlas(
                    m, row_mid, col_mid,
                    atlas_shape_dv_ap_ml=atlas_shape, atlas_res_um=atlas_res_um,
                    pitch_um=grid_pitch_um, plane=spec,
                )
                for m in mips
            ]
            # mip was bound to the pre-regrid native-grid array; single-channel
            # rendering below must pick up the regridded array too.
            mip = mips[0]  # the single-channel render must draw the regridded grid too
            logger.info(
                "regridded band MIP onto atlas grid at %.1f um after %.1fs",
                grid_pitch_um, time.perf_counter() - t1,
            )
            boundary = atlas_lines  # already standard atlas-space mm
        else:
            if ims_handles and rows_axis == 0:
                # native frame from an ims level: restore true proportions
                # (one pixel per anisotropic voxel squashes DV by dv/col-voxel)
                mips = [stretch_dv_to_isotropic(m, vox_dv, vox_zyx[cols_axis]) for m in mips]
                mip = mips[0]
            if atlas_lines is not None:
                boundary = atlas_lines_to_native_mm(
                    atlas_lines, row_mid, col_mid,
                    plane=spec, atlas_res_um=atlas_res_um,
                    row_vox_um=vox_zyx[rows_axis], col_vox_um=vox_zyx[cols_axis],
                )
        boundary_groups = None
        group_colors = None
        if boundary_region:
            # Per-region outlines traced straight on the atlas label slice:
            # upright on the atlas grid, replaces the stock all-boundary overlay.
            # The plane is picked INSIDE the slab where the regions actually have
            # voxels -- at bregma-centered slabs the center plane can sit anterior
            # of the hippocampus entirely.
            if atlas_label_volume is None:
                raise ValueError("--boundary-region needs the atlas label volume")
            ids_map = region_subtree_ids(
                boundary_region, region_csv=region_csv or DEFAULT_REGION_CSV
            )
            ids_union = np.array(sorted(set().union(*ids_map.values())), dtype=np.int64)
            lab_lo = int(np.clip(round(normal_center - half_vox), 0, n_normal_a - 1))
            lab_hi = int(np.clip(round(normal_center + half_vox), 0, n_normal_a - 1))
            best_idx, best_n = int(np.clip(round(normal_center), 0, n_normal_a - 1)), -1
            for idx in range(lab_lo, lab_hi + 1):
                n_ = int(np.isin(plane_label_slice(atlas_label_volume, spec, idx), ids_union).sum())
                if n_ > best_n:
                    best_idx, best_n = idx, n_
            lab_plane = plane_label_slice(atlas_label_volume, spec, best_idx)
            logger.info(
                "boundary-region plane: atlas %s %d (%d subtree voxels in slab %d-%d)",
                spec.normal, best_idx, best_n, lab_lo, lab_hi,
            )
            lines_by: dict[str, list[np.ndarray]] = {}
            for r in boundary_region:
                ids_r = np.fromiter(ids_map[r], dtype=np.int64)
                m_ = np.isin(lab_plane, ids_r).astype(np.uint8)
                lines_by[r] = (
                    _region_contour_lines_mm(
                        m_, row_vox_um=atlas_res_um, col_vox_um=atlas_res_um,
                        downsample=2, smoothing=boundary_smooth,
                    )
                    if m_.any()
                    else []
                )
            boundary_groups = [(r, lines_by[r]) for r in boundary_region]
            group_colors = boundary_region_colors or ["white", "yellow", "cyan", "orange"][
                : len(boundary_region)
            ]
            boundary = None  # region outlines replace the stock all-boundary lines
        if channel_windows is not None:
            # 用户固定窗口: (min, max), 低于 min 归零, 高于 max 饱和
            mips = [np.clip(m - wmin, 0.0, None).astype(np.float32)
                    for m, (wmin, wmax) in zip(mips, channel_windows)]
            vmaxs = [wmax - wmin for wmin, wmax in channel_windows]
            gammas = gamma if isinstance(gamma, (list, tuple)) else [gamma] * len(mips)
            if any(g != 1.0 for g in gammas):
                mips = [((m / v) ** (1.0 / g) * v).astype(np.float32)
                        for m, v, g in zip(mips, vmaxs, gammas)]
            vmax_eff = vmaxs[-1]
            mip = _compose_rgb(mips, cmaps, vmaxs)
        elif len(mips) > 1:
            vmaxs = [resolve_display_vmax(m, percentile=percentile, explicit=vmax) for m in mips]
            vmax_eff = vmaxs[-1]
            mip = _compose_rgb(mips, cmaps, vmaxs)
        else:
            vmax_eff = resolve_display_vmax(mip, percentile=percentile, explicit=vmax)
        if auto_symmetry:
            # per-MIP left-right symmetry optimum (small in-plane roll sweep)
            from PIL import Image as _I

            mip_u8 = (np.clip(mip, 0.0, 1.0) * 255).astype(np.uint8)
            small = _I.fromarray(mip_u8).resize(
                (1200, int(mip_u8.shape[0] * 1200 / mip_u8.shape[1])), _I.BILINEAR)
            best_ang, best_iou = 0.0, -1.0
            th = -6.0
            while th <= 6.0 + 1e-9:
                r = small.rotate(th, resample=_I.BILINEAR, fillcolor=(0, 0, 0))
                lum = np.asarray(r).astype(np.float32).mean(2)
                mask = lum > 12
                ys, xs = np.nonzero(mask)
                slab_iou = 0.0
                if len(xs) >= 1000:
                    xc = xs.mean()
                    H, W = mask.shape
                    fl = mask[:, ::-1]
                    for dx in range(-30, 31, 3):
                        ax = int(round(xc + dx))
                        seg = fl[:, max(0, ax - W):]
                        wseg = min(W, seg.shape[1])
                        inter = int((mask[:, :wseg] & seg[:, :wseg]).sum())
                        union = int((mask[:, :wseg] | seg[:, :wseg]).sum())
                        val = inter / union if union else 0.0
                        if val > slab_iou:
                            slab_iou = val
                if slab_iou > best_iou:
                    best_iou, best_ang = slab_iou, th
                th += 0.25
            if abs(best_ang) > 1e-6:
                from scipy import ndimage as _ndi
                mip = _ndi.rotate(mip, best_ang, axes=(1, 0), reshape=False,
                                  order=1, mode="constant", cval=0.0)
            logger.info("auto-symmetry: best roll %+.2f deg (IoU %.4f)", best_ang, best_iou)
        if split_atlas or overlay_atlas:
            # Atlas boundary lines from contour tracing (no skeletonization, so
            # thin sheets like the corpus callosum stay whole), rasterized onto
            # the image grid. overlay_atlas composites them over the FULL raw
            # signal; split_atlas instead paints them on a black left half.
            from PIL import Image as _PilImage
            from PIL import ImageDraw as _PilDraw
            from matplotlib import colors as _mcolors
            from scipy import ndimage as _ndi

            lab_plane = plane_label_slice(atlas_label_volume, spec, center_idx)
            if split_nucleus_merge:
                id2group = _nucleus_group_map()
                lut = np.arange(int(lab_plane.max()) + 1, dtype=np.int64)
                for i in range(len(lut)):
                    lut[i] = id2group.get(int(i), int(i))
                lab_plane = lut[lab_plane]
            merged_lines = nucleus_contour_lines_mm(
                lab_plane, vox_um=atlas_res_um, smoothing=boundary_smooth
            )
            logger.info("atlas contours (%s): %d paths from %d groups",
                        "nucleus-merged" if split_nucleus_merge else "raw parcellation",
                        len(merged_lines), int(np.unique(lab_plane[lab_plane > 0]).size))

            n_rows, n_cols = mip.shape
            pitch_mm = grid_pitch_um / 1000.0
            lines_img = _PilImage.new("L", (n_cols, n_rows), 0)
            draw = _PilDraw.Draw(lines_img)
            for ln in merged_lines:
                pts = [(x / pitch_mm, y / pitch_mm) for x, y in ln]
                draw.line(pts, fill=255, width=2, joint="curve")
            line_mask = np.asarray(lines_img) > 0
            # contours are continuous; only drop degenerate tiny loops
            comps, n_comp = _ndi.label(line_mask, structure=np.ones((3, 3), bool))
            if n_comp:
                sizes = np.bincount(comps.ravel())
                sizes[0] = 0
                line_mask = sizes[comps] >= split_min_line_px
            normed = np.clip(mip.astype(np.float32) / max(vmax_eff, 1e-6), 0.0, 1.0)
            rgb = np.repeat(normed[..., None], 3, axis=2)
            line_rgb = np.asarray(_mcolors.to_rgb(boundary_color), dtype=np.float32)
            if overlay_atlas:
                rgb[line_mask] = line_rgb
            else:
                mid_col = int(round(DEFAULT_BREGMA_DV_AP_ML[2] * atlas_res_um / grid_pitch_um))
                rgb[:, :mid_col] = np.where(line_mask[:, :mid_col, None], line_rgb, 0.0)
            mip = rgb
            boundary = None  # the lines are already composited into the image
        anchor = ApAnchor(
            index=float(np.nanmean(0.5 * (win_lo + win_hi))),
            anterior="low",
            source="atlas-band",
            label_check=mapper.label_check,
        )
        stretched = bool(ims_handles) and not atlas_grid and rows_axis == 0
        if grid_pitch_um:
            meta_voxel = (grid_pitch_um, grid_pitch_um, grid_pitch_um)
            meta_source = "atlas-grid %.1f um" % grid_pitch_um
        elif stretched:
            meta_voxel = (vox_zyx[cols_axis],) * 3
            meta_source = (
                f"{voxel_source}, {AXIS_NAMES_DV_AP_ML[rows_axis]} stretched to isotropic "
                f"{vox_zyx[cols_axis]:g} um"
            )
        else:
            # render_bregma_png reads [0] as the column and [2] as the row pixel size
            meta_voxel = (vox_zyx[cols_axis], vox_zyx[normal_axis], vox_zyx[rows_axis])
            meta_source = voxel_source
        meta = RenderMeta(
            bregma_mm=bregma,
            thickness_mm=thickness_mm,
            tilt_deg=0.0,
            anchor=anchor,
            voxel_xyz_um=meta_voxel,
            voxel_source=meta_source,
            ap_lo=int(np.nanmin(win_lo)),
            ap_hi=int(np.nanmax(win_hi)),
            vmax=vmax_eff,
            zarr_path=zarr_path,
            level=0,
            plane=plane,
        )
        # Full-scale render: canvas = image, one display pixel per native voxel
        # (max_pixels/pooling deliberately ignored in this mode).
        stem = (
            "+".join(p.stem for p in zarr_paths) + "_"
            + (
                "atlasband_atlasgrid_ovl" if overlay_atlas
                else "atlasband_atlasgrid_split" if split_atlas
                else "atlasband_atlasgrid" if atlas_grid
                else "atlasband"
            )
        )
        position_tag = (
            f"bregma{bregma:+.2f}mm" if plane == "coronal"
            else f"{plane}_{spec.normal.lower()}{bregma:+.2f}mm"
        )
        out_path = out_dir / (
            f"{sample_dir.name}_{stem}_{position_tag}_"
            f"thick{thickness_mm:.2f}mm_{boundary_style}.png"
        )
        render_bregma_png(
            mip,
            output_path=out_path,
            meta=meta,
            flip_dv=flip_dv,
            flip_ml=flip_ml,
            cmap=cmaps[0] if cmaps else "gray",
            boundary_lines=boundary,
            boundary_color=boundary_color,
            boundary_linewidth=boundary_linewidth,
            boundary_style=boundary_style,
            full_scale=True,
            boundary_groups=boundary_groups,
            boundary_group_colors=group_colors if boundary_groups else None,
            boundary_group_linewidth=boundary_linewidth,
            boundary_group_style=boundary_style,
        )
        normal_key = spec.normal.lower()
        record: dict[str, object] = {"bregma_mm": bregma}
        if plane != "coronal":
            record["plane"] = plane
        record.update(
            {
                f"atlas_{normal_key}_center_index": round(normal_center, 1),
                f"native_{normal_key}_window": [int(np.nanmin(win_lo)), int(np.nanmax(win_hi))],
                "valid_fraction": round(float(finite.mean()), 4),
                "vmax": round(vmax_eff, 1),
                "full_scale": True,
                "atlas_grid_pitch_um": grid_pitch_um,
                "boundary_overlay": bool(boundary),
                "boundary_regions": list(boundary_region) if boundary_groups else [],
                "output": str(out_path),
            }
        )
        outputs.append(record)
        logger.info("Rendered %s", out_path)

    for handle in ims_handles:
        handle.close()
    result: dict[str, object] = {
        "zarr": str(zarr_path),
        "space": "atlas-band",
        "shape_zyx": list(native_shape),
        "atlas_shape_dv_ap_ml": list(atlas_shape),
        "thickness_mm": thickness_mm,
        "transform_convention": mapper.convention,
        "label_check": mapper.label_check,
        "ims_level": int(ims_level) if ims_handles else None,
        "ims_channel": int(ims_channel) if ims_handles else None,
        "outputs": outputs,
    }
    if plane != "coronal":
        result["plane"] = plane
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_gamma(value: str) -> float | list[float]:
    """Scalar (all channels) or comma list (per channel, in --cmap order)."""
    if "," in value:
        return [float(v) for v in value.split(",")]
    return float(value)


def parse_bregma_list(text: str) -> list[float]:
    values = [float(p) for p in str(text).split(",") if p.strip()]
    if not values:
        raise argparse.ArgumentTypeError("--bregma-mm needs at least one number")
    return values


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Render slab-MIP PNG screenshots of a brain Zarr at bregma-anchored atlas "
            "coordinates. Sample zarr axes are (z=DV, y=AP, x=ML). Default --space atlas "
            "cuts the slab in standard atlas space, maps it back to the native image "
            "through the stored registration transforms, and renders an orthogonal "
            "camera MIP along the slab normal (AP for the default coronal plane)."
        )
    )
    parser.add_argument(
        "--plane", choices=("coronal", "sagittal", "horizontal"), default="coronal",
        help="Imaging plane = slab normal, same axis contract as atlas_slice.py. coronal "
             "(default): normal AP, rows DV, cols ML. sagittal: normal ML, rows DV (dorsal "
             "up), cols AP (anterior on the left). horizontal: normal DV, rows AP (anterior "
             "at the top), cols ML with the coronal columns' left/right direction. "
             "--space atlas-band and atlas only",
    )
    parser.add_argument(
        "--zarr", required=True,
        help="Signal zarr path, e.g. sample/ch1.zarr; comma-separate several channels "
             "of the same sample for a false-color composite (e.g. ch1.zarr,ch2.zarr)",
    )
    parser.add_argument(
        "--cmap", default="",
        help="Colormap per channel, comma-separated (e.g. green,magenta); default gray "
             "for one channel or a color palette when several zarrs are given",
    )
    parser.add_argument(
        "--boundary-color", default="white",
        help="Color of the atlas region boundary overlay (default white)",
    )
    parser.add_argument(
        "--boundary-linewidth", type=float, default=0.8,
        help="Boundary line width in points (default 0.8)",
    )
    parser.add_argument(
        "--boundary-style", choices=("dashed", "solid"), default=None,
        help="Boundary line style (default dashed; solid when --bilateral)",
    )
    parser.add_argument(
        "--boundary-smooth", type=float, default=2.0,
        help="Boundary smoothing gaussian in atlas label voxels "
             "(default 2; 0 disables)",
    )
    parser.add_argument(
        "--boundary-min-area-mm2", type=float, default=0.5,
        help="Regions smaller than this atlas area merge into their parent structure "
             "before boundary extraction, keeping tracts like the corpus callosum whole "
             "(default 0.5; 0 disables)",
    )
    parser.add_argument(
        "--bilateral", action="store_true",
        help="Split at the atlas midline: display-left hemisphere shows only the atlas "
             "boundary divisions (solid white on black), the right half is the raw MIP",
    )
    parser.add_argument(
        "--no-boundary", action="store_true",
        help="Skip all boundary/outline overlays (MIP only)",
    )
    parser.add_argument(
        "--auto-symmetry", action="store_true",
        help="Per-MIP: sweep small rolls and keep the most left-right-symmetric view",
    )
    parser.add_argument(
        "--gamma", type=parse_gamma, default=1.0,
        help="Gamma applied to each windowed channel before composing "
             "(>1 brightens midtones; default 1.0 = off)",
    )
    parser.add_argument(
        "--bregma-mm", required=True, type=parse_bregma_list,
        help="Slab centre in mm relative to bregma along the plane's normal axis "
             "(same convention as atlas_slice.py); comma list allowed. coronal: AP, "
             "anterior positive. sagittal: ML from the atlas midline, 0 = midline, "
             "positive toward the right of the coronal view. horizontal: DV from the "
             "bregma DV level, 0 = bregma level, positive ventral",
    )
    parser.add_argument("--thickness-mm", required=True, type=float,
                        help="Slab thickness along the plane's normal that the MIP covers")
    parser.add_argument(
        "--space", choices=("atlas", "atlas-band", "native"), default="atlas-band",
        help="atlas-band: atlas-defined slab, native-voxel band MIP, optionally regridded "
             "onto the atlas grid (--atlas-grid, default on) for upright standard atlas "
             "output. atlas: per-point pull sampling on a fine atlas grid (pitch-um; "
             "strictly orthogonal camera, heavy at fine pitch). native: slab on the "
             "sample AP axis with a manual anchor (default: atlas-band)",
    )
    parser.add_argument(
        "--pitch-um", type=float, default=5.0,
        help="Atlas-space sampling pitch in microns for --space atlas (default 5)",
    )
    parser.add_argument(
        "--fixed-nii", default=None,
        help="Downsample NIfTI defining the registration fixed grid; default: "
             "<sample>/*_downsample/volume.nii.gz",
    )
    parser.add_argument(
        "--chunk-points", type=int, default=250000,
        help="Points per ANTs point-mapping call for --space atlas",
    )
    parser.add_argument("--bregma-index", type=float, default=None,
                        help="AP index of bregma on the rendered grid (manual anchor)")
    parser.add_argument("--bregma-offset-mm", type=float, default=None,
                        help="Distance from the volume's anterior edge to bregma (manual anchor)")
    parser.add_argument("--anterior", choices=("low", "high"), default="low",
                        help="Which end of AP axis 1 is anterior (default: low)")
    parser.add_argument(
        "--tilt-deg", type=float, default=0.0,
        help="Cutting-angle correction: positive samples more anterior tissue at higher "
             "DV rows; flip sign if boundaries tilt the wrong way",
    )
    parser.add_argument("--tilt-ref-row", type=float, default=None,
                        help="DV row the tilt pivots on (default: volume DV midpoint)")
    parser.add_argument(
        "--voxel-xyz-um", default="",
        help="Native voxel size x,y,z in microns; else multiscales attrs, config, or "
             "repo default 1.8,1.8,2.0",
    )
    parser.add_argument("--config", default=None, help="Pipeline config.json for voxel size")
    parser.add_argument(
        "--level", type=int, default=0,
        help="Zarr pyramid level (0=full res); voxel and indices scale by 2^level",
    )
    parser.add_argument("--dataset", default="0", help="Zarr dataset name of the base level")
    parser.add_argument(
        "--transforms-dir", default=None,
        help="transforms/ dir with fwd_* files; default: <zarr parent>/transforms",
    )
    parser.add_argument("--no-transforms", action="store_true",
                        help="Never use stored transforms; require a manual anchor")
    parser.add_argument("--no-labels", action="store_true",
                        help="Skip the warped atlas-region boundary overlay")
    parser.add_argument("--atlas-panel", action="store_true",
                        help="Add a side-by-side Allen atlas coronal slice at the same bregma")
    parser.add_argument("--atlas-image", default=None, help="Override atlas.tiff path")
    parser.add_argument("--atlas-label", default=None, help="Override atlas_label.tiff path")
    parser.add_argument("--label-zarr", default=None,
                        help="Override upsampled_atlas_label.zarr path")
    parser.add_argument("--percentile", type=float, default=99.5)
    parser.add_argument("--vmax", type=float, default=None)
    parser.add_argument("--flip-dv", action="store_true", help="Flip image vertically for display")
    parser.add_argument("--flip-ml", action="store_true",
                        help="Flip image horizontally for display")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-pixels", type=int, default=0,
                        help="Cap long image side via max-pooling (0 disables; "
                             "default 0 = no pooling, full-resolution output)")
    parser.add_argument("--atlas-grid", action=argparse.BooleanOptionalAction, default=True,
                        help="atlas-band only: regrid the band MIP onto the standard atlas "
                             "coronal grid -- upright atlas-space output with native band "
                             "detail (2D bilinear regrid) and standard atlas boundary lines "
                             "(default on; --no-atlas-grid keeps the native-grid output)")
    parser.add_argument("--atlas-grid-pitch-um", type=float, default=None,
                        help="Atlas-grid sampling pitch for --atlas-grid "
                             "(default: native ML voxel size, e.g. 1.8)")
    parser.add_argument("--ims-level", type=int, default=0,
                        help="IMS pyramid level to read when --zarr points at an .ims file "
                             "(default 0 = full resolution; atlas-band space only)")
    parser.add_argument("--ims-channel", type=int, default=0,
                        help="IMS channel index when --zarr points at an .ims file (default 0)")
    parser.add_argument("--ims-timepoint", type=int, default=0,
                        help="IMS timepoint index when --zarr points at an .ims file (default 0)")
    parser.add_argument("--ims-hdf-cache-mb", type=int, default=1024,
                        help="HDF5 chunk cache in MB for the .ims read (default 1024)")
    parser.add_argument("--split-atlas", action=argparse.BooleanOptionalAction, default=False,
                        help="atlas-band only: half-and-half composite -- left half native "
                             "signal, right half colored atlas annotation, split at the ML "
                             "midline (implies --atlas-grid; default off)")
    parser.add_argument("--split-nucleus-merge", action=argparse.BooleanOptionalAction, default=False,
                        help="--split-atlas only: merge the label slice to the cfos report's "
                             "nucleus-level parcellation before contour tracing "
                             "(default off -- raw parcellation contours; "
                             "--split-nucleus-merge enables the merged view)")
    parser.add_argument("--overlay-atlas", action="store_true",
                        help="atlas-band only: draw the find_contours parcellation boundary "
                             "lines over the FULL raw signal image (no split; default off)")
    parser.add_argument("--dv-block", type=int, default=256,
                        help="Rows per band tile in the rendered plane (DV rows for coronal "
                             "and sagittal); match the zarr chunk depth (default 256)")
    parser.add_argument(
        "--boundary-region", default="",
        help="Comma acronyms (e.g. DG,CA1): draw ONLY these regions' outlines "
             "(subtree = the region + its children), each in its own color; "
             "requires the label zarr. Overrides the all-boundary overlay",
    )
    parser.add_argument(
        "--boundary-region-colors", default="",
        help="Colors per --boundary-region (default white,yellow,cyan,orange)",
    )
    parser.add_argument(
        "--ap-window-from-regions", default="",
        help="native mode only: derive the slab AP window from where these "
             "acronyms' labels appear in the label zarr (no bregma anchor needed)",
    )
    parser.add_argument(
        "--ap-window-margin-mm", type=float, default=0.25,
        help="Margin added on both sides of the --ap-window-from-regions window "
             "(default 0.25 mm)",
    )
    parser.add_argument("--region-csv", default=None,
                        help="Region csv for --boundary-region / --ap-window-from-regions "
                             "acronym and subtree lookup (default: registration/Region_Csv_Rev2_updated.CSV)")
    parser.add_argument("--channel-windows", default="",
                        help="Per-channel fixed display windows as 'min:max' comma-separated, "
                             "aligned with --zarr order (e.g. '150:600,100:1000,200:3000'); "
                             "values below min read as 0, above max saturate. Overrides "
                             "--percentile/--vmax when set")
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    if args.space != "atlas-band" and any(
        Path(p.strip()).suffix.lower() == ".ims" for p in str(args.zarr).split(",") if p.strip()
    ):
        print("Error: .ims inputs are supported with --space atlas-band only "
              "(the band MIP reads contiguous blocks; the point-sampling spaces need a zarr)",
              file=sys.stderr)
        return 1
    boundary_style = args.boundary_style or ("solid" if args.bilateral else "dashed")
    channel_windows = None
    if args.channel_windows:
        try:
            channel_windows = [
                tuple(float(v) for v in part.split(":", 1))
                for part in args.channel_windows.split(",") if part.strip()
            ]
            if not all(len(w) == 2 and w[0] < w[1] for w in channel_windows):
                raise ValueError
        except ValueError:
            print(f"Error: bad --channel-windows {args.channel_windows!r}; "
                  "expected 'min:max' comma-separated, e.g. '150:600,100:1000,200:3000'",
                  file=sys.stderr)
            return 1
    try:
        payload = render_bregma_mips(
            zarr_path=args.zarr,
            bregma_mm=args.bregma_mm,
            thickness_mm=args.thickness_mm,
            space=args.space,
            plane=args.plane,
            pitch_um=args.pitch_um,
            cmaps=args.cmap or None,
            boundary_color=args.boundary_color,
            boundary_linewidth=args.boundary_linewidth,
            boundary_style=boundary_style,
            boundary_smooth=args.boundary_smooth,
            boundary_min_area_mm2=args.boundary_min_area_mm2,
            bilateral=args.bilateral,
            fixed_nii=args.fixed_nii,
            chunk_points=args.chunk_points,
            bregma_index=args.bregma_index,
            bregma_offset_mm=args.bregma_offset_mm,
            anterior=args.anterior,
            tilt_deg=args.tilt_deg,
            tilt_ref_row=args.tilt_ref_row,
            voxel_xyz_um=args.voxel_xyz_um,
            config_path=args.config,
            level=args.level,
            dataset=args.dataset,
            transforms_dir=args.transforms_dir,
            atlas_image_path=args.atlas_image,
            atlas_label_path=args.atlas_label,
            label_zarr_path=args.label_zarr,
            use_transforms=not args.no_transforms,
            overlay_labels=not args.no_labels,
            atlas_panel=args.atlas_panel,
            percentile=args.percentile,
            vmax=args.vmax,
            flip_dv=args.flip_dv,
            flip_ml=args.flip_ml,
            output_dir=args.output_dir,
            max_pixels=args.max_pixels,
            dv_block=args.dv_block,
            atlas_grid=args.atlas_grid,
            atlas_grid_pitch_um=args.atlas_grid_pitch_um,
            split_atlas=args.split_atlas,
            overlay_atlas=args.overlay_atlas,
            split_nucleus_merge=args.split_nucleus_merge,
            no_boundary=args.no_boundary,
            gamma=args.gamma,
            auto_symmetry=args.auto_symmetry,
            boundary_region=[a.strip() for a in args.boundary_region.split(",") if a.strip()] or None,
            boundary_region_colors=[c.strip() for c in args.boundary_region_colors.split(",") if c.strip()] or None,
            ap_window_from_regions=[a.strip() for a in args.ap_window_from_regions.split(",") if a.strip()] or None,
            ap_window_margin_mm=args.ap_window_margin_mm,
            region_csv=args.region_csv,
            channel_windows=channel_windows,
            ims_level=args.ims_level,
            ims_channel=args.ims_channel,
            ims_timepoint=args.ims_timepoint,
            ims_hdf_cache_mb=args.ims_hdf_cache_mb,
        )
    except (AnchorError, ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
