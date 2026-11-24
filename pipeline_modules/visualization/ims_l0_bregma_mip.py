"""Native L0 bregma slab MIP streamed straight from an Imaris (.ims) file.

``bregma_mip --space atlas-band`` takes the slab MIP on the voxels of a signal
zarr, and the finest zarr on disk is usually a pyramid level (L2/L3): an L0
zarr would be terabytes. This module keeps that slab definition and that
per-pixel curved-window MIP, but reads the signal straight from
``ResolutionLevel 0`` of the IMS file one (DV, ML) tile at a time, so the
projection runs on true L0 voxels with no L0 zarr on disk.

Reused from :mod:`pipeline_modules.visualization.bregma_mip` (imported, never
modified): the atlas->native mapper, the warped slab boundary surfaces
(``_atlas_surface_y_field``), the per-pixel window MIP
(``band_mip_per_pixel``), the atlas boundary lines warped to native
millimetres, the display-vmax rule and the PNG renderer. Added here:

* a tile scheduler that reads each IMS block once and projects every
  requested bregma from that same block (neighbouring bregma windows overlap
  heavily along AP);
* parallel tile workers, each with its own HDF5 file handle: HDF5 serializes
  reads through one handle and the L0 data is gzip-compressed, so one handle
  delivers only ~0.2 GB/s;
* a physically proportioned output. The atlas-band renderer draws one display
  pixel per voxel with ``aspect="auto"``; L0 voxels are anisotropic (e.g.
  0.71 x 0.71 x 2.0 um), so a voxel-grid image comes out squashed along DV by
  ``vox_dv / vox_ml``. ``stretch_dv_to_isotropic`` resamples the DV axis only
  (linear, nothing pooled): every ML sample is kept and the picture has true
  millimetre proportions.

Coordinate contract: the IMS pyramid level N voxel ``(i, j, k)`` is the
``2**N`` block at L0 ``(i*2**N, j*2**N, k*2**N)``, so an L0 index is the
registered-grid index times the level stride. ``native_shape_zyx`` (the grid
the registration transforms refer to, e.g. ``original_shape.json``) must be
that registered grid; it may be smaller than the IMS level (the pyramid pads
the last block) but shares index 0.

Output: ``<output-dir>/<style>/<sample>_<ims stem>_L0atlasband_bregma<X>mm_
thick<T>mm[_raw].png`` for ``style`` in ``raw`` (no overlay) and ``boundary``
(atlas region outlines). The native voxel-grid MIP arrays (uint16, rows = DV,
cols = ML, unstretched) stay in ``work-dir`` as ``mip_<X>mm.npy``.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from pipeline_modules.qc.ims_io import open_ims_dataset
from pipeline_modules.visualization import bregma_mip as _B

logger = logging.getLogger(__name__)

ATLAS_RES_UM = 25.0


# ---------------------------------------------------------------------------
# Tiling and projection (pure; unit-tested)
# ---------------------------------------------------------------------------


def plan_tiles(n_rows: int, n_cols: int, dv_block: int, ml_block: int) -> list[tuple[int, int, int, int]]:
    """(r0, r1, c0, c1) tiles covering a rows x cols image, block-aligned."""
    return [
        (r0, min(r0 + int(dv_block), n_rows), c0, min(c0 + int(ml_block), n_cols))
        for r0 in range(0, int(n_rows), int(dv_block))
        for c0 in range(0, int(n_cols), int(ml_block))
    ]


def tile_band(windows, r0: int, r1: int, c0: int, c1: int) -> tuple[int, int] | None:
    """Union AP band ``[lo, hi)`` covering every window inside one tile.

    ``windows`` is a list of ``(y_win_lo, y_win_hi)`` float arrays (rows = DV,
    cols = ML; NaN = no window). Returns None when no window touches the tile.
    """
    blo: int | None = None
    bhi: int | None = None
    for lo, hi in windows:
        sub_lo = lo[r0:r1, c0:c1]
        if not np.isfinite(sub_lo).any():
            continue
        a = int(np.floor(np.nanmin(sub_lo))) - 1
        b = int(np.ceil(np.nanmax(hi[r0:r1, c0:c1]))) + 2
        blo = a if blo is None else min(blo, a)
        bhi = b if bhi is None else max(bhi, b)
    return None if blo is None else (blo, int(bhi))


def project_block(block: np.ndarray, band_start: int, windows, r0: int, r1: int, c0: int, c1: int) -> list[np.ndarray | None]:
    """Per-pixel window MIP of one in-memory AP band, one array per window set.

    ``block`` holds AP planes ``[band_start, band_start + block.shape[1])``;
    the window bounds are shifted into that frame and handed to
    ``bregma_mip.band_mip_per_pixel`` unchanged, so the projection is the
    stock one. A window set that does not touch the tile yields None.

    The stock projection zeroes outside-window voxels *in place* (it is
    normally fed a fresh zarr read per call), so every window set gets its
    own copy of the block: the next bregma must still see the full band.
    """
    outs: list[np.ndarray | None] = []
    for lo, hi in windows:
        sub_lo = lo[r0:r1, c0:c1] - np.float32(band_start)
        sub_hi = hi[r0:r1, c0:c1] - np.float32(band_start)
        if not np.isfinite(sub_lo).any():
            outs.append(None)
            continue
        outs.append(
            _B.band_mip_per_pixel(
                [block.copy()], y_win_lo=sub_lo, y_win_hi=sub_hi,
                dv_block=r1 - r0, ml_block=c1 - c0,
            )[0]
        )
    return outs


def stretch_dv_to_isotropic(
    mip: np.ndarray, vox_dv_um: float, vox_ml_um: float, *, slab_cols: int = 2048
) -> np.ndarray:
    """Resample the DV (row) axis so rows and columns are ``vox_ml_um`` apart.

    Linear interpolation, no pooling: column samples are untouched and the
    physical DV extent is preserved (``n_rows * vox_dv == n_new * vox_ml``).
    Columns are processed in slabs of ``slab_cols`` to bound memory.
    """
    from scipy import ndimage as ndi

    vox_dv_um, vox_ml_um = float(vox_dv_um), float(vox_ml_um)
    if vox_dv_um <= 0 or vox_ml_um <= 0:
        raise ValueError(f"voxel sizes must be positive, got dv={vox_dv_um}, ml={vox_ml_um}")
    n_new = int(round(mip.shape[0] * vox_dv_um / vox_ml_um))
    # output pixel i spans source rows [i*r - 0.5, (i+1)*r - 0.5], r = ml/dv, so
    # its centre is i*r - 0.5 + r/2: the stretched image covers exactly the
    # source extent. The first/last centres sit just outside the pixel-centre
    # range, hence "nearest" there (a 0 fill would dim the edge rows).
    ratio = vox_ml_um / vox_dv_um
    rows = np.arange(n_new, dtype=np.float64) * ratio - 0.5 + 0.5 * ratio
    out = np.empty((n_new, mip.shape[1]), dtype=np.float32)
    for c0 in range(0, mip.shape[1], int(slab_cols)):
        # coordinates are relative to the slab, not to the whole image
        cols = np.arange(min(int(slab_cols), mip.shape[1] - c0), dtype=np.float64)
        coords = np.meshgrid(rows, cols, indexing="ij")
        out[:, c0:c0 + cols.size] = ndi.map_coordinates(
            np.asarray(mip[:, c0:c0 + cols.size], dtype=np.float32), coords,
            order=1, mode="nearest",
        )
    return out


# ---------------------------------------------------------------------------
# Tile workers
# ---------------------------------------------------------------------------

_W: dict = {}


def _init_worker(ims_path, window_files, output_files, channel, timepoint, hdf_cache_mb) -> None:
    # the stock per-tile INFO line would repeat once per bregma per tile
    logging.getLogger(_B.__name__).setLevel(logging.WARNING)
    stack = ExitStack()
    ds, _info = stack.enter_context(
        open_ims_dataset(ims_path, resolution_level=0, channel=channel, timepoint=timepoint, hdf_cache_mb=hdf_cache_mb)
    )
    _W["stack"] = stack
    _W["ds"] = ds
    _W["windows"] = [(np.load(lo, mmap_mode="r"), np.load(hi, mmap_mode="r")) for lo, hi in window_files]
    _W["outputs"] = [np.load(p, mmap_mode="r+") for p in output_files]


def _run_tile(tile: tuple[int, int, int, int]) -> tuple[int, int, int]:
    r0, r1, c0, c1 = tile
    ds = _W["ds"]
    band = tile_band(_W["windows"], r0, r1, c0, c1)
    if band is None:
        return r0, c0, 0
    blo, bhi = max(0, band[0]), min(int(ds.shape[1]), band[1])
    if bhi <= blo:
        return r0, c0, 0
    block = np.asarray(ds[r0:r1, blo:bhi, c0:c1])
    mips = project_block(block, blo, _W["windows"], r0, r1, c0, c1)
    for out, mip in zip(_W["outputs"], mips):
        if mip is not None:
            out[r0:r1, c0:c1] = mip
    return r0, c0, int(bhi - blo)


def run_band_mips(
    ims_path: str | Path,
    window_files: list[tuple[str | Path, str | Path]],
    output_files: list[str | Path],
    *,
    dv_block: int,
    ml_block: int,
    workers: int = 8,
    channel: int = 0,
    timepoint: int = 0,
    hdf_cache_mb: int = 256,
    progress=None,
) -> dict[str, object]:
    """Project every window set from the IMS L0 into the ``output_files`` arrays.

    ``output_files`` are ``.npy`` uint16 arrays (rows = DV, cols = ML) that
    already exist (created with :func:`create_output_arrays`). ``progress`` is
    ``callable(done, total)``.
    """
    ims_path = str(ims_path)
    n_rows, n_cols = np.load(output_files[0], mmap_mode="r").shape
    tiles = plan_tiles(n_rows, n_cols, dv_block, ml_block)
    started = time.perf_counter()
    planes = 0
    if workers <= 1:
        _init_worker(ims_path, window_files, [str(p) for p in output_files], int(channel), int(timepoint), int(hdf_cache_mb))
        try:
            for n_done, tile in enumerate(tiles):
                planes += _run_tile(tile)[2]
                if progress:
                    progress(n_done + 1, len(tiles))
        finally:
            _W["stack"].close()
            _W.clear()
    else:
        with ProcessPoolExecutor(
            max_workers=int(workers), initializer=_init_worker,
            initargs=(ims_path, window_files, [str(p) for p in output_files], int(channel), int(timepoint), int(hdf_cache_mb)),
        ) as pool:
            futures = [pool.submit(_run_tile, tile) for tile in tiles]
            for n_done, future in enumerate(as_completed(futures)):
                planes += future.result()[2]
                if progress:
                    progress(n_done + 1, len(tiles))
    logger.info("L0 band MIP: %d tiles, %.1f GB read in %.0fs", len(tiles), planes * n_cols * 2 / 1e9, time.perf_counter() - started)
    return {"tiles": len(tiles), "ap_plane_rows": planes, "seconds": round(time.perf_counter() - started, 1)}


# ---------------------------------------------------------------------------
# Slab geometry and rendering
# ---------------------------------------------------------------------------


def build_windows(
    mapper: _B.AtlasNativeMapper,
    *,
    atlas_shape_dv_ap_ml: tuple[int, int, int],
    bregma_mm: list[float],
    thickness_mm: float,
    native_shape_zyx: tuple[int, int, int],
    height_subsample: int,
    work_dir: Path,
) -> list[dict[str, object]]:
    """Per-pixel AP windows of every slab, saved as float32 ``.npy`` pairs."""
    work_dir.mkdir(parents=True, exist_ok=True)
    n_ap_a = atlas_shape_dv_ap_ml[1]
    half_vox = thickness_mm * 1000.0 / 2.0 / ATLAS_RES_UM
    specs: list[dict[str, object]] = []
    for bregma in bregma_mm:
        ap_center = _B.DEFAULT_BREGMA_DV_AP_ML[1] - bregma * 1000.0 / ATLAS_RES_UM
        if ap_center + half_vox < 0 or ap_center - half_vox > n_ap_a - 1:
            raise _B.AnchorError(
                f"Bregma {bregma:+.2f} mm maps to atlas AP index {ap_center:.1f}, outside 0..{n_ap_a - 1}"
            )
        t0 = time.perf_counter()
        y_a = _B._atlas_surface_y_field(
            mapper, atlas_shape_dv_ap_ml=atlas_shape_dv_ap_ml, ap_index=ap_center - half_vox,
            native_shape_zyx=native_shape_zyx, subsample=height_subsample,
        )
        y_b = _B._atlas_surface_y_field(
            mapper, atlas_shape_dv_ap_ml=atlas_shape_dv_ap_ml, ap_index=ap_center + half_vox,
            native_shape_zyx=native_shape_zyx, subsample=height_subsample,
        )
        tag = f"{bregma:+.2f}".replace("+", "p").replace("-", "m").replace(".", "_")
        lo_file, hi_file = work_dir / f"ywin_lo_{tag}.npy", work_dir / f"ywin_hi_{tag}.npy"
        np.save(lo_file, np.fmin(y_a, y_b).astype(np.float32))
        np.save(hi_file, np.fmax(y_a, y_b).astype(np.float32))
        specs.append({
            "bregma_mm": float(bregma), "ap_center": float(ap_center),
            "window_lo": str(lo_file), "window_hi": str(hi_file),
            "seconds": round(time.perf_counter() - t0, 1),
        })
        logger.info("Bregma %+.2f mm: boundary surfaces ready after %.1fs", bregma, time.perf_counter() - t0)
        del y_a, y_b
    return specs


def render_outputs(
    mips: list[np.ndarray],
    specs: list[dict[str, object]],
    *,
    mapper: _B.AtlasNativeMapper,
    atlas_label_volume: np.ndarray | None,
    atlas_shape_dv_ap_ml: tuple[int, int, int],
    thickness_mm: float,
    voxel_xyz_um: tuple[float, float, float],
    ims_path: Path,
    sample_name: str,
    output_dir: Path,
    styles: list[str],
    percentile: float,
    vmax: float | None,
    stretch_dv: bool,
    boundary_color: str,
    boundary_linewidth: float,
    boundary_style: str,
    boundary_smooth: float,
    dpi: int,
) -> list[dict[str, object]]:
    """Render every slab in every style with the stock ``render_bregma_png``."""
    vox_ml, _vox_ap, vox_dv = (float(v) for v in voxel_xyz_um)
    pix = vox_ml if stretch_dv else None
    outputs: list[dict[str, object]] = []
    n_ap_a = atlas_shape_dv_ap_ml[1]
    for mip, spec in zip(mips, specs):
        bregma = float(spec["bregma_mm"])
        lo = np.load(spec["window_lo"], mmap_mode="r")
        hi = np.load(spec["window_hi"], mmap_mode="r")
        finite = np.isfinite(lo)
        if not finite.any():
            raise _B.AnchorError(f"Bregma {bregma:+.2f} mm: warped slab does not intersect the image grid")
        vmax_eff = _B.resolve_display_vmax(mip, percentile=percentile, explicit=vmax)

        boundary = None
        if atlas_label_volume is not None:
            center_ap = int(np.clip(round(float(spec["ap_center"])), 0, n_ap_a - 1))
            atlas_lines = _B.label_boundary_lines_mm(
                np.asarray(atlas_label_volume[:, center_ap, :]),
                row_vox_um=ATLAS_RES_UM, col_vox_um=ATLAS_RES_UM, smoothing=boundary_smooth,
            )
            z_mid, _y_mid, x_mid = _B._atlas_surface_grid(
                mapper, atlas_shape_dv_ap_ml=atlas_shape_dv_ap_ml, ap_index=float(center_ap)
            )
            boundary = _B._atlas_lines_to_native_mm(
                atlas_lines, z_mid, x_mid,
                atlas_res_um=ATLAS_RES_UM, vox_ml_um=vox_ml, vox_dv_um=vox_dv,
            )

        image = stretch_dv_to_isotropic(mip, vox_dv, vox_ml) if stretch_dv else mip
        meta = _B.RenderMeta(
            bregma_mm=bregma,
            thickness_mm=thickness_mm,
            tilt_deg=0.0,
            anchor=_B.ApAnchor(
                index=float(np.nanmean(0.5 * (lo + hi))), anterior="low",
                source="ims-L0 atlas-band", label_check=mapper.label_check,
            ),
            voxel_xyz_um=(pix, pix, pix) if pix is not None else (vox_ml, _vox_ap, vox_dv),
            voxel_source=(
                f"ims L0 ({vox_ml:g}, {_vox_ap:g}, {vox_dv:g}) um, DV stretched to isotropic"
                if stretch_dv else f"ims L0 ({vox_ml:g}, {_vox_ap:g}, {vox_dv:g}) um"
            ),
            ap_lo=int(np.nanmin(lo)), ap_hi=int(np.nanmax(hi)),
            vmax=vmax_eff,
            zarr_path=Path(ims_path),
            level=0,
        )
        for style in styles:
            lines = boundary if style == "boundary" else None
            out_path = output_dir / style / (
                f"{sample_name}_{Path(ims_path).stem}_L0atlasband_bregma{bregma:+.2f}mm_"
                f"thick{thickness_mm:.2f}mm_{boundary_style}{'' if lines else '_raw'}.png"
            )
            _B.render_bregma_png(
                image, output_path=out_path, meta=meta, boundary_lines=lines,
                boundary_color=boundary_color, boundary_linewidth=boundary_linewidth,
                boundary_style=boundary_style, dpi=dpi, full_scale=True,
            )
            outputs.append({
                "bregma_mm": bregma, "style": style, "vmax": round(float(vmax_eff), 1),
                "image_shape_zyx": list(image.shape), "output": str(out_path),
            })
            logger.info("Rendered %s", out_path)
    return outputs


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def resolve_l0_voxel_xyz_um(sample_dir: Path, explicit: str | None) -> tuple[float, float, float]:
    """L0 voxel size (x, y, z) in microns: explicit argument, else the sample config."""
    if explicit:
        return tuple(float(v) for v in explicit.split(","))  # type: ignore[return-value]
    config_path = sample_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"No voxel size: pass --voxel-xyz-um or provide {config_path}")
    res = json.loads(config_path.read_text(encoding="utf-8"))["input"]["resolution_xyz"]
    return tuple(float(v) for v in res)  # type: ignore[return-value]


def registered_shape_zyx(sample_dir: Path, ims_shape_zyx: tuple[int, int, int]) -> tuple[int, int, int]:
    """Grid the registration transforms refer to: ``original_shape.json`` if it fits the IMS level."""
    path = sample_dir / "original_shape.json"
    if path.exists():
        shape = tuple(int(v) for v in json.loads(path.read_text(encoding="utf-8"))["original_shape"])
        if len(shape) == 3 and all(0 < s <= n for s, n in zip(shape, ims_shape_zyx)):
            return shape
    return tuple(int(v) for v in ims_shape_zyx)


def parse_bregma_list(text: str) -> list[float]:
    values = [float(v) for v in text.split(",") if v.strip()]
    if not values:
        raise ValueError("No bregma value given")
    return values


def run(
    *,
    ims_path: str | Path,
    sample_dir: str | Path,
    bregma_mm: list[float],
    thickness_mm: float,
    output_dir: str | Path,
    work_dir: str | Path,
    styles: list[str],
    transforms_dir: str | Path | None = None,
    atlas_image_path: str | Path | None = None,
    atlas_label_path: str | Path | None = None,
    label_zarr_path: str | Path | None = None,
    fixed_nii: str | Path | None = None,
    voxel_xyz_um: tuple[float, float, float] | None = None,
    channel: int = 0,
    timepoint: int = 0,
    workers: int = 8,
    dv_block: int = 256,
    ml_block: int = 1536,
    height_subsample: int = 8,
    percentile: float = 99.5,
    vmax: float | None = None,
    stretch_dv: bool = True,
    boundary_color: str = "white",
    boundary_linewidth: float = 0.35,
    boundary_style: str = "dashed",
    boundary_smooth: float = 2.0,
    hdf_cache_mb: int = 256,
    dpi: int = 200,
    progress=None,
) -> dict[str, object]:
    """End to end: mapper -> windows -> streamed L0 MIPs -> rendered PNGs."""
    from pipeline_modules.utils.data_paths import reference_dir

    ims_path, sample_dir = Path(ims_path), Path(sample_dir)
    output_dir, work_dir = Path(output_dir), Path(work_dir)
    unknown = [s for s in styles if s not in ("raw", "boundary")]
    if unknown:
        raise ValueError(f"styles must be 'raw' and/or 'boundary', got {unknown}")

    voxel = tuple(float(v) for v in (voxel_xyz_um or resolve_l0_voxel_xyz_um(sample_dir, None)))
    with open_ims_dataset(ims_path, resolution_level=0, channel=channel, timepoint=timepoint) as (_ds, info):
        ims_shape = tuple(int(v) for v in info.shape_zyx)
    native_shape = registered_shape_zyx(sample_dir, ims_shape)

    if atlas_image_path is None or atlas_label_path is None:
        ref_dir = reference_dir()
        atlas_image_path = atlas_image_path or ref_dir / "atlas.tiff"
        atlas_label_path = atlas_label_path or ref_dir / "atlas_label.tiff"
    atlas_image_path, atlas_label_path = Path(atlas_image_path), Path(atlas_label_path)
    transforms_dir = Path(transforms_dir) if transforms_dir else sample_dir / "transforms"
    label_zarr = Path(label_zarr_path) if label_zarr_path else sample_dir / "upsampled_atlas_label.zarr"

    atlas_shape = _B._atlas_label_shape_dv_ap_ml(atlas_label_path)
    mapper = _B.resolve_atlas_native_mapper(
        sample_dir=sample_dir, transforms_dir=transforms_dir,
        atlas_image_path=atlas_image_path, atlas_label_path=atlas_label_path,
        label_zarr_path=label_zarr, native_shape_zyx=native_shape, fixed_nii=fixed_nii,
    )
    logger.info("Atlas->native mapper ready (%s)", mapper.label_check)

    specs = build_windows(
        mapper, atlas_shape_dv_ap_ml=atlas_shape, bregma_mm=bregma_mm, thickness_mm=thickness_mm,
        native_shape_zyx=native_shape, height_subsample=height_subsample, work_dir=work_dir,
    )
    window_files, mip_files = [], []
    for spec in specs:
        tag = Path(spec["window_lo"]).stem.replace("ywin_lo_", "")
        mip_file = work_dir / f"mip_{tag}.npy"
        new = np.lib.format.open_memmap(mip_file, mode="w+", dtype="uint16", shape=native_shape[:1] + native_shape[2:])
        new[:] = 0
        new.flush()
        del new
        window_files.append((spec["window_lo"], spec["window_hi"]))
        mip_files.append(mip_file)
        spec["mip"] = str(mip_file)
    stats = run_band_mips(
        ims_path, window_files, mip_files, dv_block=dv_block, ml_block=ml_block, workers=workers,
        channel=channel, timepoint=timepoint, hdf_cache_mb=hdf_cache_mb, progress=progress,
    )

    atlas_label_volume = None
    if "boundary" in styles:
        import tifffile

        atlas_label_volume = tifffile.imread(str(atlas_label_path))
    outputs = render_outputs(
        [np.load(p, mmap_mode="r") for p in mip_files], specs,
        mapper=mapper, atlas_label_volume=atlas_label_volume, atlas_shape_dv_ap_ml=atlas_shape,
        thickness_mm=thickness_mm, voxel_xyz_um=voxel, ims_path=ims_path,
        sample_name=sample_dir.name, output_dir=output_dir, styles=styles,
        percentile=percentile, vmax=vmax, stretch_dv=stretch_dv,
        boundary_color=boundary_color, boundary_linewidth=boundary_linewidth,
        boundary_style=boundary_style, boundary_smooth=boundary_smooth, dpi=dpi,
    )
    return {
        "ims": str(ims_path), "ims_level0_shape_zyx": list(ims_shape),
        "registered_shape_zyx": list(native_shape), "voxel_xyz_um": list(voxel),
        "label_check": mapper.label_check, "transform_convention": mapper.convention,
        "thickness_mm": thickness_mm, "percentile": percentile, "stretch_dv": stretch_dv,
        "windows": [{k: v for k, v in s.items() if k != "mip"} for s in specs],
        "band_mip": stats, "work_dir": str(work_dir), "outputs": outputs,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Native L0 bregma slab MIP streamed from an Imaris .ims (atlas-band geometry, "
                    "no L0 zarr needed)"
    )
    parser.add_argument("--ims", required=True, help="Imaris .ims file to read ResolutionLevel 0 from")
    parser.add_argument("--sample-dir", required=True, help="Sample directory (transforms/, label zarr, config)")
    parser.add_argument("--bregma-mm", required=True,
                        help="AP mm relative to bregma (anterior positive); comma list allowed")
    parser.add_argument("--thickness-mm", required=True, type=float, help="Slab thickness along AP")
    parser.add_argument("--output-dir", default=None,
                        help="Default <sample>/visualization/bregma_mip_L0/<style>/")
    parser.add_argument("--work-dir", default=None,
                        help="Window and native-MIP arrays; default <sample>/Temp/ims_l0_bregma_mip")
    parser.add_argument("--styles", default="raw,boundary", help="Comma list from raw,boundary")
    parser.add_argument("--transforms-dir", default=None, help="Default <sample>/transforms")
    parser.add_argument("--atlas-image", default=None, help="Override atlas.tiff path")
    parser.add_argument("--atlas-label", default=None, help="Override atlas label tiff path")
    parser.add_argument("--label-zarr", default=None, help="Override upsampled_atlas_label.zarr path")
    parser.add_argument("--fixed-nii", default=None, help="Downsample NIfTI defining the registration fixed grid")
    parser.add_argument("--voxel-xyz-um", default=None, help='L0 voxel size "x,y,z" in microns; default config.json')
    parser.add_argument("--channel", type=int, default=0, help="IMS channel index")
    parser.add_argument("--timepoint", type=int, default=0, help="IMS timepoint index")
    parser.add_argument("--workers", type=int, default=8, help="Parallel tile readers (one HDF5 handle each)")
    parser.add_argument("--dv-block", type=int, default=256, help="Tile rows; multiple of the IMS z chunk")
    parser.add_argument("--ml-block", type=int, default=1536, help="Tile columns; multiple of the IMS x chunk")
    parser.add_argument("--height-subsample", type=int, default=8,
                        help="Native spacing (L0 voxels) of the decimated surface grid")
    parser.add_argument("--percentile", type=float, default=99.5, help="Display vmax percentile of each MIP")
    parser.add_argument("--vmax", type=float, default=None, help="Fixed display vmax (skips the percentile)")
    parser.add_argument("--no-stretch-dv", action="store_true",
                        help="Keep one pixel per voxel (anisotropic voxels drawn square: squashed along DV)")
    parser.add_argument("--boundary-color", default="white")
    parser.add_argument("--boundary-linewidth", type=float, default=0.35)
    parser.add_argument("--boundary-style", default="dashed")
    parser.add_argument("--boundary-smooth", type=float, default=2.0)
    parser.add_argument("--hdf-cache-mb", type=int, default=256, help="HDF5 chunk cache per worker")
    parser.add_argument("--dpi", type=int, default=200)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    sample_dir = Path(args.sample_dir)
    output_dir = Path(args.output_dir) if args.output_dir else sample_dir / "visualization" / "bregma_mip_L0"
    work_dir = Path(args.work_dir) if args.work_dir else sample_dir / "Temp" / "ims_l0_bregma_mip"

    def progress(done: int, total: int) -> None:
        if done == total or done % max(1, total // 20) == 0:  # ~20 PROGRESS lines per run
            print(f"PROGRESS {done}/{total} L0 band MIP", flush=True)

    try:
        result = run(
            ims_path=args.ims, sample_dir=sample_dir, bregma_mm=parse_bregma_list(args.bregma_mm),
            thickness_mm=args.thickness_mm, output_dir=output_dir, work_dir=work_dir,
            styles=[s.strip() for s in args.styles.split(",") if s.strip()],
            transforms_dir=args.transforms_dir, atlas_image_path=args.atlas_image,
            atlas_label_path=args.atlas_label, label_zarr_path=args.label_zarr, fixed_nii=args.fixed_nii,
            voxel_xyz_um=resolve_l0_voxel_xyz_um(sample_dir, args.voxel_xyz_um) if args.voxel_xyz_um else None,
            channel=args.channel, timepoint=args.timepoint, workers=args.workers,
            dv_block=args.dv_block, ml_block=args.ml_block, height_subsample=args.height_subsample,
            percentile=args.percentile, vmax=args.vmax, stretch_dv=not args.no_stretch_dv,
            boundary_color=args.boundary_color, boundary_linewidth=args.boundary_linewidth,
            boundary_style=args.boundary_style, boundary_smooth=args.boundary_smooth,
            hdf_cache_mb=args.hdf_cache_mb, dpi=args.dpi, progress=progress,
        )
    except Exception as exc:  # noqa: BLE001 - the progress file must learn about the failure
        try:
            from pipeline_modules.harness.progress import report_failed

            report_failed(str(exc), sample_dir=sample_dir)
        except Exception:  # noqa: BLE001
            pass
        logger.exception("ims L0 bregma MIP failed")
        print(json.dumps({"error": {"code": "IMS_L0_MIP_FAILED", "message": str(exc)}}, ensure_ascii=False), flush=True)
        return 1
    (output_dir / "ims_l0_bregma_mip.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("OUTPUT " + json.dumps(result["outputs"], ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
