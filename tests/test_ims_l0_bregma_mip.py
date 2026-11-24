"""Tests for pipeline_modules.visualization.ims_l0_bregma_mip."""

from __future__ import annotations

import numpy as np
import pytest


def _brute_force_window_max(vol, lo, hi):
    """Reference: per pixel, max over integer AP planes y with lo <= y <= hi (NaN window -> 0)."""
    n_rows, _n_y, n_cols = vol.shape
    out = np.zeros((n_rows, n_cols), dtype=vol.dtype)
    for r in range(n_rows):
        for c in range(n_cols):
            if np.isnan(lo[r, c]) or np.isnan(hi[r, c]):
                continue
            planes = [y for y in range(vol.shape[1]) if lo[r, c] <= y <= hi[r, c]]
            if planes:
                out[r, c] = vol[r, planes, c].max()
    return out


def _windows(shape, rng):
    lo = rng.uniform(2.2, 6.4, shape).astype(np.float32)
    hi = lo + rng.uniform(1.0, 4.0, shape).astype(np.float32)
    lo[0, shape[1] - 1] = np.nan
    hi[0, shape[1] - 1] = np.nan
    return lo, hi


def test_plan_tiles_covers_grid_block_aligned():
    from pipeline_modules.visualization.ims_l0_bregma_mip import plan_tiles

    tiles = plan_tiles(10, 7, 4, 3)
    assert tiles[0] == (0, 4, 0, 3)
    assert (8, 10, 6, 7) in tiles
    rows = sorted({(r0, r1) for r0, r1, _c0, _c1 in tiles})
    assert rows == [(0, 4), (4, 8), (8, 10)]
    assert tiles[-1][1] == 10 and tiles[-1][3] == 7


def test_tile_band_unions_windows_and_skips_empty():
    from pipeline_modules.visualization.ims_l0_bregma_mip import tile_band

    lo_a = np.full((4, 6), np.nan, dtype=np.float32)
    hi_a = np.full((4, 6), np.nan, dtype=np.float32)
    lo_b = lo_a.copy()
    hi_b = hi_a.copy()
    lo_a[1:3, 2:5] = 10.2
    hi_a[1:3, 2:5] = 12.9
    lo_b[0:2, 0:2] = 30.4
    hi_b[0:2, 0:2] = 33.1

    assert tile_band([(lo_a, hi_a), (lo_b, hi_b)], 0, 4, 0, 6) == (9, 36)
    assert tile_band([(lo_a, hi_a), (lo_b, hi_b)], 0, 4, 0, 2) == (29, 36)
    assert tile_band([(lo_a, hi_a)], 0, 1, 0, 6) is None


def test_project_block_matches_direct_window_max():
    from pipeline_modules.visualization.ims_l0_bregma_mip import project_block, tile_band

    rng = np.random.default_rng(0)
    vol = rng.integers(0, 3000, (6, 14, 5), dtype=np.uint16)
    lo_a, hi_a = _windows((6, 5), rng)
    lo_b, hi_b = _windows((6, 5), rng)
    windows = [(lo_a, hi_a), (lo_b, hi_b)]

    for tile in ((0, 3, 0, 3), (3, 6, 2, 5), (0, 6, 0, 5)):
        r0, r1, c0, c1 = tile
        band = tile_band(windows, r0, r1, c0, c1)
        blo, bhi = band
        block = vol[r0:r1, blo:bhi, c0:c1]
        outs = project_block(block, blo, windows, r0, r1, c0, c1)
        for (lo, hi), out in zip(windows, outs):
            expected = _brute_force_window_max(vol[r0:r1, :, c0:c1], lo[r0:r1, c0:c1], hi[r0:r1, c0:c1])
            np.testing.assert_array_equal(out, expected)


def test_stretch_dv_keeps_columns_and_physical_extent():
    from pipeline_modules.visualization.ims_l0_bregma_mip import stretch_dv_to_isotropic

    mip = np.arange(5, dtype=np.float32)[:, None] * np.ones((1, 3), dtype=np.float32)  # rows 0..4
    out = stretch_dv_to_isotropic(mip, vox_dv_um=2.0, vox_ml_um=1.0)

    assert out.shape == (10, 3)  # 5 * 2.0 / 1.0
    np.testing.assert_allclose(out[:, 0], out[:, 2])  # columns untouched relative to each other
    assert np.all(np.diff(out[:, 0]) >= 0)
    # output row i spans source rows [i/2 - 0.5, (i+1)/2 - 0.5]: centres at -0.25, 0.25, 0.75, ...
    np.testing.assert_allclose(out[:5, 0], [0.0, 0.25, 0.75, 1.25, 1.75], atol=1e-6)
    np.testing.assert_allclose(out[-2:, 0], [3.75, 4.0], atol=1e-6)  # last centre 4.25 -> edge row
    assert out.shape[0] * 1.0 == pytest.approx(5 * 2.0)
    with pytest.raises(ValueError):
        stretch_dv_to_isotropic(mip, vox_dv_um=0.0, vox_ml_um=1.0)


def test_stretch_dv_across_column_slabs_keeps_every_column():
    """Regression: the slab coordinates were absolute image columns, so every
    column of a slab read the slab's last column (clamped by 'nearest')."""
    from pipeline_modules.visualization.ims_l0_bregma_mip import stretch_dv_to_isotropic

    rng = np.random.default_rng(3)
    mip = rng.integers(0, 4000, (7, 53), dtype=np.uint16)  # 53 columns = 3 slabs of 25 + 2
    out = stretch_dv_to_isotropic(mip, vox_dv_um=2.0, vox_ml_um=1.0, slab_cols=25)

    assert out.shape == (14, 53)
    ratio = 1.0 / 2.0
    for i in range(14):
        x = i * ratio - 0.5 + 0.5 * ratio
        r0 = int(np.clip(np.floor(x), 0, 6))
        r1 = min(r0 + 1, 6)
        w = float(np.clip(x - np.floor(x), 0.0, 1.0)) if 0 <= x <= 6 else 0.0
        expected = (1 - w) * mip[r0].astype(np.float32) + w * mip[r1].astype(np.float32)
        np.testing.assert_allclose(out[i], expected, atol=1e-3)
    # a column-identifiable pattern must stay identifiable after the stretch
    ramp = np.tile(np.arange(53, dtype=np.float32) * 100, (7, 1))
    np.testing.assert_allclose(stretch_dv_to_isotropic(ramp, 2.0, 1.0, slab_cols=25)[3, ::7],
                               ramp[0, ::7], atol=1e-3)


def test_run_band_mips_streams_from_ims_layout(tmp_path):
    h5py = pytest.importorskip("h5py")
    from pipeline_modules.visualization.ims_l0_bregma_mip import plan_tiles, run_band_mips

    rng = np.random.default_rng(1)
    vol = rng.integers(0, 3000, (9, 20, 11), dtype=np.uint16)
    ims = tmp_path / "sample.ims"
    with h5py.File(ims, "w") as handle:
        group = handle.create_group("DataSet/ResolutionLevel 0/TimePoint 0/Channel 0")
        group.create_dataset("Data", data=vol, chunks=(4, 5, 5), compression="gzip")

    windows = [_windows((9, 11), rng), _windows((9, 11), rng)]
    window_files, output_files = [], []
    for i, (lo, hi) in enumerate(windows):
        lo_file, hi_file = tmp_path / f"lo_{i}.npy", tmp_path / f"hi_{i}.npy"
        np.save(lo_file, lo)
        np.save(hi_file, hi)
        window_files.append((str(lo_file), str(hi_file)))
        out_file = tmp_path / f"mip_{i}.npy"
        new = np.lib.format.open_memmap(out_file, mode="w+", dtype="uint16", shape=(9, 11))
        new[:] = 0
        del new
        output_files.append(out_file)

    seen: list[tuple[int, int]] = []
    stats = run_band_mips(
        ims, window_files, output_files, dv_block=4, ml_block=4, workers=2, hdf_cache_mb=64,
        progress=lambda done, total: seen.append((done, total)),
    )

    assert stats["tiles"] == len(plan_tiles(9, 11, 4, 4)) == 9
    assert seen[-1] == (9, 9)
    for (lo, hi), out_file in zip(windows, output_files):
        np.testing.assert_array_equal(np.load(out_file), _brute_force_window_max(vol, lo, hi))
    # a second pass with one worker gives the same arrays
    ref_files = [tmp_path / f"ref_{i}.npy" for i in range(2)]
    for ref in ref_files:
        new = np.lib.format.open_memmap(ref, mode="w+", dtype="uint16", shape=(9, 11))
        new[:] = 0
        del new
    run_band_mips(ims, window_files, ref_files, dv_block=4, ml_block=4, workers=1, hdf_cache_mb=64)
    for out_file, ref in zip(output_files, ref_files):
        np.testing.assert_array_equal(np.load(out_file), np.load(ref))
