"""Tests for the .ims signal path in bregma_mip (atlas-band space)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from pipeline_modules.visualization.bregma_mip import (
    ImsLevelView,
    band_mip_per_pixel,
    registered_grid_shape_zyx,
    stretch_dv_to_isotropic,
)


def _brute_force_window_max(vol, lo, hi):
    """Reference: per pixel, max over integer AP planes y with lo <= y <= hi."""
    out = np.zeros(vol.shape[::2], dtype=vol.dtype)
    for r in range(vol.shape[0]):
        for c in range(vol.shape[2]):
            if np.isnan(lo[r, c]) or np.isnan(hi[r, c]):
                continue
            planes = [y for y in range(vol.shape[1]) if lo[r, c] <= y <= hi[r, c]]
            if planes:
                out[r, c] = vol[r, planes, c].max()
    return out


def _write_ims(path, vol, chunks=(4, 5, 5)):
    h5py = pytest.importorskip("h5py")
    with h5py.File(path, "w") as handle:
        group = handle.create_group("DataSet/ResolutionLevel 0/TimePoint 0/Channel 0")
        group.create_dataset("Data", data=vol, chunks=chunks, compression="gzip")


def test_ims_level_view_clips_shape_and_forwards_slices(tmp_path):
    h5py = pytest.importorskip("h5py")
    from pipeline_modules.visualization.bregma_mip import open_ims_signal

    rng = np.random.default_rng(0)
    vol = rng.integers(0, 3000, (17, 21, 13), dtype=np.uint16)  # padded level
    ims = tmp_path / "sample.ims"
    _write_ims(ims, vol)

    dataset, info, handle = open_ims_signal(ims)
    try:
        assert info.shape_zyx == (17, 21, 13)
        view = ImsLevelView(dataset, (15, 20, 11))  # registered grid, same origin
        assert view.shape == (15, 20, 11)
        assert view.dtype == np.dtype("uint16")
        np.testing.assert_array_equal(view[2:5, 1:9, 0:7], vol[2:5, 1:9, 0:7])
    finally:
        handle.close()


def test_band_mip_over_ims_view_matches_direct(tmp_path):
    h5py = pytest.importorskip("h5py")
    from pipeline_modules.visualization.bregma_mip import open_ims_signal

    rng = np.random.default_rng(1)
    vol = rng.integers(0, 3000, (9, 20, 11), dtype=np.uint16)
    ims = tmp_path / "sample.ims"
    _write_ims(ims, vol)
    lo = rng.uniform(2.2, 6.4, (9, 11)).astype(np.float32)
    hi = lo + rng.uniform(1.0, 4.0, (9, 11)).astype(np.float32)
    lo[0, -1] = np.nan
    hi[0, -1] = np.nan

    dataset, info, handle = open_ims_signal(ims, hdf_cache_mb=64)
    try:
        via_ims = band_mip_per_pixel(
            [ImsLevelView(dataset, info.shape_zyx)], y_win_lo=lo, y_win_hi=hi, dv_block=4, ml_block=4
        )[0]
    finally:
        handle.close()
    direct = band_mip_per_pixel([vol], y_win_lo=lo, y_win_hi=hi, dv_block=4, ml_block=4)[0]

    np.testing.assert_array_equal(via_ims, direct)
    np.testing.assert_array_equal(via_ims, _brute_force_window_max(vol, lo, hi))


def test_registered_grid_shape_prefers_original_shape_json(tmp_path):
    (tmp_path / "original_shape.json").write_text(
        json.dumps({"original_shape": [15, 20, 11]}), encoding="utf-8"
    )
    assert registered_grid_shape_zyx(tmp_path, (17, 21, 13)) == (15, 20, 11)  # fits
    assert registered_grid_shape_zyx(tmp_path, (14, 21, 13)) == (14, 21, 13)  # does not fit
    (tmp_path / "original_shape.json").write_text("{ not json", encoding="utf-8")
    assert registered_grid_shape_zyx(tmp_path, (17, 21, 13)) == (17, 21, 13)  # unreadable -> level
    bare = tmp_path / "no_json"
    bare.mkdir()
    assert registered_grid_shape_zyx(bare, (17, 21, 13)) == (17, 21, 13)  # missing -> level


def test_stretch_dv_keeps_columns_and_physical_extent():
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
    """Regression: slab coordinates must be slab-relative; absolute columns made
    every column of a slab read the slab's last column (clamped by 'nearest')."""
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
    ramp = np.tile(np.arange(53, dtype=np.float32) * 100, (7, 1))
    np.testing.assert_allclose(stretch_dv_to_isotropic(ramp, 2.0, 1.0, slab_cols=25)[3, ::7],
                               ramp[0, ::7], atol=1e-3)
