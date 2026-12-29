"""render_atlas_band_mips: a single-channel render must draw the regridded atlas grid.

Regression: ``--atlas-grid`` resamples the band MIPs onto the atlas grid in ``mips``, but the
single-channel path used to keep the pre-regrid native-grid ``mip``. The image was then the
native frame while its metadata and region outlines were in atlas coordinates (~1 mm off on
SQ_25_2610_0413 SHAM_1).
"""
from __future__ import annotations

import numpy as np

import pipeline_modules.visualization.bregma_mip as mod

NATIVE_ZYX = (40, 30, 50)
ATLAS_DV_AP_ML = (20, 528, 18)
BAND_SHAPE = (NATIVE_ZYX[0], NATIVE_ZYX[2])  # native (z, x) band MIP
REGRID_SHAPE = (27, 24)  # deliberately unlike BAND_SHAPE


def test_single_channel_atlas_band_renders_regridded_grid(monkeypatch, tmp_path):
    class FakeMapper:
        convention = "fwd"
        label_check = "fake"

    captured = {}

    def fake_render(mip, **kwargs):
        captured["mip"] = np.asarray(mip)
        return tmp_path / "out.png"

    surface = lambda *a, **k: np.full((ATLAS_DV_AP_ML[0], ATLAS_DV_AP_ML[2]), 5.0)  # noqa: E731
    monkeypatch.setattr(mod, "open_zarr_dataset", lambda p: np.zeros(NATIVE_ZYX, np.uint16))
    monkeypatch.setattr(mod, "resolve_voxel_xyz_um", lambda *a, **k: ((1.0, 1.0, 1.0), "test"))
    monkeypatch.setattr(mod, "_atlas_label_shape_dv_ap_ml", lambda p: ATLAS_DV_AP_ML)
    monkeypatch.setattr(mod, "resolve_atlas_native_mapper", lambda **k: FakeMapper())
    monkeypatch.setattr(mod, "_atlas_surface_y_field", surface)
    monkeypatch.setattr(mod, "_atlas_surface_grid", lambda *a, **k: (surface(), surface(), surface()))
    monkeypatch.setattr(mod, "band_mip_per_pixel", lambda arrays, **k: [np.ones(BAND_SHAPE, np.float32)])
    monkeypatch.setattr(
        mod, "regrid_band_mip_to_atlas", lambda mip, *a, **k: np.full(REGRID_SHAPE, 2.0, np.float32)
    )
    monkeypatch.setattr(mod, "render_bregma_png", fake_render)

    mod.render_atlas_band_mips(
        zarr_path=str(tmp_path / "ch1.zarr"),
        bregma_mm=[-0.8],
        thickness_mm=0.2,
        atlas_image_path=tmp_path / "atlas.tiff",
        atlas_label_path=tmp_path / "atlas_label.tiff",
        overlay_labels=False,
        output_dir=tmp_path,
    )

    assert captured["mip"].shape == REGRID_SHAPE, "single-channel render must use the regridded MIP"
    assert (captured["mip"] == 2.0).all()
