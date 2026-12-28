"""--plane (coronal / sagittal / horizontal) contract tests for bregma_mip.

Axis contract under test (same as atlas_slice.py): atlas (DV, AP, ML) == native (z, y, x);
coronal rows DV / cols ML with AP the slab normal, sagittal rows DV / cols AP with ML the
normal, horizontal rows AP / cols ML with DV the normal. --bregma-mm is anterior-positive
on AP and otherwise the offset from the atlas anchor (ML 228 = midline, DV 18 = bregma DV
level) toward higher index.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from pipeline_modules.visualization import bregma_mip as bm

SCALE = 1.5
ATLAS_SHAPE = (12, 14, 16)  # (DV, AP, ML) of the tiny atlas
NATIVE_SHAPE = (18, 21, 24)  # (z, y, x) = SCALE x the atlas grid on every axis
TINY_BREGMA = (6, 7, 8)
THICKNESS = "0.08"  # mm = 3.2 atlas voxels: window bounds land off integer values


class _ScaleMapper:
    """Atlas (DV, AP, ML) voxel -> native (z, y, x) = SCALE * voxel; records calls."""

    def __init__(self, scale: float = SCALE) -> None:
        self.scale = scale
        self.convention = "test"
        self.label_check = "test mapper"
        self.calls = []

    def map(self, dv, ap, ml):
        coords = tuple(np.asarray(a, dtype=np.float64) for a in (dv, ap, ml))
        self.calls.append(coords)
        return tuple(self.scale * a for a in coords)


class _MemArray:
    """Zarr-like 3D signal: shape/dtype and slicing that returns copies, like a real store."""

    def __init__(self, vol: np.ndarray) -> None:
        self._vol = vol
        self.shape = vol.shape
        self.dtype = vol.dtype
        self.ndim = 3

    def __getitem__(self, key):
        return np.array(self._vol[key], copy=True)


def _brute_force_window_max(vol, plane, lo, hi):
    """Reference: per output pixel, max over integer normal-axis planes inside its window."""
    rows_axis, normal_axis, cols_axis = bm.PLANES[plane].axes
    out = np.zeros((vol.shape[rows_axis], vol.shape[cols_axis]), dtype=vol.dtype)
    for r in range(out.shape[0]):
        for c in range(out.shape[1]):
            if np.isnan(lo[r, c]) or np.isnan(hi[r, c]):
                continue
            key = [slice(None)] * 3
            key[rows_axis] = r
            key[cols_axis] = c
            key[normal_axis] = [p for p in range(vol.shape[normal_axis]) if lo[r, c] <= p <= hi[r, c]]
            if key[normal_axis]:
                out[r, c] = vol[tuple(key)].max()
    return out


# ---------------------------------------------------------------------------
# plane definitions
# ---------------------------------------------------------------------------


def test_plane_axes_follow_atlas_slice_contract():
    assert bm.PLANES["coronal"].axes == (0, 1, 2)  # rows DV, normal AP, cols ML
    assert bm.PLANES["sagittal"].axes == (0, 2, 1)  # rows DV, normal ML, cols AP
    assert bm.PLANES["horizontal"].axes == (1, 0, 2)  # rows AP, normal DV, cols ML
    assert [bm.PLANES[p].normal for p in bm.PLANES] == ["AP", "ML", "DV"]
    with pytest.raises(ValueError, match="plane must be one of"):
        bm.resolve_plane("axial")


def test_plane_slab_center_follows_bregma_mm_convention():
    # 25 um atlas voxels: 1 mm = 40 voxels
    assert bm.plane_slab_center(bm.PLANES["coronal"], 0.0) == 216.0
    assert bm.plane_slab_center(bm.PLANES["coronal"], 1.0) == 176.0  # anterior positive lowers AP
    assert bm.plane_slab_center(bm.PLANES["sagittal"], 0.0) == 228.0  # midline
    assert bm.plane_slab_center(bm.PLANES["sagittal"], 1.0) == 268.0
    assert bm.plane_slab_center(bm.PLANES["horizontal"], 0.0) == 18.0  # bregma DV level
    assert bm.plane_slab_center(bm.PLANES["horizontal"], 1.0) == 58.0  # positive = ventral


def test_plane_label_slice_keeps_atlas_rows_cols():
    dv, ap, ml = np.indices(ATLAS_SHAPE)
    vol = (dv * 100 + ap * 10 + ml).astype(np.int32)  # value encodes (dv, ap, ml)
    np.testing.assert_array_equal(bm.plane_label_slice(vol, "coronal", 3), vol[:, 3, :])
    np.testing.assert_array_equal(bm.plane_label_slice(vol, "sagittal", 4), vol[:, :, 4])
    np.testing.assert_array_equal(bm.plane_label_slice(vol, "horizontal", 2), vol[2, :, :])


@pytest.mark.parametrize(
    "plane, normal_index, shape, normal_axis",
    [
        ("coronal", 3.0, (12, 16), 1),  # (DV, ML) grid at one AP index
        ("sagittal", 4.0, (12, 14), 2),  # (DV, AP) grid at one ML index
        ("horizontal", 2.0, (14, 16), 0),  # (AP, ML) grid at one DV index
    ],
)
def test_plane_surface_grid_puts_the_normal_on_the_right_axis(plane, normal_index, shape, normal_axis):
    mapper = _ScaleMapper()
    z, y, x = bm.plane_surface_grid(
        mapper, plane, atlas_shape_dv_ap_ml=ATLAS_SHAPE, normal_index=normal_index
    )
    rows_axis, _normal_axis, cols_axis = bm.PLANES[plane].axes

    assert z.shape == y.shape == x.shape == shape
    assert np.all(mapper.calls[0][normal_axis] == normal_index)
    np.testing.assert_array_equal(
        mapper.calls[0][rows_axis], np.arange(shape[0])[:, None] * np.ones((1, shape[1]))
    )
    np.testing.assert_array_equal(
        mapper.calls[0][cols_axis], np.ones((shape[0], 1)) * np.arange(shape[1])[None, :]
    )
    # native = SCALE x atlas on the matching axis
    for native, atlas in zip((z, y, x), mapper.calls[0]):
        np.testing.assert_array_equal(native, SCALE * atlas)


@pytest.mark.parametrize(
    "plane, field_shape",
    [("coronal", (18, 24)), ("sagittal", (18, 21)), ("horizontal", (21, 24))],
)
def test_plane_normal_field_is_the_warped_normal_coordinate(plane, field_shape):
    """Scale mapping: the field is SCALE * normal index on the other two native axes."""
    field = bm.plane_normal_field(
        _ScaleMapper(), plane, atlas_shape_dv_ap_ml=ATLAS_SHAPE, normal_index=3.0,
        native_shape_zyx=NATIVE_SHAPE, subsample=4,
    )

    assert field.shape == field_shape
    inside = np.isfinite(field)
    assert inside[field_shape[0] // 2, field_shape[1] // 2]
    assert not inside[-1, -1]  # beyond the mapped atlas footprint
    np.testing.assert_allclose(np.nanmin(field), SCALE * 3.0, atol=1e-4)
    np.testing.assert_allclose(np.nanmax(field), SCALE * 3.0, atol=1e-4)


# ---------------------------------------------------------------------------
# band MIP and regrid
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("plane", ["coronal", "sagittal", "horizontal"])
def test_band_mip_window_max_matches_brute_force(plane):
    rng = np.random.default_rng(0)
    vol = rng.integers(0, 3000, (6, 7, 8), dtype=np.uint16)  # (z, y, x)
    rows_axis, normal_axis, cols_axis = bm.PLANES[plane].axes
    shape = (vol.shape[rows_axis], vol.shape[cols_axis])
    lo = rng.uniform(0.4, vol.shape[normal_axis] - 3.2, shape).astype(np.float32)
    hi = lo + rng.uniform(0.5, 2.5, shape).astype(np.float32)
    lo.flat[0] = np.nan
    hi.flat[0] = np.nan

    out = bm.band_mip_window_max(
        [vol.copy()], win_lo=lo, win_hi=hi, plane=plane, row_block=2, col_block=3
    )[0]

    assert out.shape == shape
    np.testing.assert_array_equal(out, _brute_force_window_max(vol, plane, lo, hi))


def test_coronal_band_mip_wrapper_matches_generic_engine():
    rng = np.random.default_rng(1)
    vol = rng.integers(0, 3000, (6, 7, 8), dtype=np.uint16)
    lo = rng.uniform(0.4, 4.8, (6, 8)).astype(np.float32)
    hi = lo + rng.uniform(0.5, 2.5, (6, 8)).astype(np.float32)

    via_wrapper = bm.band_mip_per_pixel(
        [vol.copy()], y_win_lo=lo, y_win_hi=hi, dv_block=2, ml_block=3
    )[0]
    via_plane = bm.band_mip_window_max([vol.copy()], win_lo=lo, win_hi=hi, row_block=2, col_block=3)[0]

    np.testing.assert_array_equal(via_wrapper, via_plane)


@pytest.mark.parametrize("plane", ["coronal", "sagittal", "horizontal"])
def test_regrid_band_mip_samples_the_mid_surface(plane):
    spec = bm.PLANES[plane]
    rows_axis, _normal_axis, cols_axis = spec.axes
    surface = bm.plane_surface_grid(_ScaleMapper(), spec, atlas_shape_dv_ap_ml=ATLAS_SHAPE, normal_index=3.0)
    n_row, n_col = NATIVE_SHAPE[rows_axis], NATIVE_SHAPE[cols_axis]
    mip = (100.0 * np.arange(n_row)[:, None] + np.arange(n_col)[None, :]).astype(np.float32)

    out = bm.regrid_band_mip_to_atlas(
        mip, surface[rows_axis], surface[cols_axis],
        atlas_shape_dv_ap_ml=ATLAS_SHAPE, atlas_res_um=25.0, pitch_um=25.0, plane=spec,
    )

    n_rows_a, n_cols_a = ATLAS_SHAPE[rows_axis], ATLAS_SHAPE[cols_axis]
    assert out.shape == (n_rows_a, n_cols_a)
    # atlas voxel (r, c) sits on native (SCALE r, SCALE c); skip the clamped last row/col
    expected = 100.0 * SCALE * np.arange(n_rows_a - 1)[:, None] + SCALE * np.arange(n_cols_a - 1)[None, :]
    np.testing.assert_allclose(out[:-1, :-1], expected, atol=1e-2)


@pytest.mark.parametrize(
    "plane, bregma_mm, anchor_mm, center",
    [
        ("coronal", -1.0, 216.0, 256.0),  # posterior of bregma: higher AP index
        ("sagittal", 0.5, 228.0, 248.0),  # 0.5 mm off the midline
        ("horizontal", 2.0, 18.0, 98.0),  # 2 mm ventral of the bregma DV level
    ],
)
def test_atlas_slab_geometry_follows_the_plane(plane, bregma_mm, anchor_mm, center):
    atlas_shape = (320, 528, 456)
    rows_axis, _normal_axis, cols_axis = bm.PLANES[plane].axes
    geometry = bm.atlas_slab_geometry(
        bregma_mm=bregma_mm, thickness_mm=0.1, pitch_um=25.0, atlas_shape_dv_ap_ml=atlas_shape, plane=plane
    )

    assert anchor_mm == bm.DEFAULT_BREGMA_DV_AP_ML[bm.PLANES[plane].axes[1]]
    assert (len(geometry.rows), len(geometry.cols)) == (atlas_shape[rows_axis], atlas_shape[cols_axis])
    assert geometry.normal_center == center
    assert geometry.normal.min() == pytest.approx(center - 2.0)
    assert geometry.normal.max() == pytest.approx(center + 2.0)
    assert list(geometry.coarse_normal) == list(range(int(center) - 2, int(center) + 3))


def test_atlas_slab_geometry_rejects_off_atlas_positions():
    with pytest.raises(bm.AnchorError, match="atlas DV index 498.0"):
        bm.atlas_slab_geometry(
            bregma_mm=12.0, thickness_mm=0.1, pitch_um=25.0,
            atlas_shape_dv_ap_ml=(320, 528, 456), plane="horizontal",
        )


@pytest.mark.parametrize("plane", ["coronal", "sagittal", "horizontal"])
def test_interp_coarse_to_fine_is_identity_on_the_coarse_grid(plane, monkeypatch):
    monkeypatch.setattr(bm, "DEFAULT_BREGMA_DV_AP_ML", TINY_BREGMA)
    rows_axis, _normal_axis, cols_axis = bm.PLANES[plane].axes
    geometry = bm.atlas_slab_geometry(
        bregma_mm=0.0, thickness_mm=0.1, pitch_um=25.0, atlas_shape_dv_ap_ml=ATLAS_SHAPE, plane=plane
    )
    coarse_shape = (ATLAS_SHAPE[rows_axis], geometry.coarse_normal.size, ATLAS_SHAPE[cols_axis])
    coarse = np.arange(int(np.prod(coarse_shape)), dtype=np.float32).reshape(coarse_shape)

    fine = bm.interp_coarse_to_fine(coarse, coarse_normal=geometry.coarse_normal, geometry=geometry)

    assert fine.shape == coarse_shape  # pitch == atlas voxel: the coarse planes themselves
    np.testing.assert_allclose(fine, coarse, atol=1e-4)


# ---------------------------------------------------------------------------
# wiring: CLI parser -> main -> dispatch -> renderer, on a tiny stubbed brain
# ---------------------------------------------------------------------------


def _position_volume() -> np.ndarray:
    """Brighter toward higher native z (ventral), y (posterior) and x."""
    z, y, x = np.indices(NATIVE_SHAPE)
    return (1000 * z + 100 * y + 10 * x).astype(np.uint16)


def _marker_volume(centre_atlas) -> np.ndarray:
    """Signal only within a 1-voxel ball at native SCALE * (DV, AP, ML)."""
    z, y, x = np.indices(NATIVE_SHAPE)
    cz, cy, cx = (SCALE * c for c in centre_atlas)
    return np.where((z - cz) ** 2 + (y - cy) ** 2 + (x - cx) ** 2 <= 1.0, 5000, 0).astype(np.uint16)


# plane -> (atlas DV, AP, ML of a marker on the slab's centre surface, image row, col on the
# 25 um grid). A monotone test volume cannot tell axes apart; a single marker can. Markers
# stay >= 1 atlas voxel inside the footprint: the surface interpolation leaves the outer
# half coarse cell (4 native px here) without a window.
MARKERS = {
    "coronal": ((4, 7, 4), (4, 4)),
    "sagittal": ((4, 3, 8), (4, 3)),
    "horizontal": ((6, 3, 4), (3, 4)),
}


def _wire_tiny_brain(monkeypatch, tmp_path, volume=None):
    tifffile = pytest.importorskip("tifffile")
    monkeypatch.setattr(bm, "DEFAULT_BREGMA_DV_AP_ML", TINY_BREGMA)
    atlas_label = tmp_path / "atlas_label.tiff"
    tifffile.imwrite(str(atlas_label), np.zeros(ATLAS_SHAPE, dtype=np.uint32))
    monkeypatch.setattr(bm, "resolve_atlas_native_mapper", lambda **kwargs: _ScaleMapper())
    monkeypatch.setattr(
        bm, "open_zarr_dataset", lambda p, dataset_name="0": _MemArray(volume if volume is not None else _position_volume())
    )

    seen = {"mips": [], "titles": [], "texts": []}
    real_render = bm.render_bregma_png
    real_slab_render = bm.render_atlas_slab_png
    real_close = bm.plt.close

    def spy_render(mip, **kwargs):
        seen["mips"].append(np.array(mip))
        return real_render(mip, **kwargs)

    def spy_slab_render(mips, **kwargs):
        seen["mips"].append(np.array(mips[0]))
        return real_slab_render(mips, **kwargs)

    def spy_close(fig=None):
        if fig is not None and fig.axes:
            seen["titles"].append(fig.axes[0].get_title())
            seen["texts"].extend(t.get_text() for t in fig.axes[0].texts)
        real_close(fig)

    monkeypatch.setattr(bm, "render_bregma_png", spy_render)
    monkeypatch.setattr(bm, "render_atlas_slab_png", spy_slab_render)
    monkeypatch.setattr(bm.plt, "close", spy_close)
    return atlas_label, seen


def _argv(tmp_path, atlas_label, *extra):
    return [
        "--zarr", str(tmp_path / "sample" / "C1.zarr"),
        "--bregma-mm", "0",
        "--thickness-mm", THICKNESS,
        "--atlas-label", str(atlas_label),
        "--atlas-image", str(tmp_path / "atlas.tiff"),
        "--no-labels",
        "--output-dir", str(tmp_path / "out"),
        *extra,
    ]


def _run_main(capsys, argv):
    code = bm.main(argv)
    captured = capsys.readouterr()
    assert code == 0, captured.err
    return json.loads(captured.out)


def _expected_native_window(normal_anchor: int) -> list[int]:
    half_vox = float(THICKNESS) * 1000.0 / 2.0 / 25.0
    return [int(SCALE * (normal_anchor - half_vox)), int(SCALE * (normal_anchor + half_vox))]


@pytest.mark.parametrize(
    "plane, image_shape, letters, position_tag",
    [
        ("sagittal", (12, 14), {"D", "V", "A", "P"}, "sagittal_ml+0.00mm"),
        ("horizontal", (14, 16), {"A", "P"}, "horizontal_dv+0.00mm"),
    ],
)
def test_cli_plane_reaches_the_renderer_in_anatomical_orientation(
    tmp_path, monkeypatch, capsys, plane, image_shape, letters, position_tag
):
    """--plane goes parser -> main -> atlas-band -> band MIP -> regrid -> PNG.

    The stub volume brightens ventrally and posteriorly, so the image itself
    proves the orientation: sagittal dorsal-up / anterior-left, horizontal
    anterior-up.
    """
    atlas_label, seen = _wire_tiny_brain(monkeypatch, tmp_path)
    payload = _run_main(
        capsys, _argv(tmp_path, atlas_label, "--space", "atlas-band", "--plane", plane,
                      "--atlas-grid-pitch-um", "25")
    )

    mip = seen["mips"][-1]
    assert mip.shape == image_shape  # (rows, cols) on the atlas grid of that plane
    n_rows, n_cols = mip.shape
    if plane == "sagittal":
        assert mip[:, n_cols // 2:].mean() > mip[:, :n_cols // 2].mean()  # posterior brighter -> anterior on the left
    assert mip[n_rows // 2:, :].mean() > mip[:n_rows // 2, :].mean()  # ventral / posterior brighter -> at the bottom
    assert letters <= set(seen["texts"]) and not {"L", "R"} & set(seen["texts"])
    assert seen["titles"][-1].startswith(plane.capitalize())
    record = payload["outputs"][0]
    assert f"_{position_tag}_" in record["output"]
    assert (tmp_path / "out" / f"sample_C1_atlasband_atlasgrid_{position_tag}_thick{THICKNESS}mm_dashed.png").exists()
    assert payload["plane"] == plane and record["plane"] == plane
    normal_anchor = TINY_BREGMA[bm.PLANES[plane].axes[1]]
    normal_key = bm.PLANES[plane].normal.lower()
    assert record[f"atlas_{normal_key}_center_index"] == normal_anchor
    assert record[f"native_{normal_key}_window"] == _expected_native_window(normal_anchor)


@pytest.mark.parametrize("space", ["atlas-band", "atlas"])
@pytest.mark.parametrize("plane", ["coronal", "sagittal", "horizontal"])
def test_signal_lands_on_its_atlas_pixel_in_every_plane(tmp_path, monkeypatch, capsys, space, plane):
    """Regression: a voxel cluster at a known atlas point lights up exactly that image pixel.

    Guards the axis order of every sampling stage (coarse grid -> mapper -> fine
    grid -> native sampling -> regrid); the horizontal normal (DV) is the lowest
    atlas axis, so building the coarse grid in (DV, AP, ML) order once swapped
    rows and normal and smeared the signal into stripes.
    """
    marker_atlas, (row, col) = MARKERS[plane]
    atlas_label, seen = _wire_tiny_brain(monkeypatch, tmp_path, volume=_marker_volume(marker_atlas))
    extra = (["--space", "atlas-band", "--atlas-grid-pitch-um", "25"] if space == "atlas-band"
             else ["--space", "atlas", "--pitch-um", "25"])
    _run_main(capsys, _argv(tmp_path, atlas_label, "--plane", plane, *extra))

    mip = np.asarray(seen["mips"][-1])
    spec = bm.PLANES[plane]
    assert mip.shape == (ATLAS_SHAPE[spec.axes[0]], ATLAS_SHAPE[spec.axes[2]])
    assert [tuple(p) for p in np.argwhere(mip > 0)] == [(row, col)]


def test_cli_atlas_space_titles_and_reports_the_plane(tmp_path, monkeypatch, capsys):
    atlas_label, seen = _wire_tiny_brain(monkeypatch, tmp_path)
    payload = _run_main(
        capsys, _argv(tmp_path, atlas_label, "--space", "atlas", "--pitch-um", "25", "--plane", "horizontal")
    )

    assert {"A", "P"} <= set(seen["texts"])
    assert seen["titles"][-1].startswith("Atlas-space slab MIP  |  DV +0.00 mm from bregma DV level")
    record = payload["outputs"][0]
    assert record["atlas_dv_center_index"] == TINY_BREGMA[0] and record["plane"] == "horizontal"
    assert "_atlas_horizontal_dv+0.00mm_" in record["output"]
    assert payload["plane"] == "horizontal"


def test_cli_default_plane_keeps_the_coronal_contract(tmp_path, monkeypatch, capsys):
    atlas_label, seen = _wire_tiny_brain(monkeypatch, tmp_path)
    payload = _run_main(capsys, _argv(tmp_path, atlas_label, "--space", "atlas-band", "--atlas-grid-pitch-um", "25"))

    assert seen["mips"][-1].shape == (12, 16)  # rows DV, cols ML, as before --plane existed
    assert seen["titles"][-1] == f"Bregma AP +0.00 mm  |  slab {THICKNESS} mm"
    assert not {"A", "P", "D", "V"} & set(seen["texts"])
    record = payload["outputs"][0]
    assert "plane" not in payload and "plane" not in record
    assert record["atlas_ap_center_index"] == TINY_BREGMA[1]
    assert record["native_ap_window"] == _expected_native_window(TINY_BREGMA[1])
    assert "_atlasband_atlasgrid_bregma+0.00mm_" in record["output"]


def test_render_bregma_mips_passes_the_plane_to_both_atlas_spaces(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(bm, "render_atlas_band_mips", lambda **kw: calls.append(("band", kw["plane"])) or {})
    monkeypatch.setattr(bm, "render_atlas_space_mips", lambda **kw: calls.append(("atlas", kw["plane"])) or {})
    common = dict(zarr_path="x.zarr", bregma_mm=[0.0], thickness_mm=0.1, output_dir=tmp_path)

    bm.render_bregma_mips(**common)  # default space atlas-band, default plane
    bm.render_bregma_mips(plane="SAGITTAL", **common)
    bm.render_bregma_mips(space="atlas", plane="horizontal", **common)

    assert calls == [("band", "coronal"), ("band", "sagittal"), ("atlas", "horizontal")]


def test_space_native_is_coronal_only(capsys):
    code = bm.main([
        "--zarr", "x.zarr", "--space", "native", "--plane", "sagittal",
        "--bregma-mm", "0", "--thickness-mm", "0.1", "--voxel-xyz-um", "1.8,1.8,2.0",
    ])

    assert code == 1
    assert "--plane sagittal is supported with --space atlas-band and --space atlas only" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--split-atlas", "--overlay-atlas", "--auto-symmetry"])
def test_coronal_only_overlays_fail_fast_for_other_planes(capsys, tmp_path, flag):
    out_dir = tmp_path / "out"
    code = bm.main([
        "--zarr", "x.zarr", "--space", "atlas-band", "--plane", "sagittal", flag,
        "--bregma-mm", "0", "--thickness-mm", "0.1", "--output-dir", str(out_dir),
    ])

    assert code == 1
    assert f"{flag} split or roll about the ML midline and are coronal-only" in capsys.readouterr().err
    assert not out_dir.exists()  # rejected before any output is written


def test_bilateral_is_coronal_only(capsys, tmp_path):
    out_dir = tmp_path / "out"
    code = bm.main([
        "--zarr", "x.zarr", "--space", "atlas", "--bilateral", "--plane", "horizontal",
        "--bregma-mm", "0", "--thickness-mm", "0.1", "--output-dir", str(out_dir),
    ])

    assert code == 1
    assert "--bilateral splits at the ML midline and is coronal-only" in capsys.readouterr().err
    assert not out_dir.exists()


def test_parser_rejects_unknown_plane(capsys):
    with pytest.raises(SystemExit) as exc:
        bm.build_parser().parse_args(
            ["--zarr", "x.zarr", "--plane", "axial", "--bregma-mm", "0", "--thickness-mm", "0.1"]
        )
    assert exc.value.code == 2
    assert "invalid choice" in capsys.readouterr().err
