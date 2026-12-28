"""Single-channel colormaps in bregma_mip: a plain colour name (--cmap green) must render.

``--cmap`` documents colour names (green, magenta, ...) and the multi-channel composer turns
them into black->colour ramps, but the single-channel 2-D branch of ``render_bregma_png``
handed the raw string to ``imshow``, which only knows real matplotlib colormaps.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from pipeline_modules.visualization import bregma_mip as bm


def _meta(vmax: float = 500.0) -> bm.RenderMeta:
    return bm.RenderMeta(
        bregma_mm=0.0, thickness_mm=0.15, tilt_deg=0.0,
        anchor=bm.ApAnchor(index=1.0, anterior="low", source="test"),
        voxel_xyz_um=(1.8, 1.8, 1.8), voxel_source="test", ap_lo=0, ap_hi=1, vmax=vmax,
        zarr_path=bm.Path("C1.zarr"), level=0,
    )


def _marker_mip() -> np.ndarray:
    """400 x 300 zeros with a 120 x 120 block at the display maximum, clear of the scale bar."""
    mip = np.zeros((300, 400), dtype=np.uint16)
    mip[40:160, 60:180] = 500
    return mip


def _png_pixels(path):
    Image = pytest.importorskip("PIL.Image")
    with Image.open(path) as handle:
        return np.asarray(handle.convert("RGB")).astype(int)


def _non_grey(pixels: np.ndarray) -> np.ndarray:
    flat = pixels.reshape(-1, 3)
    return flat[(flat[:, 0] != flat[:, 1]) | (flat[:, 1] != flat[:, 2])]


def test_render_bregma_png_colour_name_builds_a_black_to_colour_ramp(tmp_path):
    out = tmp_path / "green.png"
    bm.render_bregma_png(_marker_mip(), output_path=out, meta=_meta(), cmap="green", full_scale=True)

    pixels = _png_pixels(out)
    tinted = _non_grey(pixels)
    # marker block: exactly 120 x 120 saturated pure-green pixels, one display pixel per voxel
    green = (pixels[..., 1] == 255) & (pixels[..., 0] == 0) & (pixels[:, :, 2] == 0)
    rows, cols = np.nonzero(green)
    assert green.sum() == 120 * 120
    assert np.ptp(rows) == 119 and np.ptp(cols) == 119
    # every tinted pixel lies on the black <-> green <-> white line (text antialiasing over green)
    assert np.all(tinted[:, 0] == tinted[:, 2]) and np.all(tinted[:, 1] >= tinted[:, 0])
    # the image background around the block is exactly black
    r0, c0 = rows.min(), cols.min()
    assert np.all(pixels[r0 - 5 : r0, c0 : c0 + 120] == 0) and np.all(pixels[r0 + 120 : r0 + 125, c0 : c0 + 120] == 0)


def test_render_bregma_png_keeps_real_colormaps_unchanged(tmp_path):
    """Registered matplotlib colormaps pass through _channel_colormap untouched."""
    import matplotlib.pyplot as plt

    samples = np.linspace(0.0, 1.0, 256)
    for name in ("gray", "viridis", "Greens_r", "inferno"):
        # the lookup table imshow would resolve from the string, entry for entry
        np.testing.assert_array_equal(
            bm._channel_colormap(name)(samples), plt.get_cmap(name)(samples)
        )
    out = tmp_path / "gray.png"
    bm.render_bregma_png(_marker_mip(), output_path=out, meta=_meta(), cmap="gray", full_scale=True)
    pixels = _png_pixels(out)
    assert _non_grey(pixels).size == 0  # the default greyscale render stays greyscale
    assert np.all(pixels == 0, axis=2).sum() >= 400 * 300 - 120 * 120  # background exactly black


class _ScaleMapper:
    convention = "test"
    label_check = "test mapper"

    def map(self, dv, ap, ml):
        return tuple(1.5 * np.asarray(a, dtype=np.float64) for a in (dv, ap, ml))


class _CopyArray:
    """Zarr-like 3-D signal whose slicing returns copies, like a real store."""

    def __init__(self, vol: np.ndarray) -> None:
        self._vol = vol
        self.shape = vol.shape
        self.dtype = vol.dtype
        self.ndim = 3

    def __getitem__(self, key):
        return np.array(self._vol[key], copy=True)


def test_cli_cmap_green_single_channel_atlas_band_writes_a_green_png(tmp_path, monkeypatch, capsys):
    """End to end: --cmap green with one zarr in atlas-band space (the delivered-MIP style)."""
    tifffile = pytest.importorskip("tifffile")
    monkeypatch.setattr(bm, "DEFAULT_BREGMA_DV_AP_ML", (6, 7, 8))
    atlas_label = tmp_path / "atlas_label.tiff"
    tifffile.imwrite(str(atlas_label), np.zeros((12, 14, 16), dtype=np.uint32))
    monkeypatch.setattr(bm, "resolve_atlas_native_mapper", lambda **kwargs: _ScaleMapper())
    monkeypatch.setattr(bm, "open_zarr_dataset", lambda p, dataset_name="0": _CopyArray(np.full((18, 21, 24), 900, np.uint16)))

    code = bm.main([
        "--zarr", str(tmp_path / "sample" / "C1.zarr"), "--cmap", "green", "--space", "atlas-band",
        "--bregma-mm", "0", "--thickness-mm", "0.08", "--atlas-label", str(atlas_label),
        "--atlas-image", str(tmp_path / "atlas.tiff"), "--no-labels", "--atlas-grid-pitch-um", "25",
        "--output-dir", str(tmp_path / "out"),
    ])

    assert code == 0, capsys.readouterr().err
    record = json.loads(capsys.readouterr().out)["outputs"][0]
    tinted = _non_grey(_png_pixels(record["output"]))
    assert len(tinted) > 0
    assert np.all(tinted[:, 0] == tinted[:, 2]) and np.all(tinted[:, 1] >= tinted[:, 0])  # green line only
