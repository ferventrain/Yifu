"""Regression tests: registered label/hemisphere Zarrs smaller than the signal grid.

Imaris pads IMS HDF5 tiles up to 128-voxel multiples, so a signal Zarr streamed
from the raw storage can be strictly larger than the registered label built on
the true ImageSize shape (verified against ``ImageSizeX/Y/Z`` attrs). The padded
band is empty background, so ``analyze_zarr_graph`` zero-pads the label/hemisphere
views instead of failing; a label larger than the signal grid still raises.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pipeline_modules.registration.region_signal_analysis_zarr_graph import analyze_zarr_graph
from pipeline_modules.utils.zarr_io import create_output_zarr

VOL_SHAPE = (6, 16, 16)
SMALL_LABEL_SHAPE = (5, 16, 16)
CHUNKS = (6, 8, 8)

# One object fully inside the label's own extent (z < 3 < 5).
OBJECT = (slice(0, 3), slice(10, 14), slice(10, 14))


def _write_region_csv(path):
    rows = [
        {"id": 1, "name": "root", "acronym": "root", "structure_id_path": "[1]"},
        {"id": 10, "name": "RegionA", "acronym": "RA", "structure_id_path": "[1, 10]"},
    ]
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _write_inputs(tmp_path, label_shape=SMALL_LABEL_SHAPE):
    mask = tmp_path / "mask.zarr"
    _, mask_arr = create_output_zarr(mask, VOL_SHAPE, CHUNKS, "uint8")
    mask_arr[OBJECT] = 1

    label = tmp_path / "label.zarr"
    _, label_arr = create_output_zarr(label, label_shape, CHUNKS, "int32")
    label_arr[OBJECT] = 10

    signal = tmp_path / "signal.zarr"
    _, signal_arr = create_output_zarr(signal, VOL_SHAPE, CHUNKS, "uint16")
    signal_arr[OBJECT] = 100

    hemisphere = tmp_path / "hemi.zarr"
    _, hemi_arr = create_output_zarr(hemisphere, label_shape, CHUNKS, "uint8")
    hemi_arr[OBJECT] = 1  # Left

    region_csv = _write_region_csv(tmp_path / "regions.csv")
    return mask, label, signal, hemisphere, region_csv


def _run(inputs, tmp_path, **overrides):
    mask, label, signal, hemisphere, region_csv = inputs
    kwargs = dict(
        mask_zarr_path=str(mask),
        label_zarr_path=str(label),
        signal_zarr_path=str(signal),
        cfg_path=str(region_csv),
        output_path=str(tmp_path / "out.xlsx"),
        dataset_name="0",
        block_size=None,
        foreground_mode="equal",
        foreground_label=1,
        min_voxels=5,
        flush_every=0,
        resolution_xyz=(1.8, 1.8, 2.0),
        tmp_dir="",
        keep_tmp=False,
        pass1_workers=1,
        hemisphere_zarr_path=str(hemisphere),
    )
    kwargs.update(overrides)
    analyze_zarr_graph(**kwargs)
    return pd.read_excel(kwargs["output_path"], sheet_name=None)


def test_smaller_label_and_hemisphere_are_zero_padded(tmp_path):
    sheets = _run(_write_inputs(tmp_path), tmp_path)

    row = sheets["Level_1"][sheets["Level_1"]["Name"] == "RegionA"].iloc[0]
    assert int(row["Signal Count"]) == 1
    assert int(row["Signal Voxels"]) == 3 * 4 * 4
    assert int(row["Left Signal Count"]) == 1
    assert int(row["Right Signal Count"]) == 0

    root = sheets["Level_0"][sheets["Level_0"]["Name"] == "root"].iloc[0]
    assert int(root["Signal Count"]) == 1


def test_label_larger_than_signal_grid_still_raises(tmp_path):
    inputs = _write_inputs(tmp_path, label_shape=(7, 16, 16))
    with pytest.raises(ValueError):
        _run(inputs, tmp_path)


def test_multiprocess_pass1_pads_label_in_workers(tmp_path):
    """Workers reopen arrays from paths; they must re-apply the padding.

    Label z-extent 5 is not a multiple of the 6-voxel chunk, so the first block
    row straddles the padded band exactly like production (3183 inside 3200).
    Regression for the broadcast error (128,256,256) vs (111,256,256).
    """
    sheets = _run(_write_inputs(tmp_path), tmp_path, pass1_workers=2)
    row = sheets["Level_1"][sheets["Level_1"]["Name"] == "RegionA"].iloc[0]
    assert int(row["Signal Count"]) == 1
    assert int(row["Signal Voxels"]) == 3 * 4 * 4
    assert int(row["Left Signal Count"]) == 1


def test_padded_view_block_straddling_the_band_has_full_shape(tmp_path):
    from pipeline_modules.registration.region_signal_analysis_zarr_graph import (
        _PaddedArrayView,
        pad_array_to_shape,
    )

    _, label_arr = create_output_zarr(tmp_path / "l.zarr", (5, 8, 8), (6, 8, 8), "int32")
    label_arr[:] = 7
    view = pad_array_to_shape(label_arr, (6, 8, 8), "label")
    assert isinstance(view, _PaddedArrayView)
    block = np.asarray(view[0:6, 0:8, 0:8])
    assert block.shape == (6, 8, 8)
    assert int(block[:5].sum()) == 5 * 8 * 8 * 7
    assert int(block[5:].sum()) == 0  # padded band reads as background
