from __future__ import annotations

from pathlib import Path
import shutil
import uuid

import numpy as np
import pytest
import zarr

from pipeline_modules.visualization.lsa.core import GridConfig, default_transform
from pipeline_modules.visualization.lsa_dl.selection import select_dispersed_rois


@pytest.fixture
def tmp_path():
    base = Path(__file__).resolve().parents[1] / "_tmp"
    base.mkdir(exist_ok=True)
    path = base / f"lsa_dl_sel_{uuid.uuid4().hex[:8]}"
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def make_grid():
    sp = (2.0, 1.0, 1.0)
    return GridConfig(
        sample_id="sel-toy", full_shape_zyx=(32, 64, 64), block_shape_zyx=(8, 16, 16),
        spacing_zyx_um=sp, channels=("ch0",), channel_transforms={"ch0": default_transform(sp)}, halo_zyx=(0, 0, 0),
    )


def test_selection_without_overview_falls_back_unique_spatial_candidates():
    grid = make_grid()
    result = select_dispersed_rois(grid, preview_root=None, channel="ch0", count=5)
    ids = [row["block_id"] for row in result["selected"]]
    assert len(ids) == 5 and len(set(ids)) == 5
    assert result["tissue_confirmed"] is False
    assert "未确认组织" in result["note"]
    assert result["candidate_count"] <= 36
    # deterministic
    assert [r["block_id"] for r in select_dispersed_rois(grid, preview_root=None, channel="ch0", count=5)["selected"]] == ids
    assert select_dispersed_rois(grid, preview_root=None, channel="ch0", count=0)["selected"] == []


def test_selection_with_overview_uses_small_windows_and_tissue_flag(tmp_path):
    grid = make_grid()
    root = tmp_path / "preview"
    p = root / "ch0.zarr" / "0"
    p.parent.mkdir(parents=True)
    # tiny overview: bright in half of X, low elsewhere
    arr = zarr.open_array(str(p), mode="w", shape=(8, 16, 16), chunks=(8, 16, 8), dtype="uint16")
    data = np.zeros((8, 16, 16), dtype=np.uint16)
    data[:, :, 8:] = 500
    arr[:] = data
    result = select_dispersed_rois(grid, preview_root=root, channel="ch0", count=3)
    ids = [r["block_id"] for r in result["selected"]]
    assert len(ids) == 3 and len(set(ids)) == 3
    assert result["candidate_count"] <= 512
    assert all(r["tissue_fraction"] is not None for r in result["selected"])
    assert result["tissue_confirmed"] is True


def test_selection_exclude_rotates_to_fresh_candidates():
    grid = make_grid()
    first = select_dispersed_rois(grid, preview_root=None, channel="ch0", count=3)["selected"]
    first_ids = [r["block_id"] for r in first]
    second = select_dispersed_rois(
        grid, preview_root=None, channel="ch0", count=3, exclude=first_ids,
    )["selected"]
    second_ids = [r["block_id"] for r in second]
    assert len(second_ids) == 3 and set(first_ids).isdisjoint(second_ids)
    third = select_dispersed_rois(
        grid, preview_root=None, channel="ch0", count=3,
        exclude=first_ids + second_ids,
    )["selected"]
    assert set(r["block_id"] for r in third).isdisjoint(first_ids + second_ids)
