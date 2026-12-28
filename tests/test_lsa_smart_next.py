from __future__ import annotations

import numpy as np
import pytest

from pipeline_modules.visualization.lsa import smart_next
from pipeline_modules.visualization.lsa.core import GridConfig, default_transform


def make_grid():
    spacing = (2.0, 1.8, 1.8)
    return GridConfig(
        sample_id="smart-toy",
        full_shape_zyx=(8 * 8, 12 * 8, 12 * 8),
        block_shape_zyx=(8, 8, 8),
        spacing_zyx_um=spacing,
        channels=("ch0",),
        channel_transforms={"ch0": default_transform(spacing)},
        halo_zyx=(0, 0, 0),
        encoder_signature="frozen-test-sig",
    )


def test_spatial_pool_prioritizes_uncovered_bins_excludes_and_limits():
    grid = make_grid()
    # Two bins with valid IDs: A uncovered, B covered.
    a = "z0000_y0000_x0000"  # bin (0,0,0)
    b_ids = [f"z0000_y{by:04d}_x0000" for by in range(4, 8)]  # y bin 1 = 4..7
    covered = {b_ids[0]}
    pool = smart_next.spatial_candidate_pool(
        grid, valid_ids=[a] + b_ids, exclude_ids={b_ids[1]}, covered_ids=covered, budget=4
    )
    assert pool[0] == a, "uncovered bin must win before covered bins"
    assert b_ids[1] not in pool
    assert len(pool) == 4 and len(set(pool)) == 4
    assert set(pool[1:]) <= set(b_ids)


def test_spatial_pool_default_limits_32_and_all_excluded_is_empty():
    grid = make_grid()
    pool = smart_next.spatial_candidate_pool(grid)
    assert len(pool) == smart_next.SMART_BUDGET == 32
    assert len(set(pool)) == 32
    assert all(smart_next._block_bin(grid, bid) is not None for bid in pool)
    assert smart_next.spatial_candidate_pool(
        grid, exclude_ids=pool, valid_ids=pool
    ) == []
    assert smart_next.spatial_candidate_pool(grid, valid_ids=[], budget=32) == []
    # Deterministic; rotation still respects exclusions and budget.
    again = smart_next.spatial_candidate_pool(grid)
    assert again == pool
    rotated = smart_next.spatial_candidate_pool(grid, rotation=2)
    assert len(rotated) == 32 and set(rotated) <= set(grid_blocks(grid))


def grid_blocks(grid):
    nz, ny, nx = grid.grid_shape
    return [
        f"z{bz:04d}_y{by:04d}_x{bx:04d}"
        for bz in range(nz) for by in range(ny) for bx in range(nx)
    ]


def test_preview_coordinates_stable_stratified_and_bounded():
    shape = (8, 64, 64)
    idx = smart_next.preview_coordinates(shape, sample_id="S", block_id="z0000_y0000_x0000")
    assert idx.dtype == np.int64 and len(idx) == round(np.prod(shape) * 0.01)
    assert len(np.unique(idx)) == len(idx)
    assert int(idx.min()) >= 0 and int(idx.max()) < np.prod(shape)
    assert np.array_equal(idx, smart_next.preview_coordinates(shape, sample_id="S", block_id="z0000_y0000_x0000"))
    other = smart_next.preview_coordinates(shape, sample_id="S", block_id="z0000_y0000_x0001")
    assert not np.array_equal(idx, other)
    # 4x4x4 strata are all represented in this modest cube.
    z, rem = np.divmod(idx, 64 * 64)
    y, x = np.divmod(rem, 64)
    bins = {(int(zz) // 2, int(yy) // 16, int(xx) // 16) for zz, yy, xx in zip(z, y, x)}
    assert len(bins) == 64
    assert smart_next.preview_coordinates((1, 1, 1), sample_id="S", block_id="b").tolist() == [0]


def test_preview_scores_and_missing_values_are_explicit():
    p = np.array([0.5, 0.42, 0.9, 0.0, 1.0], dtype=np.float32)
    u = smart_next.preview_uncertainty(p)
    assert u["available"] and u["mode"] == "preview"
    assert u["n_sampled"] == 5 and u["n_uncertain"] == 2  # 0.5 and 0.42
    assert u["value"] == pytest.approx(0.4)
    assert not smart_next.preview_uncertainty(np.array([np.nan, 0.5]))["available"]
    assert not smart_next.preview_uncertainty(np.array([0.5, 1.2]))["available"]
    assert not smart_next.preview_uncertainty(np.array([]))["available"]
    assert not smart_next.preview_uncertainty(p, threshold=None)["available"]

    old = np.array([[[1, 0], [1, 1]]], dtype=np.uint8)
    new = np.array([[[0, 0], [1, 1]]], dtype=np.uint8)
    d = smart_next.preview_disagreement(old, new)
    assert d["available"] and d["n_disagree"] == 1 and d["value"] == pytest.approx(0.25)
    sub = smart_next.preview_disagreement(old, new, np.array([0, 1], dtype=np.int64))
    assert sub["n_disagree"] == 1 and sub["value"] == pytest.approx(0.5)
    assert not smart_next.preview_disagreement(None, new)["available"]
    assert not smart_next.preview_disagreement(old, new, np.array([999]))["available"]


def test_order_smart_rows_missing_last_ties_keep_pool_order():
    rows = [
        {"block_id": "a", "preview": {"uncertainty": {"available": True, "value": 0.2}}},
        {"block_id": "b", "preview": {}},
        {"block_id": "c", "preview": {"uncertainty": {"available": True, "value": 0.8}}},
        {"block_id": "d", "preview": {"uncertainty": {"available": False, "reason": "x"}}},
        {"block_id": "e", "preview": {"uncertainty": {"available": True, "value": 0.8}}},
    ]
    ordered = smart_next.order_smart_rows(rows, "uncertainty")
    assert [r["block_id"] for r in ordered] == ["c", "e", "a", "b", "d"]
    assert [r["block_id"] for r in smart_next.order_smart_rows(rows, "space")] == ["a", "b", "c", "d", "e"]
    with pytest.raises(ValueError):
        smart_next.order_smart_rows(rows, "high_impact")
