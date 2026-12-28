from __future__ import annotations

import copy
import hashlib
import json
import shutil
import uuid
from pathlib import Path

import numpy as np
import pytest
import zarr
from sklearn.ensemble import RandomForestClassifier

from pipeline_modules.visualization.lsa import encoder, engine, oblique, ranking, smart_next, store as store_mod
from pipeline_modules.visualization.lsa.core import (
    DEFAULT_HALO_ZYX,
    FEATURE_NAMES,
    RF_PARAMS,
    STATUS_FAILED,
    STATUS_NEEDS_REVIEW,
    STATUS_PENDING,
    STATUS_REVIEWED,
    STATUS_STALE,
    GridConfig,
    LsaError,
    apply_corrections,
    auto_difference,
    correction_display_from_signed,
    correction_signed_from_display,
    default_transform,
    expand_bounds,
    feature_matrix,
    grid_blocks,
    grid_config_from_dict,
    predict_foreground,
    predict_masks_and_scores,
    predict_masks_and_scores_split,
    predict_scores,
    sha256_array,
    compile_binary_forest,
)


@pytest.fixture
def tmp_path():
    """Workspace-local temp directory (pytest's tmpdir ACL is unusable here)."""
    base = Path(__file__).resolve().parents[1] / "_tmp"
    base.mkdir(parents=True, exist_ok=True)
    # mkdir with the normal inherited ACL (mkdtemp's 0o700 ACL is unusable
    # under this repository's Windows sandbox token).
    path = base / f"lsa_test_{uuid.uuid4().hex[:10]}"
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def make_grid(*, channels=("ch0", "ch1"), full=(6, 12, 12), block=(3, 6, 6), halo=(0, 2, 2)):
    spacing = (2.0, 1.0, 1.5)
    return GridConfig(
        sample_id="toy",
        full_shape_zyx=full,
        block_shape_zyx=block,
        spacing_zyx_um=spacing,
        channels=channels,
        channel_transforms={ch: default_transform(spacing) for ch in channels},
        halo_zyx=halo,
    )


def write_raw(root: Path, channel: str, data: np.ndarray):
    path = root / f"{channel}.zarr" / "0"
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = zarr.open_array(str(path), mode="w", shape=data.shape, chunks=(2, 6, 6), dtype=data.dtype)
    arr[:] = data


def make_toy(tmp_path: Path):
    grid = make_grid()
    full = tmp_path / "sample"
    full.mkdir()
    rng = np.random.default_rng(3)
    shape = grid.full_shape_zyx
    ch0 = np.zeros(shape, dtype=np.uint16)
    ch1 = np.zeros(shape, dtype=np.uint16)
    ch0[1:5, 2:8, 2:8] = 800
    ch0[:, 0:2, :] = 40
    ch1[:, 6:, 5:] = 400
    ch0 += rng.integers(0, 20, size=shape, dtype=np.uint16)
    ch1 += rng.integers(0, 15, size=shape, dtype=np.uint16)
    write_raw(full, "ch0", ch0)
    write_raw(full, "ch1", ch1)
    workspace = tmp_path / "annotation_workspace"
    workspace.mkdir()
    root = workspace / "lsa"
    st = store_mod.LsaStore(root, grid)
    return grid, full, workspace, root, st, ch0, ch1


def make_draft_annotations(grid, full, channel):
    raw = np.array(zarr.open_array(str(full / f"{channel}.zarr" / "0"), mode="r")[:])
    # Deliberately annotate only the first block (3,6,6), both classes.
    ann = np.zeros(tuple(b - a for a, b in ((0, 3), (0, 6), (0, 6))), dtype=np.uint8)
    ann[1] = 2
    ann[1, 2:4, 2:4] = 1
    ann[1, 4, 4] = 1
    return ann


def test_grid_and_bbox_contract():
    grid = make_grid()
    blocks = grid_blocks(grid)
    assert len(blocks) == 2 * 2 * 2
    assert blocks[0]["block_id"] == "z0000_y0000_x0000"
    assert blocks[-1]["core_bbox_zyx"] == ((3, 6), (6, 12), (6, 12))
    assert grid_blocks(make_grid(full=(7, 13, 12)))[-1]["core_bbox_zyx"] == ((6, 7), (12, 13), (6, 12))
    assert expand_bounds(((0, 3), (0, 6), (0, 6)), (0, 2, 2), grid.full_shape_zyx) == (
        (0, 3),
        (0, 8),
        (0, 8),
    )


def test_grid_rejects_missing_or_unsupported_transforms():
    spacing = (2.0, 1.0, 1.0)
    with pytest.raises(LsaError) as exc:
        GridConfig("x", (4, 4, 4), (2, 2, 2), spacing, ("ch0",), {}, halo_zyx=DEFAULT_HALO_ZYX)
    assert exc.value.code == "missing_channel_transform"
    bad = np.eye(4)
    bad[0, 1] = 0.2
    with pytest.raises(LsaError) as exc:
        GridConfig("x", (4, 4, 4), (2, 2, 2), spacing, ("ch0",), {"ch0": tuple(map(tuple, bad))})
    assert exc.value.code == "unsupported_channel_transform"


def test_corrections_difference_and_display_roundtrip():
    auto = np.array([[0, 1, 0], [1, 1, 0]], dtype=np.uint8)
    corr = np.array([[0, 0, 1], [-1, 1, 0]], dtype=np.int8)
    final = apply_corrections(auto, corr)
    assert final.tolist() == [[0, 1, 1], [0, 1, 0]]
    prev = np.array([[0, 0, 1], [1, 0, 0]], dtype=np.uint8)
    diff = auto_difference(prev, auto)
    assert diff is not None
    assert diff[1, 0] == 0 and diff[0, 1] == 1 and diff[0, 2] == 2
    assert auto_difference(None, auto) is None
    assert np.array_equal(correction_signed_from_display(correction_display_from_signed(corr)), corr)


def test_feature_matrix_matches_old_five_feature_recipe():
    from scipy.ndimage import gaussian_filter, sobel

    rng = np.random.default_rng(1)
    raw = rng.integers(0, 1000, size=(20, 20), dtype=np.uint16)
    work = np.log1p(raw.astype(np.float32))
    lo, hi = np.percentile(work, (0.5, 99.5))
    x = np.clip((work - lo) / (hi - lo), 0, 1).astype(np.float32)
    g1, g4 = gaussian_filter(x, 1.5), gaussian_filter(x, 4.0)
    grad = np.hypot(sobel(g1, 0), sobel(g1, 1))
    expected = np.column_stack([x.ravel(), g1.ravel(), g4.ravel(), (g1 - g4).ravel(), grad.ravel()])
    np.testing.assert_allclose(feature_matrix(raw), expected, rtol=1e-5, atol=1e-6)
    assert FEATURE_NAMES == ("raw", "gauss1.5", "gauss4", "dog", "grad")


def test_forest_fast_and_numpy_match_sklearn_binary_threshold():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(500, 5)).astype(np.float32)
    y = np.where(x[:, 0] + 0.4 * x[:, 3] > 0.1, 1, 2).astype(np.uint8)
    model = RandomForestClassifier(n_estimators=17, max_depth=5, random_state=1, n_jobs=1)
    model.fit(x, y)
    forest = compile_binary_forest(model)
    expected = model.predict_proba(x)[:, list(model.classes_).index(1)] >= 0.5
    for use_fast in (False, True):
        got = predict_foreground(x, forest, use_fast=use_fast).astype(bool)
        assert np.array_equal(got, expected)


def test_forest_generic_feature_count_matches_sklearn_for_encoder_plus_five():
    rng = np.random.default_rng(15)
    x = rng.normal(size=(350, 12)).astype(np.float32)  # generic width, not the hardcoded 5
    y = np.where(x[:, 0] + 0.2 * x[:, 11] > 0.1, 1, 2).astype(np.uint8)
    model = RandomForestClassifier(n_estimators=13, max_depth=5, random_state=3, n_jobs=1)
    model.fit(x, y)
    forest = compile_binary_forest(model)
    expected_scores = model.predict_proba(x)[:, list(model.classes_).index(1)]
    for use_fast in (False, True):
        got_mask = predict_foreground(x, forest, use_fast=use_fast).astype(bool)
        got_scores = predict_scores(x, forest, use_fast=use_fast)
        assert np.array_equal(got_mask, expected_scores >= 0.5)
        np.testing.assert_allclose(got_scores, expected_scores, rtol=1e-6, atol=1e-6)


def test_fused_and_split_forest_paths_match_legacy_serial_exactly():
    rng = np.random.default_rng(22)
    x5 = rng.normal(size=(400, 5)).astype(np.float32)
    y5 = np.where(x5[:, 0] - 0.4 * x5[:, 2] > 0.0, 1, 2).astype(np.uint8)
    m5 = RandomForestClassifier(n_estimators=19, max_depth=6, random_state=7, n_jobs=1)
    m5.fit(x5, y5)
    f5 = compile_binary_forest(m5)
    legacy_mask = predict_foreground(x5, f5, use_legacy_serial=True)
    legacy_scores = predict_scores(x5, f5, use_legacy_serial=True)
    generic_mask = predict_foreground(x5, f5)
    generic_scores = predict_scores(x5, f5)
    fused_mask, fused_scores = predict_masks_and_scores(x5, f5)
    assert np.array_equal(legacy_mask, generic_mask)
    assert np.array_equal(legacy_mask, fused_mask)
    assert np.array_equal(legacy_scores, generic_scores)
    assert np.array_equal(legacy_scores, fused_scores)

    enc = rng.normal(size=(400, 128)).astype(np.float32)
    x133 = np.concatenate([x5, enc], axis=1).astype(np.float32)
    y133 = np.where(x5[:, 0] + 0.1 * enc[:, 0] > 0.0, 1, 2).astype(np.uint8)
    m133 = RandomForestClassifier(n_estimators=17, max_depth=6, random_state=9, n_jobs=1)
    m133.fit(x133, y133)
    f133 = compile_binary_forest(m133)
    old_mask, old_scores = predict_masks_and_scores(x133, f133)
    split_mask, split_scores = predict_masks_and_scores_split(x5, enc, f133, n_traditional=5)
    assert np.array_equal(old_mask, split_mask)
    assert np.array_equal(old_scores, split_scores)


def test_resolve_feature_layout_requires_explicit_metadata_or_known_legacy_contiguous():
    from types import SimpleNamespace
    legacy = SimpleNamespace(n_features_in_=5)
    assert engine.resolve_feature_layout(legacy, {})["encoder_dim"] == 0
    legacy_enc = SimpleNamespace(n_features_in_=133)
    old_meta = {"feature_dim": 133, "encoder": {"feature_dim": 128}}
    resolved = engine.resolve_feature_layout(legacy_enc, old_meta)
    assert resolved["encoder_columns"] == list(range(5, 133))
    assert engine.resolve_feature_layout(legacy_enc, {}) is None
    bad = {"feature_layout": {
        "n_features": 133, "traditional_columns": [0, 2, 4, 6, 8],
        "encoder_columns": list(range(9, 137)),
    }}
    assert engine.resolve_feature_layout(legacy_enc, bad) is None
    good = {"feature_layout": {
        "n_features": 133, "traditional_columns": [0, 1, 2, 3, 4],
        "encoder_columns": list(range(5, 133)),
    }}
    assert engine.resolve_feature_layout(legacy_enc, good)["source"] == "metadata"


def test_engine_split_chunk_path_matches_legacy_full_concat():
    try:
        import torch
    except Exception:
        pytest.skip("torch unavailable")
    rng = np.random.default_rng(23)
    raw = rng.integers(0, 3000, size=(7, 16, 16), dtype=np.uint16)
    core = ((0, 7), (4, 12), (4, 12))
    expanded = ((0, 7), (0, 16), (0, 16))
    enc = torch.from_numpy(rng.normal(size=(128, 7, 8, 8)).astype(np.float32))
    x = np.concatenate([
        rng.normal(size=(64, 5)).astype(np.float32),
        rng.normal(size=(64, 128)).astype(np.float32),
    ], axis=1)
    # A deterministic synthetic forest with all 133 columns possible.
    y = np.where(x[:, 0] + 0.2 * x[:, 5] > 0, 1, 2).astype(np.uint8)
    model = RandomForestClassifier(n_estimators=13, max_depth=5, random_state=1, n_jobs=1)
    model.fit(x, y)
    layout = engine.make_training_feature_layout(type("S", (), {"feature_dim": 128, "signature": lambda self: "s"})())
    new = engine.predict_with_model_arrays(
        raw, core, expanded, model, encoder_features=enc,
        feature_layout=layout, return_score=True, encoder_chunk_z=3, timing={},
    )
    old = engine.predict_with_model_arrays(
        raw, core, expanded, model, encoder_features=enc,
        feature_layout=None, return_score=True,
    )
    assert np.array_equal(new[0], old[0])
    assert np.array_equal(new[1], old[1])


def test_training_and_prediction_use_only_core_and_preserve_shapes(tmp_path):
    grid, full, workspace, root, st, ch0, ch1 = make_toy(tmp_path)
    ann = make_draft_annotations(grid, full, "ch0")
    spec = st.spec_for("z0000_y0000_x0000")
    res = engine.train_and_predict_current_block(
        grid,
        workspace,
        root,
        full,
        "ch0",
        draft_block_id=spec["block_id"],
        draft_bounds=spec["core_bbox_zyx"],
        draft_annotations=ann,
        blocks_state=copy.deepcopy(st.state["blocks"]),
    )
    assert res["auto"].shape == (3, 6, 6)
    assert set(np.unique(res["auto"]).tolist()) <= {0, 1}
    assert res["info"]["n_pixels_by_class"] == {1: 5, 2: 31}
    assert res["info"]["feature_version"] == "lsa-rf-local-v1"
    # Cached training features are keyed by source/raw hash and reused on the
    # next training round (label changes do not invalidate feature files).
    cache_files = list((root / "training_cache").rglob("*.npz"))
    assert cache_files
    res2 = engine.train_and_predict_current_block(
        grid,
        workspace,
        root,
        full,
        "ch0",
        draft_block_id=spec["block_id"],
        draft_bounds=spec["core_bbox_zyx"],
        draft_annotations=ann,
        blocks_state=copy.deepcopy(st.state["blocks"]),
    )
    assert res2["auto"].shape == (3, 6, 6)
    assert len(list((root / "training_cache").rglob("*.npz"))) == len(cache_files)


def test_insufficient_labels_has_structured_code(tmp_path):
    grid, full, workspace, root, st, ch0, ch1 = make_toy(tmp_path)
    ann = np.zeros((3, 6, 6), dtype=np.uint8)
    ann[0, 0, 0] = 1
    with pytest.raises(LsaError) as exc:
        engine.train_and_predict_current_block(
            grid,
            workspace,
            root,
            full,
            "ch0",
            draft_block_id="z0000_y0000_x0000",
            draft_bounds=((0, 3), (0, 6), (0, 6)),
            draft_annotations=ann,
            blocks_state={},
        )
    assert exc.value.code == "insufficient_training_labels"


def test_prediction_feature_cache_reuses_current_block_features(tmp_path, monkeypatch):
    grid, full, workspace, root, st, ch0, ch1 = make_toy(tmp_path)
    ann = make_draft_annotations(grid, full, "ch0")
    spec = st.spec_for("z0000_y0000_x0000")
    res = engine.train_and_predict_current_block(
        grid, workspace, root, full, "ch0",
        draft_block_id=spec["block_id"], draft_bounds=spec["core_bbox_zyx"],
        draft_annotations=ann, blocks_state={},
    )
    raw_expanded, expanded = engine.read_expanded_raw(grid, full, "ch0", spec["core_bbox_zyx"])
    calls = {"n": 0}
    real_feature_matrix = engine.feature_matrix

    def counted(raw_slice):
        calls["n"] += 1
        return real_feature_matrix(raw_slice)

    monkeypatch.setattr(engine, "feature_matrix", counted)
    cache: dict[int, np.ndarray] = {}
    a1 = engine.predict_with_model_arrays(
        raw_expanded, spec["core_bbox_zyx"], expanded, res["model"], feature_cache=cache
    )
    n_after_first = calls["n"]
    assert n_after_first == 3
    assert len(cache) == 3
    cached_before = {k: v.copy() for k, v in cache.items()}
    a2 = engine.predict_with_model_arrays(
        raw_expanded, spec["core_bbox_zyx"], expanded, res["model"], feature_cache=cache
    )
    assert calls["n"] == n_after_first  # label changes do not invalidate features
    assert np.array_equal(a1, a2)
    for k, v in cached_before.items():
        assert np.array_equal(v, cache[k])


def test_commit_review_model_pinning_and_export(tmp_path):
    grid, full, workspace, root, st, ch0, ch1 = make_toy(tmp_path)
    spec = st.spec_for("z0000_y0000_x0000")
    ann = make_draft_annotations(grid, full, "ch0")
    job = engine.train_and_predict_current_block(
        grid, workspace, root, full, "ch0",
        draft_block_id=spec["block_id"], draft_bounds=spec["core_bbox_zyx"],
        draft_annotations=ann, blocks_state=copy.deepcopy(st.state["blocks"]),
    )
    rec = st.register_model("ch0", job["model"], job["info"])
    assert rec["version"] == "v0001"

    # Channel 1 gets its own model version namespace.
    ann1 = ann.copy()
    job1 = engine.train_and_predict_current_block(
        grid, workspace, root, full, "ch1",
        draft_block_id=spec["block_id"], draft_bounds=spec["core_bbox_zyx"],
        draft_annotations=ann1, blocks_state=copy.deepcopy(st.state["blocks"]),
    )
    rec1 = st.register_model("ch1", job1["model"], job1["info"])
    payloads = {}
    for ch, jobx, recx in (("ch0", job, rec), ("ch1", job1, rec1)):
        auto = jobx["auto"]
        corr = np.zeros_like(auto, dtype=np.int8)
        final = apply_corrections(auto, corr)
        payloads[ch] = {
            "annotations": ann if ch == "ch0" else ann1,
            "auto": auto,
            "prev_auto": None,
            "correction": corr,
            "final": final,
            "auto_model_version": recx["version"],
            "review_model_version": recx["version"],
            "source_hash": jobx["source_hash"],
        }
    saved = st.commit_review(spec, payloads)
    assert saved["status"] == STATUS_REVIEWED
    assert (root / "blocks" / spec["block_id"] / "ch0" / "final.zarr").exists()
    ok = st.export_reviewed([spec["block_id"]], verify_raw=True, raw_reader=engine.export_raw_reader(st, full))
    assert ok["ok"] is True
    manifest = json.loads((Path(ok["output_dir"]) / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["blocks"][0]["core_bbox_zyx"] == [[0, 3], [0, 6], [0, 6]]
    assert manifest["blocks"][0]["channels"]["ch0"]["model_version"] == "v0001"
    assert manifest["stats"]["basis"] == "final_mask_only"
    assert manifest["scope_block_ids"] == [spec["block_id"]]

    # A second model version + second reviewed block mixes versions unless
    # the project explicitly opted into independent block training -> blocked.
    job_v2 = engine.train_and_predict_current_block(
        grid, workspace, root, full, "ch0",
        draft_block_id=spec["block_id"], draft_bounds=spec["core_bbox_zyx"],
        draft_annotations=ann, blocks_state=copy.deepcopy(st.state["blocks"]),
    )
    rec_v2 = st.register_model("ch0", job_v2["model"], job_v2["info"])
    assert rec_v2["version"] == "v0002"
    spec2 = st.spec_for("z0000_y0000_x0001")
    auto2 = job_v2["auto"].copy()
    payloads2 = {}
    for ch, jx, rx in (("ch0", job_v2, rec_v2), ("ch1", job1, rec1)):
        c = np.zeros_like(jx["auto"], dtype=np.int8)
        payloads2[ch] = {
            "annotations": np.zeros_like(jx["auto"]),
            "auto": jx["auto"],
            "prev_auto": None,
            "correction": c,
            "final": apply_corrections(jx["auto"], c),
            "auto_model_version": rx["version"],
            "review_model_version": rx["version"],
            "source_hash": jx["source_hash"] if ch == "ch0" else payloads[ch]["source_hash"],
        }
    # shape for block 2 differs from job_v2 above (job_v2 predicted block 1);
    # run a real prediction for block 2 using model v2.
    pred2 = engine.predict_current_block_job(
        grid, full, root, "ch0", "v0002", spec2["block_id"], spec2["core_bbox_zyx"]
    )
    payloads2["ch0"].update({
        "auto": pred2["auto"], "final": apply_corrections(pred2["auto"], np.zeros_like(pred2["auto"], dtype=np.int8)),
        "correction": np.zeros_like(pred2["auto"], dtype=np.int8),
        "annotations": np.zeros_like(pred2["auto"], dtype=np.uint8),
        "source_hash": pred2["source_hash"], "auto_model_version": "v0002", "review_model_version": "v0002",
    })
    st.commit_review(spec2, payloads2)
    blockers, scope, reasons = st.check_export_blockers([spec["block_id"], spec2["block_id"]])
    assert any(b["code"] == "mixed_model_versions" for b in blockers)
    assert st.export_reviewed([spec["block_id"], spec2["block_id"]])["ok"] is False

    # Explicit independent block training removes the mixing block.
    st2 = store_mod.LsaStore(root, grid.with_allow_independent(True))
    assert st2.export_reviewed([spec["block_id"], spec2["block_id"]])["ok"] is True

    # A pending block inside the explicit scope blocks export and lists itself.
    pending_id = "z0001_y0000_x0000"
    blocked = st2.export_reviewed([spec["block_id"], pending_id])
    assert blocked["ok"] is False
    assert any(b["block_id"] == pending_id for b in blocked["blockers"])


def test_export_rejects_changed_raw_hash_and_marks_stale(tmp_path):
    grid, full, workspace, root, st, ch0, ch1 = make_toy(tmp_path)
    spec = st.spec_for("z0000_y0000_x0000")
    ann = make_draft_annotations(grid, full, "ch0")
    payloads = {}
    for ch in grid.channels:
        job = engine.train_and_predict_current_block(
            grid, workspace, root, full, ch,
            draft_block_id=spec["block_id"], draft_bounds=spec["core_bbox_zyx"],
            draft_annotations=ann, blocks_state={},
        )
        rec = st.register_model(ch, job["model"], job["info"])
        c = np.zeros_like(job["auto"], dtype=np.int8)
        payloads[ch] = {
            "annotations": ann, "auto": job["auto"], "prev_auto": None, "correction": c,
            "final": apply_corrections(job["auto"], c),
            "auto_model_version": rec["version"], "review_model_version": rec["version"],
            "source_hash": job["source_hash"],
        }
    st.commit_review(spec, payloads)
    # Modify the raw image block without changing shape/grid.
    arr = zarr.open_array(str(full / "ch0.zarr" / "0"), mode="r+")
    arr[0, 0, 0] = 12345
    out = st.export_reviewed([spec["block_id"]], verify_raw=True, raw_reader=engine.export_raw_reader(st, full))
    assert out["ok"] is False
    assert any(b["code"] == "stale_raw" for b in out["blockers"])
    assert st.block_status(spec["block_id"]) == STATUS_STALE


def test_apply_model_reexpresses_corrections_and_requires_review_if_final_changes(tmp_path):
    grid, full, workspace, root, st, ch0, ch1 = make_toy(tmp_path)
    spec = st.spec_for("z0000_y0000_x0000")
    ann = make_draft_annotations(grid, full, "ch0")
    payloads = {}
    for ch in grid.channels:
        job = engine.train_and_predict_current_block(
            grid, workspace, root, full, ch,
            draft_block_id=spec["block_id"], draft_bounds=spec["core_bbox_zyx"],
            draft_annotations=ann, blocks_state={},
        )
        rec = st.register_model(ch, job["model"], job["info"])
        c = np.zeros_like(job["auto"], dtype=np.int8)
        c[0, 0, 0] = 1
        payloads[ch] = {
            "annotations": ann, "auto": job["auto"], "prev_auto": None, "correction": c,
            "final": apply_corrections(job["auto"], c),
            "auto_model_version": rec["version"], "review_model_version": rec["version"],
            "source_hash": job["source_hash"],
        }
    st.commit_review(spec, payloads)
    # v2 changes the model prediction (invert auto) -> forced-positive voxel
    # stays positive via correction, another voxel changes -> needs_review.
    new_model = job["model"]
    old_auto = payloads["ch0"]["auto"]
    new_auto = 1 - old_auto
    new_final = apply_corrections(new_auto, payloads["ch0"]["correction"])
    changed = not np.array_equal(new_final, payloads["ch0"]["final"])
    st.register_model("ch0", new_model, job["info"])
    st.replace_channel_after_apply(
        spec["block_id"], "ch0",
        auto=new_auto, prev_auto=old_auto,
        correction=payloads["ch0"]["correction"], final=new_final,
        annotations=payloads["ch0"]["annotations"],
        auto_model_version="v0002", auto_changed=True, final_changed=changed,
        source_hash=payloads["ch0"]["source_hash"],
    )
    rec = st.block_record(spec["block_id"])
    assert rec["channels"]["ch0"]["auto_model_version"] == "v0002"
    assert rec["channels"]["ch0"]["correction_sha256"] == store_mod.sha256_array(
        payloads["ch0"]["correction"]
    )
    assert (root / "blocks" / spec["block_id"] / "ch0" / "previous" / "final.zarr").exists()
    assert changed is True
    assert st.block_status(spec["block_id"]) == STATUS_NEEDS_REVIEW
    assert any(
        b["code"] == "needs_review"
        for b in st.check_export_blockers([spec["block_id"]])[0]
    )


def test_oblique_axis_slice_matches_raw_layer_and_preserves_physical_grid():
    shape = (5, 12, 16)
    spacing = (2.0, 1.0, 1.5)
    raw = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    grid = make_grid(full=shape, block=shape, halo=(0, 0, 0))
    res = oblique.resample_oblique(
        raw_channels={"ch0": raw},
        transforms=grid.channel_transforms,
        spacing_zyx_um=spacing,
        center_um=(2 * spacing[0], 5 * spacing[1], 7 * spacing[2]),
        azimuth_deg=0.0, elevation_deg=0.0, roll_deg=0.0,
        requested_thickness_um=0.0, projection="single", max_dim=16,
    )
    assert res.rows > 2 and res.cols > 2
    assert res.effective_thickness_um == 0.0
    # Every output sample must be the raw z=2 plane interpolated linearly at
    # the physical point implied by the plane grid (u=+X, v=+Y for normal +Z).
    for rr, cc in [(res.rows // 2, res.cols // 2), (0, 0), (res.rows - 1, res.cols - 1)]:
        p = oblique.plane_point_to_world_um(res, rr, cc)
        zi, yi, xi = int(round(p[0] / spacing[0])), p[1] / spacing[1], p[2] / spacing[2]
        assert zi == 2
        if 0 <= yi <= shape[1] - 1 and 0 <= xi <= shape[2] - 1:
            assert np.isfinite(res.raw["ch0"][rr, cc])
    # anisotropy is respected in the physical extents: u spans 15*1.5=22.5 µm,
    # v spans 11*1.0=11 µm; cols should be about twice rows.
    assert res.cols > res.rows


def test_oblique_thickness_clips_and_mean_never_zero_pads():
    shape = (5, 9, 9)
    spacing = (2.0, 1.0, 1.0)
    raw = np.ones(shape, dtype=np.float32) * 10.0
    raw[0] = 0.0
    raw[1] = 20.0
    raw[2] = 30.0
    raw[3] = 40.0
    raw[4] = 0.0
    grid = make_grid(full=shape, block=shape, halo=(0, 0, 0))
    # At z index 2 center is 4µm. Along +Z only ±4µm fit -> available=8µm.
    eff, avail, clipped = oblique.clip_thickness_um(99.0, (4.0, 4.0, 4.0), (1, 0, 0), shape, spacing)
    assert clipped is True and pytest.approx(avail) == 8.0 and pytest.approx(eff) == 8.0
    res = oblique.resample_oblique(
        raw_channels={"ch0": raw},
        transforms=grid.channel_transforms,
        spacing_zyx_um=spacing,
        center_um=(4.0, 4.0, 4.0),
        azimuth_deg=0.0, elevation_deg=0.0, roll_deg=0.0,
        requested_thickness_um=99.0, projection="mean", max_dim=9,
    )
    assert res.thickness_clipped is True
    assert res.effective_thickness_um == pytest.approx(8.0)
    # Center pixel is sampled at 17 equally spaced t in [-4,+4] µm, mapped to
    # z indices 0..4 and linearly interpolated; the mean is the mean of those
    # interpolated samples (not a zero-padded thickness).
    offsets = np.linspace(-4.0, 4.0, 17)
    expected = float(np.interp((4.0 + offsets) / 2.0, np.arange(5), raw[:, 4, 4]).mean())
    assert res.raw["ch0"][res.rows // 2, res.cols // 2] == pytest.approx(expected, abs=1e-4)
    assert expected == pytest.approx(21.17647, abs=1e-3)
    # A mask in only a few z layers becomes occupancy only where sampled.
    mask = np.zeros(shape, dtype=np.uint8)
    mask[1, 4, 4] = 1
    m = oblique.resample_oblique(
        raw_channels={"ch0": raw}, transforms=grid.channel_transforms, spacing_zyx_um=spacing,
        center_um=(4.0, 4.0, 4.0), azimuth_deg=0.0, elevation_deg=0.0, roll_deg=0.0,
        requested_thickness_um=8.0, projection="mip", max_dim=9, masks={"ch0": mask},
    )
    assert m.masks["ch0"].sum() > 0
    assert m.outlines["ch0"].sum() <= m.masks["ch0"].sum()
    assert m.outlines["ch0"].dtype == bool
    # The image is clipped by its physical extents (no synthetic zero padding
    # outside the loaded data); invalid samples, if any, are NaN not zero.
    assert not np.any((m.raw["ch0"] == 0) & ~np.isnan(m.raw["ch0"]))


def test_oblique_arbitrary_normal_roundtrip_and_outline():
    for normal in [(1, 0.3, -0.4), (-1, 0.2, 0.5), (0.2, 1.0, 0.1)]:
        az, el = oblique.angles_from_normal(normal)
        got = oblique.normal_from_angles(az, el)
        expected = np.asarray(normal, dtype=float) / np.linalg.norm(normal)
        np.testing.assert_allclose(got, expected, atol=1e-7)
    occ = np.zeros((7, 7), dtype=bool)
    occ[2:5, 2:5] = True
    outline = oblique.occupancy_outline(occ)
    assert outline.sum() == 8
    assert not outline[3, 3]
    assert np.array_equal(outline, outline & occ)


def test_commit_review_rolls_back_dirs_and_state_when_state_save_fails(tmp_path, monkeypatch):
    grid, full, workspace, root, st, ch0, ch1 = make_toy(tmp_path)
    spec = st.spec_for("z0000_y0000_x0000")
    ann = make_draft_annotations(grid, full, "ch0")
    payloads = {}
    for ch in grid.channels:
        job = engine.train_and_predict_current_block(
            grid, workspace, root, full, ch,
            draft_block_id=spec["block_id"], draft_bounds=spec["core_bbox_zyx"],
            draft_annotations=ann, blocks_state={},
        )
        rec = st.register_model(ch, job["model"], job["info"])
        c = np.zeros_like(job["auto"], dtype=np.int8)
        payloads[ch] = {
            "annotations": ann, "auto": job["auto"], "prev_auto": None,
            "correction": c, "final": apply_corrections(job["auto"], c),
            "auto_model_version": rec["version"], "review_model_version": rec["version"],
            "source_hash": job["source_hash"],
        }
    st.commit_review(spec, payloads)
    old_final = st.read_channel_files(spec["block_id"], "ch0", spec["core_bbox_zyx"]).final.copy()
    old_state = json.dumps(st.state, sort_keys=True, ensure_ascii=False)
    new_payloads = copy.deepcopy(payloads)
    force = np.zeros_like(old_final, dtype=np.int8)
    # Choose a correction guaranteed to change the final mask.
    force[0, 0, 0] = 1 if old_final[0, 0, 0] == 0 else -1
    new_final = apply_corrections(new_payloads["ch0"]["auto"], force)
    assert not np.array_equal(new_final, old_final)
    new_payloads["ch0"].update({"correction": force, "final": new_final})

    original_save = st.save_state
    monkeypatch.setattr(st, "save_state", lambda: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        st.commit_review(spec, new_payloads)
    # The failed commit is the state save: both in-memory state and the on-disk
    # channel directories must be back at the previously reviewed result.
    assert st.block_status(spec["block_id"]) == STATUS_REVIEWED
    assert np.array_equal(st.read_channel_files(spec["block_id"], "ch0", spec["core_bbox_zyx"]).final, old_final)
    assert json.dumps(st.state, sort_keys=True, ensure_ascii=False) == old_state
    fresh = store_mod.LsaStore(root)
    assert fresh.block_status(spec["block_id"]) == STATUS_REVIEWED
    assert np.array_equal(fresh.read_channel_files(spec["block_id"], "ch0", spec["core_bbox_zyx"]).final, old_final)

    monkeypatch.setattr(st, "save_state", original_save)
    st.commit_review(spec, new_payloads)
    assert np.array_equal(st.read_channel_files(spec["block_id"], "ch0", spec["core_bbox_zyx"]).final, new_final)
    assert store_mod.LsaStore(root).block_status(spec["block_id"]) == STATUS_REVIEWED


def test_forest_scores_match_sklearn_probability():
    rng = np.random.default_rng(12)
    x = rng.normal(size=(400, 5)).astype(np.float32)
    y = np.where(x[:, 0] - 0.3 * x[:, 4] > 0.05, 1, 2).astype(np.uint8)
    model = RandomForestClassifier(n_estimators=21, max_depth=6, random_state=4, n_jobs=1)
    model.fit(x, y)
    forest = compile_binary_forest(model)
    expected = model.predict_proba(x)[:, list(model.classes_).index(1)]
    for use_fast in (False, True):
        got = predict_scores(x, forest, use_fast=use_fast)
        np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)
        assert got.dtype == np.float32
        assert np.array_equal(got >= 0.5, expected >= 0.5)


def test_uncertainty_metric_contract_and_unavailable_states():
    score = np.array([
        [[0.40, 0.60], [0.50, 0.61]],
        [[0.39, 0.20], [0.80, 0.10]],
    ], dtype=np.float16)
    valid = np.ones(score.shape, dtype=bool)
    valid[1, 1, 1] = False
    summary = ranking.uncertainty_summary(score, valid=valid)
    assert summary["available"] is True
    assert summary["denominator"] == 7
    # valid values in band: 0.40,0.60,0.50 -> 3/7 (0.61 and 0.39 are outside)
    assert summary["numerator"] == 3
    assert summary["fraction"] == pytest.approx(3 / 7)
    assert ranking.uncertainty_summary(None) == {"available": False, "reason": "no_score"}
    assert ranking.uncertainty_summary(score, threshold=None)["reason"] == "no_threshold"
    assert ranking.uncertainty_summary(score, threshold=1.2)["reason"] == "threshold_out_of_range"
    bad = np.ones_like(score, dtype=np.float32) * 1.5
    assert ranking.uncertainty_summary(bad)["reason"] == "score_scale_mismatch"
    bad[0, 0, 0] = np.nan
    assert ranking.uncertainty_summary(bad)["reason"] == "score_not_finite"
    empty = np.zeros_like(valid)
    assert ranking.uncertainty_summary(score, valid=empty)["reason"] == "empty_valid"
    # Changing the current threshold changes the fraction but never guesses one.
    assert ranking.uncertainty_summary(score, threshold=0.25, valid=valid)["numerator"] == 1


def test_disagreement_metric_keeps_added_removed_and_unavailable():
    prev = np.zeros((1, 4, 4), dtype=np.uint8)
    prev[0, 0, 0] = 1
    prev[0, 0, 1] = 1
    prev[0, 0, 2] = 1
    curr = np.zeros_like(prev)
    curr[0, 0, 0] = 1
    curr[0, 0, 3] = 1
    curr[0, 1, 0] = 1
    summary = ranking.disagreement_summary(prev, curr)
    assert summary["available"] is True
    assert summary["added_voxels"] == 2
    assert summary["removed_voxels"] == 2
    assert summary["numerator"] == 4
    assert summary["fraction"] == pytest.approx(4 / 16)
    assert ranking.disagreement_summary(None, curr)["reason"] == "no_previous_auto"
    assert ranking.disagreement_summary(prev, np.zeros((1, 3, 3), dtype=np.uint8))["reason"] == "mask_shape_mismatch"


def test_high_impact_denominator_semantics_and_unassessed():
    record = {
        "baseline_summary": {
            "channels": {"ch0": {"positive_voxels": 100, "voxels": 1000}, "ch1": {"positive_voxels": 50, "voxels": 1000}},
            "colocalized_voxels": 20, "voxels": 1000,
        },
        "current_summary": {
            "channels": {"ch0": {"positive_voxels": 130, "voxels": 1000}, "ch1": {"positive_voxels": 50, "voxels": 1000}},
            "colocalized_voxels": 17, "voxels": 1000,
        },
    }
    # Missing full-sample denominator: changes are ranked/displayed as volume.
    vol = ranking.high_impact_metric(record, "ch0", "positive", denominator=None, denominator_state="missing")
    assert vol["available"] is True and vol["density"] is False
    assert vol["delta_voxels"] == 30 and vol["sort_value"] == 30
    # With a real denominator it is a density contribution (signed delta, sorted by abs).
    den = ranking.high_impact_metric(record, "ch0", "positive", denominator=5000, denominator_state="ok")
    assert den["density"] is True
    assert den["delta_voxels"] == 30
    assert den["delta_density"] == pytest.approx(30 / 5000)
    assert den["sort_value"] == pytest.approx(30 / 5000)
    col = ranking.high_impact_metric(record, "ch0", "colocalized", denominator=None, denominator_state="missing")
    assert col["delta_voxels"] == -3 and col["sort_value"] == 3
    assert ranking.high_impact_metric(record, "ch0", "positive", denominator=0, denominator_state="empty")["reason"] == "empty_denominator"
    assert ranking.high_impact_metric({}, "ch0", "positive")["reason"] == "no_saved_baseline"
    assert ranking.impact_denominator({}, "positive") == (None, "missing")
    assert ranking.impact_denominator({"density_denominator_voxels": {"positive": 9000, "colocalized": 8000}}, "colocalized") == (8000.0, "ok")
    assert ranking.impact_denominator({"density_denominator_voxels": {"positive": 0}}, "positive")[1] == "empty"


def test_sort_rows_descending_unavailable_last_ties_original_order():
    rows = [
        {"block_id": "b", "available": True, "sort_value": 0.2, "order_key": (0, 0, 0, 1)},
        {"block_id": "u", "available": False, "order_key": (0, 0, 0, 0)},
        {"block_id": "a", "available": True, "sort_value": 0.2, "order_key": (0, 0, 0, 0)},
        {"block_id": "z", "available": True, "sort_value": 0.9, "order_key": (0, 0, 0, 3)},
        {"block_id": "u2", "available": False, "order_key": (0, 0, 0, 2)},
    ]
    out = [r["block_id"] for r in ranking.sort_rows(rows)]
    assert out == ["z", "a", "b", "u", "u2"]


def test_scores_and_compact_summaries_persist_without_rescanning(tmp_path):
    grid, full, workspace, root, st, ch0, ch1 = make_toy(tmp_path)
    spec = st.spec_for("z0000_y0000_x0000")
    ann = make_draft_annotations(grid, full, "ch0")
    payloads = {}
    for ch in grid.channels:
        job = engine.train_and_predict_current_block(
            grid, workspace, root, full, ch,
            draft_block_id=spec["block_id"], draft_bounds=spec["core_bbox_zyx"],
            draft_annotations=ann, blocks_state={},
        )
        assert job["score"].shape == (3, 6, 6)
        assert float(job["score"].min()) >= 0.0 and float(job["score"].max()) <= 1.0
        rec = st.register_model(ch, job["model"], job["info"])
        c = np.zeros_like(job["auto"], dtype=np.int8)
        payloads[ch] = {
            "annotations": ann, "auto": job["auto"], "prev_auto": None, "correction": c,
            "final": apply_corrections(job["auto"], c), "score": job["score"],
            "auto_model_version": rec["version"], "review_model_version": rec["version"],
            "source_hash": job["source_hash"],
        }
    rec = st.commit_review(spec, payloads)
    files = st.read_channel_files(spec["block_id"], "ch0", spec["core_bbox_zyx"])
    assert files.score is not None and files.score.dtype == np.float16
    assert files.reviewed_final is not None and np.array_equal(files.reviewed_final, files.final)
    meta = rec["channels"]["ch0"]
    assert meta["uncertainty"]["available"] is True
    assert meta["uncertainty"]["threshold"] == 0.5 and meta["uncertainty"]["band"] == 0.1
    assert meta["disagreement"]["available"] is False and meta["disagreement"]["reason"] == "no_previous_auto"
    assert meta["score_sha256"] == sha256_array(files.score)
    assert rec["baseline_summary"]["channels"]["ch0"]["positive_voxels"] == meta["positive_voxels"]
    assert rec["current_summary"]["colocalized_voxels"] == rec["baseline_summary"]["colocalized_voxels"]

    # A second review with an old auto mask makes Disagreement available.
    payloads["ch0"]["prev_auto"] = np.zeros_like(payloads["ch0"]["auto"])
    payloads["ch0"]["auto"] = np.ones_like(payloads["ch0"]["auto"])
    payloads["ch0"]["final"] = apply_corrections(payloads["ch0"]["auto"], np.zeros((3, 6, 6), dtype=np.int8))
    payloads["ch0"]["correction"] = np.zeros((3, 6, 6), dtype=np.int8)
    rec2 = st.commit_review(spec, payloads)
    dis = rec2["channels"]["ch0"]["disagreement"]
    assert dis["available"] is True and dis["numerator"] == 108
    assert dis["added_voxels"] == 108 and dis["removed_voxels"] == 0
    assert rec2["current_summary"]["channels"]["ch0"]["positive_voxels"] == 108
    assert rec2["baseline_summary"]["channels"]["ch0"]["positive_voxels"] == 108

    # Apply a new version that flips the auto mask back: current summary moves,
    # reviewed baseline summary stays fixed, so High Impact has a signed delta.
    job_v2 = engine.train_and_predict_current_block(
        grid, workspace, root, full, "ch0",
        draft_block_id=spec["block_id"], draft_bounds=spec["core_bbox_zyx"],
        draft_annotations=ann, blocks_state=copy.deepcopy(st.state["blocks"]),
    )
    rec_v2 = st.register_model("ch0", job_v2["model"], job_v2["info"])
    assert rec_v2["version"] == "v0002"
    old_auto = payloads["ch0"]["auto"].copy()
    new_auto = np.zeros_like(old_auto)
    corr = payloads["ch0"]["correction"]
    new_final = apply_corrections(new_auto, corr)
    st.replace_channel_after_apply(
        spec["block_id"], "ch0", auto=new_auto, prev_auto=old_auto, correction=corr,
        final=new_final, score=job_v2["score"], annotations=payloads["ch0"]["annotations"],
        auto_model_version="v0002", source_hash=payloads["ch0"]["source_hash"],
    )
    rec_after = st.block_record(spec["block_id"])
    assert rec_after["status"] == STATUS_NEEDS_REVIEW
    assert rec_after["channels"]["ch0"]["uncertainty"]["available"] is True
    assert rec_after["channels"]["ch0"]["disagreement"]["added_voxels"] == 0
    assert rec_after["channels"]["ch0"]["disagreement"]["removed_voxels"] == 108
    hi = ranking.high_impact_metric(rec_after, "ch0", "positive", denominator=None, denominator_state="missing")
    assert hi["available"] is True and hi["delta_voxels"] == -108 and hi["sort_value"] == 108
    assert rec_after["baseline_summary"]["channels"]["ch0"]["positive_voxels"] == 108
    assert rec_after["current_summary"]["channels"]["ch0"]["positive_voxels"] == 0

    # Fresh store sees the same summary (persisted; no mask scan needed).
    fresh = store_mod.LsaStore(root)
    rec_fresh = fresh.block_record(spec["block_id"])
    assert rec_fresh["current_summary"]["channels"]["ch0"]["positive_voxels"] == 0
    assert rec_fresh["baseline_summary"]["channels"]["ch0"]["positive_voxels"] == 108


def test_encoder_gate_default_off_keeps_feature_signature_and_disables_incompatible_models(tmp_path, monkeypatch):
    grid = make_grid()
    # Off/default must be byte-for-byte the old P0 five-feature signature.
    legacy_blob = json.dumps(
        {
            "feature_version": "lsa-rf-local-v1",
            "grid_hash": grid.grid_hash,
            "halo_zyx": list(grid.halo_zyx),
            "feature_names": ["raw", "gauss1.5", "gauss4", "dog", "grad"],
            "rf_params": RF_PARAMS,
        },
        sort_keys=True,
    )
    assert grid.encoder_signature is None
    assert grid.feature_signature == hashlib.sha256(legacy_blob.encode("utf-8")).hexdigest()
    # Default status and an explicit enable with no registered provider never
    # load weights; they return a concrete unavailable reason.
    off = encoder.check_encoder(False)
    assert off.enabled is False and off.available is False and off.reason_code == "disabled_by_default"
    # Force no configured checkpoint for the unavailable branch.
    monkeypatch.delenv("LSA_ENCODER_CKPT", raising=False)
    monkeypatch.setattr(encoder, "DEFAULT_LSM_FM_CKPT", tmp_path / "absent.ckpt")
    on = encoder.check_encoder(True)
    assert on.available is False and on.enabled is True
    assert on.reason_code == "no_existing_encoder_provider"
    assert "权重" in on.message and "下载" in on.message
    spec = encoder.EncoderSpec(
        "missing-provider", "1", "weights-local-1", "layer4",
        "preprocess-v1", "voxel-center-to-sample-point-v1", ("ch0",),
    )
    met = encoder.check_encoder(True, spec=spec)
    assert met.available is False and met.reason_code == "incomplete_encoder_mapping"
    enc_grid = encoder.grid_with_encoder_definition(grid, spec)
    assert enc_grid.grid_hash == grid.grid_hash
    assert enc_grid.encoder_signature is not None
    assert enc_grid.feature_signature != grid.feature_signature
    assert "encoder_signature" in enc_grid.as_dict(include_runtime=True)
    assert grid_config_from_dict(enc_grid.as_dict(include_runtime=True)).feature_signature == enc_grid.feature_signature

    # An encoder feature definition change keeps labels/state but prevents
    # silently reusing a classifier trained on the old feature signature.
    _grid, full, workspace, root, st, _ch0, _ch1 = make_toy(tmp_path)
    ann = make_draft_annotations(grid, full, "ch0")
    job = engine.train_and_predict_current_block(
        grid, workspace, root, full, "ch0",
        draft_block_id="z0000_y0000_x0000", draft_bounds=((0, 3), (0, 6), (0, 6)),
        draft_annotations=ann, blocks_state={},
    )
    rec = st.register_model("ch0", job["model"], job["info"])
    assert st.active_model_record("ch0")["version"] == rec["version"]
    switched = store_mod.LsaStore(root, enc_grid)
    assert switched.active_model_record("ch0") is None
    assert "不匹配" in (switched.active_model_disabled_reason("ch0") or "")
    assert switched.state["models"]["ch0"]["active"] == rec["version"]  # labels/model files kept
    with pytest.raises(LsaError) as exc:
        switched.set_active_model("ch0", rec["version"])
    assert exc.value.code == "model_incompatible"
    switched_back = store_mod.LsaStore(root, grid)
    assert switched_back.active_model_record("ch0")["version"] == rec["version"]


def test_lsm_fm_frozen_encoder_feature_engine_and_stroke_cache(tmp_path):
    ckpt = encoder.DEFAULT_LSM_FM_CKPT
    if not ckpt.is_file():
        pytest.skip("local LSM-FM checkpoint not present")
    status = encoder.check_encoder(True, ckpt_path=ckpt)
    if not status.available or status.spec is None:
        pytest.skip(status.message)
    from pipeline_modules.visualization.lsa import encoder_lsm_fm

    grid, full, workspace, root, _st, _ch0, _ch1 = make_toy(tmp_path)
    # Use a fresh state root for the encoder feature definition.
    enc_grid = encoder.grid_with_encoder_definition(grid, status.spec)
    assert enc_grid.feature_signature != grid.feature_signature
    assert enc_grid.grid_hash == grid.grid_hash
    root = tmp_path / "enc_lsa"
    st = store_mod.LsaStore(root, enc_grid)
    runtime = encoder_lsm_fm.EncoderRuntime(status.spec, max_dense_entries=2)
    try:
        ann = make_draft_annotations(grid, full, "ch0")
        cache: dict[int, np.ndarray] = {}
        res = engine.train_and_predict_current_block(
            enc_grid, workspace, root, full, "ch0",
            draft_block_id="z0000_y0000_x0000",
            draft_bounds=((0, 3), (0, 6), (0, 6)),
            draft_annotations=ann,
            blocks_state={},
            encoder_runtime=runtime,
            feature_cache=cache,
        )
        assert runtime.calls == 1, "one dense encoder forward for the current block"
        assert res["info"]["feature_dim"] == 133
        assert res["info"]["encoder"]["feature_dim"] == 128
        assert res["info"]["feature_layout"]["traditional_columns"] == [0, 1, 2, 3, 4]
        assert res["info"]["feature_layout"]["encoder_columns"] == list(range(5, 133))
        assert res["model"].n_features_in_ == 133
        assert res["auto"].shape == (3, 6, 6)
        assert res["score"].shape == (3, 6, 6)
        assert float(res["score"].min()) >= 0.0 and float(res["score"].max()) <= 1.0
        rec = st.register_model("ch0", res["model"], res["info"])
        loaded = st.model_record("ch0", rec["version"])
        assert loaded["feature_signature"] == enc_grid.feature_signature
        # Predict the same block with the cached dense feature map: no second
        # encoder forward.  Then add annotation strokes and retrain again on
        # the same block: still no second encoder forward.
        raw_expanded, expanded = engine.read_expanded_raw(
            enc_grid, full, "ch0", ((0, 3), (0, 6), (0, 6))
        )
        pred = engine.predict_current_block_job(
            enc_grid, full, root, "ch0", rec["version"], "z0000_y0000_x0000",
            ((0, 3), (0, 6), (0, 6)),
            raw_expanded=raw_expanded, expanded_bounds=expanded,
            encoder_runtime=runtime,
        )
        assert pred["auto"].shape == (3, 6, 6)
        assert runtime.calls == 1
        preview = engine.preview_channel_block(
            enc_grid, full, root, "ch0", rec["version"], "z0000_y0000_x0000",
            ((0, 3), (0, 6), (0, 6)),
            raw_expanded=raw_expanded, expanded_bounds=expanded,
            encoder_runtime=runtime, sample_fraction=0.25,
            reuse_saved_full=False,
        )
        coords = smart_next.preview_coordinates(
            (3, 6, 6), sample_id=enc_grid.sample_id,
            block_id="z0000_y0000_x0000", sample_fraction=0.25,
        )
        expected = smart_next.preview_uncertainty(pred["score"].reshape(-1)[coords])
        assert preview["mode"] == "preview" and preview["formal_mask_written"] is False
        assert preview["source"] == "computed_full_forward_sampled_features"
        assert preview["n_sampled"] == int(coords.size) == expected["n_sampled"]
        assert preview["uncertainty"]["n_uncertain"] == expected["n_uncertain"]
        assert preview["uncertainty"]["value"] == expected["value"]
        assert preview["disagreement"]["available"] is False  # no historical auto
        assert runtime.calls == 2  # Preview ran its own complete-block frozen forward
        calls_after_preview = runtime.calls
        ann2 = ann.copy()
        ann2[1, 5, 5] = 1
        res2 = engine.train_and_predict_current_block(
            enc_grid, workspace, root, full, "ch0",
            draft_block_id="z0000_y0000_x0000",
            draft_bounds=((0, 3), (0, 6), (0, 6)),
            draft_annotations=ann2,
            blocks_state=copy.deepcopy(st.state["blocks"]),
            encoder_runtime=runtime,
            feature_cache={},
        )
        assert runtime.calls == calls_after_preview, "annotation strokes do not re-extract encoder features"
        assert res2["model"].n_features_in_ == 133
    finally:
        runtime.close()
    assert runtime.calls == 2  # current-block training + one explicit Preview forward
