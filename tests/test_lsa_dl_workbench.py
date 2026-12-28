from __future__ import annotations

import hashlib
import shutil
import uuid
from pathlib import Path

import numpy as np
import pytest
import zarr

from pipeline_modules.visualization.lsa.core import GridConfig, default_transform, sha256_array
from pipeline_modules.visualization.lsa_dl import DeepWorkbench, WorkbenchError, TrainingCancelled


@pytest.fixture
def tmp_path():
    base = Path(__file__).resolve().parents[1] / "_tmp"
    base.mkdir(exist_ok=True)
    path = base / f"lsa_dl_test_{uuid.uuid4().hex[:8]}"
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _make_sample(tmp: Path):
    spacing = (2.0, 1.0, 1.0)
    grid = GridConfig(
        sample_id="dl-toy", full_shape_zyx=(24, 16, 16), block_shape_zyx=(8, 16, 16),
        spacing_zyx_um=spacing, channels=("ch0",), channel_transforms={"ch0": default_transform(spacing)},
        halo_zyx=(0, 0, 0),
    )
    full = tmp / "sample"
    rng = np.random.default_rng(11)
    raw = np.zeros((24, 16, 16), dtype=np.uint16)
    # three distinct tissue-like blobs, one per block
    for i in range(3):
        z0 = i * 8
        raw[z0 + 2 : z0 + 6, 4:12, 4:12] = 600 + 30 * i
    raw[:] += rng.integers(0, 20, raw.shape, dtype=np.uint16)
    arr = zarr.open_array(str(full / "ch0.zarr" / "0"), mode="w", shape=raw.shape, chunks=(8, 16, 16), dtype=raw.dtype)
    arr[:] = raw
    workspace = tmp / "annotation_workspace"
    workspace.mkdir()
    return full, workspace, grid


def _ann(i, shape=(8, 16, 16)):
    a = np.zeros(shape, dtype=np.uint8)
    # sparse but both classes present: positive blob + negative ring/background
    a[2:5, 5:10, 5:10] = 1
    a[2:5, 4, 4:11] = 2
    a[2:5, 10, 4:11] = 2
    a[2:5, 5:10, 4] = 2
    a[2:5, 5:10, 10] = 2
    if i == 2:
        a[2:5, 6:9, 6:9] = 1
    return a


def test_start_training_rejects_empty_or_negative_only_annotations_before_spawning_task(tmp_path):
    full, workspace, grid = _make_sample(tmp_path)
    wb = DeepWorkbench(workspace, full, grid=grid, device="cpu")
    rid = "z0000_y0000_x0000"
    wb.initialize_canvas([rid])
    with pytest.raises(WorkbenchError) as exc:
        wb.start_training(init_mode="scratch", epochs=1)
    assert exc.value.code == "no_annotations"
    assert wb._active_task is None
    only_negative = np.zeros((8, 16, 16), dtype=np.uint8)
    only_negative[2:5, 5:9, 5:9] = 2
    wb.set_annotations(rid, only_negative)
    with pytest.raises(WorkbenchError) as exc:
        wb.start_training(init_mode="scratch", epochs=1)
    assert exc.value.code == "need_positive"
    assert wb._active_task is None
    assert wb.state["versions"] == {} and wb.state["active_version"] is None


def test_start_training_accepts_positive_only_with_implicit_active_layer_background(tmp_path):
    pytest.importorskip("torch")
    full, workspace, grid = _make_sample(tmp_path)
    cfg = {
        "arch": {"channels": [4, 8], "strides": [2], "num_res_units": 1},
        "patch_zyx": [8, 16, 16], "epochs": 1, "patches_per_roi": 1,
    }
    wb = DeepWorkbench(workspace, full, grid=grid, model_config=cfg, device="cpu")
    rid = "z0000_y0000_x0000"
    wb.initialize_canvas([rid])
    only_positive = np.zeros((8, 16, 16), dtype=np.uint8)
    only_positive[2:5, 5:9, 5:9] = 1   # no explicit label-2 anywhere
    wb.set_annotations(rid, only_positive)
    task = wb.start_training(init_mode="scratch", epochs=1, patches_per_roi=1, learning_rate=1e-3)
    assert task.wait(60) and task.error is None
    task.raise_if_failed()
    assert wb.state["active_version"] == "v0001"
    meta = wb.state["versions"]["v0001"]
    assert meta["loss"] == "slice_active_focal_dice_v2"
    assert meta["model_config"]["z_smooth_weight"] == 0.3
    assert meta["epochs"] == 1 and meta["patches_per_roi"] == 1
    assert meta["learning_rate"] == 1e-3
    assert meta["annotations"][0]["positive"] == int((only_positive == 1).sum())


@pytest.mark.skipif(__import__("importlib").util.find_spec("torch") is None, reason="torch unavailable")
def test_three_roi_train_confirm_retrain_diff_rollback_roundtrip(tmp_path):
    full, workspace, grid = _make_sample(tmp_path)
    cfg = {
        "arch": {"channels": [4, 8], "strides": [2], "num_res_units": 1, "norm": "BATCH"},
        "lr": 1e-3, "patch_zyx": [8, 16, 16],
    }
    wb = DeepWorkbench(workspace, full, grid=grid, model_config=cfg, device="cpu")
    ids = ["z0000_y0000_x0000", "z0001_y0000_x0000", "z0002_y0000_x0000"]
    for i, rid in enumerate(ids):
        wb.add_roi(rid)
        wb.set_annotations(rid, _ann(i))
    # A one-epoch tiny U-Net version from scratch; frozen snapshot in version dir.
    seen = []
    v1 = wb.train_version(init_mode="scratch", epochs=1, progress=seen.append)
    assert wb.state["active_version"] == v1["version"] == "v0001"
    assert v1["parent"] is None and v1["init"]["init_mode"] == "scratch"
    assert (wb.root / "versions" / "v0001" / "model.pt").is_file()
    assert (wb.root / "versions" / "v0001" / "annotations" / f"{ids[0]}.zarr").is_dir()
    assert any(p.get("phase") == "done" for p in seen)

    # Full 3D predictions for A/B/C, then confirm B as the fixed reference.
    for rid in ids:
        wb.predict_roi("v0001", rid)
        assert wb.get_prediction("v0001", rid).shape == (8, 16, 16)
    ref1 = wb.confirm_reference(ids[1])
    assert ref1["revision"] == "r0001" and ref1["source_version"] == "v0001"
    ref_arr1 = wb.get_reference(ids[1])
    ref_sha1 = sha256_array(ref_arr1)
    with pytest.raises(WorkbenchError) as exc:
        wb.confirm_reference(ids[1])
    assert exc.value.code == "reference_exists"
    # Explicit update keeps old revision immutable and creates r0002.
    ref2 = wb.confirm_reference(ids[1], update=True)
    assert ref2["revision"] == "r0002"
    assert sha256_array(wb.get_reference(ids[1], "r0001")) == ref_sha1

    # Add a stroke to C and train v2; v1 snapshot remains unchanged, B reference unchanged.
    ann_c2 = _ann(2).copy()
    ann_c2[3, 4, 9] = 1
    wb.set_annotations(ids[2], ann_c2)
    v1_c_snapshot = np.array(zarr.open_array(str(wb.root / "versions" / "v0001" / "annotations" / f"{ids[2]}.zarr"), mode="r")[:])
    assert np.array_equal(v1_c_snapshot, _ann(2))
    v2 = wb.train_version(init_mode="scratch", epochs=1)
    assert v2["version"] == "v0002" and v2["parent"] == "v0001"
    v2_c_snapshot = np.array(zarr.open_array(str(wb.root / "versions" / "v0002" / "annotations" / f"{ids[2]}.zarr"), mode="r")[:])
    assert np.array_equal(v2_c_snapshot, ann_c2)
    assert np.array_equal(v1_c_snapshot, _ann(2))
    assert wb.state["references"][ids[1]]["current"] == "r0002"
    assert sha256_array(wb.get_reference(ids[1])) == ref_sha1
    # v2 full predictions + same-grid 3D diff against v2 reference.
    for rid in ids:
        wb.predict_roi("v0002", rid)
    cmp = wb.compare_to_reference(ids[1], "v0002", "r0002")
    pred = wb.get_prediction("v0002", ids[1])
    assert np.array_equal(cmp["added"], (pred > 0) & (ref_arr1 == 0))
    assert np.array_equal(cmp["removed"], (pred == 0) & (ref_arr1 > 0))
    assert cmp["diff"].shape == (8, 16, 16)

    # Edit A after v2 (must be saved as recoverable draft on rollback).
    changed_a = _ann(0).copy()
    changed_a[2, 6, 6] = 2
    wb.set_annotations(ids[0], changed_a)
    restored = wb.rollback()
    assert restored["active_version"] == "v0001"
    assert restored["draft_id"] == wb.state["drafts"][-1]["draft_id"]
    assert np.array_equal(wb.get_annotations(ids[0]), _ann(0))  # v1 snapshot restored
    draft_a = np.array(zarr.open_array(str(wb.root / "drafts" / restored["draft_id"] / "annotations" / f"{ids[0]}.zarr"), mode="r")[:])
    assert np.array_equal(draft_a, changed_a)  # no lost strokes
    assert np.array_equal(wb.get_reference(ids[1]), ref_arr1)  # refs survive rollback
    assert "v0002" in wb.state["versions"]

    # Reload from disk: active version/draft/reference survive; next training forks from v1.
    wb2 = DeepWorkbench(workspace, full, device="cpu", model_config=cfg)
    assert wb2.state["active_version"] == "v0001"
    assert wb2.state["drafts"][-1]["draft_id"] == restored["draft_id"]
    assert sha256_array(wb2.get_reference(ids[1])) == ref_sha1
    v3 = wb2.train_version(init_mode="scratch", epochs=1)
    assert v3["version"] == "v0003" and v3["parent"] == "v0001"
    assert "v0002" in wb2.state["versions"] and wb2.state["active_version"] == "v0003"

    # Restore draft after rollback (explicit action) without touching refs.
    wb2.restore_draft(restored["draft_id"])
    assert np.array_equal(wb2.get_annotations(ids[0]), changed_a)
    assert np.array_equal(wb2.get_reference(ids[1]), ref_arr1)


@pytest.mark.skipif(__import__("importlib").util.find_spec("torch") is None, reason="torch unavailable")
def test_cancel_and_pretrained_missing_leave_no_partial_version(tmp_path):
    full, workspace, grid = _make_sample(tmp_path)
    cfg = {"arch": {"channels": [4, 8], "strides": [2], "num_res_units": 1}, "patch_zyx": [8, 16, 16]}
    wb = DeepWorkbench(workspace, full, grid=grid, model_config=cfg, device="cpu")
    rid = "z0000_y0000_x0000"
    wb.add_roi(rid); wb.set_annotations(rid, _ann(0))
    with pytest.raises(WorkbenchError) as exc:
        wb.train_version(init_mode="pretrained", pretrained_path=tmp_path / "missing.ckpt", epochs=1)
    assert exc.value.code == "pretrained_missing"
    assert wb.state["versions"] == {} and wb.state["active_version"] is None
    cancel = __import__("threading").Event(); cancel.set()
    with pytest.raises(TrainingCancelled):
        wb.train_version(init_mode="scratch", epochs=2, cancel_event=cancel)
    assert wb.state["versions"] == {} and wb.state["active_version"] is None
    assert not any(p.is_dir() for p in (wb.root / "versions").iterdir())


@pytest.mark.skipif(__import__("importlib").util.find_spec("torch") is None, reason="torch unavailable")
def test_background_training_freezes_snapshot_reports_progress_and_stops(tmp_path):
    full, workspace, grid = _make_sample(tmp_path)
    cfg = {"arch": {"channels": [4, 8], "strides": [2], "num_res_units": 1}, "patch_zyx": [8, 16, 16], "lr": 1e-3}
    wb = DeepWorkbench(workspace, full, grid=grid, model_config=cfg, device="cpu")
    ids = ["z0000_y0000_x0000", "z0001_y0000_x0000", "z0002_y0000_x0000"]
    for i, rid in enumerate(ids):
        wb.add_roi(rid); wb.set_annotations(rid, _ann(i))
    task = wb.start_training(init_mode="scratch", epochs=2)
    # The task snapshot was frozen synchronously before start(); this late edit
    # must remain a working change waiting for the next training round.
    late = _ann(0).copy(); late[2, 5, 5] = 2
    wb.set_annotations(ids[0], late)
    with pytest.raises(WorkbenchError) as exc:
        wb.start_training(init_mode="scratch", epochs=1)
    assert exc.value.code == "training_running"
    assert task.wait(60), "background training did not finish"
    task.raise_if_failed()
    assert task.result and task.result["version"] == "v0001"
    assert task.progress().get("phase") == "done"
    snap = np.array(zarr.open_array(str(wb.root / "versions" / "v0001" / "annotations" / f"{ids[0]}.zarr"), mode="r")[:])
    assert np.array_equal(snap, _ann(0))
    assert np.array_equal(wb.get_annotations(ids[0]), late)
    assert not task.is_running()

    # Stop a long task: no partial version and the active v1 stays intact.
    task2 = wb.start_training(init_mode="scratch", epochs=30)
    task2.stop()
    assert task2.wait(60)
    assert task2.cancelled is True
    assert task2.result is None
    with pytest.raises(TrainingCancelled):
        task2.raise_if_failed()
    assert wb.state["active_version"] == "v0001"
    assert sorted(wb.state["versions"]) == ["v0001"]
    assert not (wb.root / "versions" / "v0002").exists()


def test_canvas_replace_moveout_restore_never_deletes_annotations_or_reference(tmp_path):
    full, workspace, grid = _make_sample(tmp_path)
    wb = DeepWorkbench(workspace, full, grid=grid, device="cpu")
    ids = ["z0000_y0000_x0000", "z0001_y0000_x0000", "z0002_y0000_x0000"]
    wb.initialize_canvas(ids)
    for i, rid in enumerate(ids):
        wb.set_annotations(rid, _ann(i))
    # A 4th legal block comes from a separate sample/grid slot; replace slot 1.
    grid2 = __import__("dataclasses").replace(grid, full_shape_zyx=(32, 16, 16))
    # Instead of changing grid mid-workbench, use repeated logical test by putting
    # an off-canvas saved annotation directly (simulates a previously displayed ROI).
    extra = "z0000_y0000_x0000"
    old = ids[1]
    before_ann = wb.get_annotations(old).copy()
    with pytest.raises(WorkbenchError) as exc:
        wb.replace_slot(1, ids[0])
    assert exc.value.code == "duplicate_roi"
    out = wb.move_out_slot(1)
    assert out == old and wb.state["canvas"][1] is None
    assert np.array_equal(wb.get_annotations(old), before_ann)  # not deleted
    assert wb.state["rois"][old]["displayed"] is False
    slot = wb.restore_saved_roi(old)
    assert slot == 1 and wb.state["canvas"][1] == old
    assert wb.state["rois"][old]["displayed"] is True
    assert np.array_equal(wb.get_annotations(old), before_ann)
    # No duplicate IDs in the canvas.
    with pytest.raises(WorkbenchError) as exc:
        wb.restore_saved_roi(old)
    assert exc.value.code == "duplicate_roi"


def test_real_foundation_pretrained_initialization_reports_exact_loaded_and_head(tmp_path):
    ckpt = Path(r"S:\Yifu_data\models\foundation\unet_image_text_best.ckpt")
    if not ckpt.is_file():
        pytest.skip("local foundation checkpoint unavailable")
    full, workspace, grid = _make_sample(tmp_path)
    wb = DeepWorkbench(workspace, full, grid=grid, device="cpu")
    model, info = wb._initialize_model("pretrained", ckpt, "cpu")
    assert info["init_mode"] == "pretrained"
    # The anti-checkerboard decoder replaces/reinitializes the transposed-conv
    # upsamplers, so those 8 parameter entries are deliberately not loaded.
    assert len(info["kept"]) == 134 and len(info["dropped"]) == 14
    assert len(info["reinitialized_upsample"]) == 8
    upsample_drops = [d for d in info["dropped"] if "upsampling" in d["reason"].lower()]
    head_drops = [d for d in info["dropped"] if d.get("reason") == "segmentation head reinitialized"]
    assert len(upsample_drops) == 8 and len(head_drops) == 6
    assert all(d["key"].startswith("model.2.") for d in head_drops)
    assert len(info["missing"]) == 14 and len(info["newly_initialized"]) == 14
    assert sum(p.numel() for p in model.parameters()) == 18_368_016


def test_interpolate_upsample_replaces_transposed_convs_but_legacy_config_survives(tmp_path):
    pytest.importorskip("torch")
    import torch
    arch = {"channels": [4, 8], "strides": [2], "num_res_units": 1}
    new_model = DeepWorkbench._model_from_config({"arch": arch, "upsample_mode": "interpolate_conv"}, device="cpu")
    old_model = DeepWorkbench._model_from_config({"arch": arch, "upsample_mode": "transposed"}, device="cpu")
    assert any(type(m) is torch.nn.ConvTranspose3d for m in old_model.modules())
    assert not any(type(m) is torch.nn.ConvTranspose3d for m in new_model.modules())
    replaced = [m for m in new_model.modules() if getattr(m, "is_interpolate_conv_upsample", False)]
    assert replaced and all(isinstance(m, torch.nn.ConvTranspose3d) for m in replaced)
    # Both variants preserve the same parameter keys/shapes so old version
    # checkpoints can still be loaded with their own stored architecture.
    assert old_model.state_dict().keys() == new_model.state_dict().keys()
    for key in old_model.state_dict():
        assert old_model.state_dict()[key].shape == new_model.state_dict()[key].shape


def test_old_version_uses_its_stored_decoder_and_new_arch_resets_weights_once(tmp_path):
    pytest.importorskip("torch")
    import torch
    full, workspace, grid = _make_sample(tmp_path)
    cfg = {
        "arch": {"channels": [4, 8], "strides": [2], "num_res_units": 1},
        "patch_zyx": [8, 16, 16], "epochs": 1, "patches_per_roi": 1,
        "upsample_mode": "transposed",
    }
    wb_old = DeepWorkbench(workspace, full, grid=grid, model_config=cfg, device="cpu")
    rid = "z0000_y0000_x0000"
    wb_old.initialize_canvas([rid]); wb_old.set_annotations(rid, _ann(0))
    wb_old.train_version(init_mode="scratch", epochs=1)
    # A new workbench with the new default must still load the legacy version
    # with the stored transposed decoder, not reinterpret its weights.
    wb_new = DeepWorkbench(workspace, full, grid=grid,
                           model_config={**cfg, "upsample_mode": "interpolate_conv"}, device="cpu")
    legacy = wb_new._load_model("v0001", "cpu")
    assert any(type(m) is torch.nn.ConvTranspose3d for m in legacy.modules())
    v2 = wb_new.train_version(init_mode="scratch", epochs=1)
    assert v2["parent"] == "v0001" and v2["branch_of"] is None
    assert v2["init"].get("architecture_reset_from") == "v0001"
    assert v2["init"].get("resumed_from") is None
    new_model = wb_new._load_model("v0002", "cpu")
    assert not any(type(m) is torch.nn.ConvTranspose3d for m in new_model.modules())
    assert any(getattr(m, "is_interpolate_conv_upsample", False) for m in new_model.modules())


def test_sparse_sampling_uses_multiple_patches_and_warm_start_continues_parent(tmp_path):
    pytest.importorskip("torch")
    import torch
    full, workspace, grid = _make_sample(tmp_path)
    cfg = {
        "arch": {"channels": [4, 8], "strides": [2], "num_res_units": 1},
        "patch_zyx": [8, 16, 16], "epochs": 1, "patches_per_roi": 2,
        "augment": True, "weight_decay": 0.0,
    }
    wb = DeepWorkbench(workspace, full, grid=grid, model_config=cfg, device="cpu")
    rid = "z0000_y0000_x0000"
    wb.initialize_canvas([rid])
    wb.set_annotations(rid, _ann(0))
    seen = []
    v1 = wb.train_version(init_mode="scratch", epochs=1, progress=seen.append, learning_rate=1e-3)
    assert seen[0]["steps"] == 2 and v1["init"].get("resumed_from") is None
    assert len(v1["init"].get("kept", [])) == 0
    state1 = torch.load(str(wb.root / "versions" / "v0001" / "model.pt"), map_location="cpu", weights_only=False)["model_state"]
    # With lr=0 the only way v0002 can equal trained v0001 is genuine
    # warm-starting from the active parent (not a fresh random init).
    v2 = wb.train_version(init_mode="scratch", epochs=1, learning_rate=0.0)
    assert v2["parent"] == "v0001" and v2["branch_of"] is None
    assert v2["init"].get("resumed_from") == "v0001"
    assert v2["init"].get("resume_mode") == "parent_weights_strict"
    state2 = torch.load(str(wb.root / "versions" / "v0002" / "model.pt"), map_location="cpu", weights_only=False)["model_state"]
    assert state1.keys() == state2.keys()
    # BatchNorm running buffers still update during a forward/backward pass;
    # all learned parameters must be exactly the trained parent's weights.
    buffer_suffixes = ("running_mean", "running_var", "num_batches_tracked")
    assert all(torch.equal(state1[k], state2[k]) for k in state1 if not k.endswith(buffer_suffixes))
    # Sparse anchor sampling actually picks both classes when both are present.
    rng = np.random.default_rng(7)
    pos = np.array([[0, 0, 0]]); neg = np.array([[1, 1, 1]])
    picks = [tuple(DeepWorkbench._pick_sparse_anchor(pos, neg, rng).tolist()) for _ in range(50)]
    assert (0, 0, 0) in picks and (1, 1, 1) in picks


def test_export_version_manifest_for_existing_batch_runner_no_state_change(tmp_path):
    full, workspace, grid = _make_sample(tmp_path)
    wb = DeepWorkbench(workspace, full, grid=grid, device="cpu",
                       model_config={"arch": {"channels": [4, 8], "strides": [2], "num_res_units": 1}, "patch_zyx": [8, 16, 16]})
    rid = "z0000_y0000_x0000"
    wb.add_roi(rid); wb.set_annotations(rid, _ann(0))
    wb.train_version(init_mode="scratch", epochs=1)
    before_active = wb.state["active_version"]
    out = tmp_path / "handoff_export"
    manifest = wb.export_version(out_dir=out)
    assert manifest["version"] == "v0001" and manifest["parent"] is None
    assert manifest["init"]["init_mode"] == "scratch" and manifest["channel"] == "ch0"
    assert manifest["model_config"]["threshold"] == 0.5
    assert manifest["preprocess"]["intensity"] == "percentile_1_99_per_volume_clip_0_1"
    assert manifest["references_recorded_not_overwritten"] == {}
    assert (out / "model.pt").is_file() and (out / "manifest.json").is_file() and (out / "meta.json").is_file()
    assert hashlib.sha256((out / "model.pt").read_bytes()).hexdigest() == manifest["weights"]["sha256"]
    assert wb.state["active_version"] == before_active  # export is read-only on training state


def test_prediction_cache_sidecar_tracks_context_padding_settings(tmp_path):
    pytest.importorskip("torch")
    import json
    full, workspace, grid = _make_sample(tmp_path)
    cfg = {
        "arch": {"channels": [4, 8], "strides": [2], "num_res_units": 1},
        "patch_zyx": [8, 16, 16], "epochs": 1, "patches_per_roi": 1,
    }
    wb = DeepWorkbench(workspace, full, grid=grid, model_config=cfg, device="cpu")
    rid = "z0000_y0000_x0000"
    wb.initialize_canvas([rid]); wb.set_annotations(rid, _ann(0))
    wb.train_version(init_mode="scratch", epochs=1)
    assert wb.prediction_cache_current("v0001", [rid]) is False
    wb.predict_roi("v0001", rid)
    assert wb.get_prediction("v0001", rid).shape == (8, 16, 16)
    assert wb.prediction_cache_current("v0001", [rid]) is True
    sidecar = wb._prediction_sidecar("v0001", rid)
    side = json.loads(sidecar.read_text(encoding="utf-8"))
    assert side["settings"]["protocol_version"] == 2
    assert side["settings"]["context_pad_zyx"] == [0, 0, 0]
    assert side["settings"]["context_pad_mode"] == "reflect"
    assert side["settings"]["full_z_window"] is False
    assert side["settings"]["bn_inference_mode"] == "batch"
    # An old prediction zarr without the sidecar is treated as stale and must
    # be recomputed, never silently used as if it had contextual padding.
    sidecar.unlink()
    assert wb.prediction_cache_current("v0001", [rid]) is False
    wb.predict_roi("v0001", rid)
    assert wb.prediction_cache_current("v0001", [rid]) is True
    # Experimental protocol-1 flags stored in older version metadata must not
    # reactivate the boundary-contaminating full-Z padding after code upgrade.
    legacy_cfg = {
        "inference_context_pad_zyx": [16, 0, 0],
        "inference_full_z_window": True,
    }
    migrated = DeepWorkbench._inference_settings(legacy_cfg)
    assert migrated["protocol_version"] == 2
    assert migrated["context_pad_zyx"] == [0, 0, 0]
    assert migrated["full_z_window"] is False
    assert migrated["bn_inference_mode"] == "batch"
    opt_in = DeepWorkbench._inference_settings({
        "inference_protocol_version": 2,
        "inference_context_pad_zyx": [4, 0, 0],
        "inference_full_z_window": True,
    })
    assert opt_in["context_pad_zyx"] == [4, 0, 0] and opt_in["full_z_window"] is True


def test_label_free_crops_on_active_layer_still_participate_in_background_loss(tmp_path):
    pytest.importorskip("torch")
    full, workspace, grid = _make_sample(tmp_path)
    cfg = {
        "arch": {"channels": [4, 8], "strides": [2], "num_res_units": 1},
        "patch_zyx": [8, 4, 4], "epochs": 1, "patches_per_roi": 32,
        "augment": False, "z_smooth_weight": 0.0,
    }
    wb = DeepWorkbench(workspace, full, grid=grid, model_config=cfg, device="cpu")
    rid = "z0000_y0000_x0000"
    wb.initialize_canvas([rid])
    arr = np.zeros((8, 16, 16), dtype=np.uint8)
    arr[3, 5, 5] = 1
    arr[3, 6, 6] = 2
    wb.set_annotations(rid, arr)
    seen = []
    wb.train_version(init_mode="scratch", epochs=1, progress=seen.append)
    # Every random crop of an active Z slice must count, even when that crop
    # happens not to contain any painted voxel (label-0 is still background).
    assert seen[0]["steps"] == 32


def test_reference_overlap_metrics_match_voxel_dice_and_iou(tmp_path):
    pytest.importorskip("torch")
    full, workspace, grid = _make_sample(tmp_path)
    cfg = {
        "arch": {"channels": [4, 8], "strides": [2], "num_res_units": 1},
        "patch_zyx": [8, 16, 16], "epochs": 1, "patches_per_roi": 1,
    }
    wb = DeepWorkbench(workspace, full, grid=grid, model_config=cfg, device="cpu")
    rid = "z0000_y0000_x0000"
    wb.initialize_canvas([rid])
    wb.set_annotations(rid, _ann(0))
    v = wb.train_version(init_mode="scratch", epochs=1)["version"]
    wb.predict_roi(v, rid)
    wb.confirm_reference(rid)
    same = wb.reference_overlap_metrics()
    assert same["roi_count"] == 1 and not same["missing"]
    assert np.isclose(same["dice_mean"], 1.0) and np.isclose(same["iou_mean"], 1.0)
    # Change one predicted foreground voxel to background, then compare the
    # metric with an explicit voxel-wise Dice/IoU calculation.
    pred = wb.get_prediction(v, rid).copy()
    fg = np.argwhere(pred > 0)[0]
    pred[tuple(fg)] = 0
    zarr.open_array(
        str(wb._version_dir(v) / "predictions" / f"{rid}.zarr"), mode="r+",
    )[:] = pred
    ref = wb.get_reference(rid) > 0
    p = pred > 0
    inter = int(np.count_nonzero(p & ref))
    expected_dice = 2.0 * inter / (int(p.sum()) + int(ref.sum()))
    expected_iou = inter / int(np.count_nonzero(p | ref))
    got = wb.reference_overlap_metrics(version=v, roi_ids=[rid])
    row = got["rois"][0]
    assert np.isclose(row["dice"], expected_dice) and np.isclose(row["iou"], expected_iou)
    assert np.isclose(got["dice_mean"], expected_dice) and np.isclose(got["iou_mean"], expected_iou)


def test_slice_activation_supervises_whole_active_layer_and_ignores_unpainted_layers():
    pytest.importorskip("torch")
    rng = np.random.default_rng(1)
    shape = (8, 16, 16)
    raw = rng.random(shape, dtype=np.float32)
    labels = np.zeros(shape, dtype=np.uint8)
    # Layer 2 has one positive and one hard-negative stroke; its unpainted
    # voxels become background. Layer 5 is a pure label-2 (negative) layer and
    # must also activate the whole layer's background. Other layers are ignore.
    labels[2, 2:4, 2:4] = 1
    labels[2, 9:11, 9:11] = 2
    labels[5, 1, 1] = 2
    active = np.any(labels > 0, axis=(1, 2))
    pos = np.argwhere(labels == 1)
    x, y, w = DeepWorkbench._crop_sparse_patch(
        raw, labels, pos, wanted=shape, factor=2, rng=rng, augment=False,
        active_slices=active,
    )
    assert y.shape == w.shape == shape
    assert np.all(w[2] == 1) and np.all(w[5] == 1)
    assert np.all(w[[0, 1, 3, 4, 6, 7]] == 0)
    # Zero-valued voxels on an active layer are weighted background, not ignore.
    assert labels[2, 7, 7] == 0 and w[2, 7, 7] == 1
    # Label 2 is background target when active (not a third class).
    assert w[5, 1, 1] == 1 and (y[5, 1, 1] == 2)
    target = (y == 1).astype(np.float32)
    assert target[5].sum() == 0 and target[2].sum() == 4
    # A hard-negative-only ROI has no positive anchors; random-crop fallback
    # must still work and return matching weight geometry.
    x2, y2, w2 = DeepWorkbench._crop_sparse_patch(
        raw, labels, np.argwhere(labels == 1)[:0], wanted=shape, factor=2,
        rng=np.random.default_rng(2), augment=True, active_slices=active,
    )
    assert x2.shape == y2.shape == w2.shape == shape
    assert set(np.unique(w2).tolist()) <= {0.0, 1.0}


def test_switching_init_mode_creates_new_branch_and_keeps_old_versions(tmp_path):
    full, workspace, grid = _make_sample(tmp_path)
    cfg = {"arch": {"channels": [4, 8], "strides": [2], "num_res_units": 1}, "patch_zyx": [8, 16, 16]}
    wb = DeepWorkbench(workspace, full, grid=grid, device="cpu", model_config=cfg)
    rid = "z0000_y0000_x0000"
    wb.add_roi(rid); wb.set_annotations(rid, _ann(0))
    v1 = wb.train_version(init_mode="scratch", epochs=1)
    assert v1["parent"] is None and v1["branch_of"] is None
    # Simulate an active version trained from pretrained initialization,
    # then switch to a scratch training: explicit new branch root.
    wb.state["versions"]["v0001"]["init"]["init_mode"] = "pretrained"
    v2 = wb.train_version(init_mode="scratch", epochs=1)
    assert v2["branch_of"] == "v0001" and v2["parent"] is None
    assert "v0001" in wb.state["versions"] and wb.state["active_version"] == "v0002"
    # Continuing on the same initialization mode stays on this new branch.
    v3 = wb.train_version(init_mode="scratch", epochs=1)
    assert v3["parent"] == "v0002" and v3["branch_of"] is None
    assert "v0001" in wb.state["versions"]
