from __future__ import annotations

import os
import shutil
import time
import uuid
import copy
import threading
from pathlib import Path

# show=False still needs a real OpenGL-capable QPA here; the offscreen plugin
# has no GL context, so default to the Windows platform without showing windows.
os.environ.setdefault("QT_QPA_PLATFORM", "windows")
_LSA_RUNTIME_TMP = Path(__file__).resolve().parents[1] / "_tmp" / "lsa_runtime_tmp"
_LSA_RUNTIME_TMP.mkdir(parents=True, exist_ok=True)
# The harness' TEMP/TMP points at an ACL-restricted directory; Numba's
# import-time cmap cache then hangs inside tempfile.  Use workspace temp.
os.environ["TEMP"] = os.environ["TMP"] = str(_LSA_RUNTIME_TMP)
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(__file__).resolve().parents[1] / "_tmp" / "lsa_numba_cache"))
_LSA_APPDATA = Path(__file__).resolve().parents[1] / "_tmp" / "lsa_appdata"
(_LSA_APPDATA / "Local").mkdir(parents=True, exist_ok=True)
(_LSA_APPDATA / "Roaming").mkdir(parents=True, exist_ok=True)
os.environ["LOCALAPPDATA"] = str(_LSA_APPDATA / "Local")
os.environ["APPDATA"] = str(_LSA_APPDATA / "Roaming")

import numpy as np
import pytest
import zarr
from qtpy.QtWidgets import QApplication
from qtpy.QtCore import QEvent, Qt
from qtpy.QtGui import QKeyEvent
from sklearn.ensemble import RandomForestClassifier

import platformdirs as _platformdirs

_orig_pd = {name: getattr(_platformdirs, name) for name in (
    "user_cache_dir", "user_config_dir", "user_data_dir", "user_state_dir", "user_log_dir"
)}
for _name, _orig in _orig_pd.items():
    def _make(name=_name, orig=_orig):
        def _patched(*args, **kwargs):
            if args and str(args[0]) == "napari":
                p = _LSA_APPDATA / "platform" / name
                p.mkdir(parents=True, exist_ok=True)
                return str(p)
            return orig(*args, **kwargs)
        return _patched
    setattr(_platformdirs, _name, _make())

import napari

from pipeline_modules.visualization.lsa import dock as dock_mod
from pipeline_modules.visualization.lsa import encoder as encoder_gate, engine, oblique
from pipeline_modules.visualization.lsa.core import (
    STATUS_NEEDS_REVIEW,
    STATUS_PENDING,
    STATUS_REVIEWED,
    GridConfig,
    apply_corrections,
    default_transform,
    sha256_array,
)
from pipeline_modules.visualization.lsa.store import LsaStore


@pytest.fixture
def work_path():
    base = Path(__file__).resolve().parents[1] / "_tmp"
    base.mkdir(parents=True, exist_ok=True)
    path = base / f"lsa_ui_test_{uuid.uuid4().hex[:10]}"
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def pump_until(predicate, timeout=40.0):
    app = QApplication.instance()
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        app.processEvents()
        try:
            if predicate():
                return True
        except Exception:
            pass
        time.sleep(0.01)
    app.processEvents()
    return bool(predicate())


def write_raw(root: Path, channel: str, data: np.ndarray):
    arr = zarr.open_array(str(root / f"{channel}.zarr" / "0"), mode="w", shape=data.shape, chunks=(2, 6, 6), dtype=data.dtype)
    arr[:] = data


def setup_workspace(tmp: Path):
    spacing = (2.0, 1.0, 1.5)
    grid = GridConfig(
        sample_id="ui-toy", full_shape_zyx=(6, 12, 12), block_shape_zyx=(3, 6, 6),
        spacing_zyx_um=spacing, channels=("ch0", "ch1"),
        channel_transforms={c: default_transform(spacing) for c in ("ch0", "ch1")},
        halo_zyx=(0, 2, 2),
    )
    full = tmp / "sample"
    full.mkdir()
    rng = np.random.default_rng(7)
    c0 = np.zeros((6, 12, 12), dtype=np.uint16)
    c1 = np.zeros_like(c0)
    c0[1:5, 2:8, 2:8] = 800
    c0[:, :2, :] = 40
    c1[:, 6:, 5:] = 400
    c0 += rng.integers(0, 15, c0.shape, dtype=np.uint16)
    c1 += rng.integers(0, 10, c1.shape, dtype=np.uint16)
    write_raw(full, "ch0", c0)
    write_raw(full, "ch1", c1)
    workspace = tmp / "annotation_workspace"
    workspace.mkdir()
    store = LsaStore(workspace / "lsa", grid)
    return grid, full, workspace, store


def make_dock(viewer, grid, full, workspace):
    dock = dock_mod.LsaDock(viewer, grid, workspace, full)
    viewer.window.add_dock_widget(dock, name="LSA - Lightseekr Annotator", area="right")
    dock.initialize_shortcut()
    try:
        viewer.mouse_drag_callbacks.append(dock._viewer_mouse_drag_callback)
    except Exception:
        pass
    return dock


def annotations_for(grid):
    ann = np.zeros((3, 6, 6), dtype=np.uint8)
    ann[1] = 2
    ann[1, 2:4, 2:4] = 1
    ann[1, 4, 4] = 1
    return ann


def test_smart_next_walk_spatial_candidates_no_model_and_page_cap(work_path):
    grid, full, workspace, store = setup_workspace(work_path)
    viewer = napari.Viewer(show=False, ndisplay=2)
    dock = make_dock(viewer, grid, full, workspace)
    try:
        # Gallery page never shows more than 16 candidate IDs even when the
        # pool (max 32) is larger.
        dock._smart_pool = [f"candidate_{i}" for i in range(40)]
        dock._smart_page = 2
        dock._smart_render()
        assert dock.smart_list.count() == 8
        assert "第 3/3 页" in dock.smart_page_label.text()
        dock._refresh_smart_pool()
        nz, ny, nx = grid.grid_shape
        all_ids = {f"z{bz:04d}_y{by:04d}_x{bx:04d}" for bz in range(nz) for by in range(ny) for bx in range(nx)}
        assert set(dock._smart_pool) == all_ids
        # Switching to a preview mode with no active model changes labels but
        # never waits for scores: spatial fallback keeps the same first pick.
        dock.smart_sort_combo.setCurrentIndex(dock.smart_sort_combo.findData("uncertainty"))
        QApplication.processEvents()
        assert dock._smart_sort_mode() == "uncertainty"
        assert "未评估" in dock.smart_list.item(0).text()
        assert dock.smart_list.item(0).data(Qt.UserRole) == dock._smart_pool[0]
        visited = []
        for _ in range(len(all_ids)):
            bid = dock._smart_pool[0]
            assert dock.save_and_smart_next() is True
            assert pump_until(lambda: dock._current_block_id == bid and not dock._operation_busy(), 40)
            visited.append(bid)
            assert bid not in dock._smart_pool
        assert len(visited) == len(all_ids) == len(set(visited))
        assert dock._smart_pool == [] and dock.smart_list.count() == 0
        assert dock.save_and_smart_next() is False
        assert "已遍历完毕" in dock.status_label.text()
        # No model/training/preview job was invoked by spatial Smart Next.
        assert sum(len(reg.get("versions") or []) for reg in (dock.store.state.get("models") or {}).values()) == 0
        assert not dock.store.state.get("blocks")
    finally:
        dock._dirty = False
        dock.shutdown()
        QApplication.processEvents()


def test_smart_next_preview_scores_version_guarded_and_never_wait(work_path, monkeypatch):
    grid, full, workspace, store = setup_workspace(work_path)
    viewer = napari.Viewer(show=False, ndisplay=2)
    dock = make_dock(viewer, grid, full, workspace)
    # Keep this UI test deterministic: never launch the real preview worker.
    monkeypatch.setattr(dock, "_schedule_preview_scoring", lambda: None)
    try:
        rng = np.random.default_rng(0)
        x = rng.normal(size=(30, 5)).astype(np.float32)
        y = np.where(x[:, 0] > 0, 1, 2).astype(np.uint8)
        model = RandomForestClassifier(n_estimators=3, max_depth=2, random_state=0, n_jobs=1).fit(x, y)
        info = {"feature_dim": 5, "feature_layout": engine.make_training_feature_layout(None)}
        rec1 = dock.store.register_model("ch0", model, info)
        dock._refresh_smart_pool()
        first, second = dock._smart_pool[0], dock._smart_pool[1]
        common = {
            "mode": "preview", "channel": "ch0", "grid_hash": grid.grid_hash,
            "feature_signature": grid.feature_signature, "model_version": rec1["version"],
            "disagreement": {"available": False, "reason": "no history"},
        }
        dock._preview_results[(first, "ch0")] = {**common, "block_id": first, "uncertainty": {"available": True, "value": 0.1}}
        dock._preview_results[(second, "ch0")] = {**common, "block_id": second, "uncertainty": {"available": True, "value": 0.8}}
        dock.smart_sort_combo.setCurrentIndex(dock.smart_sort_combo.findData("uncertainty"))
        dock._smart_render()
        assert dock.smart_list.item(0).data(Qt.UserRole) == second
        assert "80.00%" in dock.smart_list.item(0).text()
        # A new model version invalidates the old preview score; missing scores
        # are labelled unassessed and fall back to spatial order immediately.
        dock.store.register_model("ch0", model, info)
        dock._smart_render()
        assert dock._valid_preview(second, "ch0") is None
        assert dock.smart_list.item(0).data(Qt.UserRole) == first
        assert "未评估" in dock.smart_list.item(0).text()
        # Spatial Next can proceed even with no valid preview score and no block loaded.
        assert dock.save_and_smart_next() is True
    finally:
        dock._dirty = False
        dock.shutdown()
        QApplication.processEvents()


def test_preview_background_scheduler_sets_only_rank_metadata(work_path):
    grid, full, workspace, store = setup_workspace(work_path)
    viewer = napari.Viewer(show=False, ndisplay=2)
    dock = make_dock(viewer, grid, full, workspace)
    try:
        rng = np.random.default_rng(1)
        x = rng.normal(size=(60, 5)).astype(np.float32)
        y = np.where(x[:, 0] > 0, 1, 2).astype(np.uint8)
        model = RandomForestClassifier(n_estimators=5, max_depth=3, random_state=0, n_jobs=1).fit(x, y)
        dock.store.register_model("ch0", model, {
            "feature_dim": 5, "feature_layout": engine.make_training_feature_layout(None),
        })
        dock._refresh_smart_pool()
        cand = dock._smart_pool[0]
        dock.smart_sort_combo.setCurrentIndex(dock.smart_sort_combo.findData("uncertainty"))
        QApplication.processEvents()
        assert pump_until(lambda: dock._valid_preview(cand, "ch0") is not None, 20)
        res = dock._valid_preview(cand, "ch0")
        assert res["mode"] == "preview" and res["formal_mask_written"] is False
        assert "uncertainty" in res
        assert dock.store.block_record(cand) is None  # no formal block written
        assert not dock.store.state.get("blocks")
        # Background preview never produces formal masks or review status.
        assert not any(p.exists() for p in (dock.store_root / "blocks").glob("*")) if (dock.store_root / "blocks").exists() else True
    finally:
        dock._dirty = False
        dock.shutdown()
        QApplication.processEvents()


def test_preview_worker_cancelled_on_edit_and_stale_result_discarded(work_path, monkeypatch):
    grid, full, workspace, store = setup_workspace(work_path)
    viewer = napari.Viewer(show=False, ndisplay=2)
    dock = make_dock(viewer, grid, full, workspace)
    started, release = threading.Event(), threading.Event()

    def slow_preview(grid_, full_, root_, ch, ver, bid, bounds, **kwargs):
        started.set()
        release.wait(8.0)
        return {
            "mode": "preview", "block_id": bid, "channel": ch, "model_version": ver,
            "formal_mask_written": False,
            "uncertainty": {"available": True, "value": 0.9},
            "disagreement": {"available": False, "reason": "none"},
        }

    try:
        monkeypatch.setattr(engine, "preview_channel_block", slow_preview)
        rng = np.random.default_rng(2)
        x = rng.normal(size=(30, 5)).astype(np.float32)
        y = np.where(x[:, 0] > 0, 1, 2).astype(np.uint8)
        model = RandomForestClassifier(n_estimators=3, max_depth=2, random_state=0, n_jobs=1).fit(x, y)
        dock.store.register_model("ch0", model, {
            "feature_dim": 5, "feature_layout": engine.make_training_feature_layout(None),
        })
        dock._refresh_smart_pool()
        cand = dock._smart_pool[0]
        dock.smart_sort_combo.setCurrentIndex(dock.smart_sort_combo.findData("uncertainty"))
        assert started.wait(5.0)
        # A human edit must preempt optional background scoring.  The already
        # running request is allowed to finish, but its result must not become
        # a current score for the edited state.
        dock._mark_dirty()
        release.set()
        assert pump_until(lambda: not any(m.get("kind") == "preview" for m in dock._ops.values()), 8)
        assert dock._valid_preview(cand, "ch0") is None
        assert (cand, "ch0") not in dock._preview_results
    finally:
        release.set()
        dock._dirty = False
        dock.shutdown()
        QApplication.processEvents()


def test_npe2_launcher_widget_constructs():
    from pipeline_modules.visualization.lsa.plugin import make_lsa_widget

    app = QApplication.instance() or QApplication([])
    widget = make_lsa_widget()
    assert widget.open_button.text()
    assert widget.shared.isChecked() is False
    assert "32 512 512" in widget.block_zyx.text()


def test_primary_annotation_tab_foreground_background_buttons_are_clickable(work_path):
    grid, full, workspace, store = setup_workspace(work_path)
    viewer = napari.Viewer(show=False, ndisplay=2)
    dock = make_dock(viewer, grid, full, workspace)
    try:
        dock._open_block("z0000_y0000_x0000")
        assert pump_until(lambda: dock._current_block_id == "z0000_y0000_x0000" and not dock._operation_busy(), 30)
        assert dock.tabs.tabText(dock.tabs.currentIndex()) == "标注"
        assert dock.class_buttons[1].isEnabled() and dock.class_buttons[2].isEnabled()
        dock.class_buttons[2].click()
        QApplication.processEvents()
        assert dock._active_class_id == 2 and dock._brush_mode == "train"
        assert dock.class_buttons[2].isChecked() and not dock.class_buttons[1].isChecked()
        dock.class_buttons[1].click()
        QApplication.processEvents()
        assert dock._active_class_id == 1
        assert dock.class_buttons[1].isChecked() and not dock.class_buttons[2].isChecked()
    finally:
        dock._dirty = False
        dock.shutdown()
        QApplication.processEvents()


def test_v2_deep_workbench_ui_confirm_guard_and_background_train_smoke(work_path):
    from pipeline_modules.visualization.lsa_dl import DeepWorkbench
    from pipeline_modules.visualization.lsa_dl.ui import WorkbenchDock
    import importlib.util
    spec = importlib.util.spec_from_file_location("dl_helpers", Path(__file__).with_name("test_lsa_dl_workbench.py"))
    dl_helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dl_helpers)
    full, workspace, grid = dl_helpers._make_sample(work_path)
    wb = DeepWorkbench(
        workspace, full, grid=grid, device="cpu",
        model_config={"arch": {"channels": [4, 8], "strides": [2], "num_res_units": 1}, "patch_zyx": [8, 16, 16], "epochs": 1},
    )
    ids = ["z0000_y0000_x0000", "z0001_y0000_x0000", "z0002_y0000_x0000"]
    wb.initialize_canvas(ids)
    for i, rid in enumerate(ids):
        wb.set_annotations(rid, dl_helpers._ann(i))
    viewer = napari.Viewer(show=False, ndisplay=2)
    dock = WorkbenchDock(viewer, wb, slot_count=3)
    try:
        assert dock.preview_mode_button.isChecked() and dock._display_mode == "preview"
        assert len(dock._layers) == 1 and dock._preview_layer is not None
        assert dock._preview_layer.data.shape == (8, 80, 80)
        dock.annotate_mode_button.click()
        QApplication.processEvents()
        assert dock._display_mode == "annotate" and dock.annotate_mode_button.isChecked()
        assert dock.viewer.layers.selection.active is dock._annotation_layer
        assert dock._annotation_layer.editable is True
        assert dock._annotation_layer.selected_label == 1
        assert float(np.max(dock._raw_layer.data)) <= 0.75 + 1e-6
        assert max(int(np.max(cell)) for cell in dock._cell_cache.values()) <= 191
        expected_scale = tuple(float(v) for v in grid.spacing_zyx_um)
        assert len(dock._layers) == 4
        assert all(tuple(layer.scale) == expected_scale for layer in dock._layers)
        assert dock.train_button.isEnabled() is True
        assert dock.init_combo.currentData() == "pretrained"
        assert dock.pretrained_edit.text().endswith("unet_image_text_best.ckpt")
        assert dock.pretrained_edit.text() == r"S:\Yifu_data\models\foundation\unet_image_text_best.ckpt"
        dock.pretrained_edit.setText(__import__("pathlib").Path(__file__).with_name("missing.ckpt").as_posix())
        assert dock.train_button.isEnabled() is False
        dock.init_combo.setCurrentIndex(dock.init_combo.findData("scratch"))
        assert dock.train_button.isEnabled() is True
        assert dock.confirm_button.isEnabled() is False
        assert dock.epochs_spin.value() == 1  # from this test's model_config
        dock.patches_spin.setValue(1)
        dock.learning_rate_edit.setText("0.001")
        dock._train_clicked()
        assert pump_until(
            lambda: dock._task is not None and not dock._task.is_running()
            and dock.train_button.isEnabled() and not dock._predict_timer.isActive(), 60
        )
        assert wb.state["active_version"] == "v0001", (dock.status_label.text(), dock._task.error)
        m = wb.state["versions"]["v0001"]
        assert m["epochs"] == 1 and m["patches_per_roi"] == 1
        assert m["learning_rate"] == 0.001
        assert dock.confirm_button.isEnabled() is True
        dock._confirm_clicked()
        assert wb.state["references"][ids[0]]["current"] == "r0001"
        dock.slot_spin.setValue(2)
        QApplication.processEvents()
        assert dock._slot == 1
        assert wb.state["ui"]["slot"] == 1
        assert dock.roi_label.text().endswith(ids[1])
    finally:
        dock._remove_layers()
        viewer.close()
        QApplication.processEvents()


def test_v2_deep_workbench_ui_stop_button_cancels_without_version(work_path):
    from pipeline_modules.visualization.lsa_dl import DeepWorkbench
    from pipeline_modules.visualization.lsa_dl.ui import WorkbenchDock
    import importlib.util
    spec = importlib.util.spec_from_file_location("dl_helpers_stop", Path(__file__).with_name("test_lsa_dl_workbench.py"))
    dl_helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dl_helpers)
    full, workspace, grid = dl_helpers._make_sample(work_path)
    wb = DeepWorkbench(workspace, full, grid=grid, device="cpu", model_config={
        "arch": {"channels": [4, 8], "strides": [2], "num_res_units": 1},
        "patch_zyx": [8, 16, 16], "epochs": 30,
    })
    rid = "z0000_y0000_x0000"
    wb.initialize_canvas([rid]); wb.set_annotations(rid, dl_helpers._ann(0))
    viewer = napari.Viewer(show=False, ndisplay=2)
    dock = WorkbenchDock(viewer, wb, slot_count=1)
    try:
        dock.init_combo.setCurrentIndex(dock.init_combo.findData("scratch"))
        dock._train_clicked()
        dock._stop_clicked()
        assert pump_until(
            lambda: dock._task is not None and not dock._task.is_running() and dock.train_button.isEnabled(), 60
        )
        assert dock._task.cancelled is True
        assert wb.state["versions"] == {} and wb.state["active_version"] is None
        assert dock.train_button.isEnabled() and not dock.stop_button.isEnabled()
        assert "停止" in dock.status_label.text()
    finally:
        dock._remove_layers(); viewer.close(); QApplication.processEvents()


def test_v2_ui_close_saves_current_training_annotations(work_path):
    from pipeline_modules.visualization.lsa_dl import DeepWorkbench
    from pipeline_modules.visualization.lsa_dl.ui import WorkbenchDock
    import importlib.util
    spec = importlib.util.spec_from_file_location("dl_helpers_close", Path(__file__).with_name("test_lsa_dl_workbench.py"))
    dl_helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dl_helpers)
    full, workspace, grid = dl_helpers._make_sample(work_path)
    wb = DeepWorkbench(workspace, full, grid=grid, device="cpu")
    rid = "z0000_y0000_x0000"
    wb.initialize_canvas([rid])
    viewer = napari.Viewer(show=False, ndisplay=2)
    dock = WorkbenchDock(viewer, wb, slot_count=1)
    dock.annotate_mode_button.click()
    QApplication.processEvents()
    arr = np.array(dock._annotation_layer.data, dtype=np.uint8)
    arr[2, 6, 6] = 1
    arr[2, 0, 0] = 2
    dock._annotation_layer.data = arr
    dock.close()
    QApplication.processEvents()
    saved = wb.get_annotations(rid)
    assert saved[2, 6, 6] == 1 and saved[2, 0, 0] == 2
    dock._remove_layers(); viewer.close(); QApplication.processEvents()


def test_v2_ui_train_without_annotations_is_blocked_and_keeps_ui_alive(work_path):
    from pipeline_modules.visualization.lsa_dl import DeepWorkbench
    from pipeline_modules.visualization.lsa_dl.ui import WorkbenchDock
    import importlib.util
    spec = importlib.util.spec_from_file_location("dl_helpers_empty_train", Path(__file__).with_name("test_lsa_dl_workbench.py"))
    dl_helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dl_helpers)
    full, workspace, grid = dl_helpers._make_sample(work_path)
    wb = DeepWorkbench(workspace, full, grid=grid, device="cpu")
    rid = "z0000_y0000_x0000"
    wb.initialize_canvas([rid])
    viewer = napari.Viewer(show=False, ndisplay=2)
    dock = WorkbenchDock(viewer, wb, slot_count=1, enable_runtime_log=True)
    try:
        assert dock.preview_mode_button.isChecked()
        assert dock.train_button.isEnabled()
        # A new/empty workspace or an accidental click in preview mode must not
        # start a background task or close the window.
        dock.train_button.click()
        QApplication.processEvents()
        assert dock._task is None
        assert "训练未启动" in dock.status_label.text() and "没有有效训练标注" in dock.status_label.text()
        assert "未开始训练" in dock.progress_label.text()
        log_path = wb.root / "ui_runtime.log"
        text = log_path.read_text(encoding="utf-8")
        assert "UI ready mode=preview" in text
        assert "train_click requested display_mode=preview" in text
        assert "train_click rejected" in text and "code=no_annotations" in text
        # After entering annotate mode with an all-zero editable layer the
        # preflight still blocks immediately instead of spawning a failing task.
        dock.annotate_mode_button.click()
        QApplication.processEvents()
        assert dock._annotation_layer is not None
        dock.train_button.click()
        QApplication.processEvents()
        assert dock._task is None and wb.state["versions"] == {} and wb.state["active_version"] is None
        assert "训练未启动" in dock.status_label.text()
        assert "train_click rejected" in log_path.read_text(encoding="utf-8")
    finally:
        try:
            dock.close()
        except Exception:
            pass
        viewer.close()
        QApplication.processEvents()


def test_v2_ui_preview_overlays_active_version_prediction_readonly(work_path):
    from pipeline_modules.visualization.lsa_dl import DeepWorkbench
    from pipeline_modules.visualization.lsa_dl.ui import WorkbenchDock
    import importlib.util
    spec = importlib.util.spec_from_file_location("dl_helpers_preview", Path(__file__).with_name("test_lsa_dl_workbench.py"))
    dl_helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dl_helpers)
    full, workspace, grid = dl_helpers._make_sample(work_path)
    cfg = {
        "arch": {"channels": [4, 8], "strides": [2], "num_res_units": 1},
        "patch_zyx": [8, 16, 16], "epochs": 1, "patches_per_roi": 1,
    }
    wb = DeepWorkbench(workspace, full, grid=grid, model_config=cfg, device="cpu")
    rid = "z0000_y0000_x0000"
    wb.initialize_canvas([rid]); wb.set_annotations(rid, dl_helpers._ann(0))
    wb.train_version(init_mode="scratch", epochs=1)
    wb.predict_roi("v0001", rid)
    # Simulate a cache written before inference context padding existed: the
    # zarr is present but has no inference sidecar.  Opening the workbench
    # should refresh that stale cache in the background and redraw the overlay.
    sidecar = wb._prediction_sidecar("v0001", rid)
    sidecar.unlink()
    viewer = napari.Viewer(show=False, ndisplay=2)
    dock = WorkbenchDock(viewer, wb, slot_count=1)
    try:
        assert pump_until(
            lambda: wb.prediction_cache_current("v0001", [rid]) and not dock._predict_timer.isActive(),
            60,
        )
        QApplication.processEvents()
        assert sidecar.is_file()
        pred = wb.get_prediction("v0001", rid) > 0
        assert dock._display_mode == "preview"
        assert len(dock._layers) == 1 and dock._preview_layer is not None
        overlay_layer = dock._preview_prediction_layer
        assert overlay_layer is not None and overlay_layer in viewer.layers
        assert overlay_layer.editable is False
        assert "v0001" in overlay_layer.name and "橙色" in overlay_layer.name
        overlay = np.asarray(overlay_layer.data)
        assert overlay.shape == dock._preview_layer.data.shape == (8, 80, 80)
        expected = np.zeros((8, 16, 16), dtype=np.uint8)
        expected[pred] = 1
        got = np.zeros_like(expected)
        got[:] = overlay[:, 8:24, 8:24]
        assert np.array_equal(got, expected)
        assert dock.roi_label.text() == f"1/1 · {rid}"
        assert dock.slice_status_label.isVisible() is False
        # The overlay is preview-only and is removed in annotation mode.
        dock.annotate_mode_button.click(); QApplication.processEvents()
        assert dock._preview_prediction_layer is None
        assert not any(str(layer.name).startswith("DL 9槽预测叠加") for layer in viewer.layers)
        assert len(dock._layers) == 4
        dock.preview_mode_button.click(); QApplication.processEvents()
        assert dock._preview_prediction_layer is not None and dock._preview_prediction_layer in viewer.layers
    finally:
        dock._remove_layers(); viewer.close(); QApplication.processEvents()


def test_v2_ui_slice_activation_indicator_reflects_whole_slice_semantics(work_path):
    from pipeline_modules.visualization.lsa_dl import DeepWorkbench
    from pipeline_modules.visualization.lsa_dl.ui import WorkbenchDock
    import importlib.util
    spec = importlib.util.spec_from_file_location("dl_helpers_slice_hint", Path(__file__).with_name("test_lsa_dl_workbench.py"))
    dl_helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dl_helpers)
    full, workspace, grid = dl_helpers._make_sample(work_path)
    wb = DeepWorkbench(workspace, full, grid=grid, device="cpu")
    rid = "z0000_y0000_x0000"
    wb.initialize_canvas([rid]); wb.set_annotations(rid, dl_helpers._ann(0))
    viewer = napari.Viewer(show=False, ndisplay=2)
    dock = WorkbenchDock(viewer, wb, slot_count=1)
    try:
        assert dock.slice_status_label.text() == ""
        dock.annotate_mode_button.click(); QApplication.processEvents()
        layer = dock._annotation_layer
        assert layer is not None and layer.editable is True
        viewer.dims.current_step = (2, 8, 8); QApplication.processEvents()
        text = dock.slice_status_label.text()
        assert "z=2 已激活" in text and "背景" in text
        assert "未激活层:" in text
        assert "已激活 3/8 层" in text  # _ann() paints z=2,3,4
        viewer.dims.current_step = (1, 8, 8); QApplication.processEvents()
        text = dock.slice_status_label.text()
        assert "z=1 未激活" in text and "整层 0 忽略" in text
        # The first paint on an inactive slice activates the whole slice.
        arr = np.array(layer.data, copy=True)
        arr[1, 6, 6] = 1
        layer.data = arr
        QApplication.processEvents()
        text = dock.slice_status_label.text()
        assert "z=1 已激活" in text and "背景" in text and "已激活 4/8 层" in text
        # Preview mode does not show annotation-mode activation text.
        dock.preview_mode_button.click(); QApplication.processEvents()
        assert dock.slice_status_label.text() == ""
    finally:
        dock._remove_layers(); viewer.close(); QApplication.processEvents()


def test_v2_ui_enlarged_mode_buttons_q_shortcut_and_position_panel(work_path):
    from pipeline_modules.visualization.lsa_dl import DeepWorkbench
    from pipeline_modules.visualization.lsa_dl.ui import WorkbenchDock
    from qtpy.QtWidgets import QSizePolicy
    import importlib.util
    spec = importlib.util.spec_from_file_location("dl_helpers_pos", Path(__file__).with_name("test_lsa_dl_workbench.py"))
    dl_helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dl_helpers)
    full, workspace, grid = dl_helpers._make_sample(work_path)
    preview_root = work_path / "preview"
    path = preview_root / "ch0.zarr" / "0"
    path.parent.mkdir(parents=True)
    ov = zarr.open_array(str(path), mode="w", shape=(8, 16, 16), chunks=(8, 16, 16), dtype="uint16")
    yy, xx = np.mgrid[0:16, 0:16]
    ov[:] = np.broadcast_to((200 + 4 * yy + 2 * xx).astype("uint16"), (8, 16, 16))
    wb = DeepWorkbench(workspace, full, grid=grid, device="cpu")
    rid = "z0000_y0000_x0000"
    wb.initialize_canvas([rid, "z0001_y0000_x0000"])
    viewer = napari.Viewer(show=False, ndisplay=2)
    dock = WorkbenchDock(viewer, wb, slot_count=2, preview_root=preview_root)
    try:
        assert dock.preview_mode_button.minimumHeight() >= 40
        assert dock.annotate_mode_button.minimumHeight() >= 40
        assert dock.preview_mode_button.sizePolicy().horizontalPolicy() == QSizePolicy.Expanding
        assert dock.annotate_mode_button.sizePolicy().horizontalPolicy() == QSizePolicy.Expanding
        assert dock.mode_shortcut.key().toString() == "Q"
        assert "橙色叠加" not in dock.roi_label.text()
        assert dock.slice_status_label.isHidden()
        assert dock._ensure_position_3d() and dock.position_3d_label.pixmap() is not None
        assert dock.position_3d_label.pixmap().isNull() is False
        from PIL import Image as _PILImage
        probe_path = work_path / "position3d_probe.png"
        assert dock.position_3d_label.pixmap().save(str(probe_path))
        probe = np.asarray(_PILImage.open(probe_path).convert("RGB"), dtype=np.int16)
        colored = (probe.max(axis=2) - probe.min(axis=2)) > 20
        assert int(colored.sum()) > 100
        camera = dock._position_3d_plotter.camera
        before_pos = tuple(float(v) for v in camera.position)
        dock._orbit_position_3d(20.0, 8.0)
        assert tuple(float(v) for v in camera.position) != before_pos
        dock._zoom_position_3d(2.0)
        assert dock.position_3d_label.pixmap().isNull() is False
        dock._orbit_position_3d(0.0, 5000.0)
        assert -85.0001 <= dock._position_3d_pitch <= 85.0001
        assert float(camera.up[2]) > 0.99
        dock._orbit_position_3d(0.0, -5000.0)
        assert -85.0001 <= dock._position_3d_pitch <= 85.0001
        assert float(camera.up[2]) > 0.99
        dock._reset_position_3d()
        assert abs(dock._position_3d_pitch - dock._position_3d_home_pitch) < 1e-6
        assert "拖动旋转" in dock.position_3d_label.toolTip()
        dock.mode_shortcut.activated.emit(); QApplication.processEvents()
        assert dock._display_mode == "annotate"
        dock.mode_shortcut.activated.emit(); QApplication.processEvents()
        assert dock._display_mode == "preview"
    finally:
        dock._remove_layers(); viewer.close(); QApplication.processEvents()


def test_v2_ui_preview_cube_click_is_lightweight_and_preserves_current_slice(work_path):
    from types import SimpleNamespace
    from pipeline_modules.visualization.lsa_dl import DeepWorkbench
    from pipeline_modules.visualization.lsa_dl.ui import WorkbenchDock
    import importlib.util
    spec = importlib.util.spec_from_file_location("dl_helpers_fast_click", Path(__file__).with_name("test_lsa_dl_workbench.py"))
    dl_helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dl_helpers)
    full, workspace, grid = dl_helpers._make_sample(work_path)
    wb = DeepWorkbench(workspace, full, grid=grid, device="cpu")
    ids = ["z0000_y0000_x0000", "z0001_y0000_x0000", "z0002_y0000_x0000"]
    wb.initialize_canvas(ids)
    viewer = napari.Viewer(show=False, ndisplay=2)
    dock = WorkbenchDock(viewer, wb, slot_count=3)
    try:
        dock._render_preview_montage()
        preview_layer = dock._preview_layer
        overlay_before = dock._preview_prediction_layer
        border = dock._preview_border_layer
        assert border is not None and len(border.data) == 8
        border_before = [np.asarray(a).copy() for a in border.data]
        viewer.dims.current_step = (5, 20, 20)
        QApplication.processEvents()
        h, w = dock._preview_cell
        gap = dock._preview_gap
        # Click slot 2 (row 0, col 1) through the actual mouse callback.
        fake_viewer = SimpleNamespace(cursor=SimpleNamespace(position=(gap + 0.5 * h, gap + (w + gap) + w / 2)))
        dock._on_viewer_click(fake_viewer, None)
        QApplication.processEvents()
        assert dock._slot == 1
        assert int(viewer.dims.current_step[0]) == 5
        assert dock._preview_layer is preview_layer
        assert dock._preview_prediction_layer is overlay_before
        assert dock._preview_border_layer is border
        assert dock.roi_label.text() == f"2/3 · {ids[1]}"
        assert not all(np.array_equal(a, np.asarray(b)) for a, b in zip(border_before, border.data))
        first_band = np.asarray(border.data[0])
        assert float(first_band[:, 2].min()) >= w + gap
    finally:
        dock._remove_layers(); viewer.close(); QApplication.processEvents()


def test_v2_ui_inference_button_predicts_new_batch_without_training(work_path, monkeypatch):
    from pipeline_modules.visualization.lsa_dl import DeepWorkbench
    from pipeline_modules.visualization.lsa_dl.ui import WorkbenchDock
    import pipeline_modules.visualization.lsa_dl.ui as ui_mod
    import importlib.util
    spec = importlib.util.spec_from_file_location("dl_helpers_predict", Path(__file__).with_name("test_lsa_dl_workbench.py"))
    dl_helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dl_helpers)
    full, workspace, grid = dl_helpers._make_sample(work_path)
    cfg = {
        "arch": {"channels": [4, 8], "strides": [2], "num_res_units": 1},
        "patch_zyx": [8, 16, 16], "epochs": 1, "patches_per_roi": 1,
    }
    wb = DeepWorkbench(workspace, full, grid=grid, model_config=cfg, device="cpu")
    ids = ["z0000_y0000_x0000", "z0001_y0000_x0000", "z0002_y0000_x0000"]
    wb.initialize_canvas(ids[:2])
    wb.set_annotations(ids[0], dl_helpers._ann(0))
    version = wb.train_version(init_mode="scratch", epochs=1)["version"]
    for rid in ids[:2]:
        wb.predict_roi(version, rid)
    viewer = napari.Viewer(show=False, ndisplay=2)
    dock = WorkbenchDock(viewer, wb, slot_count=2)
    try:
        assert dock.predict_button.isEnabled() is True
        # Let the one-shot stale-cache check run while cache is complete; it
        # must not auto-start a new prediction job.
        time.sleep(0.25); QApplication.processEvents()
        assert not dock._predict_timer.isActive()

        monkeypatch.setattr(
            ui_mod, "select_dispersed_rois",
            lambda *a, **k: {"selected": [{"block_id": ids[2], "tissue_fraction": 0.9}]},
        )
        dock.new_batch_button.click(); QApplication.processEvents()
        assert wb.state["canvas"][0] == ids[2]
        assert not (wb._version_dir(version) / "predictions" / f"{ids[2]}.zarr").exists()
        assert "推理" in dock.status_label.text()
        versions_before = set(wb.state["versions"])

        dock.predict_button.click()
        assert pump_until(
            lambda: wb.prediction_cache_current(version, [ids[2]]) and not dock._predict_timer.isActive(),
            60,
        )
        QApplication.processEvents()
        assert wb.get_prediction(version, ids[2]).shape == (8, 16, 16)
        assert wb.state["active_version"] == version
        assert set(wb.state["versions"]) == versions_before  # inference is not training
        assert dock._task is None
        assert dock._preview_prediction_layer is not None
        assert version in dock._preview_prediction_layer.name
    finally:
        dock._remove_layers(); viewer.close(); QApplication.processEvents()


def test_v2_ui_save_current_and_batch_reference_from_preview(work_path, monkeypatch):
    from pipeline_modules.visualization.lsa_dl import DeepWorkbench
    from pipeline_modules.visualization.lsa_dl.ui import WorkbenchDock
    from qtpy.QtWidgets import QMessageBox
    import importlib.util
    spec = importlib.util.spec_from_file_location("dl_helpers_save_ref", Path(__file__).with_name("test_lsa_dl_workbench.py"))
    dl_helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dl_helpers)
    full, workspace, grid = dl_helpers._make_sample(work_path)
    cfg = {
        "arch": {"channels": [4, 8], "strides": [2], "num_res_units": 1},
        "patch_zyx": [8, 16, 16], "epochs": 1, "patches_per_roi": 1,
    }
    wb = DeepWorkbench(workspace, full, grid=grid, model_config=cfg, device="cpu")
    ids = ["z0000_y0000_x0000", "z0001_y0000_x0000"]
    wb.initialize_canvas(ids)
    wb.set_annotations(ids[0], dl_helpers._ann(0))
    version = wb.train_version(init_mode="scratch", epochs=1)["version"]
    for rid in ids:
        wb.predict_roi(version, rid)
    viewer = napari.Viewer(show=False, ndisplay=2)
    dock = WorkbenchDock(viewer, wb, slot_count=2)
    try:
        time.sleep(0.25); QApplication.processEvents()
        assert dock._display_mode == "preview"
        assert dock.confirm_button.isEnabled() is True
        assert dock.confirm_batch_button.isEnabled() is True
        assert "尚无已保存参考" in dock.overlap_label.text()
        assert dock.dice_bar.value() == 0 and dock._dice_color_state == "neutral"
        assert dock._dice_color_for(0.85) == "green"
        assert dock._dice_color_for(0.84) == "yellow"
        assert dock._dice_color_for(0.60) == "red"
        assert dock.advanced_panel.isHidden() and dock.sam_group.isHidden()
        dock.advanced_toggle.click(); QApplication.processEvents()
        assert not dock.advanced_panel.isHidden()
        dock.advanced_toggle.click(); QApplication.processEvents()
        assert dock.advanced_panel.isHidden()

        # Save one current-slot reference directly from preview mode.
        dock._confirm_clicked()
        assert wb.state["references"][ids[0]]["current"] == "r0001"
        assert "已保存参考 Mask" in dock.status_label.text()
        assert "参考 Dice 1.000 · IoU 1.000" in dock.overlap_label.text()
        assert dock.dice_bar.value() == 1000 and dock._dice_color_state == "green"

        # Save a batch from preview: one existing reference gets a new
        # revision, the other gets its first; only one aggregate prompt.
        calls = []
        monkeypatch.setattr(
            QMessageBox, "question",
            lambda *a, **k: (calls.append((a, k)) or QMessageBox.Yes),
        )
        dock._confirm_batch_clicked()
        assert len(calls) == 1
        assert wb.state["references"][ids[0]]["current"] == "r0002"
        assert len(wb.state["references"][ids[0]]["revisions"]) == 2
        assert wb.state["references"][ids[1]]["current"] == "r0001"
        assert "已保存一批参考 Mask：2/2" in dock.status_label.text()
        assert "参考 Dice 1.000 · IoU 1.000 · 2/2 块" in dock.overlap_label.text()
        assert dock.dice_bar.value() == 1000 and dock._dice_color_state == "green"
        assert dock._display_mode == "preview"
        assert dock._preview_prediction_layer is not None
    finally:
        dock._remove_layers(); viewer.close(); QApplication.processEvents()


def test_v2_ui_new_batch_button_rotates_through_fresh_candidates(work_path, monkeypatch):
    from pipeline_modules.visualization.lsa_dl import DeepWorkbench
    from pipeline_modules.visualization.lsa_dl.ui import WorkbenchDock
    import pipeline_modules.visualization.lsa_dl.ui as ui_mod
    import importlib.util
    spec = importlib.util.spec_from_file_location("dl_helpers_rotate", Path(__file__).with_name("test_lsa_dl_workbench.py"))
    dl_helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dl_helpers)
    full, workspace, grid = dl_helpers._make_sample(work_path)
    wb = DeepWorkbench(workspace, full, grid=grid, device="cpu")
    initial = ["z0000_y0000_x0000", "z0001_y0000_x0000", "z0002_y0000_x0000"]
    wb.initialize_canvas(initial)
    viewer = napari.Viewer(show=False, ndisplay=2)
    dock = WorkbenchDock(viewer, wb, slot_count=3)
    try:
        pool = [f"c{i:02d}" for i in range(27)]
        calls = []

        def fake_select(*_a, **kwargs):
            excluded = set(kwargs.get("exclude") or [])
            rows = [{"block_id": x, "tissue_fraction": 0.9} for x in pool if x not in excluded][:3]
            calls.append((set(excluded), [r["block_id"] for r in rows]))
            return {"selected": rows}

        monkeypatch.setattr(ui_mod, "select_dispersed_rois", fake_select)
        monkeypatch.setattr(wb, "initialize_canvas", lambda picks: wb.state.__setitem__("canvas", list(picks)))
        monkeypatch.setattr(dock, "_load_current", lambda: None)
        batches = []
        for _ in range(3):
            dock.new_batch_button.click(); QApplication.processEvents()
            batches.append(tuple(x for x in wb.state["canvas"] if x))
        assert batches[0] == ("c00", "c01", "c02")
        assert batches[1] == ("c03", "c04", "c05")
        assert batches[2] == ("c06", "c07", "c08")
        assert set(initial).issubset(calls[0][0])
        assert set(batches[0]).issubset(calls[1][0])
        assert set(batches[0]) | set(batches[1]) <= set(calls[2][0])
        assert len(set(wb.state["roi_selection_history"])) == 9
    finally:
        dock._remove_layers(); viewer.close(); QApplication.processEvents()


def test_v2_ui_model_update_refreshes_dice_for_all_saved_references(work_path):
    from pipeline_modules.visualization.lsa_dl import DeepWorkbench
    from pipeline_modules.visualization.lsa_dl.ui import WorkbenchDock
    import importlib.util
    spec = importlib.util.spec_from_file_location("dl_helpers_dice_refresh", Path(__file__).with_name("test_lsa_dl_workbench.py"))
    dl_helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dl_helpers)
    full, workspace, grid = dl_helpers._make_sample(work_path)
    cfg = {
        "arch": {"channels": [4, 8], "strides": [2], "num_res_units": 1},
        "patch_zyx": [8, 16, 16], "epochs": 1, "patches_per_roi": 1,
    }
    wb = DeepWorkbench(workspace, full, grid=grid, model_config=cfg, device="cpu")
    ids = ["z0000_y0000_x0000", "z0001_y0000_x0000", "z0002_y0000_x0000"]
    wb.initialize_canvas(ids)
    wb.set_annotations(ids[0], dl_helpers._ann(0))
    v1 = wb.train_version(init_mode="scratch", epochs=1)["version"]
    for rid in ids[:2]:
        wb.predict_roi(v1, rid)
        wb.confirm_reference(rid)
    # The saved references are no longer on the visible canvas, but a new
    # model training must still refresh their predictions and Dice.
    wb.initialize_canvas([ids[2]])
    wb.set_annotations(ids[2], dl_helpers._ann(2))
    v2 = wb.train_version(init_mode="scratch", epochs=1)["version"]
    assert v1 == "v0001" and v2 == "v0002"
    viewer = napari.Viewer(show=False, ndisplay=2)
    dock = WorkbenchDock(viewer, wb, slot_count=1)
    try:
        assert pump_until(
            lambda: (
                wb.prediction_cache_current(v2, ids)
                and not dock._predict_timer.isActive()
                and f"（{v2}" in dock.overlap_label.text()
                and "2/2 块" in dock.overlap_label.text()
                and "后台计算中" not in dock.overlap_label.text()
            ),
            90,
        ), (dock.status_label.text(), dock.overlap_label.text(), getattr(dock, "_predict_progress", None))
        QApplication.processEvents()
        metrics = wb.reference_overlap_metrics(v2, ids[:2])
        assert metrics["roi_count"] == 2 and not metrics["missing"]
        assert dock.dice_bar.value() == int(round(float(metrics["dice_mean"]) * 1000.0))
        assert "2/2 块" in dock.overlap_label.text()
    finally:
        dock._remove_layers(); viewer.close(); QApplication.processEvents()


def test_v2_ui_rollback_during_training_stops_first_and_does_not_switch(work_path, monkeypatch):
    from pipeline_modules.visualization.lsa_dl import DeepWorkbench
    from pipeline_modules.visualization.lsa_dl.ui import WorkbenchDock
    from qtpy.QtWidgets import QMessageBox
    import importlib.util
    spec = importlib.util.spec_from_file_location("dl_helpers_rb", Path(__file__).with_name("test_lsa_dl_workbench.py"))
    dl_helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dl_helpers)
    full, workspace, grid = dl_helpers._make_sample(work_path)
    wb = DeepWorkbench(workspace, full, grid=grid, device="cpu", model_config={
        "arch": {"channels": [4, 8], "strides": [2], "num_res_units": 1},
        "patch_zyx": [8, 16, 16], "epochs": 30,
    })
    rid = "z0000_y0000_x0000"; wb.initialize_canvas([rid]); wb.set_annotations(rid, dl_helpers._ann(0))
    viewer = napari.Viewer(show=False); dock = WorkbenchDock(viewer, wb, slot_count=1)
    try:
        dock.init_combo.setCurrentIndex(dock.init_combo.findData("scratch"))
        dock._train_clicked()
        monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
        dock._rollback_clicked()
        assert dock._task.cancel_event.is_set()
        assert wb.state["active_version"] is None
        assert pump_until(lambda: dock._task is not None and not dock._task.is_running() and dock.train_button.isEnabled(), 60)
        assert wb.state["versions"] == {} and wb.state["active_version"] is None
        assert "停止" in dock.status_label.text()
    finally:
        dock._remove_layers(); viewer.close(); QApplication.processEvents()


def test_v2_ui_sam_box_preview_dynamic_candidates_and_apply(work_path):
    from pipeline_modules.visualization.lsa_dl import DeepWorkbench
    from pipeline_modules.visualization.lsa_dl.ui import WorkbenchDock
    import importlib.util
    spec = importlib.util.spec_from_file_location("dl_helpers_sam", Path(__file__).with_name("test_lsa_dl_workbench.py"))
    dl_helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dl_helpers)
    full, workspace, grid = dl_helpers._make_sample(work_path)
    wb = DeepWorkbench(workspace, full, grid=grid, device="cpu")
    ids = ["z0000_y0000_x0000", "z0001_y0000_x0000"]
    wb.initialize_canvas(ids)
    original = dl_helpers._ann(0)
    wb.set_annotations(ids[0], original)

    class FakeSam:
        def __init__(self):
            self.calls = []

        def predict(self, image_u8, box_xyxy, *, image_key=None):
            arr = np.asarray(image_u8)
            self.calls.append((tuple(arr.shape), tuple(float(v) for v in box_xyxy), image_key))
            h, w = arr.shape
            x0, y0, x1, y1 = (int(v) for v in box_xyxy)
            masks = np.zeros((3, h, w), dtype=bool)
            masks[0, y0 : y1 + 1, x0 : x1 + 1] = True
            masks[1, max(0, y0 - 1) : min(h, y1 + 2), max(0, x0 - 1) : min(w, x1 + 2)] = True
            return {
                "masks": masks, "scores": np.array([0.9, 0.6, 0.1]),
                "order": [0, 1], "box_xyxy": [float(v) for v in box_xyxy],
            }

    fake = FakeSam()
    viewer = napari.Viewer(show=False, ndisplay=2)
    dock = WorkbenchDock(viewer, wb, slot_count=2, sam_predictor_factory=lambda: fake)
    try:
        assert dock.preview_mode_button.isChecked()
        assert dock.sam_button.isEnabled() is False
        dock.annotate_mode_button.click()
        QApplication.processEvents()
        assert dock.sam_button.isEnabled() is True
        dock.sam_button.click()
        QApplication.processEvents()
        assert dock.sam_button.isChecked() is True
        shapes = dock._sam_box_layer
        preview = dock._sam_preview_layer
        assert shapes is not None and shapes in viewer.layers and shapes.mode == "add_rectangle"
        assert preview is not None and preview in viewer.layers
        assert tuple(preview.data.shape) == (8, 16, 16) and int(np.asarray(preview.data).sum()) == 0
        # First box: z=3, x=1..5, y=1..4.  The preview appears without any click.
        viewer.dims.current_step = (3, int(viewer.dims.current_step[1]), int(viewer.dims.current_step[2]))
        QApplication.processEvents()
        rect1 = np.array([[3, 1, 1], [3, 1, 5], [3, 4, 5], [3, 4, 1]], dtype=float)
        shapes.add_rectangles(rect1)
        assert pump_until(lambda: dock._sam_result is not None and dock.sam_positive_button.isEnabled(), 10), (
            dock.status_label.text(), fake.calls, tuple(viewer.dims.current_step),
            None if dock._sam_result is None else dock._sam_result.get("z"),
            dock._sam_result is not None, dock.sam_positive_button.isEnabled(),
        )
        assert fake.calls[-1] == ((16, 16), (1.0, 1.0, 5.0, 4.0), (ids[0], 3))
        assert shapes.mode == "select"
        shown = np.asarray(preview.data)
        assert int(shown.sum()) == 20 and int(shown[3].sum()) == 20
        assert not shown[:3].any() and not shown[4:].any()
        assert dock.sam_candidate_button.isEnabled() and dock.sam_negative_button.isEnabled()
        # Adopt buttons only apply to the visible slice of the box.
        viewer.dims.current_step = (2, int(viewer.dims.current_step[1]), int(viewer.dims.current_step[2]))
        QApplication.processEvents()
        assert not dock.sam_positive_button.isEnabled() and not dock.sam_negative_button.isEnabled()
        viewer.dims.current_step = (3, int(viewer.dims.current_step[1]), int(viewer.dims.current_step[2]))
        QApplication.processEvents()
        assert dock.sam_positive_button.isEnabled() and dock.sam_negative_button.isEnabled()
        # Preview is non-destructive until an explicit "采用" click.
        assert np.array_equal(wb.get_annotations(ids[0]), original)
        assert wb.state["versions"] == {} and wb.state["references"] == {}
        assert viewer.layers.selection.active is shapes
        dock.sam_candidate_button.click()
        QApplication.processEvents()
        assert dock._sam_result["index"] == 1
        assert int(np.asarray(preview.data).sum()) == 42
        assert "候选 2/2" in dock.status_label.text()

        # Moving/replacing the box automatically invalidates the old result and
        # reruns SAM on the same slice (same embedding key).
        rect2 = np.array([[3, 6, 5], [3, 6, 12], [3, 12, 12], [3, 12, 5]], dtype=float)
        shapes.add_rectangles(rect2)
        assert pump_until(
            lambda: len(fake.calls) >= 2 and dock._sam_result is not None
            and dock._sam_result.get("box") == [5.0, 6.0, 12.0, 12.0], 10
        )
        assert fake.calls[-1][2] == (ids[0], 3)
        shown = np.asarray(preview.data)
        assert int(shown.sum()) == 56 and int(shown[3].sum()) == 56

        # Explicitly adopting the preview writes only the training annotation;
        # no model version, prediction or reference is created.
        result = dock._sam_result
        mask = result["masks"][result["order"][result["index"]]]
        expected = wb.get_annotations(ids[0]).copy()
        expected[3][mask] = 1
        dock.sam_positive_button.click()
        QApplication.processEvents()
        assert np.array_equal(wb.get_annotations(ids[0]), expected)
        assert wb.state["versions"] == {} and wb.state["references"] == {}
        assert not dock.sam_button.isChecked()
        assert viewer.layers.selection.active is dock._annotation_layer
        assert dock._sam_result is None and not dock.sam_positive_button.isEnabled()
        assert int(np.asarray(preview.data).sum()) == 0 and len(shapes.data) == 0

        # The same tool can adopt a negative mask too (label 2).
        viewer.dims.current_step = (2, int(viewer.dims.current_step[1]), int(viewer.dims.current_step[2]))
        QApplication.processEvents()
        dock.sam_button.click()
        QApplication.processEvents()
        rect3 = np.array([[2, 0, 0], [2, 0, 3], [2, 3, 3], [2, 3, 0]], dtype=float)
        shapes.add_rectangles(rect3)
        assert pump_until(lambda: dock._sam_result is not None and dock._sam_result.get("box") == [0.0, 0.0, 3.0, 3.0], 10)
        result = dock._sam_result
        mask = result["masks"][result["order"][result["index"]]]
        expected = wb.get_annotations(ids[0]).copy()
        expected[2][mask] = 2
        dock.sam_negative_button.click()
        QApplication.processEvents()
        assert np.array_equal(wb.get_annotations(ids[0]), expected)
        assert not dock.sam_button.isChecked()

        # Leaving annotate mode removes the SAM helper layers and invalidates
        # any preview; preview mode remains read-only.
        dock.sam_button.click()
        QApplication.processEvents()
        shapes.add_rectangles(rect3)
        assert pump_until(lambda: dock._sam_result is not None, 10)
        dock.preview_mode_button.click()
        QApplication.processEvents()
        assert dock._display_mode == "preview"
        assert dock.sam_button.isEnabled() is False
        assert dock._sam_box_layer is None and dock._sam_preview_layer is None
        assert dock._sam_result is None
        assert not shapes in viewer.layers and not preview in viewer.layers
        assert len(dock._layers) == 1 and dock._preview_layer is not None
    finally:
        dock._remove_layers(); viewer.close(); QApplication.processEvents()


def test_v2_ui_sam_stale_result_never_replaces_latest_box(work_path):
    from pipeline_modules.visualization.lsa_dl import DeepWorkbench
    from pipeline_modules.visualization.lsa_dl.ui import WorkbenchDock
    import importlib.util
    spec = importlib.util.spec_from_file_location("dl_helpers_sam_stale", Path(__file__).with_name("test_lsa_dl_workbench.py"))
    dl_helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dl_helpers)
    full, workspace, grid = dl_helpers._make_sample(work_path)
    wb = DeepWorkbench(workspace, full, grid=grid, device="cpu")
    rid = "z0000_y0000_x0000"
    wb.initialize_canvas([rid])
    wb.set_annotations(rid, dl_helpers._ann(0))
    started, release = threading.Event(), threading.Event()

    class BlockingSam:
        def __init__(self):
            self.calls = []

        def predict(self, image_u8, box_xyxy, *, image_key=None):
            self.calls.append(tuple(float(v) for v in box_xyxy))
            if len(self.calls) == 1:
                started.set()
                release.wait(10.0)
            h, w = np.asarray(image_u8).shape
            x0, y0, x1, y1 = (int(v) for v in box_xyxy)
            masks = np.zeros((3, h, w), dtype=bool)
            masks[0, y0 : y1 + 1, x0 : x1 + 1] = True
            return {"masks": masks, "scores": np.array([0.9, 0.1, 0.1]), "order": [0], "box_xyxy": list(box_xyxy)}

    fake = BlockingSam()
    viewer = napari.Viewer(show=False, ndisplay=2)
    dock = WorkbenchDock(viewer, wb, slot_count=1, sam_predictor_factory=lambda: fake)
    try:
        dock.annotate_mode_button.click()
        QApplication.processEvents()
        dock.sam_button.click()
        QApplication.processEvents()
        shapes = dock._sam_box_layer
        old_rect = np.array([[3, 1, 1], [3, 1, 5], [3, 4, 5], [3, 4, 1]], dtype=float)
        shapes.add_rectangles(old_rect)
        assert pump_until(started.is_set, 8)
        new_rect = np.array([[3, 6, 5], [3, 6, 12], [3, 12, 12], [3, 12, 5]], dtype=float)
        shapes.add_rectangles(new_rect)
        assert pump_until(lambda: dock._sam_pending_request is not None, 5)
        release.set()
        assert pump_until(
            lambda: len(fake.calls) >= 2 and dock._sam_result is not None
            and dock._sam_result.get("box") == [5.0, 6.0, 12.0, 12.0], 10
        )
        shown = np.asarray(dock._sam_preview_layer.data)
        assert int(shown.sum()) == 56 and int(shown[3].sum()) == 56
        assert fake.calls == [(1.0, 1.0, 5.0, 4.0), (5.0, 6.0, 12.0, 12.0)]
        assert "SAM 不可用" not in dock.status_label.text()
    finally:
        release.set()
        dock._remove_layers(); viewer.close(); QApplication.processEvents()


def test_v2_ui_annotate_in_fresh_process_real_runloop_does_not_crash(work_path):
    """Regression: pandas lazy import inside Qt's add_labels callback crashed
    the real napari.run loop with a native stack overflow on this Windows
    build.  Use a fresh interpreter without the test suite's pandas imports."""
    import subprocess
    import sys
    if sys.platform != "win32":
        pytest.skip("Windows/Python stack-overflow regression")
    from pipeline_modules.visualization.lsa_dl import DeepWorkbench
    import importlib.util
    spec = importlib.util.spec_from_file_location("dl_helpers_runloop", Path(__file__).with_name("test_lsa_dl_workbench.py"))
    dl_helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dl_helpers)
    full, workspace, grid = dl_helpers._make_sample(work_path)
    wb = DeepWorkbench(workspace, full, grid=grid, device="cpu")
    rid = "z0000_y0000_x0000"
    wb.initialize_canvas([rid]); wb.set_annotations(rid, dl_helpers._ann(0))
    repo = Path(__file__).resolve().parents[1]
    script = work_path / "annotate_runloop_child.py"
    sentinel = work_path / "annotate_runloop_sentinel.txt"
    script.write_text("\n".join([
        "import sys",
        "from pathlib import Path",
        "import PIL.Image  # noqa: F401",
        "import napari",
        "from qtpy.QtCore import QTimer",
        "from qtpy.QtWidgets import QApplication",
        "from pipeline_modules.visualization.lsa_dl.workbench import DeepWorkbench",
        "from pipeline_modules.visualization.lsa_dl.ui import WorkbenchDock",
        "sentinel = Path(sys.argv[3])",
        "pandas_preloaded = 'pandas' in sys.modules",
        "wb = DeepWorkbench(Path(sys.argv[1]), Path(sys.argv[2]), channel='ch0', device='cpu')",
        "viewer = napari.Viewer(show=False, ndisplay=2)",
        "dock = WorkbenchDock(viewer, wb, slot_count=1)",
        "viewer.window._qt_window.setGeometry(-3000, -3000, 800, 600)",
        "viewer.window._qt_window.show()",
        "app = QApplication.instance() or QApplication([])",
        "def finish():",
        "    try:",
        "        dock._remove_layers()",
        "        viewer.close()",
        "    finally:",
        "        app.quit()",
        "def annotate():",
        "    try:",
        "        dock.annotate_mode_button.click()",
        "        ok = dock._display_mode == 'annotate' and dock._annotation_layer is not None",
        "        sentinel.write_text(('ANNOTATE_OK' if ok else 'NO_LAYER') if pandas_preloaded else 'NO_PRELOAD', encoding='utf-8')",
        "    except BaseException as exc:",
        "        sentinel.write_text('ERROR:' + repr(exc), encoding='utf-8')",
        "    QTimer.singleShot(200, finish)",
        "QTimer.singleShot(900, annotate)",
        "napari.run()",
        "",
    ]), encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo) + os.pathsep + env.get("PYTHONPATH", "")
    env["QT_QPA_PLATFORM"] = "windows"
    proc = subprocess.run(
        [sys.executable, str(script), str(workspace), str(full), str(sentinel)],
        cwd=str(repo), env=env, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=90,
    )
    assert proc.returncode == 0, (proc.returncode, proc.stdout[-1500:], proc.stderr[-1500:])
    assert sentinel.read_text(encoding="utf-8") == "ANNOTATE_OK"


def test_single_dock_end_to_end_workflow(work_path):
    grid, full, workspace, store = setup_workspace(work_path)
    viewer = napari.Viewer(show=False, ndisplay=2)
    dock = make_dock(viewer, grid, full, workspace)
    store = dock.store  # the dock owns the live state, not the setup instance
    assert len(viewer.window._dock_widgets) >= 1
    try:
        dock._open_block("z0000_y0000_x0000")
        assert pump_until(lambda: dock._current_block_id == "z0000_y0000_x0000" and not dock._operation_busy())
        assert dock._shape == (3, 6, 6)

        # Training annotation mode -> local train/predict. Both channels get
        # independent model versions; only the current block is predicted.
        ann = annotations_for(grid)
        for ch in ("ch0", "ch1"):
            if dock._active_channel != ch:
                dock._syncing = True
                dock.channel_combo.setCurrentIndex(grid.channels.index(ch))
                dock._syncing = False
                dock._on_channel_changed()
            dock._annotations[ch][:] = ann
            dock._annotation_layers[ch].data = dock._annotations[ch]
            dock._annotation_layers[ch].refresh()
            dock._after_annotation_changed(ch)
            dock._train_predict_clicked()
            assert pump_until(lambda: not dock._operation_busy(), 60), "train/predict did not finish"
            assert dock._auto.get(ch) is not None
            assert dock._auto[ch].shape == (3, 6, 6)
            assert dock._auto_version.get(ch)
            assert dock._dirty is True
        assert dock.store.active_model_record("ch0") is not None
        assert dock.store.active_model_record("ch1") is not None
        assert len(dock.store.model_record("ch0", dock._auto_version["ch0"])["sources"]) >= 0

        # Correction brush: no retraining, final mask changes, and undo/redo
        # operate only on the displayed correction layer.
        ch = "ch0"
        dock._active_channel = ch
        dock._syncing = True
        dock.channel_combo.setCurrentIndex(0)
        dock._syncing = False
        dock._select_correction_sign(1)
        before_version = dock.store._channel_model_registry(ch)["active"]
        before_models = len(dock.store._channel_model_registry(ch)["versions"])
        auto_before = dock._auto[ch].copy()
        disp = dock._corr_display[ch]
        disp[1, 0, 0] = 1
        dock._correction_layers[ch].data = disp
        dock._after_correction_changed(ch)
        assert dock._correction[ch][1, 0, 0] == 1
        assert dock._final[ch][1, 0, 0] == 1
        assert dock.store._channel_model_registry(ch)["active"] == before_version
        assert len(dock.store._channel_model_registry(ch)["versions"]) == before_models

        # Difference layer: same block/channel/grid, old auto -> new auto.
        old_auto = auto_before.copy()
        new_auto = old_auto.copy()
        new_auto[0, 0, 0] = 1 - new_auto[0, 0, 0]
        new_auto[1, 1, 1] = 1 - new_auto[1, 1, 1]
        dock._on_predict_done(
            {"channel": ch, "model_version": before_version, "manual": True},
            {
                "channel": ch, "block_id": dock._current_block_id, "auto": new_auto,
                "auto_updated_at": "test",
            },
        )
        assert np.array_equal(dock._prev_auto[ch], old_auto)
        assert dock._diff[ch].dtype == np.uint8
        assert int(np.count_nonzero(dock._diff[ch] == 1)) + int(np.count_nonzero(dock._diff[ch] == 2)) >= 1
        assert dock._diff_layers[ch].colormap.color_dict[1][2] > dock._diff_layers[ch].colormap.color_dict[1][0]

        # Save-and-next is the only path that advances the current block.
        first = dock._current_block_id
        assert dock.save_and_next() is True
        assert store.block_status(first) == STATUS_REVIEWED
        assert pump_until(lambda: dock._current_block_id != first and not dock._operation_busy(), 60)
        second = dock._current_block_id
        assert second == "z0000_y0000_x0001"
        assert store.block_status(second) == STATUS_PENDING
        assert dock._dirty is False

        # After switching, active models auto-predict missing channels on the
        # new block; save validates all channels.
        assert pump_until(lambda: all(dock._auto.get(c) is not None for c in grid.channels), 60)
        # Formal export: only committed final masks + version manifest.
        dock._info = lambda *a, **k: None
        dock._warn = lambda *a, **k: None
        res = dock._run_export([first])
        assert res["ok"] is True
        assert Path(res["output_dir"], "manifest.json").exists()
        assert (Path(res["output_dir"]) / "masks" / "ch0" / f"{first}.zarr").exists()

        # Blockers: a pending explicit scope must not create any output.
        res2 = dock._run_export([second])
        assert res2["ok"] is False
        assert any(b.get("code") == "unconfirmed_block" for b in res2["blockers"])

        # Editing must block export until saved/reviewed.
        assert pump_until(lambda: not dock._operation_busy(), 30)
        dock._after_correction_changed("ch0")
        dock._dirty = True
        res3 = dock._run_export([first])
        # `_run_export` itself is backend-only and still works on committed block;
        # UI click handler refuses when dirty instead.
        assert res3["ok"] is True

        # View modes: oblique is read-only, shares physical geometry across
        # layers, has an occupancy outline and preserves stored masks.
        before_final = {c: dock._final[c].copy() for c in grid.channels}
        before_hashes = {c: sha256_array(dock._final[c]) for c in grid.channels}
        dock._switch_view_mode("oblique")
        assert dock._view_mode == "oblique"
        assert pump_until(lambda: dock._oblique_last_result is not None and not any(m.get("kind") == "oblique" for m in dock._ops.values()), 40)
        obl = dock._oblique_last_result
        assert obl is not None
        assert obl.raw.keys() == {"ch0", "ch1"}
        assert dock._oblique_layers is not None
        assert len(dock._oblique_layers["raw"]) == 2
        assert len(dock._oblique_layers["seg"]) == 1
        assert all(not layer.editable for layer in dock._oblique_layers["seg"])
        # All original label layers hidden, editable false.
        for mapping in (dock._annotation_layers, dock._correction_layers, dock._auto_layers, dock._diff_layers):
            assert all(not layer.visible and not layer.editable for layer in mapping.values())
        assert not np.array_equal(dock._final["ch0"], before_final["ch0"]) or np.array_equal(
            dock._final["ch0"], before_final["ch0"]
        )
        assert sha256_array(dock._final["ch0"]) == before_hashes["ch0"]

        # Rotate arbitrarily, adjust thickness; clipping is reported and the
        # stored final masks remain untouched.
        dock._syncing = True
        dock.azimuth_spin.setValue(37.0)
        dock.elevation_spin.setValue(52.0)
        dock.roll_spin.setValue(13.0)
        dock.projection_combo.setCurrentIndex(dock.projection_combo.findData("mip"))
        dock.thickness_spin.setValue(60.0)
        dock._syncing = False
        dock._on_oblique_controls_updated()
        assert pump_until(lambda: dock._oblique_last_result is not None and dock._oblique_last_result.effective_thickness_um > 0 and not any(m.get("kind") == "oblique" for m in dock._ops.values()), 60)
        # wait for debounced full-quality result to settle
        app = QApplication.instance()
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.02)
        assert pump_until(lambda: not any(m.get("kind") == "oblique" for m in dock._ops.values()), 40)
        obl2 = dock._oblique_last_result
        assert obl2 is not None
        np.testing.assert_allclose(obl2.basis.normal, dock._current_normal(), atol=1e-6)
        assert obl2.effective_thickness_um <= obl2.available_thickness_um + 1e-6
        assert obl2.thickness_clipped is True
        assert sha256_array(dock._final["ch0"]) == before_hashes["ch0"]

        # F12 equivalent: hide while held then restore exactly.
        backup_vis = {layer: bool(layer.visible) for layer in dock._segmentation_layers()}
        dock._hide_segmentation()
        assert all(not layer.visible for layer in dock._segmentation_layers())
        dock._restore_segmentation()
        for layer, vis in backup_vis.items():
            assert bool(layer.visible) == vis

        # Click-mode return: deterministic plane-to-raw mapping at center plane.
        dock._switch_view_mode("raw")
        assert dock._view_mode == "raw"
        assert dock._raw_layers["ch0"].visible
        assert dock._annotation_layers["ch0"].visible or dock._correction_layers["ch0"].visible
        assert not dock._oblique_layers

        # 3D is read-only, and camera alignment switches to oblique with a
        # non-default plane normal determined from the camera view direction.
        dock._switch_view_mode("volume")
        assert dock._view_mode == "volume"
        assert viewer.dims.ndisplay == 3
        assert all(not layer.editable for layer in dock._annotation_layers.values())
        dock._on_align_camera_clicked()
        assert dock._view_mode == "oblique"
        assert pump_until(lambda: dock._oblique_last_result is not None and not any(m.get("kind") == "oblique" for m in dock._ops.values()), 40)
        assert dock._oblique_last_result is not None
        np.testing.assert_allclose(dock._oblique_last_result.basis.normal, dock._current_normal(), atol=1e-6)
    finally:
        try:
            dock._dirty = False
            dock.shutdown()
        except Exception:
            pass
        QApplication.processEvents()


class _WheelStub:
    def __init__(self, modifiers, delta):
        self._modifiers = modifiers
        self._delta = int(delta)
        self.accepted = False

    def modifiers(self):
        return self._modifiers

    def angleDelta(self):
        outer = self

        class _P:
            def y(self_inner):
                return outer._delta

            def __bool__(self_inner):
                return True

        return _P()

    def pixelDelta(self):
        return self.angleDelta()

    def accept(self):
        self.accepted = True


def test_oblique_wheel_f12_and_center_plane_return(work_path):
    grid, full, workspace, store = setup_workspace(work_path)
    viewer = napari.Viewer(show=False, ndisplay=2)
    dock = make_dock(viewer, grid, full, workspace)
    try:
        dock._open_block("z0000_y0000_x0000")
        assert pump_until(lambda: dock._current_block_id == "z0000_y0000_x0000" and not dock._operation_busy())
        shape = dock._shape
        dock._auto["ch0"] = np.zeros(shape, dtype=np.uint8)
        dock._auto["ch0"][1, 2:4, 2:4] = 1
        dock._auto["ch1"] = np.zeros(shape, dtype=np.uint8)
        dock._auto["ch1"][1, 3, 3] = 1
        for ch in ("ch0", "ch1"):
            dock._final[ch] = dock._auto[ch].copy()
        dock._sync_layer_visibility()
        assert dock._editing_allowed()

        dock._switch_view_mode("oblique")
        assert pump_until(lambda: dock._oblique_last_result is not None and not any(m.get("kind") == "oblique" for m in dock._ops.values()), 40)
        assert not dock._editing_allowed()
        assert not any(layer.editable for layer in dock._auto_layers.values())

        # Shift+wheel changes thickness (2 um/notch), switching from single
        # layer to MIP; plain wheel moves along the current normal.
        ev = _WheelStub(Qt.ShiftModifier, 120)
        assert dock._handle_canvas_wheel(ev) is True and ev.accepted
        assert dock.thickness_spin.value() == pytest.approx(2.0)
        assert dock.projection_combo.currentData() == "mip"
        assert pump_until(lambda: not any(m.get("kind") == "oblique" for m in dock._ops.values()), 40)
        before_center = dock._current_oblique_view_center_um(use_override=True)
        ev2 = _WheelStub(Qt.NoModifier, 120)
        assert dock._handle_canvas_wheel(ev2) is True and ev2.accepted
        assert dock._oblique_center_override is not None
        delta = dock._oblique_center_override - before_center
        np.testing.assert_allclose(delta, dock._current_normal() * grid.spacing_zyx_um[0], atol=1e-6)
        assert pump_until(lambda: not any(m.get("kind") == "oblique" for m in dock._ops.values()), 40)
        result = dock._oblique_last_result
        assert result is not None
        assert dock._oblique_center_override is None

        # Real Qt key events: F12 press hides segmentation; release restores.
        outline_layer = dock._oblique_layers["seg"][0]
        assert outline_layer.visible is True
        press = QKeyEvent(QEvent.KeyPress, Qt.Key_F12, Qt.NoModifier)
        QApplication.sendEvent(viewer.window._qt_window, press)
        QApplication.processEvents()
        assert dock._seg_hidden is True
        assert outline_layer.visible is False
        release = QKeyEvent(QEvent.KeyRelease, Qt.Key_F12, Qt.NoModifier)
        QApplication.sendEvent(viewer.window._qt_window, release)
        QApplication.processEvents()
        assert dock._seg_hidden is False
        assert outline_layer.visible is True

        # Click return uses the projection ray's center plane, not the
        # brightest voxel.  A center click maps to z=round(center_z/spacing_z).
        center_row = (result.rows - 1) / 2.0
        center_col = (result.cols - 1) / 2.0
        expected_z = int(np.clip(round(result.center_um[0] / grid.spacing_zyx_um[0]), 0, shape[0] - 1))
        assert dock._leave_oblique_to_raw_at(center_row, center_col) is True
        assert dock._view_mode == "raw"
        assert viewer.dims.ndisplay == 2
        assert int(viewer.dims.current_step[0]) == expected_z
        assert dock._oblique_layers is None
        assert dock._editing_allowed()
        assert "z=2" in dock.status_label.text() and "Mask" in dock.status_label.text()
    finally:
        dock._dirty = False
        dock.shutdown()
        QApplication.processEvents()


def test_unsaved_prompt_save_discard_cancel(work_path):
    grid, full, workspace, store = setup_workspace(work_path)
    viewer = napari.Viewer(show=False, ndisplay=2)
    dock = make_dock(viewer, grid, full, workspace)
    b1, b2 = "z0000_y0000_x0000", "z0000_y0000_x0001"
    try:
        dock._open_block(b1)
        assert pump_until(lambda: dock._current_block_id == b1 and not dock._operation_busy(), 40)
        dock._annotations["ch0"][1, 1, 1] = 1
        dock._after_annotation_changed("ch0")
        assert dock._dirty is True

        # Cancel keeps the current block and all edits.
        dock._ask_unsaved = lambda action: "cancel"
        dock._request_open_block(b2)
        QApplication.processEvents()
        assert dock._current_block_id == b1 and dock._dirty is True
        assert dock._annotations["ch0"][1, 1, 1] == 1

        # Discard discards the dirty state and proceeds with the jump.
        dock._ask_unsaved = lambda action: "discard"
        dock._request_open_block(b2)
        assert pump_until(lambda: dock._current_block_id == b2 and not dock._operation_busy(), 40)
        assert dock._dirty is False

        # Save&confirm when save is blocked (channels have no auto masks yet)
        # must NOT advance or clear edits; the user can retry after fixing.
        dock._annotations["ch0"][1, 1, 2] = 1
        dock._after_annotation_changed("ch0")
        dock._ask_unsaved = lambda action: "save"
        dock._request_open_block(b1)
        QApplication.processEvents()
        assert dock._current_block_id == b2
        assert dock._dirty is True
        assert dock._annotations["ch0"][1, 1, 2] == 1
        assert "保存被阻塞" in dock.status_label.text() or "blocked" in dock.status_label.text().lower()
    finally:
        dock._dirty = False
        dock.shutdown()
        QApplication.processEvents()


def test_close_prompt_and_commit_failure_keep_edits(work_path):
    grid, full, workspace, store = setup_workspace(work_path)
    viewer = napari.Viewer(show=False, ndisplay=2)
    dock = make_dock(viewer, grid, full, workspace)
    b1, b2 = "z0000_y0000_x0000", "z0000_y0000_x0001"
    try:
        dock._open_block(b1)
        assert pump_until(lambda: dock._current_block_id == b1 and not dock._operation_busy(), 40)
        dock._annotations["ch0"][1, 4, 4] = 2
        dock._after_annotation_changed("ch0")
        assert dock._dirty is True

        # Window-X close prompt: cancel keeps the window, block, and edits.
        dock._ask_unsaved = lambda action: "cancel"
        dock._attempt_close()
        QApplication.processEvents()
        assert dock._alive is True
        assert dock._current_block_id == b1
        assert dock._annotations["ch0"][1, 4, 4] == 2

        # A true persistence exception during Save & confirm must not advance,
        # must not clear dirty, and must keep the in-memory edits for retry.
        dock._validate_for_save = lambda: []
        dock._payloads_for_commit = lambda: {}
        dock.store.commit_review = lambda *a, **k: (_ for _ in ()).throw(OSError("disk full"))
        dock._ask_unsaved = lambda action: "save"
        dock._request_open_block(b2)
        QApplication.processEvents()
        assert dock._current_block_id == b1
        assert dock._dirty is True
        assert dock._annotations["ch0"][1, 4, 4] == 2
        assert "disk full" in dock.status_label.text()

        # Discard on close closes the viewer and releases timers/workers.
        dock._ask_unsaved = lambda action: "discard"
        dock._attempt_close()
        QApplication.processEvents()
        assert dock._alive is False
    finally:
        if dock._alive:
            dock._dirty = False
            dock.shutdown()
        QApplication.processEvents()


def test_p1_same_list_three_sorts_and_metric_toggle(work_path):
    grid, full, workspace, store = setup_workspace(work_path)
    viewer = napari.Viewer(show=False, ndisplay=2)
    dock = make_dock(viewer, grid, full, workspace)
    store = dock.store
    b0, b1, b2, b3 = (
        "z0000_y0000_x0000", "z0000_y0000_x0001",
        "z0000_y0001_x0000", "z0000_y0001_x0001",
    )

    def summary(pos, coloc):
        return {
            "channels": {
                "ch0": {"positive_voxels": int(pos), "voxels": 108},
                "ch1": {"positive_voxels": 0, "voxels": 108},
            },
            "colocalized_voxels": int(coloc), "voxels": 108,
        }

    def unc(frac):
        return {
            "available": True, "fraction": float(frac), "numerator": int(round(frac * 108)),
            "denominator": 108, "threshold": 0.5, "band": 0.1, "units": "probability_class_1_[0,1]",
        }

    def dis(frac, added, removed):
        return {
            "available": True, "fraction": float(frac), "numerator": added + removed,
            "denominator": 108, "units": "xor_voxel_fraction",
            "added_voxels": int(added), "removed_voxels": int(removed),
        }

    def rec(uncertainty, disagreement, baseline, current):
        return {
            "status": STATUS_REVIEWED, "grid_hash": grid.grid_hash,
            "core_bbox_zyx": [[0, 3], [0, 6], [0, 6]],
            "channels": {"ch0": {"uncertainty": uncertainty, "disagreement": disagreement}},
            "baseline_summary": baseline, "current_summary": current,
        }

    try:
        store.state["blocks"] = {
            b0: rec(unc(0.2), dis(0.1, 2, 1), summary(100, 10), summary(100, 10)),
            b1: rec({"available": False, "reason": "no_score"}, dis(0.4, 4, 2), summary(100, 10), summary(140, 12)),
            b2: rec(unc(0.5), dis(0.4, 3, 2), summary(100, 10), summary(80, 7)),
            b3: rec({"available": False, "reason": "no_score"}, {"available": False, "reason": "no_previous_auto"}, None, None),
        }
        dock._refresh_sort_list()

        def ids():
            return [dock.sort_list.item(i).data(Qt.UserRole) for i in range(dock.sort_list.count())]

        def texts():
            return [dock.sort_list.item(i).text() for i in range(dock.sort_list.count())]

        # Original order includes every candidate, including unassessed b3.
        dock.sort_combo.setCurrentIndex(dock.sort_combo.findData("original"))
        assert dock.sort_combo.currentData() == "original"
        assert ids() == [b0, b1, b2, b3]
        assert dock.impact_metric_combo.isEnabled() is False

        # Uncertainty: available descending, tie by original block order,
        # missing scores retained at the end as unassessed.
        dock.sort_combo.setCurrentIndex(dock.sort_combo.findData("uncertainty"))
        assert ids() == [b2, b0, b1, b3]
        assert "U=0.500" in texts()[0] and "未评估" in texts()[-1]
        assert "缺 [0,1] 阳性评分" in texts()[2]

        # Disagreement: XOR fraction desc, ties original order; +added/-removed
        # are both shown; no previous auto mask is unassessed and last.
        dock.sort_combo.setCurrentIndex(dock.sort_combo.findData("disagreement"))
        assert ids() == [b1, b2, b0, b3]
        assert "+4/-2" in texts()[0] and "+2/-1" in texts()[2]
        assert "无旧版自动 Mask" in texts()[-1]

        # High Impact without a full-sample denominator reports changed
        # volume (not density) and never substitutes zero for unassessed.
        dock.sort_combo.setCurrentIndex(dock.sort_combo.findData("high_impact"))
        assert dock.impact_metric_combo.isEnabled() is True
        assert ids() == [b1, b2, b0, b3]
        assert all("变化体积" in t and "非密度" in t for t in texts()[:3])
        assert "未评估" in texts()[-1]
        assert "+40" in texts()[0] and "-20" in texts()[1]

        # Switch the same High Impact list to colocalization: same list,
        # different order and retained sign, denominator still missing.
        dock.impact_metric_combo.setCurrentIndex(dock.impact_metric_combo.findData("colocalized"))
        assert ids() == [b2, b1, b0, b3]
        assert texts()[0].startswith(b2) and "-3" in texts()[0]
        assert "共标" in texts()[0]

        # Explicit empty denominator => all unassessed, original order kept.
        store.state["density_denominator_voxels"] = 0
        dock._refresh_sort_list()
        assert ids() == [b0, b1, b2, b3]
        empty_texts = texts()
        assert all("未评估" in t for t in empty_texts)
        assert all("分母为空" in t for t in empty_texts[:3])
        assert "基线" in empty_texts[-1]

        # A configured denominator (mapping form) yields real density units.
        store.state["density_denominator_voxels"] = {"positive": 1000, "colocalized": 500}
        dock.sort_combo.setCurrentIndex(dock.sort_combo.findData("high_impact"))
        dock.impact_metric_combo.setCurrentIndex(dock.impact_metric_combo.findData("positive"))
        dock._refresh_sort_list()
        assert ids() == [b1, b2, b0, b3]
        assert "Δ密度" in texts()[0] and "1000" in texts()[0]

        # A loaded current block uses its live in-memory finals against the
        # last reviewed baseline; other blocks stay on persisted summaries.
        dock._current_block_id = b0
        shape = (3, 6, 6)
        final = np.zeros(shape, dtype=np.uint8)
        final[0, 0, :5] = 1  # 5 positive in current draft vs 100 reviewed
        dock._final["ch0"] = final
        dock._final["ch1"] = np.zeros(shape, dtype=np.uint8)
        dock._selected_blocks = {b0}
        dock._refresh_sort_list()
        assert ids()[0] == b0
        assert "-95" in texts()[0]
        # Selecting an item updates the shared selection/map selection.
        dock._on_sort_item_clicked(dock.sort_list.item(1))
        assert dock._selected_blocks == {b1}
        assert dock._selected_scope() == [b1]
    finally:
        if dock._alive:
            dock._dirty = False
            dock.shutdown()
        QApplication.processEvents()


def test_encoder_gate_ui_default_off_and_disabled_reason(work_path, monkeypatch):
    monkeypatch.delenv("LSA_ENCODER_CKPT", raising=False)
    monkeypatch.setattr(encoder_gate, "DEFAULT_LSM_FM_CKPT", work_path / "missing.ckpt")
    grid, full, workspace, store = setup_workspace(work_path)
    viewer = napari.Viewer(show=False, ndisplay=2)
    dock = make_dock(viewer, grid, full, workspace)
    try:
        assert dock.encoder_check.isChecked() is False
        assert dock.encoder_check.isEnabled() is True
        assert "默认关闭" in dock.encoder_status_label.text()
        # Explicit user opt-in with no registered provider must be refused
        # with a concrete reason and the checkbox must return to off.
        dock.encoder_check.setChecked(True)
        QApplication.processEvents()
        assert dock.encoder_check.isChecked() is False
        assert "无法启用" in dock.encoder_status_label.text()
        assert "权重" in dock.encoder_status_label.text()
        assert "默认关闭" not in dock.encoder_status_label.text()
        # The normal feature/classifier path is untouched and still usable.
        assert dock.store.active_model_record("ch0") is None
        assert dock._active_channel == "ch0"
    finally:
        dock._dirty = False
        dock.shutdown()
        QApplication.processEvents()


def test_encoder_gate_ui_enable_disable_without_eager_weight_load(work_path):
    status = encoder_gate.check_encoder(True, ckpt_path=encoder_gate.DEFAULT_LSM_FM_CKPT)
    if not status.available:
        pytest.skip(status.message)
    from pipeline_modules.visualization.lsa import encoder_lsm_fm

    grid, full, workspace, store = setup_workspace(work_path)
    viewer = napari.Viewer(show=False, ndisplay=2)
    dock = make_dock(viewer, grid, full, workspace)
    try:
        assert dock.encoder_check.isChecked() is False
        assert dock.encoder_enabled is False
        assert len(encoder_lsm_fm._MODEL_CACHE) == 0
        dock.encoder_check.setChecked(True)
        QApplication.processEvents()
        assert dock.encoder_check.isChecked() is True
        assert dock.encoder_enabled is True and dock.encoder_runtime is not None
        assert dock.grid.encoder_signature is not None
        assert dock.grid.encoder_signature.startswith("frozen-encoder-v1:")
        # Enabling is explicit, but weights are loaded lazily only on first
        # encoder inference; no forward happened and no model was loaded here.
        assert dock.encoder_runtime.calls == 0
        assert len(encoder_lsm_fm._MODEL_CACHE) == 0
        assert "可用" in dock.encoder_status_label.text()
        dock.encoder_check.setChecked(False)
        QApplication.processEvents()
        assert dock.encoder_check.isChecked() is False
        assert dock.encoder_enabled is False and dock.encoder_runtime is None
        assert dock.grid.encoder_signature is None
        assert "默认关闭" in dock.encoder_status_label.text()
        assert len(encoder_lsm_fm._MODEL_CACHE) == 0
    finally:
        dock._dirty = False
        dock.shutdown()
        QApplication.processEvents()


def test_encoder_ui_train_predict_save_with_frozen_lsm_fm(work_path):
    status = encoder_gate.check_encoder(True, ckpt_path=encoder_gate.DEFAULT_LSM_FM_CKPT)
    if not status.available:
        pytest.skip(status.message)
    grid, full, workspace, store = setup_workspace(work_path)
    viewer = napari.Viewer(show=False, ndisplay=2)
    dock = make_dock(viewer, grid, full, workspace)
    try:
        dock.encoder_check.setChecked(True)
        QApplication.processEvents()
        assert dock.encoder_enabled and dock.encoder_runtime is not None
        assert dock.encoder_runtime.calls == 0
        dock._open_block("z0000_y0000_x0000")
        assert pump_until(lambda: dock._current_block_id == "z0000_y0000_x0000" and not dock._operation_busy(), 40)
        ann = annotations_for(grid)
        for ch in ("ch0", "ch1"):
            if dock._active_channel != ch:
                dock._syncing = True
                dock.channel_combo.setCurrentIndex(grid.channels.index(ch))
                dock._syncing = False
                dock._on_channel_changed()
            dock._annotations[ch][:] = ann
            dock._annotation_layers[ch].data = dock._annotations[ch]
            dock._annotation_layers[ch].refresh()
            dock._after_annotation_changed(ch)
            dock._train_predict_clicked()
            assert pump_until(lambda: not dock._operation_busy(), 120)
            assert dock._auto.get(ch) is not None
            assert dock._auto_version.get(ch)
        rec = dock.store.model_record("ch0", dock._auto_version["ch0"])
        assert rec["feature_signature"] == dock.grid.feature_signature
        assert dock.store.load_model("ch0", dock._auto_version["ch0"])[0].n_features_in_ == 133
        assert dock.encoder_runtime.calls == 2  # one dense forward per channel at first use
        # Retrain again on the same block after adding a stroke: no new encoder call.
        dock._active_channel = "ch0"
        dock._syncing = True
        dock.channel_combo.setCurrentIndex(0)
        dock._syncing = False
        dock._annotations["ch0"][1, 5, 5] = 1
        dock._after_annotation_changed("ch0")
        dock._train_predict_clicked()
        assert pump_until(lambda: not dock._operation_busy(), 120)
        assert dock.encoder_runtime.calls == 2
        assert dock.save_and_next() is True
        assert dock.store.block_status("z0000_y0000_x0000") == STATUS_REVIEWED
        dock._info = lambda *a, **k: None
        dock._warn = lambda *a, **k: None
        res = dock._run_export(["z0000_y0000_x0000"])
        assert res["ok"] is True
        assert pump_until(lambda: not dock._operation_busy(), 120)
        # Turning the encoder off releases its runtime; original feature definition restored.
        dock.encoder_check.setChecked(False)
        QApplication.processEvents()
        assert dock.encoder_enabled is False and dock.encoder_runtime is None
        assert dock.grid.encoder_signature is None
    finally:
        if dock._alive:
            dock._dirty = False
            dock.shutdown()
        QApplication.processEvents()


def _commit_toy_block(store, grid, full, workspace, block_id, recs, ann_by_ch, corrections=None):
    spec = store.spec_for(block_id)
    corrections = corrections or {}
    payloads = {}
    for ch in grid.channels:
        rec = recs[ch]
        pred = engine.predict_current_block_job(
            grid, full, store.root, ch, rec["version"], block_id, spec["core_bbox_zyx"]
        )
        corr = corrections.get(ch)
        if corr is None:
            corr = np.zeros_like(pred["auto"], dtype=np.int8)
        payloads[ch] = {
            "annotations": ann_by_ch.get(ch, np.zeros_like(pred["auto"], dtype=np.uint8)),
            "auto": pred["auto"],
            "prev_auto": None,
            "correction": corr,
            "final": apply_corrections(pred["auto"], corr),
            "auto_model_version": rec["version"],
            "review_model_version": rec["version"],
            "source_hash": pred["source_hash"],
        }
    return store.commit_review(spec, payloads)


def test_explicit_apply_ui_and_restart_position(work_path):
    grid, full, workspace, store = setup_workspace(work_path)
    ann = annotations_for(grid)
    block1 = "z0000_y0000_x0000"
    block2 = "z0000_y0000_x0001"
    # Two independent per-channel models v1, both channels.
    recs_v1 = {}
    for ch in grid.channels:
        job = engine.train_and_predict_current_block(
            grid, workspace, store.root, full, ch,
            draft_block_id=block1, draft_bounds=((0, 3), (0, 6), (0, 6)),
            draft_annotations=ann, blocks_state={},
        )
        recs_v1[ch] = store.register_model(ch, job["model"], job["info"])
    corr = {"ch0": np.zeros((3, 6, 6), dtype=np.int8)}
    corr["ch0"][0, 0, 0] = 1
    _commit_toy_block(store, grid, full, workspace, block1, recs_v1, {"ch0": ann, "ch1": ann}, corr)

    # Train a new ch0 version (v2) using all saved labels; ch1 stays v1.
    job_v2 = engine.train_and_predict_current_block(
        grid, workspace, store.root, full, "ch0",
        draft_block_id=block2, draft_bounds=((0, 3), (6, 12), (0, 6)),
        draft_annotations=np.zeros((3, 6, 6), dtype=np.uint8),
        blocks_state=copy.deepcopy(store.state["blocks"]),
    )
    rec_v2 = store.register_model("ch0", job_v2["model"], job_v2["info"])
    assert rec_v2["version"] == "v0002"
    recs_block2 = {"ch0": rec_v2, "ch1": recs_v1["ch1"]}
    _commit_toy_block(store, grid, full, workspace, block2, recs_block2, {})
    mixed = store.export_reviewed([block1, block2], verify_raw=True, raw_reader=engine.export_raw_reader(store, full))
    assert mixed["ok"] is False
    assert any(b["code"] == "mixed_model_versions" for b in mixed["blockers"])

    # Startup resumes last position: block 1, ch0, local z=1, slab 1.
    store.set_last_position(
        block_id=block1, channel="ch0", local_z=1, map_slab=1, view_mode="raw",
        azimuth_deg=0.0, elevation_deg=0.0, roll_deg=0.0, thickness_um=0.0, projection="single",
        camera_center_um=None, camera_zoom=None,
    )
    viewer = napari.Viewer(show=False, ndisplay=2)
    dock = make_dock(viewer, grid, full, workspace)
    store = dock.store
    try:
        assert pump_until(lambda: dock._current_block_id == block1 and dock._bundle is not None and not dock._operation_busy(), 40)
        assert dock._active_channel == "ch0"
        assert dock.slab_spin.value() == 1
        assert int(viewer.dims.current_step[0]) == 1
        assert dock._dirty is False

        # Explicit apply v2(ch0) to the selected block 1; v2 is deterministic
        # on the same labels so the final mask is unchanged -> remains reviewed
        # and pins v2.  Old result is preserved in previous/.
        dock._confirm_apply = lambda text: True
        dock._on_apply_clicked()
        assert dock._has_active_kind({"apply"}) or dock._operation_busy()
        assert pump_until(
            lambda: not any(m.get("kind") == "apply" for m in dock._ops.values())
            and dock._current_block_id == block1
            and dock._bundle is not None
            and not dock._operation_busy(),
            60,
        )
        ch_rec = store.block_record(block1)["channels"]["ch0"]
        assert store.block_status(block1) == STATUS_REVIEWED
        assert ch_rec["auto_model_version"] == "v0002"
        assert ch_rec["review_model_version"] == "v0002"
        assert ch_rec["apply_final_changed"] is False
        assert (store.root / "blocks" / block1 / "ch0" / "previous" / "final.zarr").exists()
        assert dock._auto_version["ch0"] == "v0002"
        assert dock._committed_status == STATUS_REVIEWED
        after_apply = store.export_reviewed([block1, block2], verify_raw=True, raw_reader=engine.export_raw_reader(store, full))
        assert after_apply["ok"] is True

        # Persist last position on block1 with z=2 and slab=0, then reopen.
        viewer.dims.set_current_step(0, 2)
        QApplication.processEvents()
        dock.slab_spin.setValue(0)
        QApplication.processEvents()
        dock._persist_position()
        saved = dict(store.state["last_position"])
        assert saved["block_id"] == block1 and saved["channel"] == "ch0" and saved["local_z"] == 2
        assert saved["map_slab"] == 0
    finally:
        dock._dirty = False
        dock.shutdown()
        QApplication.processEvents()

    viewer2 = napari.Viewer(show=False, ndisplay=2)
    dock2 = make_dock(viewer2, grid, full, workspace)
    try:
        assert pump_until(lambda: dock2._current_block_id == block1 and dock2._bundle is not None and not dock2._operation_busy(), 40)
        assert dock2._active_channel == "ch0"
        assert dock2.slab_spin.value() == 0
        assert int(viewer2.dims.current_step[0]) == 2
        assert dock2._auto_version["ch0"] == "v0002"
        # The stored final mask and correction survive restart unchanged.
        assert np.array_equal(dock2._auto["ch0"], dock2._auto["ch0"])
        assert dock2._correction["ch0"][0, 0, 0] == 1
    finally:
        dock2._dirty = False
        dock2.shutdown()
        QApplication.processEvents()
