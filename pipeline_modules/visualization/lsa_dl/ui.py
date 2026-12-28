"""First v2 workbench UI scaffold: read-only preview slots + one editable ROI."""
from __future__ import annotations

from pathlib import Path
import queue
import threading
import hashlib
import traceback
import sys
import time
from typing import Any

# Preload pandas before napari starts its Qt event loop.  Napari's Labels
# feature validation lazily imports pandas on the first add_labels(); on this
# Windows/Python build that lazy import inside a Qt callback overflows the C
# stack (reproduced from a fresh process, fixed by importing pandas here).
try:  # pragma: no cover - optional only when napari's dependency is absent
    import pandas as _pandas_preload  # noqa: F401
except Exception:
    pass

import numpy as np
from qtpy.QtCore import QEvent, QPointF, QRectF, QTimer, Qt
from qtpy.QtCore import QSize
from qtpy.QtCore import qInstallMessageHandler
from qtpy.QtGui import QColor, QFont, QIcon, QImage, QKeySequence, QPainter, QPen, QPixmap, QPolygonF
from qtpy.QtWidgets import (
    QApplication, QComboBox, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QProgressBar, QPushButton, QSpinBox, QVBoxLayout, QWidget,
    QSizePolicy, QShortcut,
)

from .workbench import DeepWorkbench, TrainingCancelled, WorkbenchError
from .selection import select_dispersed_rois, warm_selection_pool
from .sam_preview import DEFAULT_SAM_MODEL, SamBoxPredictor

# Display-only brightness for raw-image view layers. This must NOT be applied
# to model input normalization: training/inference always stay 1-99 percentile
# per ROI, clip 0..1. 0.75 dims the preview/annotation display by 25%.
DISPLAY_BRIGHTNESS = 0.75

DEFAULT_PRETRAINED_CKPT = r"S:\Yifu_data\models\foundation\unet_image_text_best.ckpt"


class WorkbenchDock(QWidget):
    """Minimal 3x3-capable slot grid + single editor dock (v2 scaffold)."""

    def __init__(self, viewer, wb: DeepWorkbench, *, preview_root: str | Path | None = None,
                 slot_count: int = 3, sam_model_type: str = DEFAULT_SAM_MODEL,
                 sam_device: str | None = None, sam_checkpoint: str | Path | None = None,
                 sam_predictor_factory=None, enable_runtime_log: bool = False,
                 parent=None):
        super().__init__(parent)
        self.viewer = viewer
        self.wb = wb
        self.preview_root = Path(preview_root) if preview_root else None
        self.slot_count = int(slot_count)
        self._slot = 0
        self._layers: list[Any] = []
        self._annotation_layer = None
        self._task = None
        self._timer = QTimer(self)
        self._timer.setInterval(150)
        self._timer.timeout.connect(self._poll_training)
        self._predict_timer = QTimer(self)
        self._predict_timer.setInterval(150)
        self._predict_timer.timeout.connect(self._poll_predictions)
        self._predict_done = threading.Event()
        self._predict_done.set()
        self._predict_progress: dict[str, Any] = {}
        self._predict_generation = 0
        self._current_prediction_ready = False
        self._pending_next_training = False
        self._cell_cache: dict[str, np.ndarray] = {}
        self._display_mode: str | None = None
        self._preview_layer = None
        self._preview_prediction_layer = None
        self._preview_border_layer = None
        self._preview_pred_ready_slots: set[int] = set()
        self._preview_cell = (0, 0)
        self._preview_gap = 8
        self._reference_metrics_cache_key = None
        self._reference_metrics_cache = None
        self._live_metric_rows: list[dict[str, Any]] = []
        self._live_metric_version = None
        self._live_metric_last_count = -1
        self._position_3d_plotter: Any = None
        self._position_3d_box_actors: list[Any] = []
        self._position_3d_canvas: tuple[str, ...] | None = None
        self._position_3d_slot: int | None = None
        self._position_3d_base_img: np.ndarray | None = None
        self._position_3d_error: str | None = None
        self._position_3d_drag = False
        self._position_3d_last = (0, 0)
        self._position_3d_target = None
        self._position_3d_radius = 1.0
        self._position_3d_yaw = 0.0
        self._position_3d_pitch = 0.0
        self._position_3d_view_angle = 30.0
        self._position_3d_home_yaw = 0.0
        self._position_3d_home_pitch = 0.0
        self._position_3d_home_view_angle = 30.0
        # SAM box-prompt preview state.  Model loading/inference leaves the UI
        # thread; only the latest request generation may update the canvas.
        self._sam_model_type = str(sam_model_type)
        self._sam_predictor_factory = sam_predictor_factory or (
            lambda: SamBoxPredictor(
                model_type=self._sam_model_type,
                device=sam_device,
                checkpoint_path=sam_checkpoint,
            )
        )
        self._sam_predictor = None
        self._sam_worker_lock = threading.Lock()
        self._sam_pending_request: dict[str, Any] | None = None
        self._sam_worker_running = False
        self._sam_results: queue.SimpleQueue = queue.SimpleQueue()
        self._sam_generation = 0
        self._sam_result: dict[str, Any] | None = None
        self._sam_box_layer = None
        self._sam_preview_layer = None
        self._sam_preview_data: np.ndarray | None = None
        self._sam_clearing = False
        self._sam_timer = QTimer(self)
        self._sam_timer.setInterval(80)
        self._sam_timer.timeout.connect(self._poll_sam_results)
        self._sam_debounce = QTimer(self)
        self._sam_debounce.setSingleShot(True)
        self._sam_debounce.setInterval(60)
        self._sam_debounce.timeout.connect(self._start_sam_request)
        if not wb.state.get("canvas"):
            wb.initialize_from_overview(self.preview_root, count=self.slot_count)
        canvas = list(wb.state.get("canvas", []))
        while len(canvas) < self.slot_count:
            canvas.append(None)
        wb.state["canvas"] = canvas[: self.slot_count]
        wb._save_state()
        self._build_ui()
        self._install_error_log()
        self._install_qt_message_log()
        self._runtime_log_handle = None
        self._runtime_log_path = self.wb.root / "ui_runtime.log"
        self._fatal_logging = False
        if enable_runtime_log:
            self._install_runtime_log()
        if Path(DEFAULT_PRETRAINED_CKPT).is_file():
            self.pretrained_edit.setText(DEFAULT_PRETRAINED_CKPT)
            pidx = self.init_combo.findData("pretrained")
            if pidx >= 0:
                self.init_combo.setCurrentIndex(pidx)
        self._last_init_mode = str(self.init_combo.currentData())
        self.init_combo.currentIndexChanged.connect(self._on_init_mode_changed)
        self._refresh_versions()
        self._refresh_slots()
        try:
            saved_slot = int((self.wb.state.get("ui") or {}).get("slot", 0))
            self._slot = max(0, min(self.slot_count - 1, saved_slot))
        except Exception:
            self._slot = 0
        self._set_display_mode("preview")
        self._refresh_slots()
        try:
            self.viewer.dims.events.current_step.connect(self._on_viewer_step_changed)
        except Exception:
            pass
        try:
            self.viewer.mouse_drag_callbacks.append(self._on_viewer_click)
        except Exception:
            pass
        self._trace(
            f"UI ready mode={self._display_mode} slot={self._slot} rois={len(self.wb.state.get('rois', {}))} "
            f"canvas={len(self.wb.state.get('canvas', []))}"
        )
        QTimer.singleShot(150, self._maybe_refresh_stale_predictions)
        if enable_runtime_log and self.preview_root is not None:
            threading.Thread(
                target=self._warm_selection_cache, name="lsa-dl-selection-warm", daemon=True,
            ).start()

    def _warm_selection_cache(self) -> None:
        try:
            warm_selection_pool(self.wb.grid, self.preview_root, self.wb.channel)
        except Exception:
            pass

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        self.advanced_panel = QWidget()
        advanced = QVBoxLayout(self.advanced_panel)
        advanced.setContentsMargins(0, 0, 0, 0)
        top = QVBoxLayout()
        top1 = QHBoxLayout()
        self.init_combo = QComboBox()
        self.init_combo.addItem("从零", "scratch")
        self.init_combo.addItem("预训练", "pretrained")
        top1.addWidget(QLabel("初始化"))
        top1.addWidget(self.init_combo)
        self.pretrained_edit = QLineEdit()
        self.pretrained_edit.setPlaceholderText("预训练 checkpoint 路径（可选）")
        self.pretrained_edit.setMaximumWidth(220)
        top1.addWidget(self.pretrained_edit, 1)
        top.addLayout(top1)
        top2 = QHBoxLayout()
        self.version_combo = QComboBox()
        top2.addWidget(QLabel("当前"))
        top2.addWidget(self.version_combo)
        self.rollback_button = QPushButton("回滚")
        top2.addWidget(self.rollback_button)
        self.export_button = QPushButton("导出版本")
        self.export_button.setToolTip("只导出选中版本的权重/manifest，不启动全量推理、不改参考")
        top2.addWidget(self.export_button)
        self.restore_draft_button = QPushButton("恢复草稿")
        self.restore_draft_button.setToolTip("把最近一次回滚前自动保存的标注草稿恢复到 working；模型/参考不变")
        top2.addWidget(self.restore_draft_button)
        top.addLayout(top2)
        advanced.addLayout(top)
        paramrow = QHBoxLayout()
        paramrow.addWidget(QLabel("轮数"))
        self.epochs_spin = QSpinBox()
        self.epochs_spin.setRange(1, 2000)
        self.epochs_spin.setValue(int(self.wb.model_config.get("epochs", 120)))
        self.epochs_spin.setFixedWidth(68)
        self.epochs_spin.setToolTip("本次训练的 epoch 数（默认 120）")
        paramrow.addWidget(self.epochs_spin)
        paramrow.addWidget(QLabel("每ROI patch"))
        self.patches_spin = QSpinBox()
        self.patches_spin.setRange(1, 256)
        self.patches_spin.setValue(int(self.wb.model_config.get("patches_per_roi", 16)))
        self.patches_spin.setFixedWidth(56)
        self.patches_spin.setToolTip("每个 ROI 每轮采样的 patch 数；更多=更稳但更慢")
        paramrow.addWidget(self.patches_spin)
        paramrow.addStretch(1)
        advanced.addLayout(paramrow)
        lrrow = QHBoxLayout()
        lrrow.addWidget(QLabel("学习率"))
        self.learning_rate_edit = QLineEdit(str(self.wb.model_config.get("lr", 3e-4)))
        self.learning_rate_edit.setMaximumWidth(100)
        self.learning_rate_edit.setToolTip("AdamW 学习率；ch0 实测 3e-4 比 1e-3 更稳")
        lrrow.addWidget(self.learning_rate_edit)
        lrrow.addStretch(1)
        advanced.addLayout(lrrow)

        mid = QHBoxLayout()
        right = QVBoxLayout()
        moderow = QHBoxLayout()
        self.preview_mode_button = QPushButton("预览 9 槽")
        self.annotate_mode_button = QPushButton("标注当前 ROI")
        for b in (self.preview_mode_button, self.annotate_mode_button):
            b.setCheckable(True)
            b.setAutoExclusive(True)
            b.setMinimumHeight(46)
            b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            b.setStyleSheet("QPushButton { font-size: 14px; font-weight: 600; padding: 8px 10px; }")
        self.preview_mode_button.setChecked(True)
        self.preview_mode_button.setToolTip("预览当前 9 槽（快捷键 Q 切换）")
        self.annotate_mode_button.setToolTip("标注当前 ROI（快捷键 Q 切换）")
        moderow.addWidget(self.preview_mode_button)
        moderow.addWidget(self.annotate_mode_button)
        right.addLayout(moderow)
        slotrow = QHBoxLayout()
        slotrow.addWidget(QLabel("当前槽位"))
        self.slot_spin = QSpinBox()
        self.slot_spin.setRange(1, max(1, self.slot_count))
        self.slot_spin.setMinimumHeight(28)
        slotrow.addWidget(self.slot_spin, 1)
        right.addLayout(slotrow)
        self.position_3d_label = QLabel()
        self.position_3d_label.setAlignment(Qt.AlignCenter)
        self.position_3d_label.setToolTip(
            "全样本低分辨率 3D 组织体积；橙框=当前 9 个 ROI，白框=当前槽。\n"
            "拖动旋转 · 滚轮缩放 · 双击复位。"
        )
        self.position_3d_label.setCursor(Qt.OpenHandCursor)
        self.position_3d_label.installEventFilter(self)
        right.addWidget(self.position_3d_label)
        self.roi_label = QLabel("")
        self.roi_label.setWordWrap(True)
        right.addWidget(self.roi_label)
        self.slice_status_label = QLabel("")
        self.slice_status_label.setWordWrap(True)
        right.addWidget(self.slice_status_label)
        self.slice_status_label.setVisible(False)
        self.overlap_label = QLabel("参考 Dice — · 尚无已保存参考 Mask")
        self.overlap_label.setWordWrap(True)
        self.overlap_label.setStyleSheet("font-weight: 600;")
        right.addWidget(self.overlap_label)
        self.dice_bar = QProgressBar()
        self.dice_bar.setRange(0, 1000)
        self.dice_bar.setTextVisible(False)
        self.dice_bar.setFixedHeight(16)
        self.dice_bar.setValue(0)
        self.dice_bar.setToolTip(
            "当前版本完整 3D 预测与已保存参考的体素 Dice。"
            " 绿≥0.85；黄 0.60–0.85；红≤0.60。参考不是人工金标准。"
        )
        right.addWidget(self.dice_bar)
        self._set_dice_bar(0, "neutral")
        self.progress_label = QLabel("未训练")
        self.progress_label.setWordWrap(True)
        right.addWidget(self.progress_label)
        row = QHBoxLayout()
        self.train_button = QPushButton("训练")
        self.stop_button = QPushButton("停止")
        self.predict_button = QPushButton("推理")
        self.predict_button.setToolTip("用当前激活版本给画布内可见块做完整3D预测；不训练，不改标注/参考")
        row.addWidget(self.train_button)
        row.addWidget(self.stop_button)
        row.addWidget(self.predict_button)
        right.addLayout(row)
        saverow = QHBoxLayout()
        self.confirm_button = QPushButton("保存当前参考")
        self.confirm_button.setToolTip("把当前槽的当前版本完整 3D 预测保存为参考 Mask；预览/标注模式都可用")
        self.confirm_batch_button = QPushButton("保存一批参考")
        self.confirm_batch_button.setToolTip("把画布内所有已有完整预测的可见块保存为参考 Mask；已有参考会先询问再新增修订")
        saverow.addWidget(self.confirm_button)
        saverow.addWidget(self.confirm_batch_button)
        right.addLayout(saverow)
        row2 = QHBoxLayout()
        self.replace_button = QPushButton("换一个")
        self.new_batch_button = QPushButton("换一批")
        self.new_batch_button.setToolTip("重新选 9 个高组织占比、空间分散的 ROI；旧 ROI 标注/参考保留")
        row2.addWidget(self.replace_button)
        row2.addWidget(self.new_batch_button)
        right.addLayout(row2)
        locrow = QHBoxLayout()
        self.block_id_edit = QLineEdit()
        self.block_id_edit.setPlaceholderText("手动定位块 ID：z0021_y0008_x0001")
        self.locate_button = QPushButton("把此块换入当前槽")
        self.locate_button.setText("换入此块")
        self.locate_button.setToolTip("输入任意合法 block ID，把旧 ROI 的标注/参考保留并换入当前槽")
        locrow.addWidget(self.block_id_edit, 1)
        locrow.addWidget(self.locate_button)
        advanced.addLayout(locrow)

        self.sam_group = QGroupBox("SAM 框选预览（当前 2D 层，只读）")
        sam_layout = QVBoxLayout(self.sam_group)
        samrow1 = QHBoxLayout()
        self.sam_button = QPushButton("SAM 框选")
        self.sam_button.setCheckable(True)
        self.sam_button.setToolTip("开启后在当前 Z 层拖矩形；松手自动显示 SAM 分割预览，拖动/缩放框会重新计算")
        self.sam_candidate_button = QPushButton("换个候选")
        self.sam_candidate_button.setToolTip("切换 SAM 返回的候选 mask")
        self.sam_clear_button = QPushButton("清除 SAM")
        self.sam_clear_button.setToolTip("清除矩形与 SAM 预览，不改训练标注")
        samrow1.addWidget(self.sam_button)
        samrow1.addWidget(self.sam_candidate_button)
        samrow1.addWidget(self.sam_clear_button)
        sam_layout.addLayout(samrow1)
        samrow2 = QHBoxLayout()
        self.sam_positive_button = QPushButton("采用为阳性")
        self.sam_positive_button.setToolTip("把当前 SAM 预览写入训练标注=1；不改模型、预测或参考")
        self.sam_negative_button = QPushButton("采用为阴性")
        self.sam_negative_button.setToolTip("把当前 SAM 预览写入训练标注=2；不改模型、预测或参考")
        samrow2.addWidget(self.sam_positive_button)
        samrow2.addWidget(self.sam_negative_button)
        sam_layout.addLayout(samrow2)
        self.sam_group.setVisible(False)
        right.addWidget(self.sam_group)
        self.advanced_toggle = QPushButton("▸ 高级：模型 / 版本 / 定位")
        self.advanced_toggle.setCheckable(True)
        self.advanced_toggle.setToolTip("展开初始化方式、预训练权重、版本回滚/导出和手动块定位")
        self.advanced_toggle.toggled.connect(self._on_advanced_toggled)
        right.addWidget(self.advanced_toggle)
        self.advanced_panel.setVisible(False)
        right.addWidget(self.advanced_panel)
        mid.addLayout(right, 1)
        root.addLayout(mid)
        self.status_label = QLabel("v2 深度学习工作台（首版 UI 骨架）")
        self.status_label.setWordWrap(True)
        root.addWidget(self.status_label)
        self.train_button.clicked.connect(lambda *_a: self._train_clicked())
        self.stop_button.clicked.connect(lambda *_a: self._stop_clicked())
        self.confirm_button.clicked.connect(lambda *_a: self._confirm_clicked())
        self.confirm_batch_button.clicked.connect(lambda *_a: self._confirm_batch_clicked())
        self.rollback_button.clicked.connect(lambda *_a: self._rollback_clicked())
        self.export_button.clicked.connect(lambda *_a: self._export_clicked())
        self.restore_draft_button.clicked.connect(lambda *_a: self._restore_draft_clicked())
        self.replace_button.clicked.connect(lambda *_a: self._replace_current_clicked())
        self.new_batch_button.clicked.connect(lambda *_a: self._new_batch_clicked())
        self.predict_button.clicked.connect(lambda *_a: self._predict_clicked())
        self.preview_mode_button.clicked.connect(lambda *_a: self._set_display_mode("preview"))
        self.annotate_mode_button.clicked.connect(lambda *_a: self._set_display_mode("annotate"))
        self.slot_spin.valueChanged.connect(self._on_slot_spin_changed)
        self.locate_button.clicked.connect(lambda *_a: self._locate_block_clicked())
        self.sam_button.toggled.connect(self._on_sam_tool_toggled)
        self.sam_candidate_button.clicked.connect(lambda *_a: self._sam_candidate_clicked())
        self.sam_clear_button.clicked.connect(lambda *_a: self._sam_clear_clicked())
        self.sam_positive_button.clicked.connect(lambda *_a: self._sam_apply_clicked(1))
        self.sam_negative_button.clicked.connect(lambda *_a: self._sam_apply_clicked(2))
        self.stop_button.setEnabled(False)
        self.confirm_button.setEnabled(False)
        self.confirm_batch_button.setEnabled(False)
        self.mode_shortcut = QShortcut(QKeySequence("Q"), self)
        self.mode_shortcut.setContext(Qt.WindowShortcut)
        self.mode_shortcut.activated.connect(self._toggle_mode_shortcut)
        try:
            QApplication.instance().focusChanged.connect(self._on_app_focus_changed)
        except Exception:
            pass
        self.pretrained_edit.textChanged.connect(self._refresh_train_availability)
        self._refresh_train_availability()
        self._refresh_sam_controls()
        self.setMaximumWidth(430)

    def _status(self, text: str) -> None:
        self.status_label.setText(str(text))

    def _on_app_focus_changed(self, _old, new) -> None:
        if not hasattr(self, "mode_shortcut"):
            return
        # Do not steal 'q' while the user is typing in a path/ID/spin field.
        self.mode_shortcut.setEnabled(
            not isinstance(new, (QLineEdit, QSpinBox, QComboBox))
        )

    def _toggle_mode_shortcut(self) -> None:
        focus = QApplication.focusWidget()
        if isinstance(focus, (QLineEdit, QSpinBox, QComboBox)):
            return
        target = "annotate" if self._display_mode != "annotate" else "preview"
        self._set_display_mode(target)

    def _on_advanced_toggled(self, checked: bool) -> None:
        self.advanced_panel.setVisible(bool(checked))
        self.advanced_toggle.setText(
            "▾ 高级：模型 / 版本 / 定位" if checked else "▸ 高级：模型 / 版本 / 定位"
        )

    @staticmethod
    def _dice_color_for(value: float) -> str:
        if value <= 0.60:
            return "red"
        if value < 0.85:
            return "yellow"
        return "green"

    def _set_dice_bar(self, value: int, state: str) -> None:
        colors = {
            "green": ("#2fa85a", "#3a7f58"),
            "yellow": ("#e0b43b", "#8f7933"),
            "red": ("#d64545", "#8a3535"),
            "neutral": ("#58616c", "#444b54"),
        }
        chunk, border = colors.get(state, colors["neutral"])
        self._dice_color_state = state
        self.dice_bar.setValue(max(0, min(1000, int(value))))
        self.dice_bar.setStyleSheet(
            "QProgressBar { border: 1px solid %s; border-radius: 4px; background-color: #2c3036; }"
            " QProgressBar::chunk { background-color: %s; border-radius: 3px; }" % (border, chunk)
        )

    def _install_error_log(self) -> None:
        """Capture otherwise-uncaught Qt slot exceptions; never let them pop up.

        Napari's default exception dialog is useful for developers but makes
        ordinary annotation unusable.  The complete traceback still goes to
        ``<workspace>/lsa_dl/ui_error.log`` and the status bar; the application
        remains usable.
        """
        prev = getattr(sys, "excepthook", None)
        self._previous_excepthook = prev
        log_path = self.wb.root / "ui_error.log"

        def _hook(exc_type, exc, tb):
            try:
                text = "".join(traceback.format_exception(exc_type, exc, tb))
                log_path.write_text(text, encoding="utf-8")
                print("LSA-DL UI error:\n" + text, file=sys.stderr)
            except Exception:
                pass
            try:
                self._status(f"界面操作出错（已记录 ui_error.log）：{exc}")
            except Exception:
                pass

        self._ui_error_hook = _hook
        try:
            sys.excepthook = _hook
        except Exception:
            pass

    def _install_qt_message_log(self) -> None:
        previous = qInstallMessageHandler(None)
        qInstallMessageHandler(previous)
        self._previous_qt_handler = previous
        log_path = self.wb.root / "ui_error.log"

        def _qt_handler(mode, context, message):
            try:
                with open(log_path, "a", encoding="utf-8") as handle:
                    handle.write(f"Qt message (mode={mode}): {message}\n")
            except Exception:
                pass
            if previous is not None:
                try:
                    previous(mode, context, message)
                except Exception:
                    pass

        self._qt_message_handler = _qt_handler
        qInstallMessageHandler(_qt_handler)

    def _install_runtime_log(self) -> None:
        """Append lifecycle breadcrumbs and native crash traces when launched."""
        try:
            self._runtime_log_handle = open(self._runtime_log_path, "a", encoding="utf-8", buffering=1)
            import faulthandler
            faulthandler.enable(file=self._runtime_log_handle, all_threads=True)
            self._fatal_logging = True
            self._trace("runtime log installed (faulthandler all threads)")
        except Exception:
            self._runtime_log_handle = None
            self._fatal_logging = False

    def _trace(self, message: str) -> None:
        handle = getattr(self, "_runtime_log_handle", None)
        if handle is None:
            return
        try:
            text = str(message).replace("\r", " ").replace("\n", " | ")
            handle.write(time.strftime("%Y-%m-%d %H:%M:%S ") + text + "\n")
            handle.flush()
        except Exception:
            pass

    def _save_ui_position(self) -> None:
        try:
            previous = list((self.wb.state.get("ui") or {}).get("dims") or [])
            if (
                self._display_mode == "annotate"
                and self._annotation_layer is not None
                and getattr(self, "_annotation_shape", None) is not None
            ):
                dims = [int(v) for v in tuple(self.viewer.dims.current_step)[:3]]
            else:
                # Preview montage pixel coordinates are 2D canvas coordinates
                # and must never become annotation slice indices.
                dims = previous
        except Exception:
            dims = []
        self.wb.state["ui"] = {"slot": int(self._slot), "dims": dims}
        self.wb._save_state()

    def _set_view_display(self, ndisplay: int) -> None:
        try:
            self.viewer.dims.ndisplay = int(ndisplay)
            self._status("已切到 " + ("3D 查看（只读）" if int(ndisplay) == 3 else "原始切片 2D 编辑"))
        except Exception as exc:
            self._status(f"切换视图失败：{exc}")

    def _toggle_selection_overview(self) -> None:
        layers = getattr(self, "_overview_layers", [])
        if layers:
            for layer in layers:
                try:
                    if layer in self.viewer.layers:
                        self.viewer.layers.remove(layer)
                except Exception:
                    pass
            self._overview_layers = []
            self._status("已关闭 3D 选区概览；当前编辑区不变。")
            return
        if not self.preview_root:
            self._status("没有低分辨率 overview，无法显示 3D 选区概览；可用手动块 ID 定位。")
            return
        try:
            import zarr
            path = self.preview_root / f"{self.wb.channel}.zarr" / "0"
            ov = zarr.open_array(str(path), mode="r")
            pz, py, px = (int(v) for v in ov.shape)
            zi = np.unique(np.linspace(0, pz - 1, min(32, pz)).astype(int))
            ys = max(1, int(np.ceil(py / 96.0)))
            xs = max(1, int(np.ceil(px / 96.0)))
            coarse = np.asarray(ov[zi][:, ::ys, ::xs], dtype=np.float32)
            lo, hi = np.percentile(coarse, [1.0, 99.0]) if coarse.size else (0.0, 1.0)
            coarse = np.clip((coarse - lo) / max(1.0, hi - lo), 0, 1) * DISPLAY_BRIGHTNESS
            spacing = tuple(float(v) for v in self.wb.grid.spacing_zyx_um)
            fz, fy, fx = self.wb.grid.full_shape_zyx
            cscale = (spacing[0] * fz / max(1, len(zi)), spacing[1] * fy / coarse.shape[1], spacing[2] * fx / coarse.shape[2])
            img = self.viewer.add_image(coarse, name="DL 3D选区概览（低分辨率）", scale=cscale, colormap="gray", blending="additive")
            boxes = []
            for rid in self.wb.state.get("canvas", []):
                if not rid:
                    continue
                b = self.wb._require_roi(rid)["core_bbox_zyx"]
                zc = (b[0][0] + b[0][1]) * 0.5
                zi_box = int(np.argmin(np.abs(zi - zc * pz / max(1, fz))))
                y0, y1 = b[1][0] * py / max(1, fy) / ys, b[1][1] * py / max(1, fy) / ys
                x0, x1 = b[2][0] * px / max(1, fx) / xs, b[2][1] * px / max(1, fx) / xs
                boxes.append([[zi_box, y0, x0], [zi_box, y0, x1], [zi_box, y1, x1], [zi_box, y1, x0]])
            shapes = None
            if boxes:
                shapes = self.viewer.add_shapes(boxes, shape_type="rectangle", name="DL 当前 ROI 框", edge_width=2, edge_color="yellow", face_color="transparent", scale=cscale)
            self._overview_layers = [img] + ([shapes] if shapes is not None else [])
            try:
                self.viewer.dims.ndisplay = 3
            except Exception:
                pass
            self._status("已显示低分辨率 3D 概览与当前 ROI 框（只读）；点击「3D选区概览」可关闭。")
        except Exception as exc:
            self._status(f"3D 选区概览加载失败：{exc}；当前编辑区不变。")

    def _on_init_mode_changed(self, *_args) -> None:
        new = str(self.init_combo.currentData() or "scratch")
        old = getattr(self, "_last_init_mode", new)
        if new == old:
            return
        active = self.wb.state.get("active_version")
        active_mode = None
        if active:
            active_mode = ((self.wb.state["versions"].get(active) or {}).get("init") or {}).get("init_mode")
        if active and active_mode and active_mode != new:
            answer = QMessageBox.question(
                self, "新建初始化分支",
                f"当前分支是 {active}（{active_mode}）。\n切换到 {new} 会在下次训练时新建一条分支；旧版本、标注、参考都保留，不覆盖原分支。是否继续？",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                self.init_combo.blockSignals(True)
                try:
                    idx = self.init_combo.findData(old)
                    if idx >= 0:
                        self.init_combo.setCurrentIndex(idx)
                finally:
                    self.init_combo.blockSignals(False)
                return
        self._last_init_mode = new
        self._status(f"已选择初始化方式 {new}；下次训练生效。")
        self._refresh_train_availability()

    def _refresh_train_availability(self, *_args) -> None:
        if not hasattr(self, "train_button"):
            return
        if self._task is not None and self._task.is_running():
            self.train_button.setEnabled(False)
            return
        mode = str(self.init_combo.currentData() or "scratch")
        path = self.pretrained_edit.text().strip()
        ok = mode != "pretrained" or Path(path).is_file()
        self.train_button.setEnabled(bool(ok))
        if not ok and mode == "pretrained":
            self._status("预训练初始化需要有效的本地 checkpoint；训练已禁用。可填写路径或改回从零训练。")
        elif not ok:
            self._status("从零训练可用。")

    def _locate_block_clicked(self) -> None:
        bid = self.block_id_edit.text().strip()
        if not bid:
            self._status("请输入块 ID，例如 z0021_y0008_x0001。")
            return
        try:
            self._sync_annotations()
            info = self.wb.replace_slot(self._slot, bid)
            self._refresh_slots()
            self._load_current()
            self._status(f"已手动把 {bid} 换入当前槽；旧 ROI {info.get('old_roi_id')} 的标注/参考保留。")
        except Exception as exc:
            self._status(f"手动定位失败：{exc}")

    def _refresh_versions(self) -> None:
        self.version_combo.blockSignals(True)
        try:
            self.version_combo.clear()
            for vid in sorted(self.wb.state.get("versions", {})):
                self.version_combo.addItem(vid, vid)
            active = self.wb.state.get("active_version")
            if active:
                idx = self.version_combo.findData(active)
                if idx >= 0:
                    self.version_combo.setCurrentIndex(idx)
        finally:
            self.version_combo.blockSignals(False)
        if hasattr(self, "predict_button"):
            self.predict_button.setEnabled(bool(self.wb.state.get("active_version")))
        self._refresh_reference_buttons()

    def _refresh_reference_buttons(self) -> None:
        """Reference-mask save actions depend on an active version and idle state."""
        if not hasattr(self, "confirm_button"):
            return
        active = bool(self.wb.state.get("active_version"))
        busy = bool(
            self._predict_timer.isActive()
            or (self._task is not None and self._task.is_running())
        )
        self.confirm_button.setEnabled(bool(active and not busy and self._current_prediction_ready))
        if hasattr(self, "confirm_batch_button"):
            self.confirm_batch_button.setEnabled(bool(active and not busy))
        self._refresh_reference_metrics()

    @staticmethod
    def _metrics_from_live_rows(version: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
        rowsc = list(rows)
        sum_inter = sum(int(r["intersection"]) for r in rowsc)
        sum_pred = sum(int(r["predicted"]) for r in rowsc)
        sum_ref = sum(int(r["reference"]) for r in rowsc)
        sum_union = sum(int(r["union"]) for r in rowsc)
        return {
            "version": str(version),
            "roi_count": len(rowsc),
            "missing": [],
            "dice_mean": float(np.mean([r["dice"] for r in rowsc])) if rowsc else None,
            "iou_mean": float(np.mean([r["iou"] for r in rowsc])) if rowsc else None,
            "dice_micro": 1.0 if (sum_pred + sum_ref) == 0 else float(2.0 * sum_inter / (sum_pred + sum_ref)),
            "iou_micro": 1.0 if sum_union == 0 else float(sum_inter / sum_union),
            "rois": rowsc,
        }

    def _show_reference_metrics(
        self, metrics: dict[str, Any], total_refs: int, version: str, *, in_progress: bool = False,
    ) -> None:
        n = int(metrics.get("roi_count") or 0)
        if n <= 0:
            if in_progress:
                self.overlap_label.setText(
                    f"参考 Dice — · 后台计算中 0/{total_refs} 块（{version}）"
                )
            else:
                self.overlap_label.setText(
                    f"参考 Dice — · 预测未就绪 0/{total_refs} 块（{version}，先点「推理」）"
                )
            self.overlap_label.setToolTip(
                "后台逐块完成参考重叠计算；尚未有可用的完整预测。"
            )
            self._set_dice_bar(0, "neutral")
            return
        dice = float(metrics.get("dice_mean"))
        iou = float(metrics.get("iou_mean"))
        rows = list(metrics.get("rois") or [])
        missing = list(metrics.get("missing") or [])
        line = f"参考 Dice {dice:.3f} · IoU {iou:.3f} · {n}/{total_refs} 块（{version}"
        line += " · 后台计算中）" if in_progress else "）"
        if missing and not in_progress:
            line += f" · 缺{len(missing)}预测"
        self.overlap_label.setText(line)
        self._set_dice_bar(int(round(dice * 1000.0)), self._dice_color_for(dice))
        details = [
            f"{row['roi_id']} {row['revision']}: Dice {row['dice']:.4f} IoU {row['iou']:.4f} "
            f"(预测 {row['predicted']} 体素 / 参考 {row['reference']} / 交集 {row['intersection']})"
            for row in rows
        ]
        details.append(
            f"合并体素: Dice {metrics['dice_micro']:.4f} · IoU {metrics['iou_micro']:.4f}；"
            "参考来自已保存预测，不等于人工金标准。"
        )
        if in_progress:
            details.append(f"后台计算中：已完成 {n}/{total_refs} 块参考。")
        elif missing:
            details.append("缺预测: " + ", ".join(missing))
        detail_text = "\n".join(details)
        self.overlap_label.setToolTip(detail_text)
        self.dice_bar.setToolTip(
            "参考 Dice 进度条：绿≥0.85；黄 0.60<Dice<0.85；红≤0.60。\n" + detail_text
        )

    def _refresh_reference_metrics(self) -> None:
        """Show Dice/IoU of the active version against saved reference masks.

        During a background prediction refresh, use the per-ROI overlap rows
        completed so far (computed in the worker thread) so the bar updates
        incrementally without blocking the UI thread.
        """
        if not hasattr(self, "overlap_label"):
            return
        version = self.wb.state.get("active_version")
        refs = {
            str(rid): str(rec.get("current"))
            for rid, rec in (self.wb.state.get("references") or {}).items()
            if rec and rec.get("current")
        }
        if not version:
            self.overlap_label.setText("参考 Dice — · 尚无模型版本")
            self.overlap_label.setToolTip("训练至少一版并保存参考 Mask 后，这里会显示当前版本与参考的 Dice/IoU。")
            self._set_dice_bar(0, "neutral")
            return
        if not refs:
            self.overlap_label.setText("参考 Dice — · 尚无已保存参考 Mask")
            self.overlap_label.setToolTip("先点「保存当前参考 Mask」或「保存一批参考 Mask」。")
            self._set_dice_bar(0, "neutral")
            return
        if self._task is not None and self._task.is_running():
            self.overlap_label.setText(f"参考 Dice — · 训练中…（{version} · {len(refs)} 块参考）")
            self._set_dice_bar(0, "neutral")
            return
        if self._predict_timer.isActive():
            if getattr(self, "_live_metric_version", None) == str(version):
                live_rows = list(getattr(self, "_live_metric_rows", []) or [])
                if live_rows:
                    metrics = self._metrics_from_live_rows(str(version), live_rows)
                    self._show_reference_metrics(metrics, len(refs), str(version), in_progress=True)
                    return
            self.overlap_label.setText(f"参考 Dice — · 后台计算中 0/{len(refs)} 块（{version}）")
            self._set_dice_bar(0, "neutral")
            return
        key = (str(version), tuple(sorted(refs.items())))
        if self._reference_metrics_cache_key != key or self._reference_metrics_cache is None:
            try:
                metrics = self.wb.reference_overlap_metrics(
                    version=str(version), roi_ids=list(refs.keys()),
                )
            except Exception as exc:
                self.overlap_label.setText(f"参考 Dice 计算失败：{exc}")
                self.overlap_label.setToolTip(str(exc))
                self._set_dice_bar(0, "neutral")
                return
            self._reference_metrics_cache_key = key
            self._reference_metrics_cache = metrics
        self._show_reference_metrics(self._reference_metrics_cache, len(refs), str(version))

    def _refresh_slots(self) -> None:
        if hasattr(self, "slot_spin"):
            self.slot_spin.blockSignals(True)
            try:
                self.slot_spin.setValue(int(self._slot) + 1)
            finally:
                self.slot_spin.blockSignals(False)

    def _volume_u8(self, rid: str) -> np.ndarray:
        cached = self._cell_cache.get(rid)
        if cached is not None:
            return cached
        rec = self.wb._require_roi(rid)
        raw = self.wb._read_raw_core(self.wb.full_root, self.wb.channel, rec["core_bbox_zyx"]).astype(np.float32)
        sample = raw[:: max(1, raw.shape[0] // 8), :: max(1, raw.shape[1] // 64), :: max(1, raw.shape[2] // 64)]
        lo, hi = np.percentile(sample, [1.0, 99.0]) if sample.size else (0.0, 1.0)
        u8 = (
            np.clip((raw - lo) / max(1.0, hi - lo), 0, 1) * (255.0 * DISPLAY_BRIGHTNESS)
        ).astype(np.uint8)
        self._cell_cache[rid] = u8
        return u8

    def _ensure_position_3d(self) -> bool:
        """Create one low-resolution PyVista 3D tissue view (offscreen)."""
        if self._position_3d_plotter is not None:
            return True
        if self._position_3d_error is not None or self.preview_root is None:
            return False
        try:
            import zarr
            import pyvista as pv

            path = self.preview_root / f"{self.wb.channel}.zarr" / "0"
            ov = zarr.open_array(str(path), mode="r")
            pz, py, px = (int(v) for v in ov.shape)
            stride = max(1, int(np.ceil(py / 300.0)))
            z_stride = max(stride, int(np.ceil(pz / 160.0)))
            coarse = np.asarray(ov[::z_stride, ::stride, ::stride], dtype=np.float32)
            if coarse.size == 0 or not np.isfinite(coarse).any():
                return False
            coarse = np.log1p(np.maximum(coarse, 0.0))
            finite = coarse[np.isfinite(coarse)]
            lo, hi = np.percentile(finite, [1.0, 99.5])
            if not np.isfinite(hi) or hi <= lo:
                hi = float(lo) + 1.0
            norm = np.clip((coarse - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
            cz, cy, cx = (int(v) for v in coarse.shape)
            full_z, full_y, full_x = (float(v) for v in self.wb.grid.full_shape_zyx)
            spacing = (
                full_x / max(1, cx - 1),
                full_y / max(1, cy - 1),
                full_z / max(1, cz - 1),
            )
            volume = pv.ImageData(dimensions=(cx, cy, cz), spacing=spacing, origin=(0, 0, 0))
            volume.point_data["v"] = np.ascontiguousarray(np.transpose(norm, (2, 1, 0))).ravel(order="F")
            pv.OFF_SCREEN = True
            pl = pv.Plotter(off_screen=True, window_size=(300, 220))
            pl.set_background("#0b0d10")
            pl.add_volume(
                volume, scalars="v", cmap="gray", clim=[0.0, 1.0],
                opacity=[0.0, 0.0, 0.0, 0.03, 0.08, 0.2, 0.45, 0.8],
                shade=True, ambient=0.35, diffuse=0.8, specular=0.15,
                specular_power=20,
            )
            pl.view_isometric()
            pl.camera.zoom(1.15)
            self._position_3d_plotter = pl
            self._init_position_3d_orbit(pl)
            return True
        except Exception as exc:
            self._position_3d_error = str(exc)
            self._position_3d_plotter = None
            return False

    def _refresh_position_overview(self) -> None:
        if not hasattr(self, "position_3d_label"):
            return
        if not self._ensure_position_3d():
            self.position_3d_label.setVisible(False)
            return
        self._snapshot_position_3d(force_render=False)

    @staticmethod
    def _position_box_corners(bounds: Any) -> list[tuple[float, float, float]]:
        (z0, z1), (y0, y1), (x0, x1) = bounds
        # (x, y, z) order; top face z1 corners are indices 1,3,7,5.
        return [
            (x0, y0, z0), (x0, y0, z1), (x0, y1, z0), (x0, y1, z1),
            (x1, y0, z0), (x1, y0, z1), (x1, y1, z0), (x1, y1, z1),
        ]

    def _draw_position_3d_boxes(self, painter: QPainter, pl: Any, w: int, h: int) -> None:
        import vtk

        rwx, rwy = pl.render_window.GetSize()
        coord = vtk.vtkCoordinate()
        coord.SetCoordinateSystemToWorld()

        def project(p: tuple[float, float, float]) -> QPointF:
            coord.SetValue(float(p[0]), float(p[1]), float(p[2]))
            d = coord.GetComputedDisplayValue(pl.renderer)
            return QPointF(
                float(d[0]) * w / max(1, rwx),
                (float(rwy) - float(d[1])) * h / max(1, rwy),
            )

        canvas = list(self.wb.state.get("canvas", []))[:9]
        order = list(range(len(canvas)))
        order.sort(key=lambda i: 1 if i == self._slot else 0)
        edges = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6),
                 (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]
        font = QFont()
        font.setPixelSize(8)
        font.setBold(True)
        for i in order:
            rid = canvas[i]
            if not rid:
                continue
            rec = (self.wb.state.get("rois") or {}).get(rid)
            if not rec:
                continue
            pts = [project(p) for p in self._position_box_corners(rec["core_bbox_zyx"])]
            if not all(np.isfinite([q.x(), q.y()]).all() for q in pts):
                continue
            is_current = i == self._slot
            color = QColor("#ffffff") if is_current else QColor("#ffae32")
            face = QColor(color)
            face.setAlpha(110 if is_current else 62)
            painter.setBrush(face)
            painter.setPen(Qt.NoPen)
            painter.drawPolygon(QPolygonF([pts[1], pts[3], pts[7], pts[5]]))
            pen = QPen(color, 3.0 if is_current else 1.8)
            pen.setJoinStyle(Qt.RoundJoin)
            pen.setCapStyle(Qt.RoundCap)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            for a, b in edges:
                painter.drawLine(pts[a], pts[b])
            cx = float(np.mean([q.x() for q in pts]))
            cy = float(np.mean([q.y() for q in pts]))
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(10, 12, 16, 200))
            painter.drawEllipse(QPointF(cx, cy), 5.5, 5.5)
            painter.setFont(font)
            painter.setPen(color)
            painter.drawText(QRectF(cx - 5.5, cy - 5.5, 11.0, 11.0), Qt.AlignCenter, str(i + 1))

    def _snapshot_position_3d(self, force_render: bool = True) -> None:
        pl = self._position_3d_plotter
        if pl is None or not hasattr(self, "position_3d_label"):
            return
        try:
            if force_render or self._position_3d_base_img is None:
                pl.render()
                img = pl.screenshot(return_img=True)
                if img is None:
                    self.position_3d_label.setVisible(False)
                    return
                self._position_3d_base_img = np.ascontiguousarray(
                    img[:, :, :3], dtype=np.uint8,
                ).copy()
            base = self._position_3d_base_img
            if base is None:
                self.position_3d_label.setVisible(False)
                return
            h, w = (int(v) for v in base.shape[:2])
            qimg = QImage(base.data, w, h, w * 3, QImage.Format_RGB888).copy()
            painter = QPainter(qimg)
            try:
                painter.setRenderHint(QPainter.Antialiasing, True)
                self._draw_position_3d_boxes(painter, pl, w, h)
            finally:
                painter.end()
            self.position_3d_label.setPixmap(QPixmap.fromImage(qimg))
            self.position_3d_label.setVisible(True)
        except Exception:
            self.position_3d_label.setVisible(False)

    def _init_position_3d_orbit(self, pl: Any) -> None:
        try:
            target = np.asarray(pl.camera.focal_point, dtype=float)
            vec = np.asarray(pl.camera.position, dtype=float) - target
            radius = float(np.linalg.norm(vec))
            if radius <= 0:
                return
            pitch = float(np.degrees(np.arcsin(np.clip(vec[2] / radius, -1.0, 1.0))))
            yaw = float(np.degrees(np.arctan2(vec[0], vec[1])))
            angle = float(pl.camera.view_angle)
            self._position_3d_target = target
            self._position_3d_radius = radius
            self._position_3d_yaw = yaw
            self._position_3d_pitch = pitch
            self._position_3d_view_angle = angle
            self._position_3d_home_yaw = yaw
            self._position_3d_home_pitch = pitch
            self._position_3d_home_view_angle = angle
        except Exception:
            pass

    def _apply_position_3d_camera(self) -> None:
        pl = self._position_3d_plotter
        target = self._position_3d_target
        if pl is None or target is None:
            return
        yaw = float(np.radians(self._position_3d_yaw))
        pitch = float(np.radians(self._position_3d_pitch))
        cp = float(np.cos(pitch))
        direction = np.array([cp * np.sin(yaw), cp * np.cos(yaw), np.sin(pitch)])
        pos = np.asarray(target, dtype=float) + float(self._position_3d_radius) * direction
        cam = pl.camera
        cam.SetFocalPoint(float(target[0]), float(target[1]), float(target[2]))
        cam.SetPosition(float(pos[0]), float(pos[1]), float(pos[2]))
        cam.SetViewUp(0.0, 0.0, 1.0)
        cam.view_angle = float(self._position_3d_view_angle)

    def _orbit_position_3d(self, dx: float, dy: float) -> None:
        if self._position_3d_plotter is None or self._position_3d_target is None:
            return
        try:
            # Clamp per-event deltas and pitch: never gimbal-flip, even when
            # the pointer runs beyond the thumbnail or screen edge.
            dx = float(np.clip(float(dx), -80.0, 80.0))
            dy = float(np.clip(float(dy), -80.0, 80.0))
            self._position_3d_yaw = float(
                (self._position_3d_yaw - dx * 0.55 + 180.0) % 360.0 - 180.0
            )
            self._position_3d_pitch = float(
                np.clip(self._position_3d_pitch + dy * 0.45, -85.0, 85.0)
            )
            self._apply_position_3d_camera()
            self._snapshot_position_3d(force_render=True)
        except Exception:
            pass

    def _zoom_position_3d(self, steps: float) -> None:
        if self._position_3d_plotter is None or self._position_3d_target is None:
            return
        try:
            angle = float(self._position_3d_view_angle) / (1.12 ** float(steps))
            self._position_3d_view_angle = float(np.clip(angle, 5.0, 120.0))
            self._apply_position_3d_camera()
            self._snapshot_position_3d(force_render=True)
        except Exception:
            pass

    def _reset_position_3d(self) -> None:
        if self._position_3d_plotter is None or self._position_3d_target is None:
            return
        try:
            self._position_3d_yaw = float(self._position_3d_home_yaw)
            self._position_3d_pitch = float(self._position_3d_home_pitch)
            self._position_3d_view_angle = float(self._position_3d_home_view_angle)
            self._apply_position_3d_camera()
            self._snapshot_position_3d(force_render=True)
        except Exception:
            pass

    @staticmethod
    def _mouse_event_global_pos(event) -> tuple[int, int]:
        try:
            pt = event.globalPosition().toPoint()
            return int(pt.x()), int(pt.y())
        except Exception:
            pt = event.globalPos()
            return int(pt.x()), int(pt.y())

    def _finish_position_3d_drag(self) -> None:
        if not getattr(self, "_position_3d_drag", False):
            return
        self._position_3d_drag = False
        try:
            self.position_3d_label.releaseMouse()
        except Exception:
            pass
        try:
            self.position_3d_label.setCursor(Qt.OpenHandCursor)
        except Exception:
            pass

    def eventFilter(self, obj, event) -> bool:
        if hasattr(self, "position_3d_label") and obj is self.position_3d_label:
            etype = event.type()
            if etype == QEvent.MouseButtonDblClick and event.button() == Qt.LeftButton:
                self._finish_position_3d_drag()
                self._reset_position_3d()
                return True
            if etype == QEvent.MouseButtonPress and event.button() == Qt.LeftButton:
                self._position_3d_drag = True
                self._position_3d_last = self._mouse_event_global_pos(event)
                try:
                    # Keep receiving moves outside the 300×220 thumbnail.
                    self.position_3d_label.grabMouse()
                except Exception:
                    pass
                self.position_3d_label.setCursor(Qt.ClosedHandCursor)
                return True
            if etype == QEvent.MouseMove and getattr(self, "_position_3d_drag", False):
                x, y = self._mouse_event_global_pos(event)
                lx, ly = self._position_3d_last
                self._position_3d_last = (x, y)
                dx, dy = x - lx, y - ly
                if dx or dy:
                    self._orbit_position_3d(dx, dy)
                return True
            if etype == QEvent.MouseButtonRelease and getattr(self, "_position_3d_drag", False):
                self._finish_position_3d_drag()
                return True
            if etype == QEvent.Wheel and self._position_3d_plotter is not None:
                delta = event.angleDelta().y()
                if delta:
                    self._zoom_position_3d(float(delta) / 120.0)
                return True
        return super().eventFilter(obj, event)

    def _preview_border_polygons(self, slot: int, z_n: int, h: int, w: int) -> np.ndarray:
        row, col = divmod(int(slot), 3)
        y0 = self._preview_gap + row * (h + self._preview_gap)
        x0 = self._preview_gap + col * (w + self._preview_gap)
        ya, yb = y0 + 1.0, y0 + h - 1.0
        xa, xb = x0 + 1.0, x0 + w - 1.0
        return np.asarray(
            [[[z, ya, xa], [z, ya, xb], [z, yb, xb], [z, yb, xa]] for z in range(int(z_n))],
            dtype=np.float64,
        )

    def _update_preview_border(self, slot: int | None = None) -> None:
        layer = self._preview_border_layer
        if layer is None or self._preview_layer is None:
            return
        try:
            z_n = int(self._preview_layer.data.shape[0])
            h, w = self._preview_cell
            layer.data = self._preview_border_polygons(
                self._slot if slot is None else int(slot), z_n, h, w,
            )
        except Exception:
            pass

    def _render_preview_montage(self) -> None:
        """9 槽只读预览直接画在 napari canvas 的 3x3 montage 中。"""
        old_step = None
        try:
            old_step = tuple(int(v) for v in self.viewer.dims.current_step[:3])
        except Exception:
            pass
        self._remove_layers()
        self.slice_status_label.setText("")
        canvas = list(self.wb.state.get("canvas", []))
        valid = [rid for rid in canvas if rid]
        if not valid:
            self.roi_label.setText("预览 · 没有 ROI")
            return
        first_shape = tuple(self.wb._require_roi(valid[0])["core_bbox_zyx"][i][1] - self.wb._require_roi(valid[0])["core_bbox_zyx"][i][0] for i in range(3))
        z_n, h, w = (int(v) for v in first_shape)
        gap = self._preview_gap
        montage = np.zeros((z_n, 3 * h + 4 * gap, 3 * w + 4 * gap), dtype=np.uint8)
        active_version = self.wb.state.get("active_version")
        overlay = np.zeros_like(montage) if active_version else None
        overlay_available = False
        current_prediction_ready = False
        pred_ready_slots: set[int] = set()
        for i, rid in enumerate(canvas[:9]):
            if not rid:
                continue
            volume = self._volume_u8(rid)
            if volume.shape != (z_n, h, w):
                continue
            y0 = gap + (i // 3) * (h + gap)
            x0 = gap + (i % 3) * (w + gap)
            montage[:, y0 : y0 + h, x0 : x0 + w] = volume
            if overlay is not None:
                try:
                    pred = self.wb.get_prediction(str(active_version), rid)
                except Exception:
                    pred = None
                if pred is not None and tuple(pred.shape) == (z_n, h, w):
                    overlay_available = True
                    pred_ready_slots.add(i)
                    if i == self._slot:
                        current_prediction_ready = True
                    cell = (np.asarray(pred) > 0).astype(np.uint8)
                    overlay[:, y0 : y0 + h, x0 : x0 + w] = cell
        self._preview_cell = (h, w)
        self._preview_layer = self.viewer.add_image(
            montage, name=f"DL 9槽×{z_n}层预览（只读，白框=当前槽）", scale=(1, 1, 1),
        )
        self._layers = [self._preview_layer]
        if overlay is not None and overlay_available:
            from napari.utils.colormaps import DirectLabelColormap
            colormap = DirectLabelColormap(color_dict={
                0: np.zeros(4, dtype=np.float32),
                1: np.array([1.0, 0.42, 0.0, 0.78], dtype=np.float32),
                None: np.zeros(4, dtype=np.float32),
            })
            self._preview_prediction_layer = self.viewer.add_labels(
                overlay, name=f"DL 9槽预测叠加 · {active_version}（只读，橙色）",
                opacity=0.68, scale=(1, 1, 1), colormap=colormap,
            )
            self._preview_prediction_layer.editable = False
            try:
                self._select_only_layer(self._preview_layer)
            except Exception:
                pass
        else:
            self._preview_prediction_layer = None
        self._preview_border_layer = None
        try:
            border_data = self._preview_border_polygons(self._slot, z_n, h, w)
            self._preview_border_layer = self.viewer.add_shapes(
                border_data, shape_type="polygon",
                edge_color=np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
                face_color=np.zeros(4, dtype=np.float32), edge_width=2.0,
                name="DL 当前槽白框（只读）", scale=(1, 1, 1),
            )
            self._preview_border_layer.editable = False
        except Exception:
            self._preview_border_layer = None
        self._annotation_layer = None
        self._current_prediction_ready = bool(active_version and current_prediction_ready)
        self._preview_pred_ready_slots = pred_ready_slots
        self._refresh_reference_buttons()
        self.roi_label.setText(
            f"{self._slot + 1}/{len(canvas)} · "
            f"{canvas[self._slot] if self._slot < len(canvas) and canvas[self._slot] else '空'}"
        )
        self._refresh_position_overview()
        try:
            self.viewer.dims.ndisplay = 2
        except Exception:
            pass
        try:
            if old_step is not None:
                self.viewer.dims.current_step = (
                    min(max(old_step[0], 0), z_n - 1),
                    min(max(old_step[1], 0), montage.shape[1] - 1),
                    min(max(old_step[2], 0), montage.shape[2] - 1),
                )
        except Exception:
            pass
        try:
            self._select_only_layer(self._preview_layer)
        except Exception:
            pass

    def _set_display_mode(self, mode: str) -> None:
        if mode not in ("preview", "annotate"):
            return
        try:
            self._sync_annotations()
        except Exception as exc:
            self._status(f"切换模式前标注保存失败，留在原模式：{exc}")
            return
        self._display_mode = mode
        if hasattr(self, "sam_group"):
            self.sam_group.setVisible(mode == "annotate")
        if hasattr(self, "preview_mode_button"):
            self.preview_mode_button.setChecked(mode == "preview")
            self.annotate_mode_button.setChecked(mode == "annotate")
        if mode == "preview":
            self._render_preview_montage()
            self._status("")
        else:
            try:
                self._load_current()
            except Exception as exc:
                try:
                    (self.wb.root / "ui_error.log").write_text(traceback.format_exc(), encoding="utf-8")
                except Exception:
                    pass
                self._display_mode = "preview"
                if hasattr(self, "sam_group"):
                    self.sam_group.setVisible(False)
                try:
                    self._render_preview_montage()
                except Exception:
                    pass
                self._status(f"切换到标注失败，已保持预览（未丢数据）：{exc}")
                return
            try:
                saved_dims = (self.wb.state.get("ui") or {}).get("dims")
                shape = getattr(self, "_annotation_shape", None)
                applied = False
                if isinstance(saved_dims, list) and len(saved_dims) >= 3 and shape is not None:
                    z, y, x = (int(v) for v in saved_dims[:3])
                    if 0 <= z < shape[0] and 0 <= y < shape[1] and 0 <= x < shape[2]:
                        self.viewer.dims.current_step = (z, y, x)
                        applied = True
                if not applied and shape is not None:
                    self.viewer.dims.current_step = (
                        int(shape[0]) // 2, int(shape[1]) // 2, int(shape[2]) // 2,
                    )
                self.viewer.dims.ndisplay = 2
            except Exception:
                pass
            self._status("")

    def _on_slot_spin_changed(self, value: int) -> None:
        if int(value) - 1 != self._slot:
            if self._display_mode == "preview":
                self._select_preview_slot(int(value) - 1)
            else:
                self._select_slot(int(value) - 1)

    def _on_viewer_click(self, viewer, event) -> None:
        if self._display_mode != "preview" or self._preview_layer is None:
            return
        try:
            pos = tuple(float(v) for v in tuple(viewer.cursor.position)[-2:])
            y, x = pos[0], pos[1]
            h, w = self._preview_cell
            gap = self._preview_gap
            row = int(y // (h + gap))
            col = int(x // (w + gap))
            if not (0 <= row < 3 and 0 <= col < 3):
                return
            ry, rx = y - row * (h + gap) - gap, x - col * (w + gap) - gap
            if not (0 <= ry <= h and 0 <= rx <= w):
                return
            slot = row * 3 + col
            if slot < len(self.wb.state.get("canvas", [])) and self.wb.state["canvas"][slot]:
                if slot != self._slot:
                    self._select_preview_slot(slot)
        except Exception:
            return

    def _select_preview_slot(self, slot: int) -> None:
        """Fast preview slot switch: no layer rebuild, no Z jump, no disk reads."""
        slot = int(slot)
        if slot == self._slot:
            return
        canvas = list(self.wb.state.get("canvas", []))
        if slot < 0 or slot >= len(canvas):
            return
        self._slot = slot
        self._refresh_slots()
        self._update_preview_border(slot)
        rid = canvas[slot]
        self.roi_label.setText(f"{slot + 1}/{len(canvas)} · {rid or '空'}")
        self._current_prediction_ready = bool(
            self.wb.state.get("active_version") and slot in self._preview_pred_ready_slots
        )
        self._refresh_reference_buttons()
        self._refresh_position_overview()
        self._save_ui_position()
        self._status("")

    def _remove_layers(self) -> None:
        # Any in-flight SAM result belongs to the layers being removed.
        self._sam_generation += 1
        with self._sam_worker_lock:
            self._sam_pending_request = None
        try:
            self._sam_debounce.stop()
        except Exception:
            pass
        if hasattr(self, "sam_button"):
            self.sam_button.blockSignals(True)
            try:
                self.sam_button.setChecked(False)
            finally:
                self.sam_button.blockSignals(False)
        self._sam_clearing = True
        try:
            for layer in (self._sam_box_layer, self._sam_preview_layer):
                if layer is not None:
                    try:
                        if layer in self.viewer.layers:
                            self.viewer.layers.remove(layer)
                    except Exception:
                        pass
        finally:
            self._sam_clearing = False
        self._sam_box_layer = None
        self._sam_preview_layer = None
        self._sam_preview_data = None
        self._sam_result = None
        try:
            if self._preview_prediction_layer is not None and self._preview_prediction_layer in self.viewer.layers:
                self.viewer.layers.remove(self._preview_prediction_layer)
        except Exception:
            pass
        self._preview_prediction_layer = None
        try:
            if self._preview_border_layer is not None and self._preview_border_layer in self.viewer.layers:
                self.viewer.layers.remove(self._preview_border_layer)
        except Exception:
            pass
        self._preview_border_layer = None
        for layer in list(self._layers):
            try:
                if layer in self.viewer.layers:
                    self.viewer.layers.remove(layer)
            except Exception:
                pass
        self._layers = []
        self._annotation_layer = None
        self._annotation_shape = None
        if hasattr(self, "slice_status_label"):
            self.slice_status_label.setText("")
        self._refresh_sam_controls()

    def _select_only_layer(self, layer) -> None:
        selection = self.viewer.layers.selection
        try:
            selection.clear()
        except Exception:
            pass
        try:
            selection.add(layer)
        except Exception:
            pass
        try:
            selection.active = layer
        except Exception:
            pass
        try:
            self.viewer.layers.selection.active = layer
        except Exception:
            pass

    def _activate_annotation_layer(self, *, reset_selected_label: bool = False) -> None:
        """Make the editable training-label layer the unambiguous paint target."""
        if self._annotation_layer is None:
            return
        self._annotation_layer.editable = True
        if reset_selected_label:
            self._annotation_layer.selected_label = 1
        self._annotation_layer.mode = "paint"
        self._annotation_layer.brush_size = 16
        self._select_only_layer(self._annotation_layer)

    def _refresh_sam_controls(self) -> None:
        if not hasattr(self, "sam_button"):
            return
        editable = bool(self._display_mode == "annotate" and self._annotation_layer is not None)
        self.sam_button.setEnabled(editable)
        has_box = False
        try:
            has_box = self._sam_box_layer is not None and len(self._sam_box_layer.data) > 0
        except Exception:
            pass
        ready = bool(editable and self._sam_result is not None)
        visible = False
        if ready:
            try:
                visible = int(tuple(self.viewer.dims.current_step)[0]) == int(self._sam_result.get("z", -1))
            except Exception:
                visible = False
        self.sam_candidate_button.setEnabled(bool(ready and len(self._sam_result.get("order", [])) > 1))
        self.sam_clear_button.setEnabled(bool(editable and (has_box or self._sam_result is not None)))
        self.sam_positive_button.setEnabled(bool(visible))
        self.sam_negative_button.setEnabled(bool(visible))

    def _ensure_sam_layers(self) -> None:
        if self._display_mode != "annotate" or self._annotation_layer is None or self._annotation_shape is None:
            raise RuntimeError("请先点击「标注当前 ROI」进入标注模式。")
        spacing = tuple(float(v) for v in self.wb.grid.spacing_zyx_um)
        if self._sam_box_layer is None or self._sam_box_layer not in self.viewer.layers:
            layer = self.viewer.add_shapes(
                name="SAM 框选（当前层矩形）", ndim=3, scale=spacing,
                edge_color="#00D5FF", face_color="transparent",
                edge_width=0.2, opacity=1.0,
            )
            layer.editable = True
            layer.events.data.connect(self._on_sam_box_changed)
            self._sam_box_layer = layer
        if self._sam_preview_layer is None or self._sam_preview_layer not in self.viewer.layers:
            from napari.utils.colormaps import DirectLabelColormap
            data = np.zeros(tuple(self._annotation_shape), dtype=np.uint8)
            colormap = DirectLabelColormap(color_dict={
                0: np.zeros(4, dtype=np.float32),
                1: np.array([0.0, 0.85, 1.0, 0.72], dtype=np.float32),
                None: np.zeros(4, dtype=np.float32),
            })
            layer = self.viewer.add_labels(
                data, name="SAM 自动分割预览（只读）", opacity=0.62,
                scale=spacing, colormap=colormap,
            )
            layer.editable = False
            self._sam_preview_data = data
            self._sam_preview_layer = layer

    def _on_sam_tool_toggled(self, checked: bool) -> None:
        if self._sam_clearing:
            return
        try:
            if checked:
                if self._display_mode != "annotate" or self._annotation_shape is None:
                    raise RuntimeError("请先点击「标注当前 ROI」进入标注模式。")
                self._ensure_sam_layers()
                self._sam_box_layer.mode = "add_rectangle"
                self._select_only_layer(self._sam_box_layer)
                self._status("SAM 框选已开启：在当前 Z 层拖矩形，松手自动显示预览；拖动/缩放框会重新计算；再次点「SAM 框选」返回标注。")
            else:
                if self._sam_box_layer is not None and self._sam_box_layer in self.viewer.layers:
                    try:
                        self._sam_box_layer.mode = "pan_zoom"
                    except Exception:
                        pass
                if self._display_mode == "annotate" and self._annotation_layer is not None:
                    try:
                        self._activate_annotation_layer()
                    except Exception:
                        pass
        except Exception as exc:
            self.sam_button.blockSignals(True)
            try:
                self.sam_button.setChecked(False)
            finally:
                self.sam_button.blockSignals(False)
            self._status(f"SAM 框选未开启：{exc}")
        finally:
            self._refresh_sam_controls()

    def _selected_sam_box(self) -> dict[str, Any] | None:
        layer = self._sam_box_layer
        if layer is None:
            return None
        data = layer.data
        if len(data) == 0:
            return None
        selected = list(layer.selected_data)
        idx = max(selected) if selected else len(data) - 1
        idx = min(max(int(idx), 0), len(data) - 1)
        if str(layer.shape_type[idx]) != "rectangle":
            raise ValueError("请用矩形框选；当前形状不是矩形。")
        pts = np.asarray(data[idx], dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError("SAM 矩形必须位于当前 3D 网格的某一层。")
        zmin, zmax = float(pts[:, 0].min()), float(pts[:, 0].max())
        if zmax - zmin > 0.01:
            raise ValueError("矩形横跨多个 Z 层；请在同一层重新框选。")
        z = int(round((zmin + zmax) * 0.5))
        _nz, h, w = (int(v) for v in self._annotation_shape)
        if not (0 <= z < h):
            raise ValueError("框选所在的 Z 层超出当前 ROI。")
        ys, xs = pts[:, 1], pts[:, 2]
        x0, x1 = max(0, int(np.floor(xs.min()))), min(w - 1, int(np.ceil(xs.max())))
        y0, y1 = max(0, int(np.floor(ys.min()))), min(h - 1, int(np.ceil(ys.max())))
        if x1 <= x0 or y1 <= y0:
            raise ValueError("框选范围太小，请拖出一个更大的矩形。")
        canvas = self.wb.state.get("canvas", [])
        rid = canvas[self._slot] if self._slot < len(canvas) else None
        if not rid:
            raise ValueError("当前槽位没有 ROI。")
        return {"roi_id": str(rid), "z": z, "box_xyxy": [x0, y0, x1, y1], "shape_index": idx}

    def _invalidate_sam_result(self) -> None:
        self._sam_generation += 1
        self._sam_result = None
        if self._sam_preview_layer is not None and self._sam_preview_data is not None:
            try:
                self._sam_preview_data[:] = 0
                self._sam_preview_layer.data = self._sam_preview_data
                self._sam_preview_layer.refresh()
            except Exception:
                pass
        self._refresh_sam_controls()

    def _on_sam_box_changed(self, _event=None) -> None:
        if self._sam_clearing or self._display_mode != "annotate":
            return
        try:
            self._sam_debounce.stop()
            self._invalidate_sam_result()
            info = self._selected_sam_box()
            if info is None:
                self._status("SAM 已无矩形框；训练标注未改动。")
                return
            self._sam_debounce.start()
            self._status("SAM 框选已变化，正在更新预览…")
        except Exception as exc:
            self._status(f"SAM 框选无效：{exc}")
            self._refresh_sam_controls()

    def _start_sam_request(self) -> None:
        if self._display_mode != "annotate":
            return
        try:
            info = self._selected_sam_box()
            if info is None:
                return
            if self._raw_layer is None:
                return
            z = int(info["z"])
            raw = self._raw_layer.data[z]
            image_u8 = (np.clip(np.asarray(raw, dtype=np.float32), 0.0, 1.0) * 255.0).round().astype(np.uint8)
            request = {
                "generation": int(self._sam_generation),
                **info,
                "image_u8": image_u8,
            }
            with self._sam_worker_lock:
                self._sam_pending_request = request
                start_worker = not self._sam_worker_running
                if start_worker:
                    self._sam_worker_running = True
            if start_worker:
                threading.Thread(target=self._sam_worker_loop, name="lsa-dl-sam", daemon=True).start()
            self._sam_timer.start()
            self._status("SAM 正在处理当前框选（只读预览，不改训练标注）…")
            self._refresh_sam_controls()
        except Exception as exc:
            self._status(f"SAM 请求无效：{exc}")
            self._refresh_sam_controls()

    def _sam_worker_loop(self) -> None:
        """One background worker; coalesce rapid box edits to the latest request."""
        while True:
            with self._sam_worker_lock:
                request = self._sam_pending_request
                self._sam_pending_request = None
                if request is None:
                    self._sam_worker_running = False
                    return
            try:
                generation = int(request["generation"])
                if generation != self._sam_generation:
                    continue
                if self._sam_predictor is None:
                    self._sam_predictor = self._sam_predictor_factory()
                result = self._sam_predictor.predict(
                    request["image_u8"], request["box_xyxy"], image_key=(request["roi_id"], request["z"]),
                )
            except Exception as exc:
                self._sam_results.put({"generation": int(request.get("generation", -1)), "error": str(exc)})
            else:
                self._sam_results.put({
                    "generation": generation, "result": result,
                    "roi_id": request["roi_id"], "z": int(request["z"]),
                    "box": list(request["box_xyxy"]),
                })

    def _poll_sam_results(self) -> None:
        while True:
            try:
                item = self._sam_results.get_nowait()
            except queue.Empty:
                break
            if int(item.get("generation", -1)) != self._sam_generation:
                continue
            if item.get("error"):
                self._sam_result = None
                self._status(f"SAM 不可用：{item.get('error')}")
                self._refresh_sam_controls()
                continue
            self._apply_sam_result(item)
        with self._sam_worker_lock:
            running = self._sam_worker_running
        if not running and self._sam_results.empty():
            self._sam_timer.stop()

    def _apply_sam_result(self, item: dict[str, Any]) -> None:
        generation = int(item.get("generation", -1))
        if generation != self._sam_generation or self._display_mode != "annotate" or self._annotation_shape is None:
            return
        canvas = self.wb.state.get("canvas", [])
        current = canvas[self._slot] if self._slot < len(canvas) else None
        if self._sam_preview_layer is None or not current or current != item.get("roi_id"):
            return
        result = item.get("result") or {}
        masks = np.asarray(result.get("masks"), dtype=bool)
        scores = np.asarray(result.get("scores"), dtype=float).reshape(-1)
        if masks.ndim != 3 or masks.shape[0] != scores.shape[0] or tuple(masks.shape[1:]) != tuple(self._annotation_shape[1:]):
            self._status("SAM 返回的 mask 形状与当前 ROI 不一致，已忽略。")
            return
        order = [int(i) for i in result.get("order", []) if 0 <= int(i) < len(masks) and bool(masks[int(i)].any())]
        if not order:
            self._status("SAM 未返回非空候选，请调整框选后重试。")
            return
        self._sam_result = {
            "generation": generation, "roi_id": str(current), "z": int(item["z"]),
            "box": list(result.get("box_xyxy") or item.get("box") or []),
            "masks": masks, "scores": scores, "order": order, "index": 0,
        }
        self._show_sam_candidate()
        # After the first rectangle, switch to SELECT so dragging/scaling the
        # box triggers a fresh data event and a freshly painted preview.
        if self._sam_box_layer is not None and self._sam_box_layer in self.viewer.layers:
            if self._sam_box_layer.mode == "add_rectangle":
                try:
                    self._sam_box_layer.mode = "select"
                except Exception:
                    pass
        score = float(scores[order[0]])
        self._status(
            f"SAM 预览完成：候选 1/{len(order)}（score {score:.3f}）。"
            "可拖动/缩放框重算；点「采用为阳性/阴性」写入训练标注，或再次点「SAM 框选」返回标注。"
        )
        self._refresh_sam_controls()

    def _show_sam_candidate(self) -> None:
        result = self._sam_result
        if result is None or self._sam_preview_layer is None or self._sam_preview_data is None:
            return
        idx = int(result["index"]) % len(result["order"])
        z = int(result["z"])
        mask = result["masks"][result["order"][idx]]
        self._sam_preview_data[:] = 0
        self._sam_preview_data[z] = mask.astype(np.uint8)
        self._sam_preview_layer.data = self._sam_preview_data
        self._sam_preview_layer.refresh()

    def _sam_candidate_clicked(self) -> None:
        result = self._sam_result
        if result is None:
            return
        result["index"] = (int(result["index"]) + 1) % len(result["order"])
        self._show_sam_candidate()
        idx = int(result["index"])
        self._status(
            f"SAM 候选 {idx + 1}/{len(result['order'])}（score {float(result['scores'][result['order'][idx]]):.3f}）；未写训练标注。"
        )
        self._refresh_sam_controls()

    def _sam_clear_clicked(self) -> None:
        self._sam_debounce.stop()
        self._invalidate_sam_result()
        self._sam_clearing = True
        try:
            if self._sam_box_layer is not None and self._sam_box_layer in self.viewer.layers:
                try:
                    self._sam_box_layer.data = []
                except Exception:
                    pass
        finally:
            self._sam_clearing = False
        if self.sam_button.isChecked():
            self.sam_button.setChecked(False)
        elif self._display_mode == "annotate" and self._annotation_layer is not None:
            try:
                self._activate_annotation_layer()
            except Exception:
                pass
        self._status("已清除 SAM 框选与预览；训练标注、预测和参考未改动。")
        self._refresh_sam_controls()

    def _sam_apply_clicked(self, label: int) -> None:
        result = self._sam_result
        if result is None or self._annotation_layer is None:
            self._status("没有可采用的 SAM 预览。")
            return
        try:
            current_z = int(tuple(self.viewer.dims.current_step)[0])
        except Exception:
            current_z = None
        if current_z != int(result["z"]):
            self._status(f"SAM 预览在第 {int(result['z'])} 层；请先回到该层再采用，避免写到不可见的层。")
            return
        canvas = self.wb.state.get("canvas", [])
        current = canvas[self._slot] if self._slot < len(canvas) else None
        if not current or current != result.get("roi_id"):
            self._status("SAM 预览属于另一块 ROI，已拒绝写入。")
            return
        try:
            arr = np.array(self._annotation_layer.data, dtype=np.uint8, copy=True)
            if tuple(arr.shape) != tuple(self._annotation_shape):
                raise ValueError("训练标注形状已变化，请重新框选。")
            idx = int(result["index"]) % len(result["order"])
            mask = result["masks"][result["order"][idx]]
            z = int(result["z"])
            count = int(mask.sum())
            arr[z][mask] = int(label)
            self._annotation_layer.data = arr
            self._annotation_layer.refresh()
            self._sync_annotations()
            self._sam_clear_clicked()
            self._status(
                f"已将 SAM 候选 {idx + 1}/{len(result['order'])} 写入 {current} 第 {z} 层训练标注={int(label)}"
                f"（{count} 像素）；未改预测/参考，尚未训练。"
            )
        except Exception as exc:
            self._status(f"采用 SAM 预览失败：{exc}")

    def _on_viewer_step_changed(self, _event=None) -> None:
        if self._display_mode == "annotate":
            self._refresh_sam_controls()
            self._refresh_annotation_activation()

    def _on_annotation_data_changed(self, _event=None) -> None:
        if self._display_mode == "annotate":
            self._refresh_annotation_activation()

    def _refresh_annotation_activation(self) -> None:
        """Show the slice-level sparse supervision state for the current ROI."""
        if not hasattr(self, "slice_status_label"):
            return
        if self._display_mode != "annotate" or self._annotation_layer is None:
            self.slice_status_label.setText("")
            return
        try:
            data = np.asarray(self._annotation_layer.data)
            if data.ndim != 3 or data.shape[0] == 0:
                self.slice_status_label.setText("")
                return
            z = int(tuple(self.viewer.dims.current_step)[0])
            z = max(0, min(z, int(data.shape[0]) - 1))
            active_mask = np.any(data > 0, axis=(1, 2))
            active_z = [int(i) for i in np.flatnonzero(active_mask)]
            missing_z = [int(i) for i in np.flatnonzero(~active_mask)]
            marked_on_current = int(np.count_nonzero(data[z] > 0))
            if marked_on_current > 0:
                state = "已激活：本层未涂的 0 全部作为背景参与训练"
            else:
                state = "未激活：整层 0 忽略；画任意一笔 1/2 即可激活整层"
            missing_note = f" · 未激活层: {','.join(str(i) for i in missing_z)}" if missing_z else " · 全部层已激活"
            self.slice_status_label.setText(
                f"z={z} {state} · 已激活 {len(active_z)}/{int(data.shape[0])} 层{missing_note}"
            )
        except Exception:
            self.slice_status_label.setText("")

    def _load_current(self) -> None:
        if self._display_mode != "annotate":
            self._render_preview_montage()
            return
        self._remove_layers()
        canvas = self.wb.state.get("canvas", [])
        rid = canvas[self._slot] if self._slot < len(canvas) else None
        if not rid:
            self.roi_label.setText("当前槽位为空")
            return
        rec = self.wb._require_roi(rid)
        raw = self.wb._read_raw_core(self.wb.full_root, self.wb.channel, rec["core_bbox_zyx"]).astype(np.float32)
        lo, hi = np.percentile(raw, [1.0, 99.0]) if raw.size else (0.0, 1.0)
        raw = np.clip((raw - lo) / max(1.0, hi - lo), 0, 1) * DISPLAY_BRIGHTNESS
        spacing = tuple(float(v) for v in self.wb.grid.spacing_zyx_um)
        self._raw_layer = self.viewer.add_image(
            raw, name=f"DL 原图 · {rid}", colormap="gray", blending="additive", scale=spacing
        )
        ann = self.wb.get_annotations(rid)
        from napari.utils.colormaps import DirectLabelColormap
        ann_colormap = DirectLabelColormap(color_dict={
            0: np.zeros(4, dtype=np.float32),
            1: np.array([1.0, 0.22, 0.22, 1.0], dtype=np.float32),
            2: np.array([0.20, 0.55, 1.0, 1.0], dtype=np.float32),
            None: np.zeros(4, dtype=np.float32),
        })
        self._annotation_layer = self.viewer.add_labels(
            ann, name=f"DL 训练标注 · {rid}", opacity=0.55, scale=spacing,
            colormap=ann_colormap,
        )
        self._annotation_layer.editable = True
        try:
            self._annotation_layer.events.data.connect(self._on_annotation_data_changed)
        except Exception:
            pass
        self._auto_layer = self.viewer.add_labels(
            np.zeros(raw.shape, np.uint8), name=f"DL 当前预测 · {rid}", opacity=0.35, scale=spacing
        )
        self._auto_layer.editable = False
        from ..lsa.widgets import make_diff_colormap
        self._diff_layer = self.viewer.add_labels(
            np.zeros(raw.shape, np.uint8), name=f"DL 参考差异 · {rid}",
            colormap=make_diff_colormap(), opacity=0.7, scale=spacing,
        )
        self._diff_layer.editable = False
        self._layers = [self._raw_layer, self._annotation_layer, self._auto_layer, self._diff_layer]
        self._annotation_shape = tuple(int(v) for v in raw.shape)
        self.roi_label.setText(rid)
        self._refresh_prediction_layers(rid)
        try:
            # Make the editable training-labels layer unmistakably active:
            # auto/diff layers are read-only, so leaving one of them selected
            # makes napari show label 0 and reject label changes.
            self._activate_annotation_layer(reset_selected_label=True)
        except Exception:
            pass
        self._refresh_sam_controls()
        self._refresh_annotation_activation()
        self._refresh_position_overview()

    def _sync_annotations(self) -> None:
        canvas = self.wb.state.get("canvas", [])
        rid = canvas[self._slot] if self._slot < len(canvas) else None
        if rid and self._annotation_layer is not None:
            arr = np.asarray(self._annotation_layer.data, dtype=np.uint8)
            old = self.wb.get_annotations(rid)
            changed = not np.array_equal(old, arr)
            self.wb.set_annotations(rid, arr)
            if changed and self._task is not None and self._task.is_running():
                self._pending_next_training = True
                self.progress_label.setText(
                    self.progress_label.text().split("（待下轮训练）")[0] + "（待下轮训练）"
                )

    def _refresh_prediction_layers(self, rid: str) -> None:
        self._current_prediction_ready = False
        self._refresh_reference_buttons()
        version = self.wb.state.get("active_version")
        if not version:
            return
        rec = self.wb._require_roi(rid)
        shape = tuple(rec["core_bbox_zyx"][i][1] - rec["core_bbox_zyx"][i][0] for i in range(3))
        try:
            pred = self.wb.get_prediction(version, rid)
            self._auto_layer.data = pred
            self._auto_layer.refresh()
            self._current_prediction_ready = True
        except WorkbenchError:
            self._current_prediction_ready = False
            pred = None
        try:
            cmp = self.wb.compare_to_reference(rid, version)
            self._diff_layer.data = cmp["diff"]
        except WorkbenchError:
            self._diff_layer.data = np.zeros(shape, np.uint8)
        self._diff_layer.refresh()
        self._refresh_reference_buttons()

    def _select_slot(self, index: int) -> None:
        if self._task is not None and self._task.is_running():
            self._status("训练中可切块浏览；切换前先自动保存当前标注。")
        try:
            self._sync_annotations()
        except Exception as exc:
            self._status(f"当前标注保存失败，留在原块：{exc}")
            return
        self._slot = int(index)
        self._load_current()
        self._refresh_slots()
        self._save_ui_position()
        self._status(f"已切到槽位 {self._slot + 1}")

    def _train_clicked(self) -> None:
        if self._task is not None and self._task.is_running():
            return
        mode = str(self.init_combo.currentData() or "scratch")
        path = self.pretrained_edit.text().strip() or None
        epochs = int(self.epochs_spin.value())
        patches = int(self.patches_spin.value())
        lr_text = self.learning_rate_edit.text().strip()
        self._trace(
            f"train_click requested display_mode={self._display_mode} "
            f"annotation_layer={self._annotation_layer is not None} init={mode} pretrained={bool(path)} "
            f"epochs={epochs} patches_per_roi={patches} lr={lr_text}"
        )
        try:
            try:
                lr = float(lr_text)
            except ValueError as exc:
                raise WorkbenchError("invalid_learning_rate", "学习率必须是正数，例如 0.0003。") from exc
            if not np.isfinite(lr) or lr <= 0:
                raise WorkbenchError("invalid_learning_rate", "学习率必须是正数。")
            self._sync_annotations()
            self._task = self.wb.start_training(
                init_mode=mode, pretrained_path=path,
                epochs=epochs, learning_rate=lr, patches_per_roi=patches,
            )
            self._pending_next_training = False
        except Exception as exc:
            self._trace(
                f"train_click rejected error={type(exc).__name__} "
                f"code={getattr(exc, 'code', None)} message={exc}"
            )
            self._status(f"训练未启动：{exc}")
            if getattr(exc, "code", None) in ("no_annotations", "need_positive"):
                self.progress_label.setText(
                    "未开始训练：请先在「DL 训练标注」层画至少一笔阳性=1；激活层的未涂 0 自动作背景，2 为难负样本。"
                )
            return
        self._trace(
            f"train_click started epochs={int(getattr(self._task, 'epochs', 0))} "
            f"patches_per_roi={int(getattr(self._task, 'patches_per_roi', 0))} lr={lr_text}"
        )
        self.train_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self._refresh_reference_buttons()
        self._timer.start()
        self._status("训练中；可继续浏览/标注，后画的笔画待下轮训练。")

    def _stop_clicked(self) -> None:
        if self._task is not None and self._task.is_running():
            self._task.stop()
            self._status("已请求停止训练；保留当前版本与全部标注。")

    def _poll_training(self) -> None:
        task = self._task
        if task is None:
            return
        p = task.progress()
        self.progress_label.setText(f"训练 {p.get('epoch', 0)}/{p.get('epochs', 0)} · {p.get('phase', '')} · loss {p.get('loss', '')}")
        if task.is_running():
            return
        self._timer.stop()
        self._trace(
            f"train_task terminal error_type={type(task.error).__name__ if task.error is not None else None} "
            f"code={getattr(task.error, 'code', None) if task.error is not None else None} "
            f"cancelled={task.cancelled} result_version={(task.result or {}).get('version')} "
            f"active_version={self.wb.state.get('active_version')}"
        )
        self._refresh_train_availability()
        self.stop_button.setEnabled(False)
        try:
            task.raise_if_failed()
        except TrainingCancelled:
            self._refresh_reference_buttons()
            self._status("训练已停止；原版本和标注保留。")
            return
        except Exception as exc:
            self._refresh_reference_buttons()
            self._status(f"训练失败：{exc}；原版本和标注保留。")
            return
        self._status(f"训练完成，新版本 {task.result.get('version')} 已激活；开始刷新可见块预测。")
        self._refresh_versions()
        self._refresh_visible_predictions()

    def _predict_clicked(self) -> None:
        """Run the active model on visible ROIs without training."""
        version = self.wb.state.get("active_version")
        if not version:
            self._status("尚无模型版本：先训练至少一版，再点「推理」。")
            return
        if self._task is not None and self._task.is_running():
            self._status("训练进行中：等训练完成后再点「推理」。")
            return
        if self._predict_timer.isActive():
            self._status("当前版本正在推理/刷新可见块预测，请稍候。")
            return
        self._refresh_visible_predictions(
            start_status=f"正在用当前版本 {version} 推理可见块…（不训练，不改标注/参考）"
        )

    def _maybe_refresh_stale_predictions(self) -> None:
        """After restart, rebuild caches made by an older inference padding policy."""
        version = self.wb.state.get("active_version")
        if not version:
            return
        if self._task is not None and self._task.is_running():
            return
        if self._predict_timer.isActive():
            return
        canvas = list(self.wb.state.get("canvas", []))
        current = canvas[self._slot] if self._slot < len(canvas) else None
        confirmed = [
            str(r) for r, rec in (self.wb.state.get("references") or {}).items()
            if rec and rec.get("current")
        ]
        visible: list[str] = []
        for rid in [current] + confirmed + canvas:
            if rid and rid not in visible:
                visible.append(str(rid))
        try:
            fresh = self.wb.prediction_cache_current(version, visible)
        except Exception:
            fresh = False
        if fresh:
            return
        self._refresh_visible_predictions(
            start_status="正在后台刷新当前版本预测（含已保存参考；只读缓存，不训练、不改标注/参考）…"
        )

    def _refresh_visible_predictions(self, start_status: str | None = None) -> None:
        version = self.wb.state.get("active_version")
        if not version:
            return
        # Refresh in a background thread; only the main-thread timer touches Qt.
        self._predict_generation += 1
        gen = self._predict_generation
        all_visible = [r for r in self.wb.state.get("canvas", []) if r]
        canvas = self.wb.state.get("canvas", [])
        current = canvas[self._slot] if self._slot < len(canvas) else None
        reference_rois = [
            str(r) for r, rec in (self.wb.state.get("references") or {}).items()
            if rec and rec.get("current")
        ]
        reference_set = set(reference_rois)
        visible: list[str] = []
        for rid in [current] + reference_rois + all_visible:
            if rid and rid not in visible:
                visible.append(rid)
        self._predict_done.clear()
        self._predict_progress = {"generation": gen, "version": version, "done": 0, "total": len(visible), "error": None}
        live_rows: list[dict[str, Any]] = []
        self._live_metric_rows = live_rows
        self._live_metric_version = str(version)
        self._live_metric_last_count = 0
        self._reference_metrics_cache_key = None
        self._reference_metrics_cache = None
        self.confirm_button.setEnabled(False)
        self.confirm_batch_button.setEnabled(False)
        startup_refresh = start_status is not None
        if start_status is None:
            start_status = "训练已完成；后台刷新可见块与已保存参考的完整预测/差异…"
        self._status(start_status)

        def worker() -> None:
            try:
                for i, rid in enumerate(visible):
                    if gen != self._predict_generation:
                        return
                    self.wb.predict_roi(version, rid)
                    if rid in reference_set:
                        try:
                            one = self.wb.reference_overlap_metrics(
                                version=str(version), roi_ids=[rid],
                            )
                            rows = list(one.get("rois") or [])
                            if rows:
                                live_rows.append(rows[0])
                        except Exception:
                            pass
                    self._predict_progress.update({"done": i + 1, "roi_id": rid})
            except Exception as exc:  # delivered on main thread by _poll_predictions
                self._predict_progress["error"] = str(exc)
            finally:
                if gen == self._predict_generation:
                    self._predict_done.set()

        threading.Thread(target=worker, name="lsa-dl-predict-refresh", daemon=True).start()
        self._predict_timer.start()
        self._refresh_reference_metrics()
        self._status(start_status if startup_refresh else "后台刷新可见块与已保存参考完整预测/差异…（不阻塞浏览）")

    def _poll_predictions(self) -> None:
        if not self._predict_done.is_set():
            p = dict(self._predict_progress)
            self.progress_label.setText(f"刷新预测 {p.get('done', 0)}/{p.get('total', 0)} · {p.get('version', '')}")
            live_count = len(self._live_metric_rows or [])
            if (
                self._live_metric_version == str(p.get("version"))
                and live_count != self._live_metric_last_count
            ):
                self._live_metric_last_count = live_count
                self._refresh_reference_metrics()
            return
        self._predict_timer.stop()
        p = dict(self._predict_progress)
        if p.get("generation") != self._predict_generation:
            return
        if p.get("error"):
            self._refresh_reference_buttons()
            self.progress_label.setText(f"预测刷新失败 · {p['error']}")
            self._status(f"预测刷新失败：{p['error']}；旧版本预测/标注保留。")
            return
        # Preserve strokes painted while training/prediction was running:
        # the annotation layer is authoritative until this sync.
        try:
            self._sync_annotations()
            self._save_ui_position()
        except Exception as exc:
            self._refresh_reference_buttons()
            self.progress_label.setText("预测完成，但标注同步失败")
            self._status(f"后台刷新完成，但当前标注同步失败（未重新加载图层）：{exc}")
            return
        self._refresh_slots()
        self._load_current()
        pending = "；训练期间新增标注待下轮训练" if self._pending_next_training else ""
        self.progress_label.setText(
            f"预测就绪 · {p.get('done', 0)}/{p.get('total', 0)} 块 · {p.get('version', '')}"
            + ("（待下轮训练）" if self._pending_next_training else "")
        )
        self._status(f"预测刷新完成：{p.get('done', 0)}/{p.get('total', 0)} 个块（含已保存参考，版本 {p.get('version')}）{pending}。")

    def _confirm_clicked(self) -> None:
        canvas = self.wb.state.get("canvas", [])
        rid = canvas[self._slot] if self._slot < len(canvas) else None
        if not rid:
            self._status("空槽位不能确认参考。")
            return
        version = self.wb.state.get("active_version")
        if not version:
            self._status("尚无模型版本，不能保存参考 Mask。")
            return
        if self._predict_timer.isActive() or (self._task is not None and self._task.is_running()):
            self._status("后台训练/预测尚未完成，稍后再保存参考 Mask。")
            return
        try:
            self._sync_annotations()
            if not self.wb.prediction_cache_current(str(version), [rid]):
                self._status(f"{rid} 当前版本预测未就绪；请先点「推理」补齐再保存参考 Mask。")
                return
            exists = bool(self.wb.state.get("references", {}).get(rid, {}).get("current"))
            if exists:
                current = self.wb.state["references"][rid].get("revisions", [])[-1]
                answer = QMessageBox.question(
                    self, "更新参考 Mask",
                    f"{rid} 已有参考 Mask {current.get('revision')}（来自 {current.get('source_version')}）。\n"
                    "确认会新增修订并保留旧版；是否更新？",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
                )
                if answer != QMessageBox.Yes:
                    self._status("未更新参考 Mask；旧参考保持不变。")
                    return
            rec = self.wb.confirm_reference(rid, update=exists)
            self._refresh_slots()
            if self._display_mode == "annotate":
                self._refresh_prediction_layers(rid)
            else:
                self._refresh_reference_buttons()
            self._status(f"已保存参考 Mask {rid} {rec['revision']}（来源 {rec['source_version']}）")
        except Exception as exc:
            self._status(f"确认失败：{exc}")

    def _confirm_batch_clicked(self) -> None:
        """Save current predictions of all visible canvas ROIs as references."""
        canvas = [rid for rid in self.wb.state.get("canvas", []) if rid]
        if not canvas:
            self._status("当前画布没有可见 ROI，不能保存一批参考 Mask。")
            return
        version = self.wb.state.get("active_version")
        if not version:
            self._status("尚无模型版本，不能保存参考 Mask。")
            return
        if self._predict_timer.isActive() or (self._task is not None and self._task.is_running()):
            self._status("后台训练/预测尚未完成，稍后再保存一批参考 Mask。")
            return
        try:
            self._sync_annotations()
            missing = [
                rid for rid in canvas
                if not self.wb.prediction_cache_current(str(version), [rid])
            ]
            if missing:
                preview = "、".join(missing[:3]) + ("…" if len(missing) > 3 else "")
                self._status(
                    f"还有 {len(missing)}/{len(canvas)} 个可见块没有当前版本预测（{preview}）；"
                    "先点「推理」补齐，再保存这一批参考 Mask。"
                )
                return
            existing = [
                rid for rid in canvas
                if (self.wb.state.get("references", {}).get(rid) or {}).get("current")
            ]
            if existing:
                answer = QMessageBox.question(
                    self, "更新一批参考 Mask",
                    f"这 {len(canvas)} 个可见块中有 {len(existing)} 个已有参考 Mask。\n"
                    "继续后会为已有参考的块新增修订并保留旧版，其余块新建参考；是否继续？",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
                )
                if answer != QMessageBox.Yes:
                    self._status("未更新一批参考 Mask；旧参考保持不变。")
                    return
            saved: list[tuple[str, str]] = []
            failed: list[tuple[str, str]] = []
            for rid in canvas:
                exists = bool((self.wb.state.get("references", {}).get(rid) or {}).get("current"))
                try:
                    rec = self.wb.confirm_reference(rid, update=exists)
                    saved.append((rid, str(rec.get("revision"))))
                except Exception as exc:
                    failed.append((rid, str(exc)))
            self._refresh_slots()
            if self._display_mode == "annotate":
                current = self.wb.state.get("canvas", [])
                rid = current[self._slot] if self._slot < len(current) else None
                if rid:
                    self._refresh_prediction_layers(str(rid))
            else:
                self._refresh_reference_buttons()
            message = f"已保存一批参考 Mask：{len(saved)}/{len(canvas)} 个可见块（来源 {version}）"
            if failed:
                message += f"；失败 {len(failed)} 块：" + "、".join(
                    f"{rid}（{err}）" for rid, err in failed[:3]
                )
            self._status(message)
        except Exception as exc:
            self._status(f"保存一批参考 Mask 失败：{exc}")

    def _rollback_clicked(self) -> None:
        if self._task is not None and self._task.is_running():
            answer = QMessageBox.question(
                self, "训练中回滚",
                "训练仍在进行。是否先停止当前训练？\n停止完成后再点一次回滚；本次不会直接切换版本。",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            )
            if answer == QMessageBox.Yes:
                self._task.stop()
                self._status("已请求停止当前训练；完成后再次点回滚。未切换版本。")
            return
        target = self.version_combo.currentData()
        try:
            self._sync_annotations()
            self._predict_generation += 1  # invalidate any in-flight prediction refresh
            info = self.wb.rollback(target if target != self.wb.state.get("active_version") else None)
            self._refresh_versions()
            self._refresh_slots()
            self._load_current()
            self._status(f"已恢复 {info['active_version']}；原编辑保存在草稿 {info['draft_id']}")
        except Exception as exc:
            self._status(f"回滚未执行：{exc}")

    def _export_clicked(self) -> None:
        version = self.version_combo.currentData() or self.wb.state.get("active_version")
        if not version:
            self._status("尚无成功训练版本可导出。")
            return
        try:
            manifest = self.wb.export_version(version)
            out = self.wb.root / "exports" / str(version)
            self._status(f"已导出 {version} 给现有批处理：{out}（权重 sha256 {manifest['weights']['sha256'][:12]}…）；未启动全量推理")
        except Exception as exc:
            self._status(f"版本导出失败：{exc}")

    def _restore_draft_clicked(self) -> None:
        drafts = self.wb.state.get("drafts") or []
        if not drafts:
            self._status("没有可恢复的草稿（草稿在回滚前自动生成）。")
            return
        draft_id = str(drafts[-1].get("draft_id"))
        answer = QMessageBox.question(
            self, "恢复标注草稿",
            f"恢复草稿 {draft_id} 到 working 标注？\n当前 working 标注会被覆盖，模型版本、参考 Mask 和画布不变。",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        try:
            self.wb.restore_draft(draft_id)
            self._load_current()
            self._refresh_slots()
            self._status(f"已从草稿 {draft_id} 恢复 working 标注；模型/参考未改变。")
        except Exception as exc:
            self._status(f"恢复草稿失败：{exc}")

    def _remember_auto_selected_rois(self, roi_ids: list[str]) -> None:
        history = {str(v) for v in (self.wb.state.get("roi_selection_history") or [])}
        history.update(str(v) for v in roi_ids)
        self.wb.state["roi_selection_history"] = sorted(history)

    def _replace_current_clicked(self) -> None:
        try:
            self._sync_annotations()
            canvas = set(x for x in self.wb.state.get("canvas", []) if x)
            history = {str(v) for v in (self.wb.state.get("roi_selection_history") or [])} | canvas
            result = select_dispersed_rois(
                self.wb.grid, self.preview_root, self.wb.channel, count=1, exclude=sorted(history),
            )
            candidate = next((row["block_id"] for row in result["selected"] if row["block_id"] not in canvas), None)
            if not candidate:
                # The candidate pool (512 blocks) is exhausted: start a new
                # cycle but never pick a block already on the canvas.
                self.wb.state["roi_selection_history"] = sorted(canvas)
                result = select_dispersed_rois(
                    self.wb.grid, self.preview_root, self.wb.channel, count=1, exclude=sorted(canvas),
                )
                candidate = next((row["block_id"] for row in result["selected"] if row["block_id"] not in canvas), None)
            if not candidate:
                self._status("没有可替换的新候选；当前画布保持不变。")
                return
            info = self.wb.replace_slot(self._slot, candidate)
            self._remember_auto_selected_rois([candidate])
            self.wb._save_state()
            self._refresh_slots()
            self._load_current()
            warn = "；部分重叠提示：" + str(info["overlap_warning"]) if info.get("overlap_warning") else ""
            self._status(f"槽位 {self._slot + 1} 已换为 {candidate}；旧 ROI {info.get('old_roi_id')} 的标注/参考保留{warn}")
        except Exception as exc:
            self._status(f"替换失败，当前画布不变：{exc}")

    def _new_batch_clicked(self) -> None:
        try:
            self._sync_annotations()
            current = set(x for x in self.wb.state.get("canvas", []) if x)
            history = {str(v) for v in (self.wb.state.get("roi_selection_history") or [])} | current

            def fetch(excluded: set[str], min_fraction: float) -> list[dict[str, Any]]:
                result = select_dispersed_rois(
                    self.wb.grid, self.preview_root, self.wb.channel,
                    count=int(self.slot_count),
                    exclude=sorted(excluded),
                    tissue_fraction_min=min_fraction,
                )
                rows = list(result.get("selected") or [])
                if self.preview_root is not None:
                    rows = [
                        r for r in rows
                        if (r.get("tissue_fraction") or 0.0) >= min_fraction
                    ]
                return [r for r in rows if str(r["block_id"]) not in current]

            picked_rows: list[dict[str, Any]] = []
            used_ids: set[str] = set()

            def add_rows(rows: list[dict[str, Any]]) -> None:
                for r in rows:
                    rid = str(r["block_id"])
                    if rid in used_ids or rid in current:
                        continue
                    picked_rows.append(r)
                    used_ids.add(rid)
                    if len(picked_rows) >= self.slot_count:
                        break

            # Tier 1: tissue fraction >= 0.50. If fewer than 9 remain, fill the
            # batch from the next tier (>= 0.10) rather than bouncing back to
            # the same two high-tissue batches.
            add_rows(fetch(history, 0.50))
            if len(picked_rows) < self.slot_count:
                add_rows(fetch(history | used_ids, 0.10))
            cycled = False
            if not picked_rows:
                # Both tiers exhausted: start a new cycle, still never repeat
                # the ROI currently on the canvas.
                self.wb.state["roi_selection_history"] = sorted(current)
                add_rows(fetch(set(current), 0.50))
                if len(picked_rows) < self.slot_count:
                    add_rows(fetch(set(current) | used_ids, 0.10))
                cycled = True
            picks = [str(r["block_id"]) for r in picked_rows]
            if not picks:
                self._status("没有找到不在当前画布中的新高组织候选；画布保持不变。")
                return
            self._remember_auto_selected_rois(picks)
            self.wb.initialize_canvas(picks)
            canvas = list(self.wb.state.get("canvas", []))
            canvas += [None] * (self.slot_count - len(canvas))
            self.wb.state["canvas"] = canvas[: self.slot_count]
            self.wb._save_state()
            self._slot = 0
            self._refresh_slots()
            self._load_current()
            self._save_ui_position()
            fractions = [
                float(r["tissue_fraction"]) for r in picked_rows
                if r.get("tissue_fraction") is not None
            ]
            if fractions:
                low = sum(1 for f in fractions if f < 0.50)
                quality = f"（组织占比 {min(fractions):.2f}–{max(fractions):.2f}"
                if low:
                    quality += f"，含 {low} 块<0.50"
                quality += "）"
            else:
                quality = "（组织占比优先 ≥0.50）"
            prefix = "候选池已轮完，重新循环；" if cycled else ""
            self._status(
                f"{prefix}已换一批：{len(picks)} 个新 ROI 入槽{quality}；旧 ROI 的标注/参考仍保留。"
                f"点「推理」用当前版本给新批次生成完整预测。"
            )
        except Exception as exc:
            self._status(f"换一批失败，画布保持不变：{exc}")

    def _move_out_current_clicked(self) -> None:
        try:
            self._sync_annotations()
            old = self.wb.move_out_slot(self._slot)
            self._refresh_slots()
            self._load_current()
            self._status(f"已移出槽位 {self._slot + 1} 的 ROI {old}；标注/参考仍在，可从「找回已保存 ROI」恢复。")
        except Exception as exc:
            self._status(f"移出失败：{exc}")

    def _restore_saved_clicked(self) -> None:
        try:
            canvas = set(x for x in self.wb.state.get("canvas", []) if x)
            off = [rid for rid in self.wb.state.get("rois", {}) if rid not in canvas]
            if not off:
                self._status("没有已保存但未显示的 ROI 可找回。")
                return
            rid = off[0]
            slot = self.wb.restore_saved_roi(rid)
            self._slot = int(slot)
            self._refresh_slots()
            self._load_current()
            self._status(f"已找回 ROI {rid} 到槽位 {slot + 1}；原标注/参考保持。")
        except Exception as exc:
            self._status(f"找回失败：{exc}")

    def closeEvent(self, event) -> None:
        self._trace("closeEvent received")
        try:
            self._sync_annotations()
        except Exception as exc:
            self._trace(f"closeEvent rejected annotation_save_error={type(exc).__name__}: {exc}")
            self._status(f"关闭前标注保存失败，留在当前界面：{exc}")
            event.ignore()
            return
        self._trace(
            f"closeEvent accepted mode={self._display_mode} slot={self._slot} "
            f"active_version={self.wb.state.get('active_version')}"
        )
        try:
            if getattr(self, "_previous_excepthook", None) is not None and sys.excepthook is getattr(self, "_ui_error_hook", None):
                sys.excepthook = self._previous_excepthook
        except Exception:
            pass
        try:
            if hasattr(self, "_previous_qt_handler"):
                qInstallMessageHandler(self._previous_qt_handler)
        except Exception:
            pass
        try:
            if getattr(self, "_fatal_logging", False):
                import faulthandler
                faulthandler.disable()
                self._fatal_logging = False
        except Exception:
            pass
        try:
            handle = getattr(self, "_runtime_log_handle", None)
            if handle is not None:
                handle.flush()
                handle.close()
                self._runtime_log_handle = None
        except Exception:
            pass
        try:
            if getattr(self, "_position_3d_plotter", None) is not None:
                self._position_3d_plotter.close()
                self._position_3d_plotter = None
        except Exception:
            pass
        super().closeEvent(event)
