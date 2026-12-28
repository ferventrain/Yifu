"""LSA single-dock controller: map, local prediction/correction, save and views."""
from __future__ import annotations

import copy
import json
import math
import os
import threading
import traceback
from pathlib import Path
from dataclasses import replace as dataclass_replace
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import zarr
from qtpy.QtCore import QEvent, QPointF, QRectF, Qt, QTimer, Signal
from qtpy.QtGui import QColor, QImage, QKeySequence, QPen
from qtpy.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from . import __version__, encoder as encoder_gate, engine, oblique, smart_next
from .core import (
    ALL_STATUSES,
    DEFAULT_HALO_ZYX,
    FEATURE_VERSION,
    LsaError,
    STATUS_FAILED,
    STATUS_LABELS,
    STATUS_NEEDS_REVIEW,
    STATUS_PENDING,
    STATUS_REVIEWED,
    STATUS_STALE,
    GridConfig,
    apply_corrections,
    auto_difference,
    bbox_shape,
    correction_display_from_signed,
    correction_signed_from_display,
    parse_block_id,
    sha256_array,
)
from .store import LsaStore, now_string
from .ranking import (
    CLASSIFICATION_THRESHOLD,
    IMPACT_COLOCALIZED,
    IMPACT_METRICS,
    IMPACT_POSITIVE,
    SORT_DISAGREEMENT,
    SORT_HIGH_IMPACT,
    SORT_MODES,
    SORT_ORIGINAL,
    SORT_UNCERTAINTY,
    disagreement_summary,
    high_impact_metric,
    impact_denominator,
    sort_rows,
    summary_from_finals,
    uncertainty_summary,
)
from .widgets import (
    BlockMapWidget,
    CLASS_COLORS,
    FORCE_NEGATIVE_COLOR,
    FORCE_POSITIVE_COLOR,
    LsaClassButton,
    LsaWorker,
    RAW_COLORMAPS,
    apply_model_plan_job,
    make_annotation_colormap,
    make_auto_colormap,
    make_correction_colormap,
    make_diff_colormap,
)


BLOCKING_KINDS = {"load", "predict", "train", "apply"}
MAX_THICKNESS_UM = 500.0
THICK_SLIDER_SCALE = 2.0


class LsaDock(QWidget):
    """One dock owns the block map, editing tools, model pins and view modes."""

    def __init__(
        self, viewer, grid: GridConfig, workspace: Path, full_root: Path,
        *, preview_root: Path | None = None, parent=None, encoder_ckpt: Path | None = None,
    ):
        super().__init__(parent)
        self.viewer = viewer
        self.workspace = Path(workspace)
        self.full_root = Path(full_root)
        self.preview_root = Path(preview_root) if preview_root is not None else None
        self.store_root = self.workspace / "lsa"
        self.store = LsaStore(self.store_root, grid)
        self.grid = self.store.grid
        self._base_grid = (
            dataclass_replace(self.grid, encoder_signature=None)
            if self.grid.encoder_signature is not None
            else self.grid
        )
        if self.grid.encoder_signature is not None:
            # Encoder is always off on startup (never load weights by default);
            # encoder-trained models are disabled until explicitly re-enabled.
            self.grid = self._base_grid
            self.store.grid = self.grid
            self.store.state["grid"] = self.grid.as_dict(include_runtime=True)
            self.store.save_state()
        self.encoder_ckpt: Path | None = Path(encoder_ckpt) if encoder_ckpt is not None else None
        stored_encoder = self.store.state.get("encoder_config") or {}
        if self.encoder_ckpt is None and stored_encoder.get("ckpt_path"):
            try:
                self.encoder_ckpt = Path(str(stored_encoder["ckpt_path"]))
            except Exception:
                self.encoder_ckpt = None
        self.encoder_runtime = None
        self.encoder_spec = None
        self.encoder_enabled = False
        self._alive = True
        self._closing = False
        self._modal_open = False
        self._close_prompt_active = False
        self._syncing = False
        self._camera_syncing = False
        self._proj_sync = False
        self._angle_sync = False
        self._generation = 0
        self._request_seq = 0
        self._ops: dict[int, dict[str, Any]] = {}
        self._workers: dict[int, LsaWorker] = {}
        self._prefetch: dict[str, Any] | None = None
        self._prefetch_target: str | None = None
        self._preview_arrays: dict[str, Any] | None = None
        self._map_background: QImage | None = None
        self._last_3d_view_direction: tuple[float, float, float] | None = None
        self._last_3d_angles: tuple[float, float, float] | None = None
        self._oblique_pending: dict[str, Any] | None = None
        self._oblique_last_result: oblique.ObliqueResult | None = None
        self._oblique_center_override: np.ndarray | None = None
        self._plane_center_um: np.ndarray | None = None
        self._oblique_layers: dict[str, list[Any]] | None = None
        self._oblique_slider_dragging = False
        self._last_export_result: dict[str, Any] | None = None
        self._pending_open_status: str | None = None

        self._bundle: engine.BlockBundle | None = None
        self._spec: dict[str, Any] | None = None
        self._current_block_id: str | None = None
        self._core_bounds = None
        self._expanded_bounds = None
        self._shape: tuple[int, int, int] | None = None
        self._raw: dict[str, np.ndarray] = {}
        self._raw_core: dict[str, np.ndarray] = {}
        self._raw_hash: dict[str, str] = {}
        self._annotations: dict[str, np.ndarray] = {}
        self._auto: dict[str, np.ndarray | None] = {}
        self._prev_auto: dict[str, np.ndarray | None] = {}
        self._correction: dict[str, np.ndarray] = {}
        self._corr_display: dict[str, np.ndarray] = {}
        self._final: dict[str, np.ndarray | None] = {}
        self._score: dict[str, np.ndarray | None] = {}
        self._diff: dict[str, np.ndarray] = {}
        self._auto_version: dict[str, str | None] = {}
        self._auto_updated_at: dict[str, str | None] = {}
        self._persisted_meta: dict[str, dict[str, Any]] = {}
        self._limits: dict[str, tuple[float, float]] = {}
        # Current-block-only feature cache.  Replaced (not mutated in place) on
        # block switch so a stale worker cannot pollute the next block.
        self._feature_caches: dict[str, dict[int, np.ndarray]] = {c: {} for c in self.grid.channels}
        self._committed_status = STATUS_PENDING
        self._dirty = False
        self._draft_status_override: str | None = None
        self._active_channel = self.grid.channels[0]
        self._active_class_id = 1
        self._brush_mode = "train"
        self._correction_sign = 1
        self._erase = False
        self._view_mode = "raw"
        self._seg_hidden = False
        self._seg_backup: dict[Any, bool] = {}
        self._raw_layers: dict[str, Any] = {}
        self._annotation_layers: dict[str, Any] = {}
        self._auto_layers: dict[str, Any] = {}
        self._diff_layers: dict[str, Any] = {}
        self._correction_layers: dict[str, Any] = {}
        self._selected_blocks: set[str] = set()
        self._slab = 0
        self._smart_pool: list[str] = []
        self._smart_page = 0
        self._smart_visited: set[str] = set()
        self._smart_rotation = 0
        self._smart_valid_ids_cache: list[str] | None = None
        self._smart_valid_ids_loaded = False
        self._preview_results: dict[tuple[str, str], dict[str, Any]] = {}
        self._preview_attempted: set[tuple[str, str, str]] = set()

        self._build_ui()
        self._connect_signals()
        self._install_filters()
        self._syncing = True
        try:
            self._restore_controls_from_last()
        finally:
            self._syncing = False
        self._refresh_map_background()
        self._refresh_map()
        self._refresh_model_controls()
        self._refresh_smart_pool()
        self._update_oblique_info()
        self._update_controls()
        QTimer.singleShot(0, self._startup_restore)

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(5)
        title = QLabel("<b>LSA · Lightseekr Annotator</b>")
        title.setStyleSheet("font-size: 15px;")
        root.addWidget(title)
        self.header_info = QLabel(
            f"样本 {self.grid.sample_id} · 全图 {self.grid.full_shape_zyx[2]}×{self.grid.full_shape_zyx[1]} px × {self.grid.full_shape_zyx[0]} 层\n"
            f"块 {self.grid.block_shape_zyx[2]}×{self.grid.block_shape_zyx[1]}×{self.grid.block_shape_zyx[0]} · "
            f"间距 {self.grid.spacing_zyx_um[0]:g}/{self.grid.spacing_zyx_um[1]:g}/{self.grid.spacing_zyx_um[2]:g} µm\n"
            f"LSA {__version__} · {FEATURE_VERSION}"
        )
        self.header_info.setWordWrap(True)
        root.addWidget(self.header_info)

        # Map and action buttons stay above the scroll area.
        self.map_widget = BlockMapWidget(self)
        root.addWidget(self.map_widget)
        slab_row = QHBoxLayout()
        slab_row.addWidget(QLabel("地图 Z 块层"))
        self.slab_spin = QSpinBox()
        self.slab_spin.setRange(0, max(0, self.grid.grid_shape[0] - 1))
        slab_row.addWidget(self.slab_spin)
        slab_row.addWidget(QLabel(f"/ {self.grid.grid_shape[0]} 层"))
        slab_row.addStretch(1)
        self.clear_selection_button = QPushButton("清空多选")
        self.clear_selection_button.setToolTip("Ctrl+单击地图可多选；未多选时应用/导出作用于当前块。")
        slab_row.addWidget(self.clear_selection_button)
        root.addLayout(slab_row)
        self.selection_label = QLabel("")
        self.selection_label.setWordWrap(True)
        root.addWidget(self.selection_label)
        self.primary_bar = QWidget(self)
        buttons = QGridLayout(self.primary_bar)
        buttons.setHorizontalSpacing(5)
        buttons.setVerticalSpacing(4)
        buttons.setContentsMargins(0, 0, 0, 0)
        self.open_button = QPushButton("打开所选块")
        self.save_next_button = QPushButton("保存并下一块")
        self.save_next_button.setToolTip("全部通道有自动/最终 Mask 且写入成功才前进；失败保留修改，可重试。")
        self.save_next_button.setMinimumHeight(38)
        self.primary_train_button = QPushButton("训练并刷新当前块  P")
        self.primary_train_button.setMinimumHeight(34)
        self.primary_train_button.setToolTip("用当前样本全部训练标注训练当前通道新版本，并只刷新当前块。")
        self.apply_model_button = QPushButton("应用模型到所选块…")
        self.apply_model_button.setToolTip("显式把当前通道的当前模型重算到所选已保存块；先确认范围，保留旧结果，重套人工修正。")
        self.export_button = QPushButton("正式导出所选块…")
        self.export_button.setToolTip("只导出已审最终 Mask，附版本清单；任何阻塞块都会列出，不导出半成品。")
        self.smart_next_button = QPushButton("保存并 Smart 下一块")
        self.smart_next_button.setToolTip(
            "空间覆盖优先：4×4×4 物理分格、候选池≤32；不读原图、不跑模型。"
            "当前块有修改时沿用原保存规则，保存确认后跳到 Smart 候选。"
        )
        buttons.addWidget(self.save_next_button, 0, 0, 1, 2)
        buttons.addWidget(self.primary_train_button, 1, 0, 1, 2)
        self.save_next_button.setText("保存并下一块（顺序）")
        self.workflow_hint = QLabel(
            "日常主线：地图选块 → 前景/背景训练笔刷 → 按 P 训练并刷新 → 保存并下一块。"
            " 不提供手动改 Mask：误检请改训练标注后重训。"
        )
        self.workflow_hint.setWordWrap(True)
        self.workflow_hint.setStyleSheet("color: #aeb9c7;")
        root.addWidget(self.workflow_hint)

        # Scrollable controls.
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        content = QWidget()
        self.controls_layout = QVBoxLayout(content)
        self.controls_layout.setContentsMargins(0, 0, 4, 0)
        self._build_smart_section()
        self.smart_box = self.controls_layout.itemAt(self.controls_layout.count() - 1).widget()
        self._build_sort_section()
        self.sort_box = self.controls_layout.itemAt(self.controls_layout.count() - 1).widget()
        self._build_model_section()
        self.model_box = self.controls_layout.itemAt(self.controls_layout.count() - 1).widget()
        self._build_annotation_section()
        self.annotation_box = self.controls_layout.itemAt(self.controls_layout.count() - 1).widget()
        self._build_view_section()
        self.view_box = self.controls_layout.itemAt(self.controls_layout.count() - 1).widget()
        self.advanced_actions_box = QGroupBox("高级操作（多选、应用模型、正式导出）")
        ag = QGridLayout(self.advanced_actions_box)
        ag.addWidget(self.open_button, 0, 0)
        ag.addWidget(self.apply_model_button, 0, 1)
        ag.addWidget(self.export_button, 1, 0, 1, 2)
        self.controls_layout.addWidget(self.advanced_actions_box)
        # The workbench is organized by task stage, not by an "advanced"
        # junk drawer.  Primary actions stay outside the scroll in primary_bar.
        page_widgets = [
            self.smart_box, self.sort_box, self.model_box, self.annotation_box,
            self.view_box, self.advanced_actions_box,
        ]
        for widget in page_widgets:
            self.controls_layout.removeWidget(widget)
        self.controls_layout.addStretch(1)
        self.tabs = QTabWidget()

        def _make_page(widgets):
            page = QWidget()
            layout = QVBoxLayout(page)
            for widget in widgets:
                layout.addWidget(widget)
            layout.addStretch(1)
            return page

        annotation_page = _make_page([self.annotation_box])
        model_page = _make_page([self.model_box])
        queue_page = _make_page([self.smart_box, self.sort_box, self.advanced_actions_box])
        view_page = _make_page([self.view_box])
        # Difference display belongs to viewing, not to editing annotations.
        try:
            self.annotation_box.layout().removeWidget(self.diff_check)
            view_page.layout().insertWidget(view_page.layout().count() - 1, self.diff_check)
            self.advanced_actions_box.layout().addWidget(self.clear_selection_button, 1, 0, 1, 2)
        except Exception:
            pass
        self.tabs.addTab(annotation_page, "标注")
        self.tabs.addTab(model_page, "模型")
        self.tabs.addTab(queue_page, "队列与交付")
        self.tabs.addTab(view_page, "查看")
        scroll.setWidget(self.tabs)
        root.addWidget(scroll, 1)
        root.addWidget(self.primary_bar)
        self.flow_status_label = QLabel("")
        self.flow_status_label.setWordWrap(True)
        self.flow_status_label.setStyleSheet("color: #aeb9c7;")
        root.addWidget(self.flow_status_label)
        # The daily path exposes one next button and one P button.  Everything
        # else remains available under the advanced toggle, not as parallel
        # choices in the primary workflow.
        self.train_predict_button.setVisible(False)
        self.smart_next_button.setVisible(False)
        for widget in (self.force_pos_button, self.force_neg_button, self.train_brush_button, self.correction_brush_button):
            widget.setVisible(False)

        # Status/progress at the bottom, outside scroll, always visible.
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.setVisible(False)
        root.addWidget(self.progress)
        self.status_label = QLabel("准备就绪。")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color: #e8eef7; background: #232a33; padding: 4px; border-radius: 3px;")
        root.addWidget(self.status_label)
        self.setMinimumWidth(390)

    def _build_smart_section(self) -> None:
        box = QGroupBox("Smart Next（空间覆盖优先）")
        v = QVBoxLayout(box)
        sort_row = QHBoxLayout()
        sort_row.addWidget(QLabel("智能排序"))
        self.smart_sort_combo = QComboBox()
        self.smart_sort_combo.addItem("空间覆盖（不跑模型）", smart_next.SMART_SORT_SPACE)
        self.smart_sort_combo.addItem("Uncertainty（抽样）", SORT_UNCERTAINTY)
        self.smart_sort_combo.addItem("Disagreement（抽样）", SORT_DISAGREEMENT)
        self.smart_sort_combo.setToolTip(
            "默认空间覆盖；切到 Uncertainty/Disagreement 才在空闲时后台算前 4 个可见候选的抽样分数。"
            "缺少有效分数时立即回退空间选块，不等待。"
        )
        sort_row.addWidget(self.smart_sort_combo, 1)
        v.addLayout(sort_row)
        self.smart_info_label = QLabel("")
        self.smart_info_label.setWordWrap(True)
        self.smart_info_label.setStyleSheet("color: #aeb9c7;")
        v.addWidget(self.smart_info_label)
        self.smart_list = QListWidget()
        self.smart_list.setMinimumHeight(92)
        self.smart_list.setMaximumHeight(150)
        self.smart_list.setToolTip(
            "最多显示 16 个候选块 ID（不加载 32 份原图/特征）。单击选中，双击载入；"
            "候选只为空间覆盖推荐，未生成任何正式 Mask。"
        )
        v.addWidget(self.smart_list)
        pager = QHBoxLayout()
        self.smart_prev_page_button = QPushButton("上一页")
        self.smart_page_label = QLabel("")
        self.smart_next_page_button = QPushButton("下一页")
        pager.addWidget(self.smart_prev_page_button)
        pager.addWidget(self.smart_page_label, 1)
        pager.addWidget(self.smart_next_page_button)
        v.addLayout(pager)
        self.controls_layout.addWidget(box)

    def _build_sort_section(self) -> None:
        box = QGroupBox("审核排序（P1 · 同一列表）")
        v = QVBoxLayout(box)
        row = QHBoxLayout()
        row.addWidget(QLabel("排序"))
        self.sort_combo = QComboBox()
        self.sort_combo.addItem("原块序", SORT_ORIGINAL)
        self.sort_combo.addItem("Uncertainty 不确定度", SORT_UNCERTAINTY)
        self.sort_combo.addItem("Disagreement 预测差异", SORT_DISAGREEMENT)
        self.sort_combo.addItem("High Impact 高影响", SORT_HIGH_IMPACT)
        self.sort_combo.setToolTip(
            "同一块列表的三种排序；不自动排除任何块，未评估置后，同分按原块序。"
        )
        row.addWidget(self.sort_combo, 1)
        row.addWidget(QLabel("高影响指标"))
        self.impact_metric_combo = QComboBox()
        self.impact_metric_combo.addItem("阳性密度", IMPACT_POSITIVE)
        self.impact_metric_combo.addItem("共标密度", IMPACT_COLOCALIZED)
        self.impact_metric_combo.setEnabled(False)
        row.addWidget(self.impact_metric_combo, 1)
        v.addLayout(row)
        self.sort_info_label = QLabel("")
        self.sort_info_label.setWordWrap(True)
        self.sort_info_label.setStyleSheet("color: #aeb9c7;")
        v.addWidget(self.sort_info_label)
        self.sort_list = QListWidget()
        self.sort_list.setMinimumHeight(130)
        self.sort_list.setMaximumHeight(180)
        self.sort_list.setToolTip("候选 = 已产生状态/已载入的块（不因缺少指标而排除）。单击选中，双击/「打开所选块」载入。")
        v.addWidget(self.sort_list)
        self.controls_layout.addWidget(box)

    def _build_model_section(self) -> None:
        box = QGroupBox("① 模型版本与当前块预测")
        v = QVBoxLayout(box)
        form = QFormLayout()
        self.channel_combo = QComboBox()
        for ch in self.grid.channels:
            self.channel_combo.addItem(ch, ch)
        form.addRow("当前通道", self.channel_combo)
        self.model_combo = QComboBox()
        self.model_combo.setToolTip("模型版本按样本×通道独立编号。已审块锁定所确认版本；切换当前模型只影响下一次预测。")
        self.enable_model_button = QPushButton("启用该版本")
        self.enable_model_button.setToolTip("设为当前模型；不改写已审块，按 P 或显式应用才重算。")
        mrow = QHBoxLayout()
        mrow.addWidget(self.model_combo, 1)
        mrow.addWidget(self.enable_model_button)
        form.addRow("模型版本", mrow)
        v.addLayout(form)
        self.model_status_label = QLabel("")
        self.model_status_label.setWordWrap(True)
        v.addWidget(self.model_status_label)
        self.train_predict_button = QPushButton("训练并刷新当前块  P")
        self.train_predict_button.setMinimumHeight(32)
        self.train_predict_button.setToolTip("用该样本全部已有标注（新块 + 旧 ROI）训练当前通道新版本，并只刷新当前块；不启动整样本任务。")
        v.addWidget(self.train_predict_button)
        self.auto_refresh_check = QCheckBox("加笔后自动刷新当前块（仅训练标注触发；修正不重训）")
        self.auto_refresh_check.setToolTip("停止涂改约 1.2 秒后训练并只刷新当前块；连续涂改合并为一次请求，过期结果不覆盖。")
        v.addWidget(self.auto_refresh_check)
        self.encoder_check = QCheckBox("可选 Frozen Encoder（P1 · 默认关闭）")
        self.encoder_check.setChecked(False)
        self.encoder_check.setToolTip(
            "只有已注册的现有可运行 Encoder 代码 + 本地权重 + 可靠空间映射才会启用；"
            "默认关闭时不加载权重/不占用显存，不改变五特征+随机森林路径。"
        )
        self.encoder_check.toggled.connect(self._on_encoder_toggled)
        v.addWidget(self.encoder_check)
        self.encoder_status_label = QLabel(encoder_gate.default_status().message)
        self.encoder_status_label.setWordWrap(True)
        self.encoder_status_label.setStyleSheet("color: #aeb9c7;")
        v.addWidget(self.encoder_status_label)
        self.controls_layout.addWidget(box)

    def _build_annotation_section(self) -> None:
        box = QGroupBox("② 训练标注（仅原始切片可编辑；前景/背景）")
        v = QVBoxLayout(box)
        self.brush_mode_label = QLabel("")
        self.brush_mode_label.setWordWrap(True)
        v.addWidget(self.brush_mode_label)
        self.edit_ready_label = QLabel("")
        self.edit_ready_label.setWordWrap(True)
        v.addWidget(self.edit_ready_label)
        self.return_raw_button = QPushButton("切回原始切片并启用标注")
        self.return_raw_button.setVisible(False)
        v.addWidget(self.return_raw_button)
        train_row = QHBoxLayout()
        train_row.addWidget(QLabel("训练笔刷"))
        self.class_buttons: dict[int, LsaClassButton] = {}
        for cid, name, color in CLASS_COLORS:
            btn = LsaClassButton(f"{cid} {name}", color)
            btn.clicked.connect(lambda *_a, c=cid: self._select_training_class(c))
            self.class_buttons[cid] = btn
            train_row.addWidget(btn)
        v.addLayout(train_row)
        corr_row = QHBoxLayout()
        corr_row.addWidget(QLabel("修正笔刷"))
        self.force_pos_button = LsaClassButton("强制阳性  +1", FORCE_POSITIVE_COLOR)
        self.force_neg_button = LsaClassButton("强制阴性  -1", FORCE_NEGATIVE_COLOR)
        self.force_pos_button.clicked.connect(lambda *_a: self._select_correction_sign(1))
        self.force_neg_button.clicked.connect(lambda *_a: self._select_correction_sign(-1))
        corr_row.addWidget(self.force_pos_button)
        corr_row.addWidget(self.force_neg_button)
        v.addLayout(corr_row)
        tools = QHBoxLayout()
        self.train_brush_button = QPushButton("训练笔刷")
        self.correction_brush_button = QPushButton("修正笔刷")
        self.eraser_button = QPushButton("橡皮擦")
        self.undo_button = QPushButton("撤销")
        self.redo_button = QPushButton("重做")
        for btn in (self.train_brush_button, self.correction_brush_button, self.eraser_button):
            btn.setCheckable(True)
            btn.setAutoExclusive(False)
        self.train_brush_button.clicked.connect(lambda *_a: self._set_brush_mode("train"))
        self.correction_brush_button.clicked.connect(lambda *_a: self._set_brush_mode("correction"))
        self.eraser_button.clicked.connect(lambda *_a: self._toggle_eraser())
        self.undo_button.clicked.connect(lambda *_a: self._undo_redo("undo"))
        self.redo_button.clicked.connect(lambda *_a: self._undo_redo("redo"))
        for btn in (self.train_brush_button, self.correction_brush_button, self.eraser_button, self.undo_button, self.redo_button):
            tools.addWidget(btn)
        v.addLayout(tools)
        self.counts_label = QLabel("")
        self.counts_label.setWordWrap(True)
        v.addWidget(self.counts_label)
        self.final_info_label = QLabel("")
        self.final_info_label.setWordWrap(True)
        v.addWidget(self.final_info_label)
        self.diff_check = QCheckBox("显示本次预测差异（蓝=新增，红=删除）")
        self.diff_check.setChecked(True)
        self.diff_check.setToolTip("同块同通道同网格前后两次自动 Mask 的异或；首次预测无差异层。")
        v.addWidget(self.diff_check)
        hint = QLabel("训练标注只用前景/背景笔刷；橡皮擦清除训练笔触，最后一笔生效，支持撤销/重做。模型结果自动生成 Mask，不提供手动改 Mask。")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #aeb9c7;")
        v.addWidget(hint)
        self.controls_layout.addWidget(box)

    def _angle_row(self, layout: QVBoxLayout, label: str, lo: float, hi: float, step: float):
        row = QHBoxLayout()
        row.addWidget(QLabel(label))
        spin = QDoubleSpinBox()
        spin.setRange(lo, hi)
        spin.setSingleStep(step)
        spin.setDecimals(1)
        spin.setWrapping(True)
        spin.setKeyboardTracking(False)
        spin.setSuffix("°")
        slider = QSlider(Qt.Horizontal)
        slider.setRange(int(round(lo * 10)), int(round(hi * 10)))
        row.addWidget(spin, 0)
        row.addWidget(slider, 1)
        layout.addLayout(row)
        return spin, slider

    def _build_view_section(self) -> None:
        box = QGroupBox("③ 查看：原始切片 / 斜切厚层 / 3D（只读）")
        v = QVBoxLayout(box)
        row = QHBoxLayout()
        row.addWidget(QLabel("视图"))
        self.view_mode_combo = QComboBox()
        self.view_mode_combo.addItem("原始切片", "raw")
        self.view_mode_combo.addItem("斜切厚层", "oblique")
        self.view_mode_combo.addItem("3D 体", "volume")
        row.addWidget(self.view_mode_combo, 1)
        row.addWidget(QLabel("厚层投影"))
        self.projection_combo = QComboBox()
        self.projection_combo.addItem("单层", "single")
        self.projection_combo.addItem("MIP", "mip")
        self.projection_combo.addItem("Mean", "mean")
        row.addWidget(self.projection_combo, 1)
        v.addLayout(row)
        self.dual_channel_check = QCheckBox("双通道叠加显示原图")
        self.dual_channel_check.setChecked(True)
        v.addWidget(self.dual_channel_check)

        trow = QHBoxLayout()
        trow.addWidget(QLabel("厚度"))
        self.thickness_spin = QDoubleSpinBox()
        self.thickness_spin.setRange(0.0, MAX_THICKNESS_UM)
        self.thickness_spin.setDecimals(1)
        self.thickness_spin.setSingleStep(1.0)
        self.thickness_spin.setKeyboardTracking(False)
        self.thickness_spin.setSuffix(" µm")
        self.thickness_spin.setToolTip("0=单层；正值=以当前切面为中心的总厚度（µm），超出已加载数据时自动裁剪并提示。")
        self.thickness_slider = QSlider(Qt.Horizontal)
        self.thickness_slider.setRange(0, int(MAX_THICKNESS_UM * THICK_SLIDER_SCALE))
        trow.addWidget(self.thickness_spin, 0)
        trow.addWidget(self.thickness_slider, 1)
        v.addLayout(trow)
        self.thickness_info_label = QLabel("")
        self.thickness_info_label.setWordWrap(True)
        v.addWidget(self.thickness_info_label)
        self.azimuth_spin, self.azimuth_slider = self._angle_row(v, "方位角", 0.0, 360.0, 5.0)
        self.elevation_spin, self.elevation_slider = self._angle_row(v, "倾角", 0.0, 180.0, 5.0)
        self.roll_spin, self.roll_slider = self._angle_row(v, "滚转", 0.0, 360.0, 5.0)
        self.align_camera_button = QPushButton("对齐当前相机法向（需先切到 3D）")
        self.align_camera_button.setToolTip("用 3D 相机观察方向作为斜切平面的法向；只改观察，不改原图或 Mask。")
        v.addWidget(self.align_camera_button)
        self.depth_label = QLabel("")
        self.depth_label.setWordWrap(True)
        v.addWidget(self.depth_label)
        self.oblique_info_label = QLabel("")
        self.oblique_info_label.setWordWrap(True)
        v.addWidget(self.oblique_info_label)
        hint = QLabel(
            "斜切只读：滚轮沿法向移动；Shift+滚轮或数值框调厚度；Alt+拖动旋转；点击斜切面回到射线中心平面所在原始切片，"
            "显示法向深度范围供滚动确认后再改。MIP/Mean 不用于共标判断，不改写 3D Mask。"
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #aeb9c7;")
        v.addWidget(hint)
        hint2 = QLabel("按住 F12 暂时隐藏分割（自动 Mask / 修正 / 差异 / 轮廓 / 标注），松开恢复；斜切与 3D 只读，编辑只在原始切片。")
        hint2.setWordWrap(True)
        hint2.setStyleSheet("color: #aeb9c7;")
        v.addWidget(hint2)
        self.controls_layout.addWidget(box)

    # ------------------------------------------------------------ signals
    def _connect_signals(self) -> None:
        self.map_widget.blockClicked.connect(self._on_map_block_clicked)
        self.map_widget.blockToggleRequested.connect(self._toggle_selected)
        self.sort_combo.currentIndexChanged.connect(self._on_sort_changed)
        self.impact_metric_combo.currentIndexChanged.connect(self._on_sort_changed)
        self.sort_list.itemClicked.connect(self._on_sort_item_clicked)
        self.sort_list.itemDoubleClicked.connect(self._on_sort_item_double_clicked)
        self.slab_spin.valueChanged.connect(self._on_slab_changed)
        self.clear_selection_button.clicked.connect(self._clear_selection)
        self.open_button.clicked.connect(self._on_open_selected_clicked)
        self.save_next_button.clicked.connect(lambda *_a: self.save_and_next())
        self.primary_train_button.clicked.connect(lambda *_a: self._train_predict_clicked())
        self.return_raw_button.clicked.connect(lambda *_a: self._return_raw_for_editing())
        self.smart_next_button.clicked.connect(lambda *_a: self.save_and_smart_next())
        self.smart_sort_combo.currentIndexChanged.connect(self._on_smart_sort_changed)
        self.smart_list.itemClicked.connect(self._on_smart_item_clicked)
        self.smart_list.itemDoubleClicked.connect(self._on_smart_item_double_clicked)
        self.smart_prev_page_button.clicked.connect(lambda *_a: self._smart_page_delta(-1))
        self.smart_next_page_button.clicked.connect(lambda *_a: self._smart_page_delta(1))
        self.apply_model_button.clicked.connect(self._on_apply_clicked)
        self.export_button.clicked.connect(self._on_export_clicked)
        self.channel_combo.currentIndexChanged.connect(self._on_channel_changed)
        self.enable_model_button.clicked.connect(self._enable_selected_model)
        self.train_predict_button.clicked.connect(lambda *_a: self._train_predict_clicked())
        self.auto_refresh_check.toggled.connect(self._on_auto_refresh_toggled)
        self.diff_check.toggled.connect(lambda *_a: self._sync_layer_visibility())
        self.view_mode_combo.currentIndexChanged.connect(self._on_view_mode_changed)
        self.projection_combo.currentIndexChanged.connect(self._on_projection_changed)
        self.thickness_spin.valueChanged.connect(self._on_thickness_changed)
        self.thickness_slider.valueChanged.connect(self._on_thickness_slider_changed)
        self.thickness_slider.sliderPressed.connect(self._on_slider_pressed)
        self.thickness_slider.sliderReleased.connect(self._on_slider_released)
        for spin, slider, kind in (
            (self.azimuth_spin, self.azimuth_slider, "azimuth"),
            (self.elevation_spin, self.elevation_slider, "elevation"),
            (self.roll_spin, self.roll_slider, "roll"),
        ):
            spin.valueChanged.connect(lambda value, k=kind: self._on_angle_spin_changed(k, float(value)))
            slider.valueChanged.connect(lambda value, sp=spin: self._on_angle_slider_changed(sp, int(value)))
            slider.sliderPressed.connect(self._on_slider_pressed)
            slider.sliderReleased.connect(self._on_slider_released)
        self.dual_channel_check.toggled.connect(lambda *_a: self._sync_layer_visibility())
        self.align_camera_button.clicked.connect(self._on_align_camera_clicked)
        self._auto_train_timer = QTimer(self)
        self._auto_train_timer.setSingleShot(True)
        self._auto_train_timer.setInterval(1200)
        self._auto_train_timer.timeout.connect(self._on_auto_train_timer)
        self._oblique_debounce_timer = QTimer(self)
        self._oblique_debounce_timer.setSingleShot(True)
        self._oblique_debounce_timer.setInterval(200)
        self._oblique_debounce_timer.timeout.connect(self._on_oblique_debounce)
        self._persist_timer = QTimer(self)
        self._persist_timer.setSingleShot(True)
        self._persist_timer.setInterval(450)
        self._persist_timer.timeout.connect(self._persist_position)
        self._counts_timer = QTimer(self)
        self._counts_timer.setSingleShot(True)
        self._counts_timer.setInterval(100)
        self._counts_timer.timeout.connect(self._update_counts)
        try:
            self.viewer.dims.events.current_step.connect(self._on_dims_changed)
            self.viewer.camera.events.center.connect(self._on_camera_center_changed)
        except Exception:
            pass

    def _apply_advanced_visibility(self, visible: bool) -> None:
        for box in getattr(self, "_advanced_boxes", []):
            box.setVisible(bool(visible))
        for widget in getattr(self, "_advanced_widgets", []):
            widget.setVisible(bool(visible))
        if hasattr(self, "advanced_toggle_button"):
            self.advanced_toggle_button.setText(
                "隐藏高级选项" if visible
                else "显示高级选项（模型 / Encoder、排序、斜切 3D、批量导出）"
            )

    def _install_filters(self) -> None:
        self._app = QApplication.instance()
        self._qt_window = self.viewer.window._qt_window
        self._canvas_native = None
        try:
            self._canvas_native = self.viewer.window._qt_viewer.canvas.native
        except Exception:
            pass
        try:
            self._app.installEventFilter(self)
        except Exception:
            pass
        try:
            self._qt_window.installEventFilter(self)
        except Exception:
            pass
        try:
            if self._canvas_native is not None:
                self._canvas_native.installEventFilter(self)
        except Exception:
            pass
        try:
            self._qt_window.destroyed.connect(self._on_window_destroyed)
        except Exception:
            pass

    def initialize_shortcut(self) -> None:
        """Call after add_dock_widget so the window exists; adds P shortcut."""
        try:
            from qtpy.QtWidgets import QShortcut

            self._p_shortcut = QShortcut(QKeySequence("P"), self.viewer.window._qt_window)
            self._p_shortcut.setContext(Qt.WindowShortcut)
            self._p_shortcut.activated.connect(lambda: self._train_predict_clicked())
        except Exception:
            self._p_shortcut = None

    def _restore_controls_from_last(self) -> None:
        last = self.store.state.get("last_position") or {}
        self.channel_combo.setCurrentIndex(0)
        for key, spin in (("thickness_um", self.thickness_spin), ("azimuth_deg", self.azimuth_spin),
                          ("elevation_deg", self.elevation_spin), ("roll_deg", self.roll_spin)):
            if last.get(key) is not None:
                try:
                    spin.setValue(float(last[key]))
                except Exception:
                    pass
        if last.get("projection") in ("single", "mip", "mean"):
            idx = self.projection_combo.findData(last["projection"])
            if idx >= 0:
                self.projection_combo.setCurrentIndex(idx)
        if self.thickness_spin.value() <= 0.0:
            self.projection_combo.setCurrentIndex(self.projection_combo.findData("single"))
        self._slab = int(np.clip(int(last.get("map_slab") or 0), 0, max(0, self.grid.grid_shape[0] - 1)))
        self.slab_spin.setValue(self._slab)
        self._sync_sliders_from_spins()
        self._refresh_brush_buttons()

    # -------------------------------------------------------- helpers/state
    def _next_request_id(self) -> int:
        self._request_seq += 1
        return self._request_seq

    def _set_status(self, text: str) -> None:
        try:
            self.status_label.setText(str(text))
        except RuntimeError:
            pass

    def _set_combo_data(self, combo: QComboBox, data: Any) -> None:
        idx = combo.findData(data)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def _effective_status(self, bid: str) -> str:
        if bid == self._current_block_id and self._draft_status_override:
            return self._draft_status_override
        return self.store.block_status(bid)

    def _mark_dirty(self) -> None:
        self._dirty = True
        self._cancel_ops(kind="preview")
        self._draft_status_override = (
            STATUS_NEEDS_REVIEW if self._committed_status in (STATUS_REVIEWED, STATUS_NEEDS_REVIEW)
            else STATUS_PENDING
        )
        self._refresh_map()
        self._refresh_sort_list()

    def _require_loaded(self) -> bool:
        if self._bundle is None or self._current_block_id is None:
            self._set_status("请先在地图上单击一个块载入。")
            return False
        return True

    def _coarse_limits(self, raw_core: np.ndarray) -> tuple[float, float]:
        nz, ny, nx = raw_core.shape
        sample = np.asarray(raw_core[::max(1, nz // 8), ::max(1, ny // 64), ::max(1, nx // 64)], dtype=np.float32).ravel()
        sample = sample[np.isfinite(sample)]
        if sample.size == 0:
            return 0.0, 1.0
        hi = float(np.percentile(sample, 99.9))
        if not np.isfinite(hi) or hi <= 0:
            hi = float(sample.max())
        return 0.0, max(1.0, hi)

    def _limits_for_channel(self, ch: str) -> tuple[float, float]:
        try:
            lim = self._raw_layers[ch].contrast_limits
            return float(lim[0]), float(lim[1])
        except Exception:
            return self._limits.get(ch, (0.0, 1.0))

    # ----------------------------------------------------------- worker ops
    def _start_worker(self, kind: str, token: int | None, fn, *, channel: str | None = None, extra: dict[str, Any] | None = None) -> int:
        if kind != "preview":
            # Foreground annotation/prediction/save always preempts optional
            # background preview scoring; stale preview results are ignored.
            self._cancel_ops(kind="preview")
        req = self._next_request_id()
        event = threading.Event()
        worker = LsaWorker(req, fn, event, parent=self)
        meta: dict[str, Any] = {
            "request_id": req, "kind": kind, "token": token, "channel": channel,
            "cancel_event": event, "ignore": False, "worker": worker,
        }
        if extra:
            meta.update(extra)
        self._ops[req] = meta
        self._workers[req] = worker
        worker.progressed.connect(self._on_progress)
        worker.succeeded.connect(self._on_success)
        worker.failed.connect(self._on_failed)
        worker.cancelled.connect(self._on_cancelled)
        worker.finished.connect(lambda r=req: self._on_thread_finished(r))
        worker.start()
        return req

    def _on_progress(self, req: int, message: str) -> None:
        if not self._alive:
            return
        meta = self._ops.get(req)
        if meta is None or meta.get("ignore") or (meta.get("token") is not None and meta.get("token") != self._generation):
            return
        if meta.get("kind") in BLOCKING_KINDS:
            self._set_status(message)

    def _on_thread_finished(self, req: int) -> None:
        self._workers.pop(req, None)

    def _iter_ops(self, kind: str | None = None, channel: str | None = None, include_ignored: bool = False):
        for req, meta in list(self._ops.items()):
            if not include_ignored and meta.get("ignore"):
                continue
            if kind is not None and meta.get("kind") != kind:
                continue
            if channel is not None and meta.get("channel") != channel:
                continue
            yield req, meta

    def _has_active_kind(self, kinds) -> bool:
        if isinstance(kinds, str):
            kinds = {kinds}
        return any(meta.get("kind") in kinds for _r, meta in self._iter_ops())

    def _operation_busy(self) -> bool:
        for _r, meta in self._iter_ops():
            if meta.get("kind") in BLOCKING_KINDS:
                if meta.get("token") == self._generation or meta.get("kind") == "apply":
                    return True
        return False

    def _cancel_ops(self, *, kind: str | None = None, channel: str | None = None, include_prefetch: bool = True) -> None:
        for _r, meta in list(self._ops.items()):
            if meta.get("ignore"):
                continue
            if kind is not None and meta.get("kind") != kind:
                continue
            if not include_prefetch and meta.get("kind") == "prefetch":
                continue
            if channel is not None and meta.get("channel") != channel:
                continue
            meta["ignore"] = True
            try:
                meta["cancel_event"].set()
            except Exception:
                pass
        if kind in (None, "prefetch") and include_prefetch:
            self._prefetch_target = None
        if kind in (None, "oblique"):
            self._oblique_pending = None
            try:
                self._oblique_debounce_timer.stop()
            except Exception:
                pass

    def _on_success(self, req: int, result: Any) -> None:
        if not self._alive:
            return
        meta = self._ops.pop(req, None)
        if meta is None:
            return
        kind = meta.get("kind")
        if kind == "oblique":
            if not meta.get("ignore") and meta.get("token") == self._generation and self._view_mode == "oblique":
                # Only apply if no newer non-ignored oblique request is active.
                if not any(m.get("kind") == "oblique" and not m.get("ignore") for m in self._ops.values()):
                    self._apply_oblique_result(result)
            self._maybe_start_pending_oblique()
            self._update_controls()
            return
        if kind == "prefetch":
            if not meta.get("ignore") and meta.get("block_id") == self._prefetch_target and self._alive:
                self._prefetch = {"block_id": meta["block_id"], "bundle": result, "for_after": self._current_block_id}
            self._update_controls()
            return
        if meta.get("ignore") or meta.get("token") != self._generation:
            self._update_controls()
            return
        if kind == "preview":
            self._on_preview_success(meta, result)
            self._update_controls()
            return
        if kind == "load":
            self._apply_loaded_bundle(result, restore_position=meta.get("restore_position"))
        elif kind == "predict":
            self._on_predict_done(meta, result)
        elif kind == "train":
            self._on_train_done(meta, result)
        elif kind == "apply":
            self._on_apply_done(meta, result)
        self._update_controls()

    def _on_failed(self, req: int, code: str, message: str, detail: str) -> None:
        if not self._alive:
            return
        meta = self._ops.pop(req, None)
        if meta is None:
            return
        if meta.get("kind") == "oblique":
            if not meta.get("ignore"):
                self._set_status(f"斜切重采样失败：{message}。仍可在原始切片/3D 查看；未写回 Mask。")
            self._maybe_start_pending_oblique()
            self._update_controls()
            return
        if meta.get("ignore") or meta.get("token") != self._generation:
            self._update_controls()
            return
        kind = meta.get("kind")
        if kind == "preview":
            if not self._operation_busy():
                self._set_status(
                    f"Preview 评分未完成（{message}）：保留空间覆盖选块，不阻塞标注；不写正式 Mask。"
                )
            self._update_controls()
            return
        if kind == "load":
            bid = meta.get("block_id") or ""
            try:
                self.store.mark_failed(bid, f"[{code}] {message}")
            except Exception:
                pass
            self._refresh_map()
            self._set_status(f"载入块 {bid} 失败：{message}。已保留当前视图/编辑，可在地图上重试。")
        elif kind == "predict":
            ch = meta.get("channel") or self._active_channel
            if self._current_block_id and self._committed_status != STATUS_REVIEWED:
                self.store.mark_failed(self._current_block_id, f"[{code}] {message}", channel=ch)
                self._refresh_map()
            self._set_status(f"预测失败 {ch}：{message}。已有自动 Mask/修正保留，可重试。")
        elif kind == "train":
            ch = meta.get("channel") or self._active_channel
            if code not in ("insufficient_training_labels", "no_training_annotations") and self._current_block_id and self._committed_status != STATUS_REVIEWED:
                self.store.mark_failed(self._current_block_id, f"[{code}] {message}", channel=ch)
                self._refresh_map()
            self._set_status(f"训练/刷新失败 {ch}：{message}。已有自动 Mask、标注和修正均保留，可重试。")
        elif kind == "apply":
            self._set_status(f"应用模型失败：{message}。未写入新结果，旧结果保留。")
        if detail:
            print(f"LSA worker [{kind}] failed [{code}]: {message}\n{detail}", flush=True)
        self._update_controls()

    def _on_cancelled(self, req: int) -> None:
        if not self._alive:
            return
        meta = self._ops.pop(req, None)
        if meta is None:
            return
        if meta.get("kind") == "oblique":
            self._maybe_start_pending_oblique()
        self._update_controls()

    # ----------------------------------------------------------- map/slab
    def _init_preview_arrays(self) -> None:
        if self._preview_arrays is not None:
            return
        self._preview_arrays = {}
        if self.preview_root is None:
            return
        for ch in self.grid.channels:
            path = self.preview_root / f"{ch}.zarr" / "0"
            if path.exists():
                try:
                    self._preview_arrays[ch] = zarr.open_array(str(path), mode="r")
                except Exception:
                    pass

    def _refresh_map_background(self) -> None:
        self._init_preview_arrays()
        self._map_background = None
        if not self._preview_arrays:
            return
        ch = self.grid.channels[0] if self.grid.channels[0] in self._preview_arrays else next(iter(self._preview_arrays))
        arr = self._preview_arrays[ch]
        try:
            pz_count = int(arr.shape[0])
            full_z = self.grid.full_shape_zyx[0]
            bs = self.grid.block_shape_zyx[0]
            zc = min(full_z - 1, self._slab * bs + max(0, min(bs, full_z) - 1) / 2.0)
            pz = int(np.clip(round(zc * max(0, pz_count - 1) / max(1, full_z - 1)), 0, pz_count - 1))
            plane = np.asarray(arr[pz], dtype=np.float32)
            py, px = plane.shape
            small = plane[::max(1, int(math.ceil(py / 260.0))), ::max(1, int(math.ceil(px / 260.0)))]
            finite = np.isfinite(small)
            if not finite.any():
                return
            lo, hi = np.percentile(small[finite], (1.0, 99.5))
            if not np.isfinite(hi) or hi <= lo:
                hi = lo + 1.0
            gray = np.nan_to_num(np.clip((small - lo) / (hi - lo), 0.0, 1.0))
            u8 = (gray * 255.0).astype(np.uint8)
            h, w = u8.shape
            self._map_background = QImage(u8.tobytes(), w, h, int(w), QImage.Format_Grayscale8).copy()
        except Exception:
            self._map_background = None

    def _refresh_map(self) -> None:
        if not self._alive:
            return
        self.map_widget.set_context(
            self.store, self.grid, self._effective_status, self._current_block_id,
            self._selected_blocks, self._slab, self._map_background,
        )
        if self._selected_blocks:
            ordered = [b for b in self.store.all_grid_block_ids() if b in self._selected_blocks]
            ids = ordered + sorted(self._selected_blocks - set(ordered))
            text = "、".join(ids[:4]) + ("…" if len(ids) > 4 else "")
            self.selection_label.setText(f"已选 {len(ids)} 块：{text}（Ctrl+单击多选；未多选时作用于当前块）")
        elif self._current_block_id:
            self.selection_label.setText(f"未多选；操作对象为当前块 {self._current_block_id}")
        else:
            self.selection_label.setText("单击地图块直接载入；Ctrl+单击可多选。")

    def _on_slab_changed(self, value: int) -> None:
        if self._syncing:
            return
        self._slab = int(value)
        self._refresh_map_background()
        self._refresh_map()
        self._schedule_persist()

    def _selected_scope(self) -> list[str]:
        if self._selected_blocks:
            ordered = [b for b in self.store.all_grid_block_ids() if b in self._selected_blocks]
            return ordered + sorted(self._selected_blocks - set(ordered))
        return [self._current_block_id] if self._current_block_id else []

    def _toggle_selected(self, bid: str) -> None:
        if bid in self._selected_blocks and self._selected_blocks:
            self._selected_blocks.discard(bid)
        else:
            self._selected_blocks.add(bid)
        self._refresh_map()
        self._update_controls()

    def _clear_selection(self) -> None:
        self._selected_blocks.clear()
        self._refresh_map()
        self._update_controls()

    # ------------------------------------------------------ P1 sort list
    # ------------------------------------------------------------- Smart Next
    def _smart_valid_ids(self) -> list[str] | None:
        if self._smart_valid_ids_loaded:
            return self._smart_valid_ids_cache
        self._smart_valid_ids_loaded = True
        ids: list[str] | None = None
        state_ids = self.store.state.get("tissue_block_ids")
        if isinstance(state_ids, list) and state_ids:
            ids = [str(v) for v in state_ids]
        if ids is None:
            for path in (
                self.store_root / "tissue_blocks.json",
                self.workspace / "tissue_blocks.json",
            ):
                try:
                    if not path.is_file():
                        continue
                    obj = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(obj, dict):
                        obj = obj.get("block_ids") or obj.get("blocks")
                    if isinstance(obj, list) and obj:
                        ids = [str(v) for v in obj]
                        break
                except Exception:
                    continue
        self._smart_valid_ids_cache = ids
        return ids

    def _smart_display_ids(self) -> list[str]:
        ids = list(self._smart_pool)
        mode = self._smart_sort_mode()
        if mode == smart_next.SMART_SORT_SPACE:
            return ids
        rows = []
        for bid in ids:
            res = self._valid_preview(bid, self._active_channel)
            rows.append({
                "block_id": bid,
                "preview": ({"uncertainty": res.get("uncertainty"), "disagreement": res.get("disagreement")}
                            if res else {}),
            })
        return [str(r["block_id"]) for r in smart_next.order_smart_rows(rows, mode)]

    def _smart_render(self) -> None:
        if not hasattr(self, "smart_list"):
            return
        mode = self._smart_sort_mode()
        ids = self._smart_display_ids()
        pages = max(1, (len(ids) + smart_next.SMART_PAGE_SIZE - 1) // smart_next.SMART_PAGE_SIZE)
        self._smart_page = int(np.clip(int(self._smart_page), 0, pages - 1))
        start = self._smart_page * smart_next.SMART_PAGE_SIZE
        page_ids = ids[start : start + smart_next.SMART_PAGE_SIZE]
        self.smart_list.blockSignals(True)
        try:
            self.smart_list.clear()
            for bid in page_ids:
                status = self.store.block_status(bid)
                label = f"{bid} · {STATUS_LABELS.get(status, status)}"
                if mode != smart_next.SMART_SORT_SPACE:
                    res = self._valid_preview(bid, self._active_channel)
                    metric = None
                    short = "U" if mode == SORT_UNCERTAINTY else "D"
                    if res:
                        metric = res.get("uncertainty") if mode == SORT_UNCERTAINTY else res.get("disagreement")
                    if isinstance(metric, Mapping) and metric.get("available"):
                        label += f" · {short} {100.0 * float(metric.get('value', 0.0)):.2f}%（抽样）"
                    else:
                        label += f" · {short} 未评估"
                item = QListWidgetItem(label)
                item.setData(Qt.UserRole, bid)
                self.smart_list.addItem(item)
        finally:
            self.smart_list.blockSignals(False)
        self.smart_page_label.setText(f"第 {self._smart_page + 1}/{pages} 页 · 候选 {len(ids)}/{smart_next.SMART_BUDGET}")
        self.smart_prev_page_button.setEnabled(self._smart_page > 0)
        self.smart_next_page_button.setEnabled(self._smart_page + 1 < pages)
        if mode == smart_next.SMART_SORT_SPACE:
            info = (
                "空间覆盖：物理 XYZ 各分 4 段，优先未覆盖格；不读图、不跑模型。"
                "仅为选块推荐，不生成正式 Mask。"
            )
        else:
            info = (
                f"{smart_next.PREVIEW_NOTICE}（约 1% 点，{mode}）· 仅对当前页前 4 块空闲时后台评分；"
                "无有效分数立即按空间选块，不等待。缺历史/分数显示未评估，不当作 0。"
            )
        self.smart_info_label.setText(info)

    def _smart_sort_mode(self) -> str:
        try:
            return str(self.smart_sort_combo.currentData() or smart_next.SMART_SORT_SPACE)
        except Exception:
            return smart_next.SMART_SORT_SPACE

    def _valid_preview(self, bid: str, channel: str) -> dict[str, Any] | None:
        rec = self.store.active_model_record(channel)
        if rec is None:
            return None
        version = str(rec.get("version") or "")
        res = self._preview_results.get((str(bid), str(channel)))
        if not isinstance(res, Mapping):
            return None
        if (
            res.get("model_version") != version
            or res.get("feature_signature") != self.grid.feature_signature
            or res.get("grid_hash") != self.grid.grid_hash
            or res.get("mode") != "preview"
        ):
            return None
        return dict(res)

    def _on_smart_sort_changed(self, *_args) -> None:
        self._smart_page = 0
        self._preview_attempted.clear()
        self._smart_render()
        self._schedule_preview_scoring()

    def _on_preview_success(self, meta: Mapping[str, Any], result: Mapping[str, Any]) -> None:
        bid = str(meta.get("block_id") or "")
        ch = str(meta.get("channel") or "")
        version = str(meta.get("model_version") or "")
        rec = self.store.active_model_record(ch) if ch else None
        if rec is None or str(rec.get("version") or "") != version:
            return
        if result.get("mode") != "preview" or result.get("block_id") != bid or result.get("channel") != ch:
            return
        if meta.get("feature_signature") != self.grid.feature_signature or meta.get("grid_hash") != self.grid.grid_hash:
            return
        self._preview_results[(bid, ch)] = {
            **dict(result),
            "model_version": version,
            "feature_signature": self.grid.feature_signature,
            "grid_hash": self.grid.grid_hash,
        }
        self._smart_render()

    def _schedule_preview_scoring(self) -> None:
        if not self._alive or not hasattr(self, "smart_sort_combo"):
            return
        mode = self._smart_sort_mode()
        if mode == smart_next.SMART_SORT_SPACE:
            return
        if self._operation_busy() or self._dirty or self._modal_open or self._has_active_kind({"apply"}):
            return
        if any(m.get("kind") == "preview" and not m.get("ignore") for _r, m in self._iter_ops()):
            return
        ch = self._active_channel
        rec = self.store.active_model_record(ch)
        if rec is None:
            return
        version = str(rec.get("version") or "")
        start = self._smart_page * smart_next.SMART_PAGE_SIZE
        display = self._smart_display_ids()
        visible = display[start : start + 4]
        for bid in visible:
            key = (bid, ch, version)
            if self._valid_preview(bid, ch) is not None or key in self._preview_attempted:
                continue
            try:
                core_bounds = self.store.spec_for(bid)["core_bbox_zyx"]
            except LsaError:
                continue
            self._preview_attempted.add(key)
            fn = lambda progress, cancel, _bid=bid, _ch=ch, _ver=version, _core=core_bounds: engine.preview_channel_block(
                self.grid, self.full_root, self.store_root, _ch, _ver, _bid, _core,
                encoder_runtime=self.encoder_runtime if self.encoder_enabled else None,
                progress=progress, cancel_event=cancel,
            )
            self._start_worker(
                "preview", self._generation, fn, channel=ch,
                extra={"block_id": bid, "model_version": version,
                       "feature_signature": self.grid.feature_signature,
                       "grid_hash": self.grid.grid_hash},
            )
            self._set_status(
                f"后台 Preview 评分（抽样推荐，非完整分割，不写正式 Mask）：{bid} · {ch} · {mode}…"
            )
            return

    def _refresh_smart_pool(self, *, reset_page: bool = True) -> None:
        if not hasattr(self, "smart_list"):
            return
        saved = set((self.store.state.get("blocks") or {}).keys())
        exclude = set(saved) | set(self._smart_visited)
        if self._current_block_id:
            exclude.add(str(self._current_block_id))
        self._smart_pool = smart_next.spatial_candidate_pool(
            self.grid,
            exclude_ids=exclude,
            covered_ids=exclude,
            valid_ids=self._smart_valid_ids(),
            budget=smart_next.SMART_BUDGET,
            rotation=self._smart_rotation,
        )
        if reset_page:
            self._smart_page = 0
        self._smart_render()

    def _smart_page_delta(self, delta: int) -> None:
        self._smart_page += int(delta)
        self._smart_render()

    def _on_smart_item_clicked(self, item: QListWidgetItem) -> None:
        bid = item.data(Qt.UserRole) if item is not None else None
        if bid:
            self._selected_blocks = {str(bid)}
            self._refresh_map()

    def _on_smart_item_double_clicked(self, item: QListWidgetItem) -> None:
        bid = item.data(Qt.UserRole) if item is not None else None
        if bid:
            self._on_map_block_clicked(str(bid))

    def save_and_smart_next(self, *_args) -> bool:
        if not self._alive:
            return False
        if self._has_active_kind({"apply"}):
            self._set_status("正在应用模型，暂不能 Smart 下一块。")
            return False
        if self._dirty:
            choice = self._ask_unsaved("切换到 Smart 下一块")
            if choice == "cancel":
                return False
            if choice == "discard":
                self._dirty = False
                self._draft_status_override = None
                self._refresh_map()
            elif choice == "save":
                if self._operation_busy():
                    self._set_status("后台任务未完成，暂不能保存；当前修改保留。")
                    return False
                if not self._commit_current(advance=False):
                    return False
        self._refresh_smart_pool()
        if not self._smart_pool:
            self._set_status(
                "Smart Next 已遍历完毕：当前空间候选池为空；可继续顺序下一块、回地图主动重访或导出。"
            )
            return False
        mode = self._smart_sort_mode()
        if mode == smart_next.SMART_SORT_SPACE:
            bid = self._smart_pool[0]
        else:
            rows = []
            for cand in self._smart_pool:
                res = self._valid_preview(cand, self._active_channel)
                rows.append({
                    "block_id": cand,
                    "preview": ({"uncertainty": res.get("uncertainty"), "disagreement": res.get("disagreement")}
                                if res else {}),
                })
            # Available scores descending; missing remain in spatial pool order.
            bid = str(smart_next.order_smart_rows(rows, mode)[0]["block_id"])
        self._smart_visited.add(bid)
        self._smart_rotation += 1
        self._selected_blocks = {bid}
        self._refresh_map()
        self._open_block(bid)
        self._set_status(
            f"Smart Next 载入空间候选 {bid}（空间覆盖推荐，不生成正式 Mask；仍需按原规则训练并保存确认）。"
        )
        self._refresh_smart_pool()
        return True

    def _on_sort_changed(self, *_args) -> None:
        if self._syncing:
            return
        self._refresh_sort_list()

    def _sort_order_key(self, block_id: str):
        parsed = parse_block_id(block_id)
        if parsed is not None:
            try:
                from .core import spec_for_indices
                if spec_for_indices(self.grid, parsed) is not None:
                    return (0, int(parsed[0]), int(parsed[1]), int(parsed[2]), "")
            except Exception:
                pass
        rec = self.store.block_record(block_id) or {}
        idx = rec.get("indices_zyx") or []
        try:
            return (1, int(idx[0]), int(idx[1]), int(idx[2]), block_id)
        except Exception:
            return (2, 0, 0, 0, block_id)

    def _live_current_summary(self) -> dict[str, Any] | None:
        return summary_from_finals({ch: self._final.get(ch) for ch in self.grid.channels})

    def _live_uncertainty(self, ch: str) -> dict[str, Any]:
        score = self._score.get(ch)
        return uncertainty_summary(
            score, threshold=CLASSIFICATION_THRESHOLD, band=0.1
        )

    def _live_disagreement(self, ch: str) -> dict[str, Any]:
        return disagreement_summary(self._prev_auto.get(ch), self._auto.get(ch))

    @staticmethod
    def _unavailable_text(reason: str) -> str:
        return {
            "no_score": "缺 [0,1] 阳性评分",
            "score_format_mismatch": "评分格式不符",
            "score_scale_mismatch": "评分量纲不在 [0,1]",
            "score_not_finite": "评分含非有限值",
            "no_threshold": "缺当前分类阈值",
            "threshold_out_of_range": "阈值不在 [0,1]",
            "valid_shape_mismatch": "有效体素掩码形状不符",
            "empty_valid": "核心区有效体素为空",
            "no_previous_auto": "无旧版自动 Mask",
            "no_current_auto": "无当前自动 Mask",
            "mask_shape_mismatch": "前后 Mask 网格形状不符",
            "no_saved_baseline": "无上次已审最终结果基线",
            "no_positive_summary": "缺阳性体素汇总",
            "no_colocalization_summary": "缺共标汇总",
            "empty_denominator": "全样本分母为空",
            "invalid_denominator": "全样本分母无效",
        }.get(str(reason), str(reason))

    def _refresh_sort_list(self) -> None:
        if not self._alive or not hasattr(self, "sort_list") or not hasattr(self, "sort_combo"):
            return
        mode = str(self.sort_combo.currentData() or SORT_ORIGINAL)
        metric = str(self.impact_metric_combo.currentData() or IMPACT_POSITIVE)
        self.impact_metric_combo.setEnabled(mode == SORT_HIGH_IMPACT)
        ch = self._active_channel
        candidates = set(self.store.state.get("blocks", {}).keys())
        if self._current_block_id:
            candidates.add(self._current_block_id)
        candidates.update(self._selected_blocks)
        rows: list[dict[str, Any]] = []
        denom, denom_state = impact_denominator(self.store.state, metric)
        live_summary = self._live_current_summary()
        for bid in candidates:
            rec = self.store.block_record(bid) or {}
            status = self._effective_status(bid)
            is_current = bid == self._current_block_id
            row: dict[str, Any] = {
                "block_id": bid,
                "order_key": self._sort_order_key(bid),
                "available": True,
                "sort_value": 0.0,
                "text": f"{bid} · {STATUS_LABELS.get(status, status)}",
            }
            if mode == SORT_UNCERTAINTY:
                ch_rec = (rec.get("channels") or {}).get(ch) or {}
                if is_current and self._score.get(ch) is not None:
                    summary = self._live_uncertainty(ch)
                else:
                    stored = ch_rec.get("uncertainty")
                    summary = dict(stored) if isinstance(stored, Mapping) else {"available": False, "reason": "no_score"}
                    if summary.get("available") and (
                        summary.get("threshold") != CLASSIFICATION_THRESHOLD
                        or summary.get("band") != 0.1
                        or summary.get("units") != "probability_class_1_[0,1]"
                    ):
                        summary = {"available": False, "reason": "score_scale_mismatch"}
                row.update(summary)
                if summary.get("available"):
                    row["sort_value"] = float(summary.get("fraction", 0.0))
                    row["text"] = (
                        f"{bid} · U={row['sort_value']:.3f} "
                        f"({int(summary.get('numerator', 0))}/{int(summary.get('denominator', 0))})"
                    )
                else:
                    row["available"] = False
                    row["text"] = f"{bid} · 未评估：{self._unavailable_text(summary.get('reason', ''))}"
            elif mode == SORT_DISAGREEMENT:
                ch_rec = (rec.get("channels") or {}).get(ch) or {}
                if is_current and (self._prev_auto.get(ch) is not None or self._auto.get(ch) is not None):
                    summary = self._live_disagreement(ch)
                else:
                    stored = ch_rec.get("disagreement")
                    summary = dict(stored) if isinstance(stored, Mapping) else {"available": False, "reason": "no_previous_auto"}
                    if summary.get("available") and summary.get("units") != "xor_voxel_fraction":
                        summary = {"available": False, "reason": "mask_shape_mismatch"}
                row.update(summary)
                if summary.get("available"):
                    row["sort_value"] = float(summary.get("fraction", 0.0))
                    row["text"] = (
                        f"{bid} · D={row['sort_value']:.3f} "
                        f"(+{int(summary.get('added_voxels', 0))}/-{int(summary.get('removed_voxels', 0))} 体素)"
                    )
                else:
                    row["available"] = False
                    row["text"] = f"{bid} · 未评估：{self._unavailable_text(summary.get('reason', ''))}"
            elif mode == SORT_HIGH_IMPACT:
                summary = high_impact_metric(
                    rec, ch, metric, denominator=denom,
                    denominator_state=denom_state,
                    current_summary=live_summary if is_current else None,
                )
                row.update(summary)
                if summary.get("available"):
                    row["sort_value"] = float(summary.get("sort_value", 0.0))
                    label = "阳性" if metric == IMPACT_POSITIVE else "共标"
                    if summary.get("density"):
                        row["text"] = (
                            f"{bid} · {label}Δ密度={summary.get('delta_density', 0.0):+.4g} "
                            f"(Δ{int(summary.get('delta_voxels', 0)):+d} 体素/{summary['denominator_voxels']:.4g})"
                        )
                    else:
                        row["text"] = (
                            f"{bid} · {label}变化体积 Δ{int(summary.get('delta_voxels', 0)):+d} 体素"
                            "（缺全样本分母，非密度）"
                        )
                else:
                    row["available"] = False
                    row["text"] = f"{bid} · 未评估：{self._unavailable_text(summary.get('reason', ''))}"
            rows.append(row)
        ordered = sort_rows(rows)
        self.sort_list.blockSignals(True)
        try:
            self.sort_list.clear()
            for row in ordered:
                item = QListWidgetItem(row["text"])
                item.setData(Qt.UserRole, row["block_id"])
                if not row.get("available"):
                    item.setForeground(QColor("#9aa4b0"))
                if row.get("block_id") == self._current_block_id:
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                self.sort_list.addItem(item)
                if row.get("block_id") in self._selected_blocks and len(self._selected_blocks) == 1:
                    self.sort_list.setCurrentItem(item)
        finally:
            self.sort_list.blockSignals(False)
        if mode == SORT_UNCERTAINTY:
            info = (
                f"当前通道 {ch} · 核心区有效体素中 |p−{CLASSIFICATION_THRESHOLD:g}|≤0.1 的占比；"
                "只用已有 [0,1] 阳性评分，缺评分/阈值/量纲不符时未评估，不额外推理。"
            )
        elif mode == SORT_DISAGREEMENT:
            info = (
                f"当前通道 {ch} · 同块同通道同网格新旧自动 Mask 异或体素占比；保留 +新增 / -删除。"
                "无旧版自动 Mask 显示未评估，不记为零。"
            )
        elif mode == SORT_HIGH_IMPACT:
            label = "阳性密度" if metric == IMPACT_POSITIVE else "共标密度"
            if denom is None and denom_state == "missing":
                denom_text = "缺全样本分母：按变化体积排序/显示，不冒充密度。"
            elif denom_state == "empty":
                denom_text = "全样本分母为空：全部未评估。"
            else:
                denom_text = f"沿用配置的全样本分母 {denom:.4g} 体素。"
            info = (
                f"当前通道 {ch} · 指标 {label} · 对比上次已审最终结果（其他通道固定）；{denom_text}"
                "无可比基线显示未评估，不记为零。"
            )
        else:
            info = "同一列表的原块序；可用上方排序切换 Uncertainty / Disagreement / High Impact。候选不自动排除，未评估置后。"
        self.sort_info_label.setText(info)

    def _on_sort_item_clicked(self, item: QListWidgetItem) -> None:
        bid = item.data(Qt.UserRole) if item is not None else None
        if not bid:
            return
        self._selected_blocks = {str(bid)}
        self._refresh_map()

    def _on_sort_item_double_clicked(self, item: QListWidgetItem) -> None:
        bid = item.data(Qt.UserRole) if item is not None else None
        if bid:
            self._on_map_block_clicked(str(bid))

    def _on_map_block_clicked(self, bid: str) -> None:
        if self._has_active_kind({"apply"}):
            self._set_status("正在应用模型，暂不能切块。")
            return
        self._selected_blocks = {bid}
        self._refresh_map()
        self._request_open_block(bid)

    def _on_open_selected_clicked(self) -> None:
        if self._has_active_kind({"apply"}):
            return
        scope = self._selected_scope()
        if scope:
            self._request_open_block(scope[0])
        else:
            self._set_status("请先选择块。")

    # ------------------------------------------------------------- prompts
    def _ask_unsaved(self, action: str) -> str:
        self._modal_open = True
        try:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Warning)
            box.setWindowTitle("LSA 未保存修改")
            box.setText(f"当前块有未保存的修改（{action}）。")
            box.setInformativeText("保存会写入当前块全部通道的自动 Mask、人工修正和审核状态；放弃会丢失未保存修改。")
            save_btn = box.addButton("保存并确认", QMessageBox.AcceptRole)
            discard_btn = box.addButton("放弃修改", QMessageBox.DestructiveRole)
            cancel_btn = box.addButton("取消", QMessageBox.RejectRole)
            box.setDefaultButton(save_btn)
            box.setEscapeButton(cancel_btn)
            box.exec_()
            clicked = box.clickedButton()
            return "save" if clicked is save_btn else ("discard" if clicked is discard_btn else "cancel")
        finally:
            self._modal_open = False

    def _confirm_apply(self, text: str) -> bool:
        self._modal_open = True
        try:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Question)
            box.setWindowTitle("应用模型到所选块")
            box.setText(text)
            yes = box.addButton("确认应用", QMessageBox.AcceptRole)
            no = box.addButton("取消", QMessageBox.RejectRole)
            box.setDefaultButton(no)
            box.exec_()
            return box.clickedButton() is yes
        finally:
            self._modal_open = False

    def _warn(self, title: str, text: str) -> None:
        self._modal_open = True
        try:
            QMessageBox.warning(self, title, text)
        finally:
            self._modal_open = False

    def _info(self, title: str, text: str) -> None:
        self._modal_open = True
        try:
            QMessageBox.information(self, title, text)
        finally:
            self._modal_open = False

    def _request_open_block(self, bid: str, restore: Mapping[str, Any] | None = None) -> None:
        if self._has_active_kind({"apply"}):
            return
        if bid == self._current_block_id and self._bundle is not None and not self._dirty:
            return
        if not self._dirty:
            self._open_block(bid, restore)
            return
        choice = self._ask_unsaved(f"切换到块 {bid}")
        if choice == "cancel":
            return
        if choice == "discard":
            self._dirty = False
            self._draft_status_override = None
            self._refresh_map()
            self._open_block(bid)
        elif choice == "save":
            if self._operation_busy():
                self._set_status("后台任务未完成，暂不能保存；当前修改保留。")
                return
            if self._commit_current(advance=False):
                self._open_block(bid)

    # ------------------------------------------------------- load / prefetch
    def _startup_restore(self) -> None:
        if not self._alive:
            return
        last = dict(self.store.state.get("last_position") or {})
        if isinstance(last.get("map_slab"), (int, np.integer)):
            self._syncing = True
            try:
                self.slab_spin.setValue(int(np.clip(int(last["map_slab"]), 0, max(0, self.grid.grid_shape[0] - 1))))
                self._slab = int(self.slab_spin.value())
            finally:
                self._syncing = False
            self._refresh_map_background()
        if last.get("channel") in self.grid.channels:
            self._active_channel = str(last["channel"])
            self._syncing = True
            try:
                self.channel_combo.setCurrentIndex(self.grid.channels.index(self._active_channel))
            finally:
                self._syncing = False
        self._refresh_map()
        self._refresh_model_controls()
        self._update_controls()
        bid = last.get("block_id")
        if isinstance(bid, str):
            try:
                self.store.spec_for(bid)
            except LsaError:
                bid = None
        if bid:
            self._selected_blocks = {bid}
            self._open_block(bid, restore=last)
        else:
            self._set_status("就绪：在地图上单击一个块载入。新样本先在原始切片涂前景/背景，再按 P 训练并刷新当前块。")

    def _open_block(self, bid: str, restore: Mapping[str, Any] | None = None, *, status_after: str | None = None) -> None:
        if not self._alive:
            return
        try:
            spec = self.store.spec_for(bid)
        except LsaError as exc:
            self._set_status(exc.message)
            return
        self._smart_visited.add(str(bid))
        self._generation += 1
        token = self._generation
        self._auto_train_timer.stop()
        self._oblique_debounce_timer.stop()
        prefetched = None
        if self._prefetch is not None:
            if self._prefetch.get("block_id") == bid:
                prefetched = self._prefetch.get("bundle")
            self._prefetch = None
        self._cancel_ops()
        self._pending_open_status = status_after
        if prefetched is not None:
            self._apply_loaded_bundle(prefetched, restore_position=restore)
            if status_after is not None:
                self._pending_open_status = None
                self._set_status(status_after)
            return
        self._set_status(f"正在载入块 {bid}（原图含邻域，后台）…")
        fn = lambda progress, cancel: engine.load_block_bundle(
            self.grid, self.store_root, self.full_root, bid, spec, cancel_event=cancel, progress=progress
        )
        self._start_worker("load", token, fn, extra={"block_id": bid, "spec": spec, "restore_position": dict(restore) if restore is not None else None})
        self._update_controls()

    def _usable_persisted_channel(self, block_id: str, ch: str, raw_hash: str, persisted: engine.ChannelFiles) -> tuple[bool, str | None]:
        rec = self.store.block_record(block_id)
        if rec is None:
            return False, None
        if rec.get("grid_hash") != self.grid.grid_hash:
            return False, "原图网格/间距已变更，旧块已过期；旧修正未沿用。"
        status = self.store.block_status(block_id)
        ch_rec = (rec.get("channels") or {}).get(ch) or {}
        if status == STATUS_STALE:
            return False, "该块已标记过期；旧修正未沿用。"
        if status not in (STATUS_REVIEWED, STATUS_NEEDS_REVIEW):
            return False, None
        saved_hash = str(ch_rec.get("source_hash") or "")
        has_data = any(a is not None for a in (persisted.annotations, persisted.auto, persisted.correction, persisted.final))
        if saved_hash and saved_hash != raw_hash and has_data:
            self.store.mark_stale(block_id, "raw_changed")
            return False, "原图数据版本已变化，该块已标记过期；旧修正未沿用。"
        return True, None

    def _apply_loaded_bundle(self, bundle: engine.BlockBundle, *, restore_position: Mapping[str, Any] | None = None) -> None:
        self._restore_segmentation()
        self._cancel_ops(kind="oblique")
        self._remove_oblique_layers()
        self._bundle = bundle
        self._spec = dict(bundle.spec)
        self._current_block_id = bundle.block_id
        self._core_bounds = bundle.core_bounds
        self._expanded_bounds = bundle.expanded_bounds
        self._shape = bbox_shape(bundle.core_bounds)
        self._raw = dict(bundle.raw)
        self._raw_core = {ch: bundle.core_raw(ch) for ch in self.grid.channels}
        self._raw_hash = dict(bundle.raw_hash)
        self._feature_caches = {ch: {} for ch in self.grid.channels}
        self._annotations, self._auto, self._prev_auto = {}, {}, {}
        self._correction, self._corr_display, self._final, self._diff, self._score = {}, {}, {}, {}, {}
        self._auto_version, self._auto_updated_at, self._persisted_meta = {}, {}, {}
        self._limits = {}
        self._oblique_last_result = None
        self._oblique_center_override = None
        self._plane_center_um = None
        notes: list[str] = []
        for ch in self.grid.channels:
            raw_core = self._raw_core[ch]
            self._limits[ch] = self._coarse_limits(raw_core)
            shape = tuple(int(v) for v in raw_core.shape)
            persisted = bundle.persisted.get(ch, engine.ChannelFiles())
            usable, note = self._usable_persisted_channel(bundle.block_id, ch, self._raw_hash[ch], persisted)
            if note:
                notes.append(note)
            if usable:
                ann = np.array(persisted.annotations, dtype=np.uint8, copy=True) if persisted.annotations is not None and tuple(persisted.annotations.shape) == shape else np.zeros(shape, dtype=np.uint8)
                auto = np.array(persisted.auto, dtype=np.uint8, copy=True) if persisted.auto is not None and tuple(persisted.auto.shape) == shape else None
                prev = np.array(persisted.prev_auto, dtype=np.uint8, copy=True) if persisted.prev_auto is not None and tuple(persisted.prev_auto.shape) == shape else None
                corr = np.array(persisted.correction, dtype=np.int8, copy=True) if persisted.correction is not None and tuple(persisted.correction.shape) == shape else np.zeros(shape, dtype=np.int8)
                corr[~np.isin(corr, [-1, 0, 1])] = 0
                score = (
                    np.array(persisted.score, dtype=np.float16, copy=True)
                    if persisted.score is not None and tuple(persisted.score.shape) == shape
                    else None
                )
                ch_rec = (self.store.block_record(bundle.block_id) or {}).get("channels", {}).get(ch) or {}
                self._auto_version[ch] = str(ch_rec.get("auto_model_version") or "") or None
                self._auto_updated_at[ch] = ch_rec.get("auto_updated_at")
                meta = dict(ch_rec)
            else:
                ann, auto, prev = np.zeros(shape, dtype=np.uint8), None, None
                score = None
                corr = np.zeros(shape, dtype=np.int8)
                self._auto_version[ch] = None
                self._auto_updated_at[ch] = None
                meta = {}
            self._annotations[ch] = ann
            self._auto[ch] = auto
            self._prev_auto[ch] = prev
            self._correction[ch] = corr
            self._corr_display[ch] = correction_display_from_signed(corr)
            self._final[ch] = apply_corrections(auto, corr) if auto is not None else None
            self._score[ch] = score
            diff = auto_difference(prev, auto) if auto is not None and prev is not None else None
            self._diff[ch] = diff if diff is not None else np.zeros(shape, dtype=np.uint8)
            self._persisted_meta[ch] = meta
        # A failed placeholder with no saved result is just a retryable pending
        # block once it has loaded successfully again.
        pre_rec = self.store.block_record(bundle.block_id)
        if (
            pre_rec is not None
            and pre_rec.get("status") == STATUS_FAILED
            and not pre_rec.get("channels")
        ):
            self.store.clear_failed(bundle.block_id)
        self._committed_status = self.store.block_status(bundle.block_id)
        self._dirty = False
        self._draft_status_override = None
        self._erase = False
        self._brush_mode = "train"
        self._correction_sign = 1
        self._view_mode = "raw"
        restore = dict(restore_position or {})
        if restore.get("channel") in self.grid.channels:
            self._active_channel = str(restore["channel"])
        self._create_block_layers()
        self._syncing = True
        try:
            self._set_combo_data(self.channel_combo, self._active_channel)
            self._set_combo_data(self.view_mode_combo, "raw")
            if restore.get("thickness_um") is not None:
                self.thickness_spin.setValue(float(np.clip(float(restore["thickness_um"]), 0.0, MAX_THICKNESS_UM)))
            for key, spin in (("azimuth_deg", self.azimuth_spin), ("elevation_deg", self.elevation_spin), ("roll_deg", self.roll_spin)):
                if restore.get(key) is not None:
                    spin.setValue(float(restore[key]))
            if restore.get("projection") in ("single", "mip", "mean"):
                self._set_combo_data(self.projection_combo, restore["projection"])
            self._sync_sliders_from_spins()
        finally:
            self._syncing = False
        local_z = restore.get("local_z")
        if not isinstance(local_z, (int, np.integer)):
            local_z = self._shape[0] // 2
        local_z = int(np.clip(int(local_z), 0, self._shape[0] - 1))
        self._enter_raw_for_block(local_z, restore_camera=restore)
        self._refresh_model_controls()
        self._refresh_smart_pool()
        self._refresh_map()
        self._update_counts()
        self._update_oblique_info()
        self._update_controls()
        self._persist_position()
        if self._pending_open_status is not None:
            self._set_status(self._pending_open_status)
            self._pending_open_status = None
        else:
            msg = f"已载入块 {bundle.block_id} · 状态：{STATUS_LABELS.get(self._committed_status, self._committed_status)}"
            if notes:
                msg += "；" + " ".join(dict.fromkeys(notes))
            elif self._committed_status == STATUS_PENDING:
                msg += "；尚无已保存结果。标注后按 P 训练并只刷新当前块。"
            self._set_status(msg)
        self._auto_predict_after_open()
        self._schedule_prefetch()
        mode = restore.get("view_mode")
        if mode in ("oblique", "volume") and self._bundle is not None:
            QTimer.singleShot(0, lambda m=mode, t=self._generation: self._restore_mode_after_open(m, t))

    def _restore_mode_after_open(self, mode: str, token: int) -> None:
        if not self._alive or token != self._generation or self._bundle is None:
            return
        if self._operation_busy():
            QTimer.singleShot(120, lambda m=mode, t=token: self._restore_mode_after_open(m, t))
            return
        self._switch_view_mode(mode, persist=False)

    def _schedule_prefetch(self) -> None:
        if not self._alive or self._bundle is None or self._current_block_id is None:
            return
        nxt = self._smart_pool[0] if self._smart_pool else self.store.next_block_id(self._current_block_id, only_pending=True)
        if nxt is None:
            return
        if self._prefetch is not None and self._prefetch.get("block_id") == nxt:
            return
        # At most one outstanding prefetch; cancel old target and request.
        self._cancel_ops(kind="prefetch")
        self._prefetch = None
        try:
            spec = self.store.spec_for(nxt)
        except LsaError:
            return
        self._prefetch_target = nxt
        fn = lambda progress, cancel: engine.load_block_bundle(
            self.grid, self.store_root, self.full_root, nxt, spec, cancel_event=cancel, progress=None
        )
        self._start_worker("prefetch", None, fn, extra={"block_id": nxt})
        self._update_controls()

    # ------------------------------------------------------------- layers
    def _remove_layer(self, layer: Any) -> None:
        try:
            if layer is not None and layer in self.viewer.layers:
                self.viewer.layers.remove(layer)
        except Exception:
            pass

    def _all_oblique_layers(self) -> list[Any]:
        return [l for layers in (self._oblique_layers or {}).values() for l in layers]

    def _remove_oblique_layers(self) -> None:
        for layer in self._all_oblique_layers():
            self._remove_layer(layer)
        self._oblique_layers = None
        self._oblique_last_result = None
        self._oblique_center_override = None
        self._seg_backup = {}

    def _clear_block_layers(self) -> None:
        for mapping in (self._raw_layers, self._annotation_layers, self._auto_layers, self._diff_layers, self._correction_layers):
            for layer in list(mapping.values()):
                self._remove_layer(layer)
            mapping.clear()

    def _create_block_layers(self) -> None:
        self._restore_segmentation()
        self._remove_oblique_layers()
        self._clear_block_layers()
        assert self._shape is not None
        spacing = self.grid.spacing_zyx_um
        self._syncing = True
        try:
            for idx, ch in enumerate(self.grid.channels):
                self._raw_layers[ch] = self.viewer.add_image(
                    self._raw_core[ch], name=f"LSA 原图 · {ch}",
                    colormap=RAW_COLORMAPS[idx % len(RAW_COLORMAPS)], blending="additive",
                    contrast_limits=self._limits[ch], scale=spacing, cache=True, multiscale=False,
                )
            ann_cmap, auto_cmap = make_annotation_colormap(), make_auto_colormap()
            diff_cmap, corr_cmap = make_diff_colormap(), make_correction_colormap()
            for ch in self.grid.channels:
                auto_data = self._auto[ch] if self._auto[ch] is not None else np.zeros(self._shape, dtype=np.uint8)
                layer = self.viewer.add_labels(
                    auto_data, name=f"LSA 自动 Mask · {ch}", colormap=auto_cmap,
                    scale=spacing, opacity=0.40, blending="translucent", cache=True,
                )
                layer.editable = False
                self._auto_layers[ch] = layer
                layer = self.viewer.add_labels(
                    self._diff[ch], name=f"LSA 预测差异 · {ch}", colormap=diff_cmap,
                    scale=spacing, opacity=0.80, blending="translucent", cache=True,
                )
                layer.editable = False
                self._diff_layers[ch] = layer
                layer = self.viewer.add_labels(
                    self._annotations[ch], name=f"LSA 训练标注 · {ch}", colormap=ann_cmap,
                    scale=spacing, opacity=0.58, blending="translucent", cache=True,
                )
                layer.brush_size = 12
                layer.editable = False
                self._annotation_layers[ch] = layer
                layer = self.viewer.add_labels(
                    self._corr_display[ch], name=f"LSA 人工修正 · {ch}", colormap=corr_cmap,
                    scale=spacing, opacity=0.80, blending="translucent", cache=True,
                )
                layer.brush_size = 12
                layer.editable = False
                self._correction_layers[ch] = layer
            for ch in self.grid.channels:
                try:
                    self._annotation_layers[ch].events.paint.connect(lambda *_a, c=ch: self._on_annotation_painted(c))
                    self._correction_layers[ch].events.paint.connect(lambda *_a, c=ch: self._on_correction_painted(c))
                except Exception:
                    pass
        finally:
            self._syncing = False

    def _enter_raw_for_block(self, local_z: int, *, restore_camera: Mapping[str, Any] | None = None) -> None:
        self._syncing = True
        self._camera_syncing = True
        try:
            self.viewer.dims.ndisplay = 2
            self._view_mode = "raw"
            self._set_combo_data(self.view_mode_combo, "raw")
            self.viewer.reset_view()
            self.viewer.dims.set_current_step(0, int(local_z))
            rc = restore_camera or {}
            center = rc.get("camera_center_um")
            if isinstance(center, (list, tuple)) and len(center) == 3:
                try:
                    self.viewer.camera.center = tuple(float(v) for v in center)
                except Exception:
                    pass
            else:
                self.viewer.camera.center = (
                    local_z * self.grid.spacing_zyx_um[0],
                    (self._shape[1] - 1) / 2.0 * self.grid.spacing_zyx_um[1],
                    (self._shape[2] - 1) / 2.0 * self.grid.spacing_zyx_um[2],
                )
            zoom = rc.get("camera_zoom")
            if isinstance(zoom, (int, float)) and np.isfinite(zoom) and zoom > 0:
                try:
                    self.viewer.camera.zoom = float(zoom)
                except Exception:
                    pass
            self._sync_layer_visibility()
            self._refresh_brush_buttons()
        finally:
            self._camera_syncing = False
            self._syncing = False
        self._update_counts()
        self._update_controls()
        self._schedule_persist()

    def _sync_layer_visibility(self) -> None:
        if not self._raw_layers or self._shape is None:
            return
        previous = self._syncing
        self._syncing = True
        try:
            mode, active = self._view_mode, self._active_channel
            dual = bool(self.dual_channel_check.isChecked())
            for ch in self.grid.channels:
                is_active = ch == active
                rl, al, autol, dl, cl = (
                    self._raw_layers.get(ch), self._annotation_layers.get(ch),
                    self._auto_layers.get(ch), self._diff_layers.get(ch), self._correction_layers.get(ch),
                )
                if mode == "raw":
                    if rl is not None:
                        rl.visible = dual or is_active
                    if al is not None:
                        al.visible, al.editable = is_active, False
                    if autol is not None:
                        autol.visible = is_active and self._auto.get(ch) is not None
                    if dl is not None:
                        dl.visible = bool(is_active and self.diff_check.isChecked() and self._auto.get(ch) is not None and self._prev_auto.get(ch) is not None)
                    if cl is not None:
                        cl.visible, cl.editable = bool(is_active and np.any(self._correction[ch] != 0)), False
                elif mode == "volume":
                    if rl is not None:
                        rl.visible = dual or is_active
                    if autol is not None:
                        autol.visible = is_active and self._auto.get(ch) is not None
                    if dl is not None:
                        dl.visible = False
                    if al is not None:
                        al.visible, al.editable = False, False
                    if cl is not None:
                        cl.visible = bool(is_active and np.any(self._correction[ch] != 0))
                        cl.editable = False
                else:
                    for layer in (rl, al, autol, dl, cl):
                        if layer is not None:
                            layer.visible = False
                    if al is not None:
                        al.editable = False
            if mode == "raw":
                ch = active
                al, cl = self._annotation_layers.get(ch), self._correction_layers.get(ch)
                layer = None
                if self._brush_mode == "train":
                    layer = al
                    if layer is not None:
                        layer.editable = True
                        layer.selected_label = int(self._active_class_id)
                        layer.mode = "erase" if self._erase else "paint"
                else:
                    layer = cl
                    if layer is not None:
                        layer.editable = True
                        layer.selected_label = 1 if self._correction_sign > 0 else 2
                        layer.mode = "erase" if self._erase else "paint"
                if layer is not None:
                    try:
                        self.viewer.layers.selection.active = layer
                    except Exception:
                        pass
            elif mode == "volume":
                rl = self._raw_layers.get(active)
                if rl is not None:
                    try:
                        self.viewer.layers.selection.active = rl
                    except Exception:
                        pass
            if self._seg_hidden:
                for layer in self._segmentation_layers():
                    try:
                        layer.visible = False
                    except Exception:
                        pass
        finally:
            self._syncing = previous
        self._refresh_brush_buttons()

    # ------------------------------------------- auto predictions/bootstrap
    def _has_annotation_sources(self, channel: str) -> bool:
        for rec in self.store.state.get("blocks", {}).values():
            if rec.get("grid_hash") != self.grid.grid_hash:
                continue
            ch_rec = (rec.get("channels") or {}).get(channel) or {}
            if ch_rec and ch_rec.get("annotations_sha256"):
                return True
        rois_dir = self.workspace / "rois"
        if rois_dir.is_dir():
            try:
                return next(rois_dir.glob(f"*/{channel}_annotations.zarr"), None) is not None
            except Exception:
                return False
        return False

    def _auto_predict_after_open(self) -> None:
        if self._bundle is None or self._current_block_id is None:
            return
        ordered = [self._active_channel] + [c for c in self.grid.channels if c != self._active_channel]
        ready_channels = [
            ch for ch in ordered
            if self._auto.get(ch) is None and self.store.active_model_record(ch) is not None
        ]
        budget = None
        if len(ready_channels) > 1:
            # Two channel workers run concurrently on the same host CPU:
            # give each half of the logical CPUs (measured faster than both
            # using the default full thread count).
            budget = max(1, int(os.cpu_count() or 1) // 2)
        for ch in ordered:
            if self._auto.get(ch) is not None:
                continue
            active_rec = self.store.active_model_record(ch)
            if active_rec is not None:
                self._start_predict_job(
                    ch, str(active_rec["version"]), manual=False, numba_threads=budget
                )
            elif self.store.active_model_disabled_reason(ch):
                self._set_status(self.store.active_model_disabled_reason(ch) or "")
        ch = self._active_channel
        if self._auto.get(ch) is None and self.store.active_model_record(ch) is None and self._has_annotation_sources(ch):
            self._start_train_predict_job(ch, manual=False)

    def _maybe_bootstrap_channel(self) -> None:
        ch = self._active_channel
        if self._bundle is None or self._auto.get(ch) is not None or self._operation_busy():
            return
        rec = self.store.active_model_record(ch)
        if rec is not None:
            self._start_predict_job(ch, str(rec["version"]), manual=False)
        elif self.store.active_model_disabled_reason(ch):
            self._set_status(self.store.active_model_disabled_reason(ch) or "")
        elif self._has_annotation_sources(ch):
            self._start_train_predict_job(ch, manual=False)

    def _start_predict_job(
        self, channel: str, version: str, *, manual: bool = False,
        numba_threads: int | None = None,
    ) -> None:
        if self._bundle is None or self._current_block_id is None:
            return
        self._cancel_ops(kind="predict", channel=channel)
        self._cancel_ops(kind="train", channel=channel)
        token, bid = self._generation, self._current_block_id
        raw_expanded = self._raw[channel]
        expanded, core = self._bundle.expanded_bounds, self._core_bounds
        fn = lambda progress, cancel: engine.predict_current_block_job(
            self.grid, self.full_root, self.store_root, channel, version, bid, core,
            raw_expanded=raw_expanded, expanded_bounds=expanded, progress=progress, cancel_event=cancel,
            feature_cache=self._feature_caches.get(channel),
            encoder_runtime=self.encoder_runtime if self.encoder_enabled else None,
            numba_threads=numba_threads,
        )
        self._start_worker("predict", token, fn, channel=channel, extra={"block_id": bid, "model_version": version, "manual": manual})
        self._set_status(f"正在{'用模型 ' + version + ' ' if manual else '自动'}预测当前块 {bid} · {channel}…")
        self._update_controls()

    def _on_predict_done(self, meta: Mapping[str, Any], result: Mapping[str, Any]) -> None:
        ch, version = meta.get("channel"), meta.get("model_version")
        if ch not in self.grid.channels or self._bundle is None or result.get("block_id") != self._current_block_id or result.get("channel") != ch:
            return
        if not meta.get("manual") and version and self.store.model_record(ch, str(version)) is None:
            return
        new_auto = np.asarray(result["auto"], dtype=np.uint8)
        if self._shape is None or tuple(new_auto.shape) != tuple(self._shape):
            return
        old_auto = self._auto.get(ch)
        score = result.get("score")
        if score is not None and self._shape is not None and tuple(np.asarray(score).shape) == tuple(self._shape):
            self._score[ch] = np.asarray(score, dtype=np.float16)
        elif score is None:
            self._score[ch] = None
        self._auto[ch] = new_auto.copy()
        self._prev_auto[ch] = old_auto.copy() if old_auto is not None else None
        self._auto_version[ch] = str(version)
        self._auto_updated_at[ch] = str(result.get("auto_updated_at") or "")
        self._recompute_final(ch)
        self._update_auto_layer(ch)
        self._sync_layer_visibility()
        self._update_counts()
        self._set_status(self._prediction_message(ch, str(version), new_auto, old_auto))
        self._persist_position()

    def _prediction_message(self, ch: str, version: str, new_auto: np.ndarray, old_auto: np.ndarray | None) -> str:
        frac = float(np.count_nonzero(new_auto)) / max(1, int(new_auto.size)) * 100.0
        if old_auto is None:
            note = "首次自动预测：无差异层。"
        else:
            added = int(np.count_nonzero((new_auto > 0) & (old_auto == 0)))
            removed = int(np.count_nonzero((new_auto == 0) & (old_auto > 0)))
            note = f"相对上次自动 Mask：新增 {added} 蓝 / 删除 {removed} 红。"
        return f"预测完成 {ch} · 模型 {version}：当前块自动前景 {frac:.2f}%；{note}"

    # ------------------------------------------------------- train/refresh
    def _train_predict_clicked(self) -> None:
        if not self._require_loaded():
            return
        if self._operation_busy():
            self._set_status("当前有后台任务未完成；已有修改保留，请稍候再按 P。")
            return
        self._start_train_predict_job(self._active_channel, manual=True)

    def _on_encoder_toggled(self, checked: bool) -> None:
        if self._syncing:
            return
        if checked:
            status = encoder_gate.check_encoder(True, ckpt_path=self.encoder_ckpt)
            if not status.available or status.spec is None:
                self.encoder_status_label.setText(status.message)
                self._syncing = True
                try:
                    self.encoder_check.setChecked(False)
                finally:
                    self._syncing = False
                self._set_status(status.message)
                return
            try:
                from .encoder_lsm_fm import EncoderRuntime

                runtime = EncoderRuntime(status.spec, max_dense_entries=2)
            except Exception as exc:
                message = f"无法启用 Frozen Encoder：运行时初始化失败（{exc}）；原五特征路径与已有标注/模型保留。"
                self.encoder_status_label.setText(message)
                self._syncing = True
                try:
                    self.encoder_check.setChecked(False)
                finally:
                    self._syncing = False
                self._set_status(message)
                return
            self.encoder_runtime = runtime
            self.encoder_spec = status.spec
            self.encoder_enabled = True
            self.encoder_ckpt = Path(status.spec.artifact_path)
            self.grid = encoder_gate.grid_with_encoder_definition(self._base_grid, status.spec)
            self.store.grid = self.grid
            self.store.state["grid"] = self.grid.as_dict(include_runtime=True)
            self.store.state["encoder_config"] = {
                "ckpt_path": str(self.encoder_ckpt),
                "spec": runtime.describe()["spec"],
            }
            self.store.save_state()
            self.encoder_status_label.setText(
                status.message
                + f" 当前特征定义 {self.grid.encoder_signature[:16]}…；旧模型不匹配已禁用，按 P 重训当前块。"
            )
            self._refresh_model_controls()
            self._refresh_sort_list()
            self._update_controls()
            self._set_status(
                "已启用 Frozen Encoder（冻结推理，默认不微调/不下载）：新特征定义已生效；"
                "旧分类器不匹配已禁用，标注与已审结果保留。请按 P 训练当前块新模型版本；关闭 Encoder 可回到旧模型。"
            )
            return
        # Explicitly off: release model/cache and restore the exact P0 five
        # feature definition; nothing is loaded while off.
        if self.encoder_runtime is not None:
            try:
                self.encoder_runtime.close()
            except Exception:
                print("LSA encoder close warning:\n" + traceback.format_exc(), flush=True)
        self.encoder_runtime = None
        self.encoder_spec = None
        self.encoder_enabled = False
        self.grid = self._base_grid
        self.store.grid = self.grid
        self.store.state["grid"] = self.grid.as_dict(include_runtime=True)
        self.store.save_state()
        message = encoder_gate.default_status().message
        self.encoder_status_label.setText(message)
        self._refresh_model_controls()
        self._refresh_sort_list()
        self._update_controls()
        self._set_status(
            "已关闭 Frozen Encoder：已释放权重/特征缓存，恢复原五特征 + 随机森林路径；"
            "encoder 训练的模型因特征定义不匹配被禁用，原特征模型可继续使用。"
        )

    def _on_auto_refresh_toggled(self, checked: bool) -> None:
        if self._syncing:
            return
        if checked:
            self._set_status("已开启：训练标注停止约 1.2 秒后，只训练并刷新当前块；人工修正不触发重训。")
        else:
            self._auto_train_timer.stop()
            self._set_status("已关闭加笔自动刷新；仍可按 P 手动训练并刷新当前块。")

    def _on_auto_train_timer(self) -> None:
        if not self._alive or not self.auto_refresh_check.isChecked() or self._bundle is None or self._view_mode != "raw":
            return
        if self._operation_busy():
            self._auto_train_timer.start(350)
            return
        self._start_train_predict_job(self._active_channel, manual=True)

    def _start_train_predict_job(self, channel: str, *, manual: bool) -> None:
        if self._bundle is None or self._current_block_id is None or self._shape is None:
            return
        core, bid = self._core_bounds, self._current_block_id
        draft = np.array(self._annotations[channel], dtype=np.uint8, copy=True)
        snapshot = engine.make_training_snapshot(self.store)
        token = self._generation
        self._cancel_ops(kind="predict", channel=channel)
        self._cancel_ops(kind="train", channel=channel)
        fn = lambda progress, cancel: engine.train_and_predict_current_block(
            self.grid, self.workspace, self.store_root, self.full_root, channel,
            draft_block_id=bid, draft_bounds=core, draft_annotations=draft,
            blocks_state=snapshot["blocks"], progress=progress, cancel_event=cancel,
            feature_cache=self._feature_caches.get(channel),
            encoder_runtime=self.encoder_runtime if self.encoder_enabled else None,
        )
        self._start_worker("train", token, fn, channel=channel, extra={"block_id": bid, "manual": bool(manual)})
        self._set_status(f"正在用该样本全部已有标注训练 {channel} 的新模型版本，并只刷新当前块 {bid}…")
        self._update_controls()

    def _on_train_done(self, meta: Mapping[str, Any], result: Mapping[str, Any]) -> None:
        ch = meta.get("channel")
        if ch not in self.grid.channels or self._bundle is None or result.get("channel") != ch or result.get("block_id") != self._current_block_id:
            return
        try:
            rec = self.store.register_model(ch, result["model"], result["info"])
        except Exception as exc:
            code = getattr(exc, "code", "model_save_failed")
            message = getattr(exc, "message", str(exc))
            if self._current_block_id and self._committed_status != STATUS_REVIEWED:
                self.store.mark_failed(self._current_block_id, f"[{code}] {message}", channel=ch)
                self._refresh_map()
            self._set_status(f"模型保存失败 {ch}：{message}。已有自动 Mask/修正保留，可重试。")
            print("LSA register_model failed:\n" + traceback.format_exc(), flush=True)
            return
        new_auto = np.asarray(result["auto"], dtype=np.uint8)
        if self._shape is None or tuple(new_auto.shape) != tuple(self._shape):
            return
        old_auto = self._auto.get(ch)
        score = result.get("score")
        if score is not None and self._shape is not None and tuple(np.asarray(score).shape) == tuple(self._shape):
            self._score[ch] = np.asarray(score, dtype=np.float16)
        elif score is None:
            self._score[ch] = None
        self._auto[ch] = new_auto.copy()
        self._prev_auto[ch] = old_auto.copy() if old_auto is not None else None
        self._auto_version[ch] = str(rec["version"])
        self._auto_updated_at[ch] = str(result.get("auto_updated_at") or "")
        self._recompute_final(ch)
        self._update_auto_layer(ch)
        if meta.get("manual"):
            self._mark_dirty()
        self._refresh_model_controls()
        self._sync_layer_visibility()
        self._update_counts()
        info = result.get("info") or {}
        msg = (
            f"已训练 {ch} 新模型版本 {rec['version']}（{int(info.get('n_training_samples') or 0)} 样本，"
            f"{int(info.get('n_training_slices') or 0)} 张标注切片），只刷新当前块 {self._current_block_id}。"
        )
        if old_auto is not None:
            added = int(np.count_nonzero((new_auto > 0) & (old_auto == 0)))
            removed = int(np.count_nonzero((new_auto == 0) & (old_auto > 0)))
            msg += f" 相对上次自动 Mask：新增 {added} 蓝 / 删除 {removed} 红。"
        else:
            msg += " 首次自动预测：无差异层。"
        if meta.get("manual"):
            msg += " 未保存，请「保存并下一块」。"
        self._set_status(msg)
        self._persist_position()

    # ------------------------------------------------------ editing/correction
    def _current_local_z(self) -> int:
        try:
            return int(np.clip(int(self.viewer.dims.current_step[0]), 0, (self._shape or (1,))[0] - 1))
        except Exception:
            return 0

    def _editing_allowed(self) -> bool:
        return self._bundle is not None and self._view_mode == "raw" and not self._operation_busy() and not self._has_active_kind({"apply"})

    def _select_training_class(self, cid: int) -> None:
        if not self._editing_allowed():
            self._set_status("当前不可编辑：斜切/3D 只读，或后台任务未完成；请切回原始切片并稍候。")
            self._refresh_brush_buttons()
            return
        self._active_class_id, self._brush_mode, self._erase = int(cid), "train", False
        self._sync_layer_visibility()
        name = dict((c, n) for c, n, _ in CLASS_COLORS).get(int(cid), cid)
        self._set_status(f"训练标注笔刷：类别 {cid}「{name}」。")
        self._refresh_brush_buttons()

    def _select_correction_sign(self, sign: int) -> None:
        if not self._editing_allowed():
            self._set_status("当前不可编辑：斜切/3D 只读，或后台任务未完成；请切回原始切片并稍候。")
            self._refresh_brush_buttons()
            return
        self._brush_mode, self._correction_sign, self._erase = "correction", (1 if sign > 0 else -1), False
        self._sync_layer_visibility()
        self._set_status("人工修正笔刷：" + ("强制阳性 +1" if self._correction_sign > 0 else "强制阴性 -1") + "；只改最终 Mask，不触发训练。")

    def _set_brush_mode(self, mode: str) -> None:
        if self._brush_mode == mode:
            self._refresh_brush_buttons()
            return
        if not self._editing_allowed():
            self._set_status("当前不可编辑；训练/修正笔刷在切回原始切片、后台任务完成后启用。")
            self._refresh_brush_buttons()
            return
        self._brush_mode = "correction" if mode == "correction" else "train"
        self._erase = False
        self._sync_layer_visibility()
        self._set_status(f"当前模式：{'人工修正笔刷' if self._brush_mode == 'correction' else '训练标注笔刷'}（与另一种笔刷互斥）。")

    def _toggle_eraser(self) -> None:
        if not self._editing_allowed():
            self._set_status("当前不可编辑；橡皮擦在原始切片、后台任务完成后启用。")
            self._refresh_brush_buttons()
            return
        self._erase = not self._erase
        self._sync_layer_visibility()
        self._set_status("橡皮擦已开启：训练模式清除训练标注；修正模式恢复 0（沿用自动结果）。" if self._erase else "已回到当前笔刷；最后一笔生效。")

    def _refresh_brush_buttons(self) -> None:
        if not hasattr(self, "train_brush_button") or not hasattr(self, "undo_button"):
            return
        editable = self._editing_allowed()
        self.train_brush_button.setChecked(self._brush_mode == "train")
        self.correction_brush_button.setChecked(self._brush_mode == "correction")
        self.eraser_button.setChecked(self._erase)
        for btn in (self.train_brush_button, self.correction_brush_button, self.eraser_button):
            btn.setEnabled(editable)
        for cid, btn in self.class_buttons.items():
            btn.setEnabled(editable and self._brush_mode == "train")
            btn.setChecked(editable and self._brush_mode == "train" and not self._erase and cid == self._active_class_id)
        for btn in (self.force_pos_button, self.force_neg_button):
            btn.setEnabled(editable and self._brush_mode == "correction")
        self.force_pos_button.setChecked(editable and self._brush_mode == "correction" and not self._erase and self._correction_sign > 0)
        self.force_neg_button.setChecked(editable and self._brush_mode == "correction" and not self._erase and self._correction_sign < 0)
        if hasattr(self, "edit_ready_label"):
            if self._bundle is None:
                msg = "先在地图上单击一个块载入，再标注。"
            elif self._view_mode != "raw":
                msg = "当前不可标注：斜切/3D 视图只读。请切回原始切片。"
            elif self._has_active_kind({"apply"}):
                msg = "正在应用模型，完成后自动启用训练笔刷。"
            elif self._operation_busy():
                msg = "后台载入/预测/训练中，完成后自动启用训练笔刷。"
            else:
                msg = "标注已可用：点「1 前景」或「2 背景」选择笔刷。"
            self.edit_ready_label.setText(msg)
            self.return_raw_button.setVisible(bool(self._bundle is not None and self._view_mode != "raw"))
            self.return_raw_button.setEnabled(bool(self._bundle is not None and not self._operation_busy() and not self._has_active_kind({"apply"})))
        if self._brush_mode == "train":
            target = f"类别 {self._active_class_id} " + dict((c, n) for c, n, _ in CLASS_COLORS).get(self._active_class_id, "")
        else:
            target = "强制阳性 +1" if self._correction_sign > 0 else "强制阴性 -1"
        if self._erase:
            target += " · 橡皮擦"
        if self._view_mode != "raw":
            target += "（只读视图，切回原始切片再编辑）"
        self.brush_mode_label.setText(f"<b>当前模式：{'训练标注笔刷' if self._brush_mode == 'train' else '人工修正笔刷'} · {target}</b>")
        self.undo_button.setEnabled(editable)
        self.redo_button.setEnabled(editable)
        self._update_history_buttons()

    def _return_raw_for_editing(self) -> None:
        if self._bundle is None:
            self._refresh_brush_buttons()
            return
        if self._view_mode != "raw":
            self._set_combo_data(self.view_mode_combo, "raw")
            self._switch_view_mode("raw")
        self._refresh_brush_buttons()

    def _undo_redo(self, action: str) -> None:
        if not self._editing_allowed():
            return
        layer = (self._annotation_layers if self._brush_mode == "train" else self._correction_layers).get(self._active_channel)
        if layer is None:
            return
        try:
            getattr(layer, action)()
        except Exception as exc:
            self._set_status(f"{'撤销' if action == 'undo' else '重做'}失败：{exc}")
            return
        if self._brush_mode == "train":
            self._after_annotation_changed(self._active_channel)
            self._set_status(f"已{'撤销' if action == 'undo' else '重做'}训练标注的上一笔。")
        else:
            self._after_correction_changed(self._active_channel, status_text=f"已{'撤销' if action == 'undo' else '重做'}人工修正的上一笔（未重训）。")

    def _update_history_buttons(self) -> None:
        if not hasattr(self, "undo_button") or self._shape is None:
            return
        layer = (self._annotation_layers if self._brush_mode == "train" else self._correction_layers).get(self._active_channel)
        if layer is None:
            return
        try:
            editable = self._editing_allowed()
            can_u = len(getattr(layer, "_undo_history", ())) > 0
            can_r = len(getattr(layer, "_redo_history", ())) > 0
            self.undo_button.setEnabled(bool(editable and can_u))
            self.redo_button.setEnabled(bool(editable and can_r))
        except Exception:
            pass

    def _on_annotation_painted(self, ch: str) -> None:
        if self._syncing or self._shape is None or self._view_mode != "raw" or ch != self._active_channel or self._brush_mode != "train":
            return
        self._after_annotation_changed(ch)

    def _after_annotation_changed(self, ch: str) -> None:
        layer = self._annotation_layers.get(ch)
        if layer is None:
            return
        try:
            data = np.asarray(layer.data, dtype=np.uint8)
            if tuple(data.shape) == tuple(self._shape):
                self._annotations[ch] = data
        except Exception:
            pass
        self._mark_dirty()
        self._counts_timer.start()
        self._update_history_buttons()
        if self.auto_refresh_check.isChecked():
            self._auto_train_timer.start()
        else:
            self._set_status(f"训练标注已更新（{ch}，未保存，不自动重训）。按 P 训练并只刷新当前块；离开未确认块会提示保存/放弃/取消。")

    def _on_correction_painted(self, ch: str) -> None:
        if self._syncing or self._shape is None or self._view_mode != "raw" or ch != self._active_channel or self._brush_mode != "correction":
            return
        self._after_correction_changed(ch)

    def _after_correction_changed(self, ch: str, *, status_text: str | None = None) -> None:
        layer = self._correction_layers.get(ch)
        if layer is None:
            return
        display = np.asarray(layer.data, dtype=np.uint8)
        if tuple(display.shape) != tuple(self._shape):
            return
        self._corr_display[ch] = display
        self._correction[ch] = correction_signed_from_display(display)
        self._recompute_final(ch)
        self._update_counts()
        self._update_history_buttons()
        self._mark_dirty()
        self._set_status(status_text or "人工修正已更新（只改最终 Mask，不触发重训；最后一笔生效）。统计/导出只用最终 Mask。")

    def _recompute_final(self, ch: str) -> None:
        auto, corr = self._auto.get(ch), self._correction[ch]
        if auto is None:
            self._final[ch] = None
            self._diff[ch] = np.zeros_like(corr, dtype=np.uint8)
        else:
            self._final[ch] = apply_corrections(auto, corr)
            prev = self._prev_auto.get(ch)
            diff = auto_difference(prev, auto) if prev is not None else None
            self._diff[ch] = diff if diff is not None else np.zeros(auto.shape, dtype=np.uint8)
        dl = self._diff_layers.get(ch)
        if dl is not None:
            try:
                dl.data = self._diff[ch]
                dl.refresh()
            except Exception:
                pass
        al = self._auto_layers.get(ch)
        if al is not None and auto is not None:
            try:
                al.data = auto
                al.refresh()
            except Exception:
                pass
        self._refresh_sort_list()

    def _update_auto_layer(self, ch: str) -> None:
        layer = self._auto_layers.get(ch)
        auto = self._auto.get(ch)
        if layer is not None and auto is not None:
            try:
                layer.data = auto
                layer.refresh()
            except Exception:
                pass

    def _update_counts(self) -> None:
        if self._shape is None or not self._auto:
            self.counts_label.setText("")
            self.final_info_label.setText("")
            return
        ch = self._active_channel
        try:
            z = self._current_local_z()
            labels = np.asarray(self._annotations[ch][z])
            vals, cnts = np.unique(labels, return_counts=True)
            counts = {int(v): int(c) for v, c in zip(vals, cnts)}
            self.counts_label.setText(
                f"当前切片训练标注（{ch} · z={z}）：" + " · ".join(f"{name} {counts.get(cid, 0)} px" for cid, name, _ in CLASS_COLORS)
            )
            auto, final = self._auto.get(ch), self._final.get(ch)
            if auto is None or final is None:
                rec = self.store.active_model_record(ch)
                msg = f"当前块 {ch}：尚无自动 Mask。"
                if rec is None:
                    msg += "按 P 训练并刷新。"
                else:
                    msg += f"当前模型 {rec['version']} 可刷新。"
                self.final_info_label.setText(msg)
                return
            forced_p = int(np.count_nonzero(self._correction[ch] == 1))
            forced_n = int(np.count_nonzero(self._correction[ch] == -1))
            total_p = int(np.count_nonzero(final))
            extra = ""
            if self._prev_auto.get(ch) is not None:
                extra = f"本次差异 蓝新增 {int(np.count_nonzero(self._diff[ch] == 1))} / 红删除 {int(np.count_nonzero(self._diff[ch] == 2))} 体素。"
            self.final_info_label.setText(
                f"当前块 {ch} · 自动模型 {self._auto_version.get(ch) or '?'}：最终阳性 {total_p} 体素；"
                f"人工修正 强阳 {forced_p} / 强阴 {forced_n} 体素。" + extra
            )
        except Exception:
            self.counts_label.setText("当前切片训练标注：读取失败")
            self.final_info_label.setText("")

    # ----------------------------------------------------------- channel/model
    def _on_channel_changed(self, *_args) -> None:
        if self._syncing or not self._alive:
            return
        ch = self.channel_combo.currentData()
        if ch not in self.grid.channels or ch == self._active_channel:
            return
        if self._has_active_kind({"apply"}):
            self._syncing = True
            try:
                self._set_combo_data(self.channel_combo, self._active_channel)
            finally:
                self._syncing = False
            return
        self._active_channel = str(ch)
        self._sync_layer_visibility()
        self._refresh_model_controls()
        self._update_counts()
        self._update_history_buttons()
        self._set_status(f"当前通道切换为 {self._active_channel}；各通道的标注、Mask、修正与模型版本独立。")
        self._persist_position()
        if self._view_mode == "oblique":
            self._schedule_oblique("low")
            self._oblique_debounce_timer.start()
        self._maybe_bootstrap_channel()
        self._update_controls()

    def _refresh_model_controls(self) -> None:
        if not hasattr(self, "model_combo"):
            return
        ch = self._active_channel
        self._syncing = True
        try:
            self.model_combo.clear()
            reg = self.store._channel_model_registry(ch)
            active = reg.get("active")
            versions = list(reg.get("versions", []))
            for rec in versions:
                ver = str(rec.get("version"))
                text = f"{ver}{'（当前）' if ver == active else ''} · {int(rec.get('n_training_samples') or 0)} 样本 · {str(rec.get('trained_at') or '')[5:16]}"
                if rec.get("feature_signature") != self.grid.feature_signature:
                    text += " · 特征不匹配"
                self.model_combo.addItem(text, ver)
            idx = self.model_combo.findData(active)
            if idx >= 0:
                self.model_combo.setCurrentIndex(idx)
            elif versions:
                self.model_combo.setCurrentIndex(0)
            active_rec = self.store.active_model_record(ch)
            reason = self.store.active_model_disabled_reason(ch)
            if active_rec is not None:
                self.model_status_label.setText(
                    f"当前模型 {ch}：{active_rec['version']}（{int(active_rec.get('n_training_samples') or 0)} 样本，创建 {active_rec.get('created_at')}）。已审块仍锁定各自确认的版本。"
                )
            elif reason:
                self.model_status_label.setText(reason)
            elif versions:
                self.model_status_label.setText(f"{ch} 没有兼容当前特征配置的当前模型；可选择兼容版本启用或重训。")
            else:
                self.model_status_label.setText(f"当前模型 {ch}：尚无。先在当前块涂前景/背景训练标注，再按 P 训练并刷新当前块。")
        finally:
            self._syncing = False
        self._update_model_enable_button()

    def _refresh_flow_status(self) -> None:
        if not hasattr(self, "flow_status_label"):
            return
        rec = self.store.active_model_record(self._active_channel)
        model_text = str(rec.get("version")) if rec is not None else "无可用模型"
        enc_text = "开" if self.encoder_enabled else "关"
        block_text = self._current_block_id or "未载入"
        self.flow_status_label.setText(
            f"下一块：顺序相邻（固定） · 当前块 {block_text} · 通道 {self._active_channel} · "
            f"模型 {model_text} · Encoder {enc_text}"
        )

    def _update_model_enable_button(self) -> None:
        if not hasattr(self, "enable_model_button"):
            return
        ver = self.model_combo.currentData()
        rec = self.store.model_record(self._active_channel, str(ver)) if ver else None
        active = self.store._channel_model_registry(self._active_channel).get("active")
        self.enable_model_button.setEnabled(bool(
            rec is not None and ver != active and rec.get("feature_signature") == self.grid.feature_signature and not self._operation_busy()
        ))

    def _enable_selected_model(self, *_args) -> None:
        if self._operation_busy():
            return
        ver = self.model_combo.currentData()
        if not ver:
            return
        ch = self._active_channel
        try:
            rec = self.store.set_active_model(ch, str(ver))
        except LsaError as exc:
            self._set_status(exc.message)
            return
        self._cancel_ops(kind="predict", channel=ch)
        self._refresh_model_controls()
        self._set_status(f"已把 {ch} 当前模型设为 {rec['version']}；不改写已审块，按 P 或「应用模型」才重算。")
        self._update_controls()

    # ----------------------------------------------------------- save/commit
    def _validate_for_save(self) -> list[str]:
        problems: list[str] = []
        if self._bundle is None or self._current_block_id is None or self._shape is None:
            return ["没有已载入的当前块。"]
        for ch in self.grid.channels:
            auto = self._auto.get(ch)
            if auto is None:
                problems.append(f"{ch} 尚无自动 Mask（需先训练/预测）")
                continue
            if tuple(auto.shape) != tuple(self._shape):
                problems.append(f"{ch} 自动 Mask 形状不一致")
            ver = self._auto_version.get(ch)
            if not ver:
                problems.append(f"{ch} 自动 Mask 缺少模型版本")
            else:
                model_rec = self.store.model_record(ch, ver)
                if model_rec is None:
                    problems.append(f"{ch} 模型版本 {ver} 不存在")
                elif model_rec.get("feature_signature") != self.grid.feature_signature:
                    problems.append(
                        f"{ch} 模型版本 {ver} 与当前特征定义不匹配，请先按 P 训练当前块新模型"
                    )
            final = self._final.get(ch)
            if final is None or tuple(final.shape) != tuple(self._shape):
                problems.append(f"{ch} 最终 Mask 尚未生成")
        return problems

    def _payloads_for_commit(self) -> dict[str, dict[str, Any]]:
        payloads: dict[str, dict[str, Any]] = {}
        for ch in self.grid.channels:
            auto = self._auto.get(ch)
            if auto is None:
                raise LsaError("incomplete_block", f"{ch} 尚无自动 Mask，不能保存。")
            corr = np.asarray(self._correction[ch], dtype=np.int8)
            final = apply_corrections(auto, corr)
            self._final[ch] = final
            ver = str(self._auto_version.get(ch) or "")
            model_rec = self.store.model_record(ch, ver) if ver else None
            if not ver or model_rec is None:
                raise LsaError("missing_model_version", f"{ch} 自动 Mask 缺少有效模型版本，不能保存。")
            if model_rec.get("feature_signature") != self.grid.feature_signature:
                raise LsaError(
                    "model_feature_mismatch",
                    f"{ch} 模型版本 {ver} 与当前特征定义不匹配，需先按 P 重训当前块。",
                )
            payloads[ch] = {
                "annotations": np.asarray(self._annotations[ch], dtype=np.uint8),
                "auto": np.asarray(auto, dtype=np.uint8),
                "prev_auto": np.asarray(self._prev_auto[ch], dtype=np.uint8) if self._prev_auto.get(ch) is not None else None,
                "correction": corr,
                "final": final,
                "score": (
                    np.asarray(self._score[ch], dtype=np.float16)
                    if self._score.get(ch) is not None
                    else None
                ),
                "auto_model_version": ver,
                "review_model_version": ver,
                "source_hash": self._raw_hash[ch],
                "meta": {"feature_signature": self.grid.feature_signature, "feature_version": FEATURE_VERSION, "grid_hash": self.grid.grid_hash},
                "auto_updated_at": self._auto_updated_at.get(ch),
            }
        return payloads

    def _commit_current(self, *, advance: bool = False) -> bool:
        if self._operation_busy() or self._has_active_kind({"apply"}):
            self._set_status("保存被阻塞：后台任务未完成；当前修改保留，请稍后重试。")
            return False
        if self._bundle is None or self._spec is None or self._current_block_id is None:
            self._set_status("保存失败：没有当前块。")
            return False
        problems = self._validate_for_save()
        if problems:
            self._set_status("保存被阻塞：" + "；".join(problems) + "。当前修改保留，可补充后重试。")
            return False
        try:
            payloads = self._payloads_for_commit()
        except LsaError as exc:
            self._set_status(f"保存被阻塞：{exc.message}。当前修改保留，可重试。")
            return False
        bid = self._current_block_id
        try:
            self.store.commit_review(self._spec, payloads, status=STATUS_REVIEWED)
        except Exception as exc:
            self._set_status(f"保存块 {bid} 失败：{exc}。写入未确认，当前修改保留，可直接重试。")
            print("LSA save failed:\n" + traceback.format_exc(), flush=True)
            self._update_controls()
            return False
        self._dirty = False
        self._draft_status_override = None
        self._committed_status = STATUS_REVIEWED
        for ch in self.grid.channels:
            rec = (self.store.block_record(bid) or {}).get("channels", {}).get(ch) or {}
            self._persisted_meta[ch] = dict(rec)
            self._auto_updated_at[ch] = rec.get("auto_updated_at")
        self._selected_blocks = {bid}
        self._refresh_model_controls()
        self._refresh_smart_pool()
        self._refresh_map()
        self._update_controls()
        self._persist_position()
        if not advance:
            self._set_status(f"已保存并确认块 {bid}（全部通道已审）。")
            return True
        nxt = self.store.next_block_id(bid, only_pending=True)
        if nxt is None:
            self._set_status(f"已保存并确认块 {bid}；队列没有待审块。可正式导出。")
            return True
        self._selected_blocks = {nxt}
        self._open_block(nxt)
        return True

    def save_and_next(self, *_args) -> bool:
        if not self._require_loaded():
            return False
        return self._commit_current(advance=True)

    # --------------------------------------------------------- apply model
    def _on_apply_clicked(self, *_args) -> None:
        if not self._require_loaded():
            return
        if self._has_active_kind({"apply"}) or self._operation_busy():
            self._set_status("后台任务未完成，稍后再应用模型。")
            return
        if self._dirty:
            self._set_status("当前块有未保存修改；请先保存并确认或放弃修改，再应用模型到所选块。")
            return
        ch = self._active_channel
        active = self.store.active_model_record(ch)
        if active is None:
            self._set_status(f"{ch} 没有当前模型可应用；请先训练模型。")
            return
        target_version = str(active["version"])
        scope = self._selected_scope()
        if not scope:
            self._set_status("没有所选块可应用模型。")
            return
        eligible, skipped = [], []
        for bid in scope:
            rec = self.store.block_record(bid)
            status = self.store.block_status(bid)
            if rec is None or rec.get("grid_hash") != self.grid.grid_hash or status not in (STATUS_REVIEWED, STATUS_NEEDS_REVIEW):
                skipped.append(f"{bid}（{STATUS_LABELS.get(status, status)}）")
                continue
            ch_rec = (rec.get("channels") or {}).get(ch) or {}
            if not ch_rec:
                skipped.append(f"{bid}（{ch} 无已保存结果）")
                continue
            if (
                str(ch_rec.get("auto_model_version")) == target_version
                and str(ch_rec.get("review_model_version")) == target_version
                and status == STATUS_REVIEWED
                and ch_rec.get("apply_final_changed") is not True
                and ch_rec.get("reviewed_final_sha256") == ch_rec.get("final_sha256")
            ):
                skipped.append(f"{bid}（已是 {target_version} 且已审）")
                continue
            eligible.append({"block_id": bid, "core_bounds": self.store.block_bounds(bid)})
        if not eligible:
            msg = "所选块没有需要应用当前模型的对象。"
            if skipped:
                msg += " 跳过：" + "、".join(skipped[:8])
            self._set_status(msg)
            return
        shown = "、".join(p["block_id"] for p in eligible[:8]) + ("…" if len(eligible) > 8 else "")
        text = (
            f"将把 {ch} 当前模型 {target_version} 应用到所选范围 {len(eligible)} 个已保存块：\n{shown}\n\n"
            "保留旧结果快照（previous/），重预测自动 Mask 并重套现有全部人工修正。\n"
            "最终 Mask 改变 → 待复核；最终 Mask 不变 → 保持/恢复已审并锁定新模型版本。"
        )
        if skipped:
            text += "\n\n跳过不适用块：" + "、".join(skipped[:8]) + ("…" if len(skipped) > 8 else "")
        if not self._confirm_apply(text):
            return
        self._cancel_ops(kind="prefetch")
        self._prefetch = None
        token = self._generation
        fn = lambda progress, cancel: apply_model_plan_job(
            self.grid, self.full_root, self.store_root, ch, target_version, eligible, progress, cancel,
            self.encoder_runtime if self.encoder_enabled else None,
        )
        self._start_worker("apply", token, fn, channel=ch, extra={"plan": eligible, "target_version": target_version})
        self._set_status(f"正在计算模型 {ch}={target_version} 到 {len(eligible)} 个所选块（保留旧结果）…")
        self._update_controls()

    def _on_apply_done(self, meta: Mapping[str, Any], proposals: Sequence[Mapping[str, Any]]) -> None:
        ch, target_version = meta.get("channel"), str(meta.get("target_version"))
        if ch not in self.grid.channels:
            return
        changed, unchanged, errors = [], [], []
        for prop in proposals:
            bid = str(prop["block_id"])
            try:
                rec = self.store.replace_channel_after_apply(
                    bid, ch, auto=prop["auto"], prev_auto=prop["old_auto"], correction=prop["correction"],
                    final=prop["new_final"], score=prop.get("score"), annotations=prop["annotations"],
                    auto_model_version=target_version,
                    auto_changed=bool(prop.get("auto_changed")), source_hash=str(prop["source_hash"]), meta=prop.get("meta"),
                )
                new_ch = (rec.get("channels") or {}).get(ch) or {}
                (changed if new_ch.get("apply_final_changed") is True else unchanged).append(bid)
            except Exception as exc:
                errors.append(f"{bid}：{exc}")
                print(f"LSA apply persistence failed for {bid}:\n{traceback.format_exc()}", flush=True)
        msg = (
            f"应用模型 {ch}={target_version} 完成：最终 Mask 改变→待复核 {len(changed)} 块"
            + (f"（{'、'.join(changed[:6])}）" if changed else "")
            + f"；Mask 不变→已审/锁定 {len(unchanged)} 块" + (f"（{'、'.join(unchanged[:6])}）" if unchanged else "")
            + "。旧结果已保留在 previous/。"
        )
        if errors:
            msg += " 写入失败：" + "；".join(errors[:4])
        self._refresh_map()
        current = self._current_block_id
        touched = {str(p["block_id"]) for p in proposals}
        if current and current in touched and ch == self._active_channel:
            self._open_block(current, status_after=msg)
        else:
            self._set_status(msg)
        if errors:
            self._warn("应用模型部分失败", msg)

    # ---------------------------------------------------------------- export
    def _on_export_clicked(self, *_args) -> None:
        if self._has_active_kind({"apply"}) or self._operation_busy():
            self._set_status("后台任务未完成，稍后再正式导出。")
            return
        if self._dirty:
            self._set_status("当前块有未保存修改；请先保存并确认或放弃修改，再正式导出。")
            return
        scope = self._selected_scope()
        if not scope:
            self._set_status("请先选择要导出的已审块。")
            return
        self._run_export(scope)

    def _run_export(self, scope: Sequence[str]) -> dict[str, Any]:
        try:
            result = self.store.export_reviewed(
                list(scope), verify_raw=True, raw_reader=engine.export_raw_reader(self.store, self.full_root)
            )
        except Exception as exc:
            self._last_export_result = {"ok": False, "error": str(exc)}
            self._set_status(f"正式导出失败：{exc}")
            print("LSA export failed:\n" + traceback.format_exc(), flush=True)
            return self._last_export_result
        self._last_export_result = result
        self._refresh_map()
        self._update_controls()
        if result.get("ok"):
            msg = f"正式导出完成：{len(result.get('scope', []))} 个已审块 → {result['output_dir']}（只导出最终 Mask，附块/模型版本清单与总览）。"
            self._set_status(msg)
            self._info("LSA 正式导出完成", msg + "\n\n" + json.dumps(result["manifest"].get("stats", {}), ensure_ascii=False, indent=2))
        else:
            blockers = result.get("blockers", [])
            lines = []
            for b in blockers:
                prefix = str(b.get("block_id") or "") + (f"/{b['channel']}" if b.get("channel") else "")
                lines.append(f"- {prefix + '：' if prefix else ''}{b.get('message') or b.get('code')}")
            detail = "\n".join(lines[:40]) + ("\n…" if len(lines) > 40 else "")
            self._set_status("正式导出被阻塞：" + "；".join(result.get("reasons", [])[:8]))
            print("LSA export blocked:\n" + detail, flush=True)
            self._warn("LSA 正式导出被阻塞（未导出任何文件）", detail)
        return result

    # -------------------------------------------------------- oblique/view
    def _sync_sliders_from_spins(self) -> None:
        prev = self._angle_sync
        self._angle_sync = True
        try:
            for spin, slider in ((self.thickness_spin, self.thickness_slider), (self.azimuth_spin, self.azimuth_slider),
                                 (self.elevation_spin, self.elevation_slider), (self.roll_spin, self.roll_slider)):
                scale = THICK_SLIDER_SCALE if spin is self.thickness_spin else 10.0
                val = int(round(float(spin.value()) * scale))
                slider.setValue(int(np.clip(val, slider.minimum(), slider.maximum())))
        finally:
            self._angle_sync = prev

    def _update_oblique_info(self, result: oblique.ObliqueResult | None = None) -> None:
        if not hasattr(self, "thickness_info_label"):
            return
        requested = float(self.thickness_spin.value())
        proj = str(self.projection_combo.currentData() or "single")
        if requested <= 0.0 or proj == "single":
            self.thickness_info_label.setText("厚度 0 = 单层（以当前切面为中心的单层采样）。")
        else:
            self.thickness_info_label.setText(
                f"请求厚度 {requested:.1f} µm · {oblique.PROJECTION_LABELS.get(proj, proj)}；以切面为中心，超出已加载数据自动裁剪并提示；Mean 只对有效采样求均值，不补零。"
            )
        if result is None:
            self.depth_label.setText("法向深度范围：切到斜切后显示。")
            self.oblique_info_label.setText("")
            return
        if result.thickness_clipped:
            self.thickness_info_label.setText(
                f"已裁剪：请求 {result.requested_thickness_um:.1f} µm，已加载数据可用 {result.available_thickness_um:.1f} µm，当前有效厚度 {result.effective_thickness_um:.1f} µm。"
            )
        lo, hi = result.normal_offsets_um
        zlo, zhi = result.normal_depth_range_z_um()
        self.depth_label.setText(
            f"法向深度范围（仅观察）：{lo:+.1f} … {hi:+.1f} µm（总厚 {result.effective_thickness_um:.1f} µm，投影 {oblique.PROJECTION_LABELS.get(result.projection, result.projection)}）；对应 Z 物理坐标 {zlo:.1f} … {zhi:.1f} µm。"
        )
        self.oblique_info_label.setText(
            f"斜切输出 {result.rows}×{result.cols} px（步长 {result.step_um:.2f} µm）· 中心 ({result.center_um[0]:.1f}, {result.center_um[1]:.1f}, {result.center_um[2]:.1f}) µm；滚轮沿法向移动，Shift+滚轮或厚度框连续调厚。"
        )

    def _on_projection_changed(self, *_args) -> None:
        if self._syncing or self._proj_sync:
            return
        proj = str(self.projection_combo.currentData() or "single")
        self._proj_sync = True
        try:
            if proj == "single":
                self.thickness_spin.setValue(0.0)
                self._sync_sliders_from_spins()
            elif float(self.thickness_spin.value()) <= 0.0:
                self.thickness_spin.setValue(8.0)
                self._sync_sliders_from_spins()
        finally:
            self._proj_sync = False
        self._on_oblique_controls_updated()

    def _on_thickness_changed(self, value: float) -> None:
        if self._syncing or self._proj_sync:
            return
        self._proj_sync = True
        try:
            if float(value) <= 0.0:
                self._set_combo_data(self.projection_combo, "single")
            elif self.projection_combo.currentData() == "single":
                self._set_combo_data(self.projection_combo, "mip")
            self._sync_sliders_from_spins()
        finally:
            self._proj_sync = False
        self._on_oblique_controls_updated()

    def _on_thickness_slider_changed(self, value: int) -> None:
        if self._angle_sync:
            return
        self._angle_sync = True
        try:
            self.thickness_spin.setValue(float(value) / THICK_SLIDER_SCALE)
        finally:
            self._angle_sync = False

    def _on_angle_spin_changed(self, kind: str, value: float) -> None:
        if self._syncing or self._angle_sync:
            return
        self._angle_sync = True
        try:
            self._sync_sliders_from_spins()
        finally:
            self._angle_sync = False
        self._on_oblique_controls_updated()

    def _on_angle_slider_changed(self, spin: QDoubleSpinBox, value: int) -> None:
        if self._angle_sync:
            return
        self._angle_sync = True
        try:
            spin.setValue(float(value) / 10.0)
        finally:
            self._angle_sync = False

    def _on_slider_pressed(self) -> None:
        self._oblique_slider_dragging = True

    def _on_slider_released(self) -> None:
        self._oblique_slider_dragging = False
        if self._view_mode == "oblique":
            self._oblique_debounce_timer.stop()
            self._schedule_oblique("full")

    def _on_oblique_controls_updated(self) -> None:
        if self._syncing:
            return
        self._update_oblique_info()
        if self._view_mode != "oblique" or self._bundle is None:
            return
        self._oblique_debounce_timer.stop()
        self._schedule_oblique("low")
        if not self._oblique_slider_dragging:
            self._oblique_debounce_timer.start()

    def _on_oblique_debounce(self) -> None:
        if self._view_mode == "oblique" and self._bundle is not None and self._alive:
            self._schedule_oblique("full")

    def _current_normal(self) -> np.ndarray:
        return oblique.normal_from_angles(self.azimuth_spin.value(), self.elevation_spin.value())

    def _current_oblique_view_center_um(self, *, use_override: bool = True) -> np.ndarray:
        if use_override and self._oblique_center_override is not None:
            return self._oblique_center_override.copy()
        last = self._oblique_last_result
        if last is not None and self._view_mode == "oblique":
            cam = self.viewer.camera.center
            return (np.asarray(last.center_um, dtype=np.float64) + last.basis.v * (float(cam[-2]) - float(last.center_um[1]))
                    + last.basis.u * (float(cam[-1]) - float(last.center_um[2])))
        if self._plane_center_um is not None:
            return np.asarray(self._plane_center_um, dtype=np.float64).copy()
        return np.zeros(3, dtype=np.float64)

    def _get_current_physical_center_um(self) -> np.ndarray:
        if self._view_mode == "oblique":
            return self._current_oblique_view_center_um(use_override=False)
        cam = self.viewer.camera.center
        if self._view_mode == "raw":
            z = self._current_local_z()
            return np.array([z * self.grid.spacing_zyx_um[0], float(cam[-2]), float(cam[-1])], dtype=np.float64)
        return np.array([float(cam[0]), float(cam[-2]), float(cam[-1])], dtype=np.float64)

    def _on_align_camera_clicked(self, *_args) -> None:
        if not self._require_loaded() or self._operation_busy() or self._has_active_kind({"apply"}):
            return
        direction = None
        if self._view_mode == "volume":
            try:
                direction = tuple(float(v) for v in self.viewer.camera.view_direction)
                self._last_3d_view_direction = direction
            except Exception:
                direction = None
        if direction is None and self._last_3d_view_direction is not None:
            direction = self._last_3d_view_direction
        if direction is None:
            self._set_status("尚未获得 3D 相机方向：请先切到「3D 体」调整相机，再点「对齐当前相机法向」。")
            return
        az, el = oblique.view_direction_to_angles(direction)
        self._syncing = True
        try:
            self.azimuth_spin.setValue(float(az))
            self.elevation_spin.setValue(float(el))
            self.roll_spin.setValue(0.0)
            self._sync_sliders_from_spins()
        finally:
            self._syncing = False
        self._update_oblique_info()
        self._set_status(f"斜切法向已对齐 3D 相机方向：方位角 {az:.1f}°，倾角 {el:.1f}°，滚转 0°。")
        if self._view_mode != "oblique":
            self._switch_view_mode("oblique")
        else:
            self._oblique_debounce_timer.stop()
            self._schedule_oblique("full")

    def _on_view_mode_changed(self, *_args) -> None:
        if self._syncing:
            return
        mode = str(self.view_mode_combo.currentData() or "raw")
        if mode != self._view_mode:
            self._switch_view_mode(mode)

    def _revert_view_combo(self) -> None:
        self._syncing = True
        try:
            self._set_combo_data(self.view_mode_combo, self._view_mode)
        finally:
            self._syncing = False

    def _switch_view_mode(self, target: str, *, persist: bool = True) -> None:
        if target not in ("raw", "oblique", "volume"):
            return
        if self._bundle is None:
            self._revert_view_combo()
            return
        if self._operation_busy() or self._has_active_kind({"apply"}):
            self._set_status("后台任务未完成，稍后切换视图（已有修改保留）。")
            self._revert_view_combo()
            return
        old_mode = self._view_mode
        if old_mode == target:
            return
        self._restore_segmentation()
        center_um = self._get_current_physical_center_um()
        if old_mode == "volume":
            try:
                self._last_3d_view_direction = tuple(float(v) for v in self.viewer.camera.view_direction)
                self._last_3d_angles = tuple(float(v) for v in self.viewer.camera.angles)
            except Exception:
                pass
        self._cancel_ops(kind="oblique")
        if target == "raw":
            self._view_mode = "raw"
            self._remove_oblique_layers()
            local_z = int(np.clip(round(float(center_um[0]) / self.grid.spacing_zyx_um[0]), 0, self._shape[0] - 1))
            hi_y, hi_x = (self._shape[1] - 1) * self.grid.spacing_zyx_um[1], (self._shape[2] - 1) * self.grid.spacing_zyx_um[2]
            cy, cx = float(np.clip(center_um[1], 0.0, hi_y)), float(np.clip(center_um[2], 0.0, hi_x))
            self._camera_syncing = self._syncing = True
            try:
                self.viewer.dims.ndisplay = 2
                self.viewer.dims.set_current_step(0, local_z)
                self.viewer.camera.center = (local_z * self.grid.spacing_zyx_um[0], cy, cx)
                self._set_combo_data(self.view_mode_combo, "raw")
                self._sync_layer_visibility()
            finally:
                self._camera_syncing = self._syncing = False
            self._update_counts()
            self._set_status(f"已回到原始切片 z={local_z}（物理中心保留）；斜切/3D 只读，编辑在原始切片进行。")
            self._update_controls()
            if persist:
                self._persist_position()
            return
        if target == "oblique":
            hi = (np.asarray(self._shape, dtype=np.float64) - 1.0) * np.asarray(self.grid.spacing_zyx_um, dtype=np.float64)
            center = np.clip(center_um, 0.0, np.maximum(hi, 0.0))
            self._plane_center_um = center
            self._oblique_center_override = None
            self._oblique_last_result = None
            self._view_mode = "oblique"
            self._camera_syncing = self._syncing = True
            try:
                self._set_combo_data(self.view_mode_combo, "oblique")
                self.viewer.dims.ndisplay = 2
                self.viewer.dims.set_current_step(0, 0)
                self.viewer.camera.center = (0.0, float(center[1]), float(center[2]))
                self._sync_layer_visibility()
            finally:
                self._camera_syncing = self._syncing = False
            self._update_oblique_info()
            self._set_status("进入斜切厚层（只读）：滚轮沿法向移动，Shift+滚轮或数值框调厚；点击回到射线中心平面的原始切片。")
            self._schedule_oblique("full")
            self._update_controls()
            if persist:
                self._persist_position()
            return
        # volume
        z_um = float(np.clip(center_um[0], 0.0, (self._shape[0] - 1) * self.grid.spacing_zyx_um[0]))
        self._view_mode = "volume"
        self._remove_oblique_layers()
        self._camera_syncing = self._syncing = True
        try:
            self._set_combo_data(self.view_mode_combo, "volume")
            self.viewer.dims.ndisplay = 3
            self.viewer.camera.center = (z_um, float(center_um[1]), float(center_um[2]))
            if self._last_3d_angles is not None:
                try:
                    self.viewer.camera.angles = self._last_3d_angles
                except Exception:
                    pass
            self._sync_layer_visibility()
        finally:
            self._camera_syncing = self._syncing = False
        self._set_status("进入 3D 体视图（只读）：调整相机后点「对齐当前相机法向」再切到斜切；编辑回原始切片。")
        self._update_controls()
        if persist:
            self._persist_position()

    def _on_camera_center_changed(self, *_args) -> None:
        if self._syncing or self._camera_syncing or not self._alive:
            return
        if self._view_mode == "oblique" and self._bundle is not None:
            self._oblique_center_override = None
            self._on_oblique_controls_updated()
        elif self._view_mode == "raw":
            self._schedule_persist()

    def _on_dims_changed(self, *_args) -> None:
        if self._syncing or not self._alive:
            return
        if self._view_mode == "raw":
            self._counts_timer.start()
            self._update_history_buttons()
            self._schedule_persist()

    # -- oblique worker scheduling
    def _schedule_oblique(self, quality: str) -> None:
        if not self._alive or self._view_mode != "oblique" or self._bundle is None or self._shape is None:
            return
        quality = "low" if quality == "low" else "full"
        center = self._oblique_center_override.copy() if self._oblique_center_override is not None else self._current_oblique_view_center_um(use_override=False)
        active = self._active_channel
        final, corr = self._final.get(active), self._correction.get(active)
        masks_param = {active: final.copy()} if final is not None else {}
        corr_param = {active: corr.copy()} if corr is not None else {}
        raw_views = {ch: self._raw_core[ch] for ch in self.grid.channels}
        transforms = {ch: tuple(tuple(float(v) for v in row) for row in self.grid.channel_transforms[ch]) for ch in self.grid.channels}
        spacing = tuple(self.grid.spacing_zyx_um)
        params = {
            "requested_thickness_um": float(self.thickness_spin.value()),
            "projection": str(self.projection_combo.currentData() or "single"),
            "azimuth_deg": float(self.azimuth_spin.value()),
            "elevation_deg": float(self.elevation_spin.value()),
            "roll_deg": float(self.roll_spin.value()),
        }
        max_dim = 192 if quality == "low" else 512
        token = self._generation
        spec = {"quality": quality, "token": token, "params": params, "outline_channel": active}
        for _r, meta in list(self._ops.items()):
            if meta.get("kind") == "oblique" and not meta.get("ignore"):
                meta["ignore"] = True
                try:
                    meta["cancel_event"].set()
                except Exception:
                    pass
        if any(m.get("kind") == "oblique" for _r, m in self._iter_ops()):
            self._oblique_pending = spec
            return
        self._start_oblique(spec, center, raw_views, transforms, spacing, masks_param, corr_param, max_dim)

    def _start_oblique(self, spec: Mapping[str, Any], center: np.ndarray, raw_views: Mapping[str, Any], transforms: Mapping[str, Any], spacing: tuple, masks_param: Mapping[str, Any], corr_param: Mapping[str, Any], max_dim: int) -> None:
        if not self._alive or self._view_mode != "oblique" or spec.get("token") != self._generation:
            return
        params = dict(spec.get("params") or {})
        req = self._next_request_id()
        event = threading.Event()
        fn = lambda progress, cancel: oblique.resample_oblique(
            raw_channels=raw_views, transforms=transforms, spacing_zyx_um=spacing, center_um=center,
            azimuth_deg=params["azimuth_deg"], elevation_deg=params["elevation_deg"], roll_deg=params["roll_deg"],
            requested_thickness_um=params["requested_thickness_um"], projection=params["projection"],
            max_dim=max_dim, masks=masks_param, corrections=corr_param, clip=True, cancel_check=cancel.is_set,
        )
        worker = LsaWorker(req, fn, event, parent=self)
        meta = {
            "request_id": req, "kind": "oblique", "token": spec.get("token"), "channel": self._active_channel,
            "cancel_event": event, "ignore": False, "quality": spec.get("quality", "full"), "params": params,
            "outline_channel": spec.get("outline_channel"), "worker": worker,
        }
        self._ops[req] = meta
        self._workers[req] = worker
        worker.progressed.connect(self._on_progress)
        worker.succeeded.connect(self._on_success)
        worker.failed.connect(self._on_failed)
        worker.cancelled.connect(self._on_cancelled)
        worker.finished.connect(lambda r=req: self._on_thread_finished(r))
        self._oblique_pending = None
        worker.start()

    def _maybe_start_pending_oblique(self) -> None:
        if not self._alive or self._view_mode != "oblique":
            self._oblique_pending = None
            return
        # A pending full/low request is stored with its fully captured inputs.
        pending = self._oblique_pending
        if pending is None:
            return
        if any(m.get("kind") == "oblique" for _r, m in self._iter_ops()):
            return
        self._oblique_pending = None
        # Rebuild latest inputs from current UI (the pending plan may be older
        # than the slider value that superseded it).
        self._schedule_oblique(str(pending.get("quality", "full")))

    def _apply_oblique_result(self, result: oblique.ObliqueResult) -> None:
        self._oblique_last_result = result
        self._plane_center_um = np.asarray(result.center_um, dtype=np.float64).copy()
        self._oblique_center_override = None
        anchor_y, anchor_x = float(result.center_um[1]), float(result.center_um[2])
        ty = anchor_y - (result.rows - 1) / 2.0 * result.step_um
        tx = anchor_x - (result.cols - 1) / 2.0 * result.step_um
        self._syncing = True
        previous_camera_sync = self._camera_syncing
        self._camera_syncing = True
        try:
            for layers in (self._oblique_layers or {}).values():
                for layer in layers:
                    self._remove_layer(layer)
            raw_layers, seg_layers = [], []
            dual, active = bool(self.dual_channel_check.isChecked()), self._active_channel
            for idx, ch in enumerate(self.grid.channels):
                layer = self.viewer.add_image(
                    np.asarray(result.raw[ch], dtype=np.float32)[None, :, :], name=f"LSA 斜切 · {ch}",
                    colormap=RAW_COLORMAPS[idx % len(RAW_COLORMAPS)], blending="additive",
                    contrast_limits=self._limits_for_channel(ch), scale=(1.0, result.step_um, result.step_um),
                    translate=(0.0, ty, tx), cache=False, multiscale=False,
                )
                layer.visible = bool(dual or ch == active)
                try:
                    layer.events.contrast_limits.connect(lambda _e=None, c=ch: self._on_oblique_contrast_changed(c))
                except Exception:
                    pass
                raw_layers.append(layer)
            outline = np.asarray(result.outlines.get(active, np.zeros((result.rows, result.cols), dtype=bool)))
            outline_layer = self.viewer.add_labels(
                outline.astype(np.uint8)[None, :, :], name=f"LSA 最终 Mask 轮廓 · {active}", colormap=make_auto_colormap(),
                opacity=0.98, blending="translucent", scale=(1.0, result.step_um, result.step_um),
                translate=(0.0, ty, tx), cache=False,
            )
            outline_layer.editable = False
            seg_layers.append(outline_layer)
            self._oblique_layers = {"raw": raw_layers, "seg": seg_layers}
            self.viewer.dims.ndisplay = 2
            self.viewer.dims.set_current_step(0, 0)
            self.viewer.camera.center = (0.0, anchor_y, anchor_x)
            try:
                self.viewer.layers.selection.active = raw_layers[0] if raw_layers else None
            except Exception:
                pass
            for mapping in (self._raw_layers, self._annotation_layers, self._auto_layers, self._diff_layers, self._correction_layers):
                for layer in mapping.values():
                    layer.visible = False
                    try:
                        layer.editable = False
                    except Exception:
                        pass
            if self._seg_hidden:
                for layer in seg_layers:
                    layer.visible = False
        finally:
            self._camera_syncing = previous_camera_sync
            self._syncing = False
        self._update_oblique_info(result)
        if result.thickness_clipped:
            self._set_status(
                f"斜切厚层已裁剪：请求 {result.requested_thickness_um:.1f} µm，已加载数据可用 {result.available_thickness_um:.1f} µm，实际 {result.effective_thickness_um:.1f} µm。只读，未补零、未写回 Mask。"
            )
        else:
            self._set_status(
                f"斜切就绪：{result.rows}×{result.cols}，实际厚度 {result.effective_thickness_um:.1f} µm，{oblique.PROJECTION_LABELS.get(result.projection, result.projection)}；只读。"
            )
        self._schedule_persist()

    def _on_oblique_contrast_changed(self, ch: str) -> None:
        if self._syncing or not self._oblique_layers:
            return
        try:
            idx = self.grid.channels.index(ch)
            lim = tuple(float(v) for v in self._oblique_layers["raw"][idx].contrast_limits)
            self._raw_layers[ch].contrast_limits = lim
        except Exception:
            pass

    # -- wheel + mouse callbacks
    def _handle_canvas_wheel(self, event) -> bool:
        if not self._alive or self._view_mode != "oblique" or self._bundle is None or self._shape is None or self._modal_open:
            return False
        mods = event.modifiers()
        if mods not in (Qt.NoModifier, Qt.ShiftModifier):
            return False
        delta = event.angleDelta().y() or event.pixelDelta().y()
        if delta == 0:
            return False
        sign = 1.0 if delta > 0 else -1.0
        if mods == Qt.ShiftModifier:
            new_val = float(np.clip(float(self.thickness_spin.value()) + sign * 2.0, 0.0, MAX_THICKNESS_UM))
            if abs(new_val - float(self.thickness_spin.value())) > 1e-9:
                self.thickness_spin.setValue(new_val)
            event.accept()
            return True
        base = self._current_oblique_view_center_um(use_override=True)
        normal = self._current_normal()
        step_um = float(self.grid.spacing_zyx_um[0])
        candidate = base + sign * step_um * normal
        hi = (np.asarray(self._shape, dtype=np.float64) - 1.0) * np.asarray(self.grid.spacing_zyx_um, dtype=np.float64)
        clipped = np.clip(candidate, 0.0, np.maximum(hi, 0.0))
        was_clipped = bool(np.any(np.abs(clipped - candidate) > 1e-9))
        self._oblique_center_override = clipped
        self._oblique_debounce_timer.stop()
        self._schedule_oblique("low")
        self._oblique_debounce_timer.start()
        if was_clipped:
            self._set_status("沿法向移动已到达已加载 ROI 边界并裁剪；未补零。可向反方向滚动或切回原始切片。")
        else:
            self._set_status(f"沿法向移动 {sign * step_um:+.1f} µm（中心 {clipped[0]:.1f}, {clipped[1]:.1f}, {clipped[2]:.1f} µm）；停止后恢复清晰。")
        event.accept()
        return True

    def _leave_oblique_to_raw_at(self, row: float, col: float) -> bool:
        """Map a clicked oblique pixel to the raw slice on its center plane.

        Deliberately uses the geometric center plane, never the brightest voxel
        in a thick projection.  The caller remains read-only until it switches
        back to the raw orthographic slice.
        """
        result = self._oblique_last_result
        if result is None or self._bundle is None or self._shape is None:
            return False
        p = oblique.plane_point_to_world_um(result, float(row), float(col))
        local_z = int(np.clip(round(float(p[0]) / self.grid.spacing_zyx_um[0]), 0, self._shape[0] - 1))
        hi_y, hi_x = (self._shape[1] - 1) * self.grid.spacing_zyx_um[1], (self._shape[2] - 1) * self.grid.spacing_zyx_um[2]
        cy, cx = float(np.clip(p[1], 0.0, hi_y)), float(np.clip(p[2], 0.0, hi_x))
        lo, hi = result.normal_offsets_um
        depth_text = f"法向深度范围 {lo:+.1f} … {hi:+.1f} µm（厚 {result.effective_thickness_um:.1f} µm）"
        self._view_mode = "raw"
        self._cancel_ops(kind="oblique")
        self._remove_oblique_layers()
        self._camera_syncing = self._syncing = True
        try:
            self.viewer.dims.ndisplay = 2
            self.viewer.dims.set_current_step(0, local_z)
            self.viewer.camera.center = (local_z * self.grid.spacing_zyx_um[0], cy, cx)
            self._set_combo_data(self.view_mode_combo, "raw")
            self._sync_layer_visibility()
        finally:
            self._camera_syncing = self._syncing = False
        self._update_counts()
        self._set_status(
            f"已按射线中心平面回到原始切片 z={local_z}（不是取最亮位置）。{depth_text}；滚轮可沿法向确认深度，确认后再编辑；斜切从未写回 Mask。"
        )
        self._update_controls()
        self._persist_position()
        return True

    def _viewer_mouse_drag_callback(self, _viewer, event):
        if not self._alive or self._view_mode != "oblique" or self._bundle is None or self._oblique_last_result is None:
            return
        mods = tuple(str(m).lower() for m in getattr(event, "modifiers", ()) or ())
        is_alt = "alt" in mods
        is_left = getattr(event, "button", None) in (1, "left")
        if is_alt and is_left:
            sx, sy = float(event.pos[0]), float(event.pos[1])
            az0, el0 = float(self.azimuth_spin.value()), float(self.elevation_spin.value())
            yield
            moved = False
            while getattr(event, "type", "") == "mouse_move":
                dx, dy = float(event.pos[0]) - sx, float(event.pos[1]) - sy
                if abs(dx) + abs(dy) > 0.5:
                    moved = True
                    self._oblique_slider_dragging = True
                    self._syncing = True
                    try:
                        self.azimuth_spin.setValue((az0 + dx * 0.45) % 360.0)
                        self.elevation_spin.setValue(float(np.clip(el0 + dy * 0.45, 0.0, 180.0)))
                        self._sync_sliders_from_spins()
                    finally:
                        self._syncing = False
                    self._update_oblique_info()
                    self._oblique_debounce_timer.stop()
                    self._schedule_oblique("low")
                    self._oblique_debounce_timer.start()
                yield
            self._oblique_slider_dragging = False
            if moved:
                self._oblique_debounce_timer.stop()
                self._schedule_oblique("full")
            return
        if not is_left or is_alt:
            return
        sx, sy = float(event.pos[0]), float(event.pos[1])
        yield
        moved = False
        while getattr(event, "type", "") == "mouse_move":
            if abs(float(event.pos[0]) - sx) + abs(float(event.pos[1]) - sy) > 4.0:
                moved = True
            yield
        if moved:
            return
        try:
            positions = getattr(event, "position", None)
            if positions is None:
                return
            pos = tuple(float(v) for v in positions)
            layer = self._oblique_layers["raw"][0] if self._oblique_layers and self._oblique_layers.get("raw") else None
            if layer is None:
                return
            data_pos = layer.world_to_data(pos)
            if data_pos is None or len(data_pos) < 3:
                return
            self._leave_oblique_to_raw_at(float(data_pos[-2]), float(data_pos[-1]))
        except Exception:
            return
        return

    # -- F12 hide segmentation
    def _segmentation_layers(self) -> list[Any]:
        layers: list[Any] = []
        for mapping in (self._annotation_layers, self._auto_layers, self._diff_layers, self._correction_layers):
            for layer in mapping.values():
                try:
                    if layer is not None and layer in self.viewer.layers:
                        layers.append(layer)
                except Exception:
                    pass
        if self._oblique_layers:
            for layer in self._oblique_layers.get("seg", []):
                try:
                    if layer in self.viewer.layers:
                        layers.append(layer)
                except Exception:
                    pass
        return layers

    def _hide_segmentation(self) -> None:
        if self._seg_hidden:
            return
        self._seg_hidden = True
        self._seg_backup = {}
        for layer in self._segmentation_layers():
            try:
                self._seg_backup[layer] = bool(layer.visible)
                layer.visible = False
            except Exception:
                pass

    def _restore_segmentation(self) -> None:
        if not self._seg_hidden and not self._seg_backup:
            return
        backup = self._seg_backup
        self._seg_hidden = False
        self._seg_backup = {}
        for layer, visible in backup.items():
            try:
                if layer in self.viewer.layers:
                    layer.visible = bool(visible)
            except Exception:
                pass

    def _event_key_f12(self, event, press: bool) -> bool:
        try:
            if event.key() != Qt.Key_F12 or event.modifiers() != Qt.NoModifier:
                return False
            if event.isAutoRepeat():
                return True
        except Exception:
            return False
        if press:
            self._hide_segmentation()
        else:
            self._restore_segmentation()
        return True

    # -- persistence / close
    def _schedule_persist(self) -> None:
        try:
            self._persist_timer.start()
        except Exception:
            pass

    def _persist_position(self) -> None:
        if not self._alive:
            return
        try:
            cam_center = cam_zoom = None
            cam = self.viewer.camera.center
            center_obl = None
            if self._view_mode == "oblique":
                center_obl = self._current_oblique_view_center_um(use_override=False)
                cam_center = [float(center_obl[0]), float(center_obl[1]), float(center_obl[2])]
                cam_zoom = float(self.viewer.camera.zoom)
            elif self._view_mode in ("raw", "volume"):
                cam_center = [float(v) for v in cam[:3]]
                cam_zoom = float(self.viewer.camera.zoom)
            if self._view_mode == "volume":
                try:
                    self._last_3d_angles = tuple(float(v) for v in self.viewer.camera.angles)
                except Exception:
                    pass
            local_z = None
            if self._shape is not None:
                if self._view_mode == "raw":
                    local_z = self._current_local_z()
                elif self._view_mode == "oblique":
                    local_z = int(np.clip(round(float(center_obl[0]) / self.grid.spacing_zyx_um[0]), 0, self._shape[0] - 1))
                else:
                    local_z = int(np.clip(round(float(cam[0]) / self.grid.spacing_zyx_um[0]), 0, self._shape[0] - 1))
            self.store.set_last_position(
                block_id=self._current_block_id, channel=self._active_channel, local_z=local_z,
                map_slab=int(self._slab), view_mode=self._view_mode,
                azimuth_deg=float(self.azimuth_spin.value()), elevation_deg=float(self.elevation_spin.value()),
                roll_deg=float(self.roll_spin.value()), thickness_um=float(self.thickness_spin.value()),
                projection=str(self.projection_combo.currentData() or "single"),
                camera_center_um=cam_center, camera_zoom=cam_zoom,
            )
        except Exception:
            print("LSA could not persist last position:\n" + traceback.format_exc(), flush=True)

    def _close_now(self) -> None:
        if not self._alive:
            return
        try:
            self._persist_timer.stop()
            self._auto_train_timer.stop()
            self._oblique_debounce_timer.stop()
        except Exception:
            pass
        self._persist_position()
        self._alive = False
        self._closing = True
        self._shutdown_workers()
        if self.encoder_runtime is not None:
            try:
                self.encoder_runtime.close()
            except Exception:
                print("LSA encoder release warning:\n" + traceback.format_exc(), flush=True)
            self.encoder_runtime = None
            self.encoder_enabled = False
        self._remove_filters()
        try:
            self.viewer.close()
        except Exception:
            pass

    def _attempt_close(self) -> None:
        if not self._alive or self._close_prompt_active:
            return
        if self._has_active_kind({"apply"}):
            self._set_status("正在应用模型，暂时不能关闭；完成后可再退出。")
            return
        if self._dirty:
            self._close_prompt_active = True
            try:
                choice = self._ask_unsaved("退出程序")
            finally:
                self._close_prompt_active = False
            if choice == "cancel":
                return
            if choice == "save" and not self._commit_current(advance=False):
                return
        self._close_now()

    def _shutdown_workers(self) -> None:
        for _r, meta in list(self._ops.items()):
            meta["ignore"] = True
            try:
                meta["cancel_event"].set()
            except Exception:
                pass
        self._ops.clear()
        self._oblique_pending = None
        for _r, worker in list(self._workers.items()):
            try:
                if worker.isRunning():
                    worker.wait(6000)
                if worker.isRunning():
                    worker.terminate()
                    worker.wait(1500)
            except Exception:
                pass
        self._workers.clear()

    def _remove_filters(self) -> None:
        for obj in (getattr(self, "_app", None), getattr(self, "_qt_window", None), getattr(self, "_canvas_native", None)):
            try:
                if obj is not None:
                    obj.removeEventFilter(self)
            except Exception:
                pass
        try:
            if getattr(self, "_p_shortcut", None) is not None:
                self._p_shortcut.setEnabled(False)
        except Exception:
            pass

    def _on_window_destroyed(self, *_args) -> None:
        if self._alive:
            for timer in (getattr(self, "_persist_timer", None), getattr(self, "_auto_train_timer", None), getattr(self, "_oblique_debounce_timer", None)):
                try:
                    if timer is not None:
                        timer.stop()
                except Exception:
                    pass
            self._alive = False
            self._closing = True
            self._shutdown_workers()
            if self.encoder_runtime is not None:
                try:
                    self.encoder_runtime.close()
                except Exception:
                    pass
                self.encoder_runtime = None
                self.encoder_enabled = False
            self._remove_filters()

    def shutdown(self) -> None:
        self._close_now()

    # -- controls enablement
    def _update_controls(self) -> None:
        if not self._alive or not hasattr(self, "save_next_button"):
            return
        loaded = self._bundle is not None and self._current_block_id is not None
        busy = self._operation_busy()
        applying = self._has_active_kind({"apply"})
        self.progress.setVisible(busy or applying)
        map_enabled = not applying
        self.map_widget.setEnabled(map_enabled)
        self.open_button.setEnabled(bool(self._selected_scope()) and not applying)
        self.clear_selection_button.setEnabled(not applying)
        self.slab_spin.setEnabled(not applying)
        self.save_next_button.setEnabled(bool(loaded and not busy))
        self.train_predict_button.setEnabled(bool(loaded and not busy))
        self.primary_train_button.setEnabled(bool(loaded and not busy))
        self.auto_refresh_check.setEnabled(bool(loaded and not busy))
        self.channel_combo.setEnabled(bool(loaded and not busy))
        self.model_combo.setEnabled(bool(loaded and not busy))
        self.apply_model_button.setEnabled(bool(loaded and self._selected_scope() and not busy and not self._dirty))
        self.export_button.setEnabled(bool(self._selected_scope() and not busy and not self._dirty))
        self.smart_next_button.setEnabled(not applying)
        view_ok = bool(loaded and not busy)
        self.view_mode_combo.setEnabled(view_ok)
        self.projection_combo.setEnabled(view_ok)
        self.thickness_spin.setEnabled(view_ok)
        self.thickness_slider.setEnabled(view_ok)
        for widget in (self.azimuth_spin, self.azimuth_slider, self.elevation_spin, self.elevation_slider, self.roll_spin, self.roll_slider, self.thickness_slider):
            widget.setEnabled(view_ok)
        self.dual_channel_check.setEnabled(loaded and not applying)
        align_ok = bool(view_ok and (self._view_mode == "volume" or self._last_3d_view_direction is not None))
        self.align_camera_button.setEnabled(align_ok)
        self.align_camera_button.setText(
            "对齐当前相机法向（3D）" if self._view_mode == "volume" else "对齐上次 3D 相机法向"
        )
        self._update_model_enable_button()
        if hasattr(self, "encoder_check"):
            self.encoder_check.setEnabled(bool(not busy and not applying))
        self._refresh_brush_buttons()
        self._update_history_buttons()
        # Selected label should reflect state even before the map is repainted.
        self._refresh_map()
        self._refresh_sort_list()
        self._smart_render()
        self._refresh_flow_status()
        self._schedule_preview_scoring()

    def eventFilter(self, obj, event) -> bool:
        try:
            et = event.type()
            if et in (QEvent.KeyPress, QEvent.KeyRelease):
                if self._app is not None and not self._modal_open:
                    # QApplication-level filters receive the target widget as
                    # `obj`; only react to keys destined for our viewer window.
                    try:
                        target_window = obj.window() if hasattr(obj, "window") else None
                    except Exception:
                        target_window = None
                    if target_window is self._qt_window and self._event_key_f12(event, et == QEvent.KeyPress):
                        return True
                return False
            if et == QEvent.Close and obj is self._qt_window:
                if not self._closing:
                    event.ignore()
                    if self._alive:
                        QTimer.singleShot(0, self._attempt_close)
                    return True
                return False
            if et == QEvent.Wheel and self._canvas_native is not None and obj is self._canvas_native:
                if self._handle_canvas_wheel(event):
                    return True
            return False
        except Exception:
            return False
