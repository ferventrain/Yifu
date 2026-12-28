"""LSA Qt widgets/worker helpers (no controller state)."""
from __future__ import annotations

import threading
import traceback
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from qtpy.QtCore import QPoint, QPointF, QRectF, Qt, QThread, Signal
from qtpy.QtGui import QColor, QImage, QPainter, QPen
from qtpy.QtWidgets import QPushButton, QSizePolicy, QWidget

from . import engine
from .core import (
    ALL_STATUSES,
    FEATURE_VERSION,
    LsaError,
    STATUS_COLORS,
    STATUS_LABELS,
    STATUS_PENDING,
    STATUS_REVIEWED,
    STATUS_STALE,
    GridConfig,
    apply_corrections,
    bbox_shape,
    sha256_array,
)
from .oblique import ObliqueCancelled
from .store import LsaStore


RAW_COLORMAPS = ("gray", "green", "magenta", "cyan", "yellow", "red", "blue")
CLASS_COLORS = (
    (1, "前景（阳性）", "#ffdb19"),
    (2, "背景（阴性）", "#19e6f2"),
)
FORCE_POSITIVE_COLOR = "#ffe600"
FORCE_NEGATIVE_COLOR = "#ff36c5"


class LsaClassButton(QPushButton):
    def __init__(self, text: str, color: str, parent=None):
        super().__init__(text, parent)
        self.setCheckable(True)
        self.setAutoExclusive(False)
        self.setMinimumHeight(30)
        self.setStyleSheet(
            "QPushButton {"
            f"background-color: {color}; color: #111111;"
            "border: 2px solid #202020; border-radius: 5px; padding: 4px 7px;"
            "text-align: left; font-weight: normal;}"
            "QPushButton:checked { border: 3px solid white; font-weight: bold; }"
            "QPushButton:disabled { color: #333333; }"
        )


class BlockMapWidget(QWidget):
    """XY block grid for one Z slab, with optional existing overview image."""

    blockClicked = Signal(str)
    blockToggleRequested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(250)
        self.setMaximumHeight(280)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMouseTracking(True)
        self._store: LsaStore | None = None
        self._grid: GridConfig | None = None
        self._status_provider: Callable[[str], str] | None = None
        self._current: str | None = None
        self._selected: set[str] = set()
        self._slab = 0
        self._background: QImage | None = None
        self._cells: list[tuple[str, QRectF]] = []

    def set_context(
        self, store: LsaStore, grid: GridConfig, status_provider: Callable[[str], str],
        current_block_id: str | None, selected: set[str], slab: int, background: QImage | None,
    ) -> None:
        self._store = store
        self._grid = grid
        self._status_provider = status_provider
        self._current = current_block_id
        self._selected = set(selected)
        self._slab = int(slab)
        self._background = background
        self._rebuild_cells()
        self.update()

    def _plot_rect(self) -> QRectF:
        if self._grid is None:
            return QRectF(4, 22, max(1, self.width() - 8), max(1, self.height() - 26))
        fy, fx = self._grid.full_shape_zyx[1], self._grid.full_shape_zyx[2]
        top, pad, avail_w, avail_h = 22.0, 4.0, max(1.0, self.width() - 8.0), max(1.0, self.height() - 26.0)
        aspect = float(fy) / float(fx)
        if avail_w / avail_h > 1.0 / aspect:
            h = avail_h
            w = h / aspect
        else:
            w = avail_w
            h = w * aspect
        return QRectF(pad + (avail_w - w) / 2.0, top, w, h)

    def _rebuild_cells(self) -> None:
        self._cells = []
        if self._store is None or self._grid is None:
            return
        rect = self._plot_rect()
        fy, fx = self._grid.full_shape_zyx[1], self._grid.full_shape_zyx[2]
        for bid in self._store.blocks_in_slab(self._slab):
            try:
                core = self._store.block_bounds(bid)
            except LsaError:
                continue
            y0, y1 = core[1]
            x0, x1 = core[2]
            cell = QRectF(
                rect.left() + rect.width() * (x0 / fx),
                rect.top() + rect.height() * (y0 / fy),
                max(1.0, rect.width() * ((x1 - x0) / fx)),
                max(1.0, rect.height() * ((y1 - y0) / fy)),
            )
            self._cells.append((bid, cell))

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#181c21"))
        x = 6.0
        for status in ALL_STATUSES:
            painter.fillRect(QRectF(x, 4, 9, 9), QColor(STATUS_COLORS[status]))
            painter.setPen(QPen(QColor("#e5e9ef")))
            painter.drawText(QPointF(x + 12, 12.5), STATUS_LABELS[status])
            x += 14 + painter.fontMetrics().horizontalAdvance(STATUS_LABELS[status]) + 7
        rect = self._plot_rect()
        painter.fillRect(rect, QColor("#0d1014"))
        if self._background is not None and not self._background.isNull():
            painter.setOpacity(0.72)
            painter.drawImage(rect, self._background)
            painter.setOpacity(1.0)
        if self._grid is None or self._store is None:
            painter.end()
            return
        self._rebuild_cells()
        provider = self._status_provider or self._store.block_status
        for bid, cell in self._cells:
            status = provider(bid)
            color = QColor(STATUS_COLORS.get(status, STATUS_COLORS[STATUS_PENDING]))
            color.setAlpha(150 if status == STATUS_REVIEWED else 105)
            painter.fillRect(cell, color)
            painter.setPen(QPen(QColor(20, 26, 32, 170), 0.6))
            painter.drawRect(cell)
        for bid, cell in self._cells:
            if bid in self._selected and bid != self._current:
                painter.setPen(QPen(QColor("#fff36d"), 2.0))
                painter.drawRect(cell.adjusted(1, 1, -1, -1))
            if bid == self._current:
                # Current block gets an independent double border so it is
                # never confused with status fill or multi-selection.
                painter.setPen(QPen(QColor("#ffffff"), 3.4))
                painter.drawRect(cell.adjusted(1.2, 1.2, -1.2, -1.2))
                painter.setPen(QPen(QColor("#ff3b5c"), 1.8))
                painter.drawRect(cell.adjusted(1.2, 1.2, -1.2, -1.2))
        painter.end()

    def _block_at(self, pos: QPoint) -> str | None:
        for bid, cell in self._cells:
            if cell.contains(float(pos.x()), float(pos.y())):
                return bid
        return None

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.LeftButton:
            super().mousePressEvent(event)
            return
        bid = self._block_at(event.pos())
        if bid is not None:
            if bool(event.modifiers() & Qt.ControlModifier):
                self.blockToggleRequested.emit(bid)
            else:
                self.blockClicked.emit(bid)
            event.accept()

    def mouseMoveEvent(self, event) -> None:
        bid = self._block_at(event.pos())
        if bid is None or self._store is None:
            self.setToolTip("")
        else:
            status = (self._status_provider or self._store.block_status)(bid)
            self.setToolTip(f"{bid} · {STATUS_LABELS.get(status, status)}")
        super().mouseMoveEvent(event)


def _transparent() -> np.ndarray:
    return np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)


def _rgba(color: str, alpha: float) -> np.ndarray:
    text = color.lstrip("#")
    return np.array([int(text[i:i + 2], 16) / 255.0 for i in (0, 2, 4)] + [float(alpha)], dtype=np.float32)


def make_annotation_colormap():
    from napari.utils.colormaps import DirectLabelColormap

    colors: dict[Any, np.ndarray] = {0: _transparent(), None: _transparent()}
    for cid, _name, color in CLASS_COLORS:
        colors[cid] = _rgba(color, 0.95)
    return DirectLabelColormap(color_dict=colors)


def make_auto_colormap():
    from napari.utils.colormaps import DirectLabelColormap

    return DirectLabelColormap(color_dict={
        0: _transparent(),
        1: np.array([1.0, 0.42, 0.0, 0.62], dtype=np.float32),
        None: _transparent(),
    })


def make_diff_colormap():
    from napari.utils.colormaps import DirectLabelColormap

    return DirectLabelColormap(color_dict={
        0: _transparent(),
        1: np.array([0.10, 0.42, 1.0, 0.86], dtype=np.float32),  # added: blue
        2: np.array([1.0, 0.16, 0.16, 0.86], dtype=np.float32),  # removed: red
        None: _transparent(),
    })


def make_correction_colormap():
    from napari.utils.colormaps import DirectLabelColormap

    return DirectLabelColormap(color_dict={
        0: _transparent(),
        1: _rgba(FORCE_POSITIVE_COLOR, 0.92),
        2: _rgba(FORCE_NEGATIVE_COLOR, 0.92),
        None: _transparent(),
    })


class LsaWorker(QThread):
    """Run a pure function off the Qt main thread; emit one terminal signal."""

    progressed = Signal(int, str)
    succeeded = Signal(int, object)
    failed = Signal(int, str, str, str)
    cancelled = Signal(int)

    def __init__(self, request_id: int, fn: Callable[[Callable[[str], None], threading.Event], Any],
                 cancel_event: threading.Event, parent=None):
        super().__init__(parent)
        self.request_id = int(request_id)
        self.fn = fn
        self.cancel_event = cancel_event

    def run(self) -> None:
        try:
            if self.cancel_event.is_set():
                raise engine.Cancelled()
            result = self.fn(lambda msg: self.progressed.emit(self.request_id, str(msg)), self.cancel_event)
            if self.cancel_event.is_set():
                raise engine.Cancelled()
            self.succeeded.emit(self.request_id, result)
        except (engine.Cancelled, ObliqueCancelled):
            self.cancelled.emit(self.request_id)
        except LsaError as exc:
            self.failed.emit(self.request_id, exc.code, exc.message, repr(exc.details) if exc.details else "")
        except Exception as exc:
            self.failed.emit(self.request_id, "worker_exception", str(exc), traceback.format_exc())


def apply_model_plan_job(
    grid: GridConfig,
    full_root: Path,
    store_root: Path,
    channel: str,
    target_version: str,
    plan: Sequence[Mapping[str, Any]],
    progress: Callable[[str], None],
    cancel_event: threading.Event,
    encoder_runtime: Any = None,
) -> list[dict[str, Any]]:
    """Compute explicit apply proposals; never writes persistent state."""
    model, model_metadata = engine.load_model_file_with_metadata(store_root, channel, target_version)
    feature_layout = engine.resolve_feature_layout(model, model_metadata)
    proposals: list[dict[str, Any]] = []
    for index, item in enumerate(plan):
        if cancel_event.is_set():
            raise engine.Cancelled()
        bid = str(item["block_id"])
        core = tuple(tuple(int(v) for v in span) for span in item["core_bounds"])
        progress(f"应用模型 {channel}={target_version}：{index + 1}/{len(plan)} 块 {bid} 预测中…")
        raw_expanded, expanded = engine.read_expanded_raw(grid, full_root, channel, core)
        encoder_dense = None
        if encoder_runtime is not None:
            encoder_dense = encoder_runtime.extract_dense_core(
                raw_expanded,
                core,
                expanded,
                cache_key=encoder_runtime.cache_key(bid, channel, sha256_array(raw_expanded)),
            )
        old = engine._read_channel_payload(store_root, bid, channel, core)
        shape = bbox_shape(core)
        corr = (
            np.array(old.correction, dtype=np.int8, copy=True)
            if old.correction is not None and tuple(old.correction.shape) == shape
            else np.zeros(shape, dtype=np.int8)
        )
        annotations = (
            np.array(old.annotations, dtype=np.uint8, copy=True)
            if old.annotations is not None and tuple(old.annotations.shape) == shape
            else np.zeros(shape, dtype=np.uint8)
        )
        old_auto = old.auto
        old_final = old.final
        new_auto, score = engine.predict_with_model_arrays(
            raw_expanded, core, expanded, model, progress=None, cancel_event=cancel_event,
            label=f"{channel} ", return_score=True, encoder_features=encoder_dense,
            feature_layout=feature_layout,
        )
        new_final = apply_corrections(new_auto, corr)
        proposals.append({
            "block_id": bid,
            "core_bounds": core,
            "auto": new_auto,
            "score": score,
            "old_auto": np.array(old_auto, dtype=np.uint8, copy=True) if old_auto is not None else None,
            "correction": corr,
            "annotations": annotations,
            "new_final": new_final,
            "auto_changed": bool(old_auto is None or not np.array_equal(np.asarray(old_auto, dtype=np.uint8), new_auto)),
            "source_hash": sha256_array(raw_expanded),
            "meta": {
                "feature_signature": grid.feature_signature,
                "feature_version": FEATURE_VERSION,
                "grid_hash": grid.grid_hash,
            },
        })
    return proposals
