"""npe2 entry point: a small launcher for a new LSA workspace window."""
from __future__ import annotations

from pathlib import Path

from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .app import create_workspace_viewer, resolve_grid_from_args
from .core import LsaError


class LsaLauncher(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        title = QLabel("<b>LSA · Lightseekr Annotator</b>")
        title.setStyleSheet("font-size: 15px;")
        layout.addWidget(title)
        hint = QLabel("输入原图根目录、工作区和可信物理间距后打开独立 LSA 窗口；不会猜测间距或通道对齐。")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        form = QFormLayout()
        self.full_root = QLineEdit()
        self.full_root.setPlaceholderText(r"S:\path\to\sample   （含 ch0.zarr/0, ch1.zarr/0）")
        self.workspace = QLineEdit()
        self.workspace.setPlaceholderText(r"S:\path\to\annotation_workspace")
        self.preview_root = QLineEdit()
        self.preview_root.setPlaceholderText("可选：现有 overview 预览根目录")
        self.channels = QLineEdit()
        self.channels.setPlaceholderText("可选：ch0 ch1；留空自动发现")
        self.spacing = QLineEdit()
        self.spacing.setPlaceholderText("Z Y X， µm；已有 LSA 状态时可留空续做")
        self.block_zyx = QLineEdit("32 512 512")
        self.encoder_ckpt = QLineEdit()
        self.encoder_ckpt.setPlaceholderText("可选：已有本地 Frozen Encoder 权重；留空默认关闭")
        form.addRow("原图根目录", self.full_root)
        form.addRow("工作区", self.workspace)
        form.addRow("Overview 预览", self.preview_root)
        form.addRow("通道", self.channels)
        form.addRow("物理间距", self.spacing)
        form.addRow("块大小 Z Y X", self.block_zyx)
        form.addRow("Frozen Encoder", self.encoder_ckpt)
        layout.addLayout(form)
        self.shared = QCheckBox("我确认各通道可信地共享同一轴对齐物理网格（transform = diag(spacing)）")
        layout.addWidget(self.shared)
        self.open_button = QPushButton("打开 LSA 窗口")
        self.open_button.clicked.connect(self._open)
        layout.addWidget(self.open_button)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        layout.addStretch(1)
        self._viewer = None
        self._dock = None

    def _open(self, *_args) -> None:
        try:
            full = Path(self.full_root.text().strip())
            workspace = Path(self.workspace.text().strip())
            if not str(full) or not str(workspace):
                raise LsaError("missing_path", "请填写原图根目录和工作区。")
            try:
                spacing = tuple(float(v) for v in self.spacing.text().replace(",", " ").split())
                if spacing and len(spacing) != 3:
                    raise ValueError
            except ValueError as exc:
                raise LsaError("invalid_spacing", "物理间距格式应为 Z Y X（µm 三个正数）。") from exc
            try:
                block = tuple(int(v) for v in self.block_zyx.text().replace(",", " ").split())
                if len(block) != 3:
                    raise ValueError
            except ValueError as exc:
                raise LsaError("invalid_shape", "块大小格式应为 Z Y X 三个正整数。") from exc
            channels = tuple(self.channels.text().split()) or None
            preview = Path(self.preview_root.text().strip()) if self.preview_root.text().strip() else None
            grid = resolve_grid_from_args(
                sample_id=full.name or "sample", full_root=full, channels=channels,
                spacing=spacing or None, shared_grid=bool(self.shared.isChecked()),
                block_shape=block, config_path=None, store_root=workspace / "lsa",
            )
            viewer, dock = create_workspace_viewer(
                grid=grid, workspace=workspace, full_root=full, preview_root=preview,
                encoder_ckpt=Path(self.encoder_ckpt.text().strip()) if self.encoder_ckpt.text().strip() else None,
            )
            self._viewer, self._dock = viewer, dock
            self.status.setText(f"已打开：{grid.sample_id} · {grid.grid_shape} 块网格。")
        except LsaError as exc:
            self.status.setText(f"[{exc.code}] {exc.message}")
            QMessageBox.warning(self, "LSA 配置错误", f"[{exc.code}]\n{exc.message}")
        except Exception as exc:
            self.status.setText(f"打开失败：{exc}")
            QMessageBox.critical(self, "LSA 启动失败", str(exc))


def make_lsa_widget() -> QWidget:
    return LsaLauncher()
