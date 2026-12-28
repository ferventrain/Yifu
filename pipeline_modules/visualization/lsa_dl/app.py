"""CLI entry for the v2 deep-learning workbench."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
import zarr

from ..lsa.core import GridConfig, default_transform
from .workbench import DEFAULT_MODEL_CONFIG, DeepWorkbench
from .ui import DEFAULT_PRETRAINED_CKPT, WorkbenchDock
from .sam_preview import DEFAULT_SAM_MODEL


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="LSA-DL v2 3D U-Net 标注工作台（不加载旧 RF 流程）")
    p.add_argument("--full-root", required=True)
    p.add_argument("--workspace", required=True)
    p.add_argument("--preview-root", default=None)
    p.add_argument("--channel", default="ch0", help="当前单个分割任务的输入通道；首版不静默合并多通道")
    p.add_argument("--sample-id", default=None)
    p.add_argument("--spacing", nargs=3, type=float, metavar=("Z", "Y", "X"), default=None)
    p.add_argument("--shared-grid", action="store_true")
    p.add_argument("--block-zyx", nargs=3, type=int, default=(32, 512, 512))
    p.add_argument("--count", type=int, default=9, help="初始画布 ROI 槽位（默认 9；可设 3 先做小闭环）")
    p.add_argument("--pretrained-ckpt", default=DEFAULT_PRETRAINED_CKPT)
    p.add_argument("--init-mode", choices=["scratch", "pretrained"], default="pretrained")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--patches-per-roi", type=int, default=None, help="每个 ROI 每轮随机摘取的稀疏标注 patch 数（默认 8）")
    p.add_argument("--reselect-canvas", action="store_true", help="按改进后的组织评分重新自动选满当前画布槽位；旧 ROI 标注/参考仍保留")
    p.add_argument("--sam-model", default=DEFAULT_SAM_MODEL, help="SAM 框选预览的 micro-SAM 模型（默认 vit_b_lm；vit_t_lm 更快）")
    p.add_argument("--sam-device", choices=["auto", "cpu", "cuda"], default="auto", help="SAM 预览设备（默认 auto）")
    p.add_argument("--sam-checkpoint", default=None, help="可选：本地 micro-SAM checkpoint 路径")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    full = Path(args.full_root); workspace = Path(args.workspace)
    has_state = (workspace / "lsa_dl" / "state.json").is_file()
    if args.spacing is None and not has_state:
        raise SystemExit("v2 新工作区需要显式 --spacing Z Y X 并加 --shared-grid；不猜物理间距。")
    if args.spacing is not None and not args.shared_grid:
        raise SystemExit("v2 首版只支持单个输入通道的轴对齐网格，请显式给 --shared-grid。")
    zpath = full / f"{args.channel}.zarr" / "0"
    try:
        shape = tuple(int(v) for v in zarr.open_array(str(zpath), mode="r").shape)
    except Exception as exc:
        raise SystemExit(f"无法读取原图 {zpath}: {exc}")
    if len(shape) != 3:
        raise SystemExit(f"原图必须为 3D z,y,x：{shape}")
    grid = None
    if args.spacing is not None:
        spacing = tuple(float(v) for v in args.spacing)
        grid = GridConfig(
            sample_id=str(args.sample_id or full.name), full_shape_zyx=shape,
            block_shape_zyx=tuple(int(v) for v in args.block_zyx), spacing_zyx_um=spacing,
            channels=(args.channel,), channel_transforms={args.channel: default_transform(spacing)},
            halo_zyx=(0, 8, 8),
        )
    model_config = dict(DEFAULT_MODEL_CONFIG)
    if args.epochs:
        model_config["epochs"] = int(args.epochs)
    if args.patches_per_roi:
        model_config["patches_per_roi"] = int(args.patches_per_roi)
    wb = DeepWorkbench(workspace, full, channel=args.channel, grid=grid, model_config=model_config)
    if args.reselect_canvas:
        wb.initialize_from_overview(args.preview_root, count=args.count)
    try:
        import napari
        viewer = napari.Viewer(show=False)
        dock = WorkbenchDock(
            viewer, wb, preview_root=args.preview_root, slot_count=args.count,
            sam_model_type=args.sam_model,
            sam_device=None if args.sam_device == "auto" else args.sam_device,
            sam_checkpoint=args.sam_checkpoint,
            enable_runtime_log=True,
        )
        if args.pretrained_ckpt:
            dock.pretrained_edit.setText(args.pretrained_ckpt)
            idx = dock.init_combo.findData(args.init_mode)
            if idx >= 0:
                dock.init_combo.setCurrentIndex(idx)
        viewer.window.add_dock_widget(dock, name="LSA-DL · v2 3D U-Net 标注工作台", area="right")
        viewer.window._qt_window.show()
        try:
            from qtpy.QtWidgets import QApplication
            app = QApplication.instance()
            if app is not None:
                app.aboutToQuit.connect(lambda d=dock: d._trace("QApplication aboutToQuit"))
        except Exception:
            pass
        try:
            dock._trace("app main: entering napari.run()")
            napari.run()
            dock._trace("app main: napari.run() returned")
        finally:
            dock._trace("app main: leaving event loop")
    except Exception as exc:
        raise SystemExit(f"LSA-DL 启动失败：{exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
