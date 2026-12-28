"""LSA application entry: config validation, viewer creation and CLI."""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import zarr

from . import engine
from .core import DEFAULT_HALO_ZYX, LsaError, GridConfig, default_transform, grid_blocks
from .store import LsaStore


def _discover_channels(full_root: Path) -> tuple[str, ...]:
    names = []
    for path in sorted(full_root.iterdir()):
        if path.is_dir() and path.name.endswith(".zarr") and (path / "0").exists():
            names.append(path.name[: -len(".zarr")])
    if not names:
        raise LsaError("missing_channels", f"在 {full_root} 中未找到 */0 形式的原图通道数组。")
    return tuple(names)


def resolve_grid_from_args(
    *,
    sample_id: str,
    full_root: Path,
    channels: Sequence[str] | None = None,
    spacing: Sequence[float] | None = None,
    shared_grid: bool = False,
    block_shape: Sequence[int] = (32, 512, 512),
    halo_zyx: Sequence[int] = DEFAULT_HALO_ZYX,
    allow_independent: bool = False,
    config_path: Path | None = None,
    store_root: Path | None = None,
) -> GridConfig:
    """Resolve trusted spacing/transforms; never guess missing metadata.

    New workspaces need explicit ``--spacing`` + ``--shared-grid`` or a JSON
    config with per-channel transforms.  Existing LSA state resumes without
    retyping.  All channel shapes must be identical; otherwise alignment must
    be registered explicitly before using LSA.
    """
    full_root = Path(full_root)
    channels = tuple(str(c) for c in channels) if channels else _discover_channels(full_root)
    shapes: dict[str, tuple[int, int, int]] = {}
    for ch in channels:
        arr_path = full_root / f"{ch}.zarr" / "0"
        if not arr_path.exists():
            raise LsaError("missing_channel_array", f"找不到原图通道数组：{arr_path}")
        try:
            arr = zarr.open_array(str(arr_path), mode="r")
            shape = tuple(int(v) for v in arr.shape)
        except Exception as exc:
            raise LsaError("raw_open_failed", f"无法读取原图 {arr_path}：{exc}") from exc
        if len(shape) != 3:
            raise LsaError("raw_shape_invalid", f"通道 {ch} 必须是 3D (z,y,x)，得到 {shape}")
        shapes[ch] = shape  # type: ignore[assignment]
    first_shape = shapes[channels[0]]
    for ch in channels:
        if shapes[ch] != first_shape:
            raise LsaError(
                "channel_shape_mismatch",
                f"通道形状不一致：{ch}={shapes[ch]} vs {channels[0]}={first_shape}；LSA 不猜测旋转/错位通道的对齐。",
            )
    if config_path is not None:
        try:
            data = json.loads(Path(config_path).read_text(encoding="utf-8"))
        except Exception as exc:
            raise LsaError("config_read_failed", f"无法读取配置文件 {config_path}：{exc}") from exc
        cfg = dict(data.get("grid", data) if isinstance(data, dict) else {})
        transforms = cfg.get("channel_transforms")
        if not isinstance(transforms, dict):
            raise LsaError("missing_channel_transform", "配置文件缺少 channel_transforms；不会猜测。")
        cfg["sample_id"] = str(cfg.get("sample_id") or sample_id)
        cfg["full_shape_zyx"] = list(first_shape)
        cfg["channels"] = list(channels)
        cfg["allow_independent_block_training"] = bool(
            cfg.get("allow_independent_block_training", allow_independent) or allow_independent
        )
        cfg.setdefault("halo_zyx", list(halo_zyx))
        return GridConfig(
            sample_id=str(cfg["sample_id"]),
            full_shape_zyx=tuple(cfg["full_shape_zyx"]),
            block_shape_zyx=tuple(cfg.get("block_shape_zyx") or block_shape),
            spacing_zyx_um=tuple(cfg["spacing_zyx_um"]),
            channels=tuple(cfg["channels"]),
            channel_transforms={
                str(k): tuple(tuple(float(v) for v in row) for row in mat)
                for k, mat in transforms.items()
            },
            allow_independent_block_training=bool(cfg["allow_independent_block_training"]),
            halo_zyx=tuple(cfg.get("halo_zyx", halo_zyx)),
        )
    if spacing is not None:
        if not shared_grid:
            raise LsaError(
                "missing_channel_transform",
                "给了间距但没有可信通道变换：请加 --shared-grid 明确声明各通道共享同一轴对齐物理网格，"
                "或用 --config 提供每通道完整 channel_transforms；不会猜测通道对齐。",
            )
        spacing_t = tuple(float(v) for v in spacing)
        transform = default_transform(spacing_t)
        return GridConfig(
            sample_id=sample_id,
            full_shape_zyx=first_shape,  # type: ignore[arg-type]
            block_shape_zyx=tuple(int(v) for v in block_shape),  # type: ignore[arg-type]
            spacing_zyx_um=spacing_t,  # type: ignore[arg-type]
            channels=channels,
            channel_transforms={ch: transform for ch in channels},
            allow_independent_block_training=bool(allow_independent),
            halo_zyx=tuple(int(v) for v in halo_zyx),  # type: ignore[arg-type]
        )
    state_dir = Path(store_root) if store_root is not None else None
    if state_dir is not None and (state_dir / "state.json").is_file():
        grid = LsaStore(state_dir).grid
        if grid.full_shape_zyx != tuple(first_shape) or grid.channels != channels:
            raise LsaError(
                "workspace_mismatch",
                f"已有 LSA 工作区 {state_dir} 与当前原图不一致；请用 --config 重新初始化或换工作区。",
            )
        if allow_independent:
            grid = grid.with_allow_independent(True)
        return grid
    raise LsaError(
        "missing_spacing",
        "缺少可信间距/通道变换：新工作区请显式传 --spacing Z Y X um 且加 --shared-grid，"
        "或用 --config 提供含 spacing_zyx_um 与 channel_transforms 的 JSON。不会猜测。",
    )


def create_workspace_viewer(
    *, grid: GridConfig, workspace: Path, full_root: Path, preview_root: Path | None = None,
    encoder_ckpt: Path | None = None,
):
    import napari

    from .dock import LsaDock

    viewer = napari.Viewer(title=f"LSA · Lightseekr Annotator · {grid.sample_id}", ndisplay=2, show=True)
    dock = LsaDock(
        viewer, grid, workspace, full_root, preview_root=preview_root,
        encoder_ckpt=encoder_ckpt,
    )
    viewer.window.add_dock_widget(dock, name="LSA · Lightseekr Annotator", area="right")
    dock.initialize_shortcut()
    try:
        viewer.mouse_drag_callbacks.append(dock._viewer_mouse_drag_callback)
    except Exception:
        pass
    return viewer, dock


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="LSA (Lightseekr Annotator): block map -> local RF annotation/prediction -> oblique thick review -> save next with pinned model versions and guarded export."
    )
    parser.add_argument("--full-root", required=True, help="原图根目录（含 chX.zarr/0，3D z,y,x）")
    parser.add_argument("--workspace", required=True, help="标注工作区（例如旧 annotation_workspace）；LSA 状态在 <workspace>/lsa")
    parser.add_argument("--preview-root", default=None, help="可选：现成 overview 预览根目录（chX.zarr/0），只作地图底图")
    parser.add_argument("--sample-id", default=None, help="样本名，缺省取 full-root 目录名")
    parser.add_argument("--channels", nargs="+", default=None, help="通道名，缺省自动发现 full-root 下的 *.zarr/0")
    parser.add_argument("--spacing", nargs=3, type=float, metavar=("Z", "Y", "X"), default=None, help="物理间距 um；须显式给或来自已有状态/配置文件")
    parser.add_argument("--shared-grid", action="store_true", help="明确声明各通道共享同一轴对齐物理网格（配 --spacing）；不会猜测")
    parser.add_argument("--block-zyx", nargs=3, type=int, metavar=("Z", "Y", "X"), default=(32, 512, 512), help="块大小（体素，XY 网格与 Z 块层）")
    parser.add_argument("--halo-zyx", nargs=3, type=int, metavar=("Z", "Y", "X"), default=list(DEFAULT_HALO_ZYX), help="特征/预测扩展邻域体素（只写核心区）")
    parser.add_argument("--allow-independent-block-training", action="store_true", help="项目明确允许同通道不同块使用不同模型版本；默认禁止混版正式导出")
    parser.add_argument("--config", default=None, help="JSON 配置（spacing_zyx_um, channel_transforms 等）")
    parser.add_argument("--list-blocks", action="store_true", help="只列出块清单后退出，不启动 GUI")
    parser.add_argument("--export-reviewed", action="store_true", help="不开 GUI：按当前已审块正式导出；有阻塞不导出")
    parser.add_argument("--export-blocks", nargs="+", default=None, help="配合 --export-reviewed：只导出指定块")
    parser.add_argument("--export-out", default=None, help="配合 --export-reviewed：输出目录")
    parser.add_argument("--encoder-ckpt", default=None, help="可选：已有本地 Frozen Encoder 权重（LSM-FM unet_image_text_best.ckpt）；默认关闭，不会下载")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    full_root, workspace = Path(args.full_root), Path(args.workspace)
    store_root = workspace / "lsa"
    sample_id = args.sample_id or full_root.name or "sample"
    try:
        grid = resolve_grid_from_args(
            sample_id=sample_id, full_root=full_root, channels=args.channels,
            spacing=args.spacing, shared_grid=bool(args.shared_grid),
            block_shape=tuple(args.block_zyx), halo_zyx=tuple(args.halo_zyx),
            allow_independent=bool(args.allow_independent_block_training),
            config_path=Path(args.config) if args.config else None, store_root=store_root,
        )
    except LsaError as exc:
        print(f"LSA CONFIG ERROR [{exc.code}]: {exc.message}", file=sys.stderr)
        return 2
    if args.list_blocks:
        blocks = grid_blocks(grid)
        print(json.dumps({"grid": grid.as_dict(include_runtime=True), "n_blocks": len(blocks), "first_blocks": blocks[:5]}, ensure_ascii=False, indent=2))
        return 0
    if args.export_reviewed:
        store = LsaStore(store_root, grid)
        result = store.export_reviewed(
            args.export_blocks, out_dir=Path(args.export_out) if args.export_out else None,
            verify_raw=True, raw_reader=engine.export_raw_reader(store, full_root),
        )
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return 0 if result.get("ok") else 3
    try:
        import napari

        viewer, dock = create_workspace_viewer(
            grid=grid, workspace=workspace, full_root=full_root,
            preview_root=Path(args.preview_root) if args.preview_root else None,
            encoder_ckpt=Path(args.encoder_ckpt) if args.encoder_ckpt else None,
        )
    except Exception as exc:
        print(f"LSA START ERROR: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 1
    print(
        f"LSA started: sample={grid.sample_id} channels={grid.channels} grid={grid.grid_shape} "
        f"blocks={len(grid_blocks(grid))} workspace={store_root}",
        flush=True,
    )
    napari.run()
    return 0
