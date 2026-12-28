"""Headless first-round core of the v2 U-Net workbench.

Implements the three-block loop: sparse training annotations -> frozen snapshot
-> U-Net version -> full 3D prediction -> confirmed reference revision ->
new version -> 3D comparison -> rollback with drafts.  Rendering/UI is separate.
Legacy LSA/RF modules are not imported or modified by this workflow.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import zarr

from ..lsa.core import (
    GridConfig, LsaError, bbox_shape, expand_bounds, grid_config_from_dict,
    parse_block_id, sha256_array, spec_for_indices,
)

DEFAULT_MODEL_CONFIG = {
    "channels": [32, 64, 128, 256, 512],
    "strides": [2, 2, 2, 1],
    "num_res_units": 2,
    "norm": "BATCH",
    "lr": 3e-4,
    "weight_decay": 1e-5,
    "threshold": 0.5,
    "loss": "slice_active_focal_dice_v2",
    "patch_zyx": [32, 64, 64],
    "patches_per_roi": 16,
    "augment": True,
    "upsample_mode": "interpolate_conv",
    # Extra Z-continuity prior (not in the CLDN1 guide): with our pretrained
    # 3D U-Net / sparse layer coverage it suppresses whole-slice false-positive
    # bands in unactivated Z gaps. 0.3 worked best on the real v0011 labels.
    "z_smooth_weight": 0.3,
    # Protocol 2: keep inference geometry identical to the 32-slice training
    # patches.  Protocol 1's experimental reflect-16/full-Z context was found
    # to contaminate otherwise-correct interior boundary slices; old version
    # metadata lacking protocol_version is migrated to these protocol-2
    # defaults on its next prediction refresh.
    "inference_protocol_version": 2,
    "inference_context_pad_zyx": [0, 0, 0],
    "inference_context_mode": "reflect",
    "inference_full_z_window": False,
    "inference_bn_mode": "batch",
    "epochs": 120,
    "seed": 100,
}
LABEL_IGNORE, LABEL_POSITIVE, LABEL_NEGATIVE = 0, 1, 2


class WorkbenchError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)


class TrainingCancelled(RuntimeError):
    pass


def _atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{uuid.uuid4().hex[:8]}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _write_array(path: Path, arr: np.ndarray, *, chunks=None) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    za = zarr.open_array(str(path), mode="w", shape=arr.shape, chunks=chunks or arr.shape, dtype=arr.dtype)
    za[:] = arr


def _read_array(path: Path, shape=None, dtype=None) -> np.ndarray | None:
    if not path.exists():
        return None
    try:
        arr = np.array(zarr.open_array(str(path), mode="r")[:], copy=True)
    except Exception:
        return None
    if shape is not None and tuple(arr.shape) != tuple(shape):
        return None
    if dtype is not None:
        arr = arr.astype(dtype, copy=False)
    return arr


class DeepWorkbench:
    """Stable-ID store + local U-Net training/prediction/reference/version logic.

    No Qt code.  All state lives under ``workspace/<root_name>`` so the legacy
    ``lsa`` state and original annotation files remain untouched.
    """

    def __init__(
        self, workspace: Path | str, full_root: Path | str, *,
        channel: str = "ch0", root_name: str = "lsa_dl",
        grid: GridConfig | None = None, model_config: Mapping[str, Any] | None = None,
        device: str | None = None,
    ):
        self.workspace = Path(workspace)
        self.full_root = Path(full_root)
        self.root = self.workspace / root_name
        self.channel = str(channel)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "working" / "annotations").mkdir(parents=True, exist_ok=True)
        (self.root / "versions").mkdir(exist_ok=True)
        (self.root / "references").mkdir(exist_ok=True)
        (self.root / "drafts").mkdir(exist_ok=True)
        self.state_path = self.root / "state.json"
        self.state = json.loads(self.state_path.read_text(encoding="utf-8")) if self.state_path.exists() else {}
        if grid is not None:
            if self.state.get("grid") and self.state["grid"] != grid.as_dict(include_runtime=False):
                raise WorkbenchError("grid_mismatch", "已有深度学习工作区网格与请求不一致。")
            self.grid = grid
        elif self.state.get("grid"):
            self.grid = grid_config_from_dict(self.state["grid"])
        else:
            # Caller normally passes the project GridConfig; this fallback is
            # intentionally strict (no guessed spacing).
            raise WorkbenchError("grid_required", "首次创建工作台必须传入可信 GridConfig。")
        self.state.setdefault("schema", 2)
        self.state.setdefault("channel", self.channel)
        self.state.setdefault("grid", self.grid.as_dict(include_runtime=False))
        self.state.setdefault("rois", {})
        self.state.setdefault("versions", {})
        self.state.setdefault("active_version", None)
        self.state.setdefault("references", {})
        self.state.setdefault("drafts", [])
        self.state.setdefault("canvas", [])
        self.model_config = copy.deepcopy(DEFAULT_MODEL_CONFIG)
        self.model_config.update(dict(model_config or {}))
        self.device = device
        self._task_lock = threading.RLock()
        self._active_task: TrainingTask | None = None
        self._save_state()

    def _save_state(self) -> None:
        _atomic_json(self.state_path, self.state)

    # ---------------------------------------------------------------- ROIs
    def add_roi(self, block_id: str) -> dict[str, Any]:
        parsed = parse_block_id(block_id)
        if parsed is None:
            raise WorkbenchError("invalid_block_id", f"非法块 ID：{block_id}")
        spec = spec_for_indices(self.grid, parsed)
        if spec is None:
            raise WorkbenchError("unknown_block", f"块不在当前网格：{block_id}")
        rec = self.state["rois"].setdefault(block_id, {
            "roi_id": block_id, "block_id": block_id, "block_indices_zyx": list(parsed),
            "core_bbox_zyx": spec["core_bbox_zyx"],
            "expanded_bbox_zyx": expand_bounds(tuple(tuple(v) for v in spec["core_bbox_zyx"]), self.grid.halo_zyx, self.grid.full_shape_zyx),
            "channel": self.channel,
        })
        self._save_state()
        return rec

    def annotation_path(self, roi_id: str) -> Path:
        return self.root / "working" / "annotations" / f"{roi_id}.zarr"

    def get_annotations(self, roi_id: str) -> np.ndarray:
        rec = self._require_roi(roi_id)
        shape = bbox_shape(rec["core_bbox_zyx"])
        arr = _read_array(self.annotation_path(roi_id), shape, np.uint8)
        return arr if arr is not None else np.zeros(shape, dtype=np.uint8)

    def set_annotations(self, roi_id: str, arr: np.ndarray) -> None:
        rec = self._require_roi(roi_id)
        shape = bbox_shape(rec["core_bbox_zyx"])
        a = np.asarray(arr)
        if tuple(a.shape) != tuple(shape) or a.dtype != np.uint8 or np.any(~np.isin(a, [0, 1, 2])):
            raise WorkbenchError("annotation_invalid", "训练标注必须是 core 形状 uint8，值仅 0未标注/1阳性/2阴性。")
        _write_array(self.annotation_path(roi_id), a)
        rec["annotation_sha256"] = sha256_array(a)

    def _require_roi(self, roi_id: str) -> dict[str, Any]:
        rec = self.state["rois"].get(roi_id)
        if rec is None:
            raise WorkbenchError("unknown_roi", f"未加入画布/任务的有效 ROI：{roi_id}")
        return rec

    def archive_roi_annotation(self, roi_id: str) -> None:
        """Move-out does not delete annotations; only remove from current slots."""
        rec = self.state["rois"].get(roi_id)
        if rec is not None:
            rec["displayed"] = False
            self._save_state()

    # ------------------------------------------------------------- canvas slots
    def _set_display_flags(self) -> None:
        visible = {r for r in self.state.get("canvas", []) if r}
        for rid, rec in self.state["rois"].items():
            rec["displayed"] = rid in visible

    def initialize_canvas(self, roi_ids: Sequence[str]) -> list[str | None]:
        """Set the visible canvas slots; existing off-canvas ROIs stay saved."""
        canvas: list[str | None] = []
        for rid in roi_ids:
            rid = str(rid)
            if rid in canvas:
                raise WorkbenchError("duplicate_roi", "画布不能重复显示同一 ROI。")
            self.add_roi(rid)
            canvas.append(rid)
        self.state["canvas"] = canvas
        self._set_display_flags()
        self._save_state()
        return list(canvas)

    def replace_slot(self, slot: int, new_roi_id: str) -> dict[str, Any]:
        """Replace one canvas slot; never delete old annotation/reference/version."""
        canvas = list(self.state.get("canvas", []))
        if slot < 0 or slot >= len(canvas):
            raise WorkbenchError("invalid_slot", f"槽位越界：{slot}")
        old = canvas[slot]
        new = str(new_roi_id)
        if new == old:
            raise WorkbenchError("duplicate_roi", "不能把同一 ROI 替换回同一个槽位。")
        if new in canvas:
            raise WorkbenchError("duplicate_roi", "候选 ROI 已在画布中，拒绝重复。")
        self.add_roi(new)
        overlap = None
        newrec = self._require_roi(new)
        for other in canvas:
            if not other or other == old:
                continue
            ov = self._overlap_fraction(newrec["core_bbox_zyx"], self._require_roi(other)["core_bbox_zyx"])
            if ov >= 0.999:
                raise WorkbenchError("duplicate_overlap", f"候选 {new} 与已显示 ROI {other} 重叠。")
            if ov > 0:
                overlap = {"roi_id": other, "fraction": ov}
        canvas[slot] = new
        self.state["canvas"] = canvas
        self._set_display_flags()
        self._save_state()
        return {"slot": slot, "old_roi_id": old, "roi_id": new, "overlap_warning": overlap}

    def move_out_slot(self, slot: int) -> str | None:
        canvas = list(self.state.get("canvas", []))
        if slot < 0 or slot >= len(canvas):
            raise WorkbenchError("invalid_slot", f"槽位越界：{slot}")
        old = canvas[slot]
        canvas[slot] = None
        self.state["canvas"] = canvas
        self._set_display_flags()
        self._save_state()
        return old

    def restore_saved_roi(self, roi_id: str, slot: int | None = None) -> int:
        """Restore an off-canvas saved ROI into a free slot (or appended free slot)."""
        rec = self.state["rois"].get(roi_id)
        if rec is None:
            raise WorkbenchError("unknown_roi", f"未保存的 ROI：{roi_id}")
        canvas = list(self.state.get("canvas", []))
        if roi_id in canvas:
            raise WorkbenchError("duplicate_roi", "ROI 已在画布中。")
        if slot is None:
            slot = next((i for i, x in enumerate(canvas) if x is None), None)
            if slot is None:
                slot = len(canvas)
                canvas.append(None)
        elif slot < 0:
            raise WorkbenchError("invalid_slot", "槽位必须非负。")
        elif slot >= len(canvas):
            while len(canvas) <= slot:
                canvas.append(None)
        elif canvas[slot] is not None:
            raise WorkbenchError("slot_occupied", f"槽位 {slot} 已有 ROI。")
        for other in canvas:
            if other:
                ov = self._overlap_fraction(rec["core_bbox_zyx"], self._require_roi(other)["core_bbox_zyx"])
                if ov >= 0.999:
                    raise WorkbenchError("duplicate_overlap", f"ROI {roi_id} 与已显示 ROI {other} 重复。")
        canvas[slot] = roi_id
        self.state["canvas"] = canvas
        self._set_display_flags()
        self._save_state()
        return slot

    @staticmethod
    def _overlap_fraction(a: Sequence[Sequence[int]], b: Sequence[Sequence[int]]) -> float:
        va = 1.0
        vb = 1.0
        inter = 1.0
        for (a0, a1), (b0, b1) in zip(a, b):
            va *= max(0, a1 - a0); vb *= max(0, b1 - b0)
            inter *= max(0, min(a1, b1) - max(a0, b0))
        return float(inter / max(1, min(va, vb)))

    def initialize_from_overview(self, preview_root: str | Path | None, *, count: int = 3) -> dict[str, Any]:
        from .selection import select_dispersed_rois
        result = select_dispersed_rois(self.grid, preview_root, self.channel, count=count)
        ids = [r["block_id"] for r in result["selected"]]
        canvas = self.initialize_canvas(ids)
        while len(canvas) < count:
            canvas.append(None)
        self.state["canvas"] = canvas
        self._save_state()
        return {"selected": result, "canvas": list(canvas)}

    # ------------------------------------------------------------- versions
    def _version_dir(self, version: str) -> Path:
        if version not in self.state["versions"]:
            raise WorkbenchError("unknown_version", f"未知模型版本：{version}")
        return self.root / "versions" / version

    def _next_version_id(self) -> str:
        n = 0
        for vid in self.state["versions"]:
            try:
                n = max(n, int(str(vid).lstrip("v")))
            except ValueError:
                pass
        return f"v{n + 1:04d}"

    @staticmethod
    def _model_from_config(model_config: Mapping[str, Any], *, device: str):
        try:
            import torch
            from monai.networks.nets import Unet
        except Exception as exc:  # pragma: no cover
            raise WorkbenchError("dependencies_missing", f"需要 PyTorch/MONAI：{exc}") from exc
        arch = model_config.get("arch", model_config)
        model = Unet(
            spatial_dims=3, in_channels=1, out_channels=1,
            channels=tuple(int(v) for v in arch.get("channels", DEFAULT_MODEL_CONFIG["channels"])),
            strides=tuple(int(v) for v in arch.get("strides", DEFAULT_MODEL_CONFIG["strides"])),
            num_res_units=int(arch.get("num_res_units", 2)),
            norm=str(arch.get("norm", "BATCH")),
        )
        upsample_mode = str(model_config.get("upsample_mode", "transposed"))
        if upsample_mode not in ("transposed", "interpolate_conv"):
            raise WorkbenchError("invalid_upsample_mode", f"不支持的解码器上采样方式：{upsample_mode}")
        if upsample_mode == "interpolate_conv":
            # MONAI's default 3D decoder uses strided ConvTranspose3d.  With
            # sparse supervision its 3x3x3/stride-2 upsampling produces a
            # strong odd/even Z checkerboard (even on a constant input).
            # Keep the same parameter names/shapes for checkpoint
            # compatibility, but perform trilinear resize + regular Conv3d.
            # The transposed-conv weights are interpreted as a standard conv
            # for warm-starting; training adapts the new decoder.
            import torch
            import torch.nn.functional as F

            class InterpolateConvTranspose3d(torch.nn.ConvTranspose3d):
                is_interpolate_conv_upsample = True

                def forward(self, input, output_size=None):
                    x = input
                    if any(int(s) != 1 for s in self.stride):
                        x = F.interpolate(x, scale_factor=self.stride, mode="trilinear", align_corners=False)
                    # (in, out, kz, ky, kx) -> standard conv weights
                    w = self.weight.transpose(0, 1).flip(dims=(2, 3, 4))
                    pad = tuple(((int(k) - 1) * int(d)) // 2 for k, d in zip(self.kernel_size, self.dilation))
                    return F.conv3d(
                        x, w, self.bias, stride=1, padding=pad,
                        dilation=self.dilation, groups=self.groups,
                    )

            def replace_up_convs(module) -> None:
                for name, child in list(module.named_children()):
                    if type(child) is torch.nn.ConvTranspose3d:
                        if int(child.groups) != 1:
                            raise WorkbenchError("upsample_unsupported", "上采样转换只支持 groups=1 的 3D U-Net。")
                        replacement = InterpolateConvTranspose3d(
                            child.in_channels, child.out_channels, child.kernel_size,
                            stride=child.stride, padding=child.padding,
                            output_padding=child.output_padding, dilation=child.dilation,
                            groups=child.groups, bias=child.bias is not None,
                        )
                        with torch.no_grad():
                            replacement.weight.copy_(child.weight)
                            if child.bias is not None and replacement.bias is not None:
                                replacement.bias.copy_(child.bias)
                        setattr(module, name, replacement)
                    else:
                        replace_up_convs(child)

            replace_up_convs(model)
        return model.to(device)

    @staticmethod
    def _load_checkpoint_state(path: Path) -> Mapping[str, Any]:
        import torch
        try:
            ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        except Exception as exc:
            raise WorkbenchError("weights_unreadable", f"权重无法读取：{exc}") from exc
        if not isinstance(ckpt, dict):
            raise WorkbenchError("weights_invalid", "权重格式不支持。")
        return ckpt

    def _initialize_model(self, init_mode: str, pretrained_path: str | Path | None, device: str):
        if init_mode not in ("scratch", "pretrained"):
            raise WorkbenchError("invalid_init_mode", "初始化方式只能是 scratch 或 pretrained。")
        torch = __import__("torch")
        model = self._model_from_config(self.model_config, device=device)
        info: dict[str, Any] = {"init_mode": init_mode, "pretrained_path": str(pretrained_path) if pretrained_path else None}
        if init_mode == "scratch":
            info.update({"kept": [], "dropped": [], "missing": [], "newly_initialized": ["全部网络参数（随机初始化）"]})
            return model, info
        if not pretrained_path or not Path(pretrained_path).is_file():
            raise WorkbenchError("pretrained_missing", "预训练权重不存在；请提供本地 checkpoint，或改用从零训练。")
        ckpt = self._load_checkpoint_state(Path(pretrained_path))
        sd = ckpt.get("state_dict", ckpt)
        if not isinstance(sd, Mapping):
            raise WorkbenchError("weights_invalid", "预训练 checkpoint 无 state_dict。")
        mapped = {k[len("student_encoder."):]: v for k, v in sd.items() if k.startswith("student_encoder.")}
        if not mapped:
            raise WorkbenchError("pretrained_incompatible", "预训练权重不是 LSM-FM student_encoder checkpoint，未加载。")
        target = model.state_dict()
        # Interpolation+conv upsampling is not equivalent to the foundation's
        # transposed-conv upsampling.  Do not reinterpret those learned kernels
        # as regular-conv kernels (the very source of the slice-parity bias);
        # start just the upsampling convs from their Kaiming initialization.
        reinit_upsample: set[str] = set()
        for mod_name, mod in model.named_modules():
            if getattr(mod, "is_interpolate_conv_upsample", False):
                for suffix in ("weight", "bias"):
                    key = f"{mod_name}.{suffix}"
                    if key in target:
                        reinit_upsample.add(key)
        safe, dropped, unexpected = {}, [], []
        for k, v in mapped.items():
            tk = k
            if tk not in target:
                unexpected.append(tk)
                continue
            if tk in reinit_upsample:
                dropped.append({
                    "key": tk, "checkpoint_shape": list(v.shape), "model_shape": list(target[tk].shape),
                    "reason": "upsampling changed to interpolation+conv; upsampling conv reinitialized",
                })
                continue
            if tuple(v.shape) != tuple(target[tk].shape):
                if tk.startswith("model.2."):
                    dropped.append({"key": tk, "checkpoint_shape": list(v.shape), "model_shape": list(target[tk].shape), "reason": "segmentation head reinitialized"})
                else:
                    raise WorkbenchError("pretrained_incompatible", f"预训练权重与分割网络不匹配：{tk} {tuple(v.shape)} vs {tuple(target[tk].shape)}")
                continue
            safe[tk] = v
        if unexpected:
            raise WorkbenchError("pretrained_incompatible", f"预训练权重含未匹配参数：{unexpected[:3]}")
        missing = [k for k in target if k not in safe]
        missing_non_head = [k for k in missing if not k.startswith("model.2.") and k not in reinit_upsample]
        if missing_non_head:
            raise WorkbenchError("pretrained_incompatible", f"预训练缺少网络参数，未加载：{missing_non_head[:3]}")
        model.load_state_dict(safe, strict=False)
        info.update({
            "kept": sorted(safe), "dropped": dropped, "missing": missing,
            "newly_initialized": sorted(set([x["key"] for x in dropped] + missing)),
            "reinitialized_upsample": sorted(reinit_upsample),
        })
        return model, info

    @staticmethod
    def _read_raw_core(full_root: Path, channel: str, bounds: Sequence[Sequence[int]]) -> np.ndarray:
        path = Path(full_root) / f"{channel}.zarr" / "0"
        try:
            arr = zarr.open_array(str(path), mode="r")
            (z0, z1), (y0, y1), (x0, x1) = bounds
            return np.array(arr[z0:z1, y0:y1, x0:x1], copy=True)
        except Exception as exc:
            raise WorkbenchError("raw_read_failed", f"无法读取原图 {channel}：{exc}") from exc

    @staticmethod
    def _normalize_volume(raw: np.ndarray) -> np.ndarray:
        x = np.asarray(raw, dtype=np.float32)
        finite = x[np.isfinite(x)]
        if finite.size == 0:
            raise WorkbenchError("raw_invalid", "原图块为空或含非有限值。")
        lo, hi = np.percentile(finite, (1.0, 99.0))
        if not np.isfinite(hi) or hi <= lo:
            hi = float(lo) + 1.0
        return np.clip((x - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _architecture_signature(model_config: Mapping[str, Any]) -> str:
        arch = model_config.get("arch", model_config)
        payload = {
            "channels": [int(v) for v in arch.get("channels", DEFAULT_MODEL_CONFIG["channels"])],
            "strides": [int(v) for v in arch.get("strides", DEFAULT_MODEL_CONFIG["strides"])],
            "num_res_units": int(arch.get("num_res_units", 2)),
            "norm": str(arch.get("norm", "BATCH")),
            "upsample_mode": str(model_config.get("upsample_mode", "transposed")),
        }
        return json.dumps(payload, sort_keys=True)

    @staticmethod
    def _pick_sparse_anchor(pos: np.ndarray, neg: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Pick a labeled voxel, balancing positive and negative strokes."""
        if len(pos) and len(neg):
            pts = pos if float(rng.random()) < 0.5 else neg
        elif len(pos):
            pts = pos
        else:
            pts = neg
        return pts[int(rng.integers(0, len(pts)))]

    @staticmethod
    def _augment_sparse_patch(
        x: np.ndarray, y: np.ndarray, rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Cheap, label-preserving microscopy augmentation for sparse strokes."""
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y, dtype=np.uint8)
        if float(rng.random()) < 0.5:
            x = np.flip(x, axis=-1)
            y = np.flip(y, axis=-1)
        if float(rng.random()) < 0.5:
            x = np.flip(x, axis=-2)
            y = np.flip(y, axis=-2)
        turns = int(rng.integers(0, 4))
        if turns:
            x = np.rot90(x, turns, axes=(-2, -1))
            y = np.rot90(y, turns, axes=(-2, -1))
        if float(rng.random()) < 0.5:
            scale = float(rng.uniform(0.95, 1.05))
            shift = float(rng.uniform(-0.02, 0.02))
            x = np.clip(x * scale + shift, 0.0, 1.0)
        return np.ascontiguousarray(x, dtype=np.float32), np.ascontiguousarray(y, dtype=np.uint8)

    @classmethod
    def _crop_sparse_patch(
        cls, raw: np.ndarray, labels: np.ndarray,
        positive_anchors: np.ndarray, *,
        wanted: tuple[int, int, int], factor: int,
        rng: np.random.Generator, augment: bool,
        active_slices: np.ndarray | None = None,
        fg_probability: float = 0.7,
    ):
        """Sparse-patch crop: 70% around label-1, else fully random (V2 practice)."""
        shape = labels.shape
        use_positive = len(positive_anchors) > 0 and float(rng.random()) < float(fg_probability)
        anchor = (positive_anchors[int(rng.integers(0, len(positive_anchors)))]
                  if use_positive else None)
        bounds = []
        for axis, want in enumerate(wanted):
            n = int(shape[axis])
            # Scale patch down for small synthetic volumes but keep dimensions
            # divisible by the network's total stride.
            p = max(factor, min(n, int(want)))
            p = min(n, max(factor, (p // factor) * factor))
            if p > n:
                p = n
            if anchor is not None:
                base = int(anchor[axis]) - p // 2
                if p < n:
                    jitter = max(1, p // 4)
                    base += int(rng.integers(-jitter, jitter + 1))
                start = int(np.clip(base, 0, max(0, n - p)))
            else:
                start = int(rng.integers(0, max(0, n - p) + 1))
            bounds.append((start, start + p))
        if any((b - a) % factor != 0 for a, b in bounds):
            bounds = [(0, min(int(n), (int(n) // factor) * factor)) for n in shape]
        sl = tuple(slice(a, b) for a, b in bounds)
        x = np.array(raw[sl], dtype=np.float32, copy=True)
        y = np.array(labels[sl], dtype=np.uint8, copy=True)
        layer_weight = None
        if active_slices is not None:
            z0, z1 = bounds[0]
            layer_active = np.asarray(active_slices[z0:z1], dtype=np.float32)
            layer_weight = np.broadcast_to(layer_active[:, None, None], y.shape).copy()
        if augment:
            x, y = cls._augment_sparse_patch(x, y, rng)
        if layer_weight is not None:
            return x, y, layer_weight
        return x, y

    def train_version(
        self, *, init_mode: str = "scratch", pretrained_path: str | Path | None = None,
        epochs: int | None = None, progress: Callable[[dict[str, Any]], None] | None = None,
        cancel_event: threading.Event | None = None, learning_rate: float | None = None,
        patches_per_roi: int | None = None,
        seed: int | None = None,
        annotation_snapshot: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Train one immutable version from a frozen snapshot of all annotations."""
        import torch
        import torch.nn.functional as F

        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        epochs = int(epochs if epochs is not None else self.model_config.get("epochs", 40))
        if epochs < 1:
            raise WorkbenchError("invalid_epochs", "epochs 必须 ≥1。")
        patches_per_roi = int(
            patches_per_roi if patches_per_roi is not None
            else self.model_config.get("patches_per_roi", 1)
        )
        if patches_per_roi < 1:
            raise WorkbenchError("invalid_patches_per_roi", "每个 ROI 每轮的 patch 数必须 ≥1。")
        augment = bool(self.model_config.get("augment", True))
        z_smooth_weight = float(self.model_config.get("z_smooth_weight", 0.0))
        seed = int(seed if seed is not None else self.model_config.get("seed", 100))
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); np.random.seed(seed)
        version = self._next_version_id()
        parent = self.state.get("active_version")
        branch_of = None
        warm_start = None
        parent_meta: dict[str, Any] = {}
        if parent:
            parent_meta = self.state["versions"].get(parent) or {}
            parent_init = (parent_meta.get("init") or {}).get("init_mode")
            architectures_match = (
                self._architecture_signature(parent_meta.get("model_config") or {})
                == self._architecture_signature(self.model_config)
            )
            if parent_init and parent_init != init_mode:
                # Switching initialization starts a new branch; old versions
                # and annotations remain intact.
                branch_of = parent
                parent = None
            elif parent_init == init_mode and architectures_match:
                warm_start = parent
        tmp_dir = self.root / "versions" / f".tmp-{version}-{uuid.uuid4().hex[:6]}"
        (tmp_dir / "annotations").mkdir(parents=True, exist_ok=True)
        (tmp_dir / "predictions").mkdir(exist_ok=True)
        snapshot_meta: list[dict[str, str]] = []
        arrays: dict[str, np.ndarray] = {}
        for roi in sorted(self.state["rois"]):
            if annotation_snapshot is not None:
                arr = np.asarray(annotation_snapshot.get(roi, np.zeros(bbox_shape(self._require_roi(roi)["core_bbox_zyx"]), dtype=np.uint8)))
            else:
                arr = self.get_annotations(roi)
            if not np.any(arr > 0):
                continue
            arrays[roi] = arr
            digest = sha256_array(arr)
            _write_array(tmp_dir / "annotations" / f"{roi}.zarr", arr, chunks=None)
            snapshot_meta.append({"roi_id": roi, "sha256": digest, "positive": int((arr == 1).sum()), "negative": int((arr == 2).sum())})
        if not arrays:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise WorkbenchError("no_annotations", "没有任何有效训练标注；先画至少一笔阳性=1，激活层中的未涂 0 会自动作为背景。")
        classes = {int(v) for a in arrays.values() for v in np.unique(a)}
        if 1 not in classes:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise WorkbenchError(
                "need_positive",
                "训练至少需要一笔阳性=1 标注；已激活层里的未涂 0 会自动作为背景，无需另外画阴性。",
            )
        try:
            if warm_start is not None:
                # Same branch: fine-tune the active model instead of reloading
                # the foundation checkpoint/random initialization every click.
                model = self._model_from_config(self.model_config, device=dev)
                try:
                    ckpt = torch.load(
                        str(self._version_dir(warm_start) / str(parent_meta.get("weights_file", "model.pt"))),
                        map_location="cpu", weights_only=False,
                    )
                    model.load_state_dict(ckpt["model_state"], strict=True)
                except Exception as exc:
                    raise WorkbenchError("warm_start_failed", f"当前版本权重加载失败，未创建新版本：{exc}") from exc
                init_info = copy.deepcopy(parent_meta.get("init") or {})
                init_info.update({
                    "init_mode": init_mode,
                    "pretrained_path": str(pretrained_path) if pretrained_path else None,
                    "resumed_from": warm_start,
                    "resume_mode": "parent_weights_strict",
                })
            else:
                model, init_info = self._initialize_model(init_mode, pretrained_path, dev)
                if parent is not None and not architectures_match:
                    # Keep the lineage/rollback parent, but do not reinterpret
                    # weights from a different (legacy transposed-conv) decoder.
                    init_info["architecture_reset_from"] = parent
                    init_info["resumed_from"] = None
        except Exception:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise
        lr = float(learning_rate if learning_rate is not None else self.model_config.get("lr", 3e-4))
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(self.model_config.get("weight_decay", 1e-5)))
        rng = np.random.default_rng(seed)
        raw_norm: dict[str, np.ndarray] = {}
        for roi in arrays:
            rec = self._require_roi(roi)
            raw_norm[roi] = self._normalize_volume(self._read_raw_core(self.full_root, self.channel, rec["core_bbox_zyx"]))
        positive_anchors = {roi: np.argwhere(arr == 1) for roi, arr in arrays.items()}
        active_slices = {roi: np.any(arr > 0, axis=(1, 2)) for roi, arr in arrays.items()}
        factor = int(np.prod([int(s) for s in self.model_config.get("strides", DEFAULT_MODEL_CONFIG["strides"])]))
        wanted = tuple(int(v) for v in self.model_config.get("patch_zyx", DEFAULT_MODEL_CONFIG["patch_zyx"]))
        total_steps = 0
        try:
            for epoch in range(epochs):
                model.train()
                roi_order = list(arrays)
                rng.shuffle(roi_order)
                epoch_loss = 0.0
                steps = 0
                for roi in roi_order:
                    arr = arrays[roi]
                    raw = raw_norm[roi]
                    pos = positive_anchors[roi]
                    for _sample_i in range(patches_per_roi):
                        if cancel_event is not None and cancel_event.is_set():
                            raise TrainingCancelled()
                        x_np, y_np, w_np = self._crop_sparse_patch(
                            raw, arr, pos,
                            wanted=wanted, factor=factor, rng=rng, augment=augment,
                            active_slices=active_slices[roi],
                        )
                        x = torch.from_numpy(x_np)[None, None].to(dev)
                        y = torch.from_numpy(y_np)[None, None].to(dev)
                        w = torch.from_numpy(np.ascontiguousarray(w_np))[None, None].to(dev)
                        if float(w.sum().item()) <= 0:
                            continue
                        logits = model(x)
                        target = (y == 1).float()
                        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
                        # Slice-level sparse supervision (CLDN1 V2 practice):
                        # a z layer is active once it has ANY label 1/2, then
                        # every voxel in that layer is supervised (unpainted 0
                        # and hard-negative 2 are background).  Inactive layers
                        # have weight 0 (ignore).
                        p = torch.sigmoid(logits)
                        pt = torch.where(target.bool(), p, 1.0 - p)
                        focal_voxel = (1.0 - pt) ** 2 * bce
                        focal = (focal_voxel * w).sum() / w.sum().clamp_min(1.0)
                        inter = (p * target * w).sum()
                        denom = (p * w).sum() + (target * w).sum()
                        dice_loss = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
                        loss = 0.5 * focal + 0.5 * dice_loss
                        if z_smooth_weight > 0.0 and int(p.shape[2]) > 1:
                            # Optional unsupervised continuity prior: works on
                            # probability maps, also on inactive Z layers where
                            # no sparse-label loss exists.
                            z_smooth = ((p[:, :, 1:] - p[:, :, :-1]) ** 2).mean()
                            loss = loss + z_smooth_weight * z_smooth
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                        optimizer.step()
                        epoch_loss += float(loss.detach().item())
                        steps += 1
                        total_steps += 1
                if progress is not None:
                    progress({"phase": "train", "epoch": epoch + 1, "epochs": epochs, "steps": steps, "loss": epoch_loss / max(1, steps), "version": version})
            if total_steps == 0:
                raise WorkbenchError("no_labeled_patch", "采样没有覆盖到任何人工标注体素；未生成模型版本。")
            model.eval()
            weights_tmp = tmp_dir / "model.pt"
            torch.save({"schema": 2, "model_state": model.state_dict(), "model_config": copy.deepcopy(self.model_config), "threshold": float(self.model_config.get("threshold", 0.5))}, weights_tmp)
            meta = {
                "schema": 2, "version": version, "parent": parent, "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "branch_of": branch_of,
                "channel": self.channel, "init": init_info, "epochs": epochs, "seed": seed,
                "learning_rate": lr, "loss": self.model_config.get("loss"),
                "patches_per_roi": patches_per_roi,
                "model_config": {
                    **copy.deepcopy(self.model_config),
                    "epochs": epochs, "patches_per_roi": patches_per_roi, "lr": lr,
                }, "annotations": snapshot_meta,
                "annotation_snapshot_digest": hashlib.sha256(json.dumps(snapshot_meta, sort_keys=True).encode()).hexdigest(),
                "weights_file": "model.pt",
            }
            _atomic_json(tmp_dir / "meta.json", meta)
            final_dir = self.root / "versions" / version
            if final_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
                raise WorkbenchError("version_exists", "版本已存在，不能覆盖。")
            os.replace(tmp_dir, final_dir)
            self.state["versions"][version] = meta
            self.state["active_version"] = version
            self._save_state()
            if progress is not None:
                progress({"phase": "done", "epoch": epochs, "epochs": epochs, "version": version})
            return meta
        except TrainingCancelled:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise
        except Exception:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise
        finally:
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    def start_training(
        self, *, init_mode: str = "scratch", pretrained_path: str | Path | None = None,
        epochs: int | None = None, learning_rate: float | None = None,
        patches_per_roi: int | None = None,
        seed: int | None = None,
    ) -> "TrainingTask":
        """Freeze annotations synchronously, then train in one background thread.

        No second task may be started while one is running.  Editing the working
        annotations after this call cannot enter the frozen snapshot.
        """
        with self._task_lock:
            if self._active_task is not None and self._active_task.is_running():
                raise WorkbenchError("training_running", "已有训练任务正在运行；不能重复启动。")
            snapshot = {roi: self.get_annotations(roi) for roi in sorted(self.state["rois"])}
            active = [arr for arr in snapshot.values() if np.any(arr > 0)]
            if not active:
                raise WorkbenchError(
                    "no_annotations",
                    "当前没有有效训练标注。请先在「标注当前 ROI」的「DL 训练标注」层画至少一笔阳性=1（激活层中的未涂 0 自动作背景；2 为难负样本），再点训练。",
                )
            if not any(np.any(arr == 1) for arr in active):
                raise WorkbenchError(
                    "need_positive",
                    "训练至少需要一笔阳性=1 标注；已激活层里的未涂 0 会自动作为背景，无需另外画阴性。",
                )
            task = TrainingTask(
                self, init_mode=init_mode, pretrained_path=pretrained_path,
                epochs=epochs, learning_rate=learning_rate,
                patches_per_roi=patches_per_roi, seed=seed,
                annotation_snapshot=snapshot,
            )
            self._active_task = task
        task.start()
        return task

    def _load_model(self, version: str, device: str):
        import torch
        meta = self.state["versions"].get(version)
        if meta is None:
            raise WorkbenchError("unknown_version", f"未知模型版本：{version}")
        # Older versions predate explicit architecture flags; absent
        # upsample_mode means the original MONAI ConvTranspose decoder.
        model_cfg = meta.get("model_config") or self.model_config
        model = self._model_from_config(model_cfg, device=device)
        path = self._version_dir(version) / meta.get("weights_file", "model.pt")
        try:
            ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["model_state"], strict=True)
        except Exception as exc:
            raise WorkbenchError("version_corrupt", f"模型版本 {version} 无法加载：{exc}") from exc
        model.eval()
        return model

    @staticmethod
    def _inference_settings(model_config: Mapping[str, Any]) -> dict[str, Any]:
        protocol = int(model_config.get("inference_protocol_version", 0) or 0)
        # v0004-v0007 stored the experimental protocol-1 reflect16/full-depth
        # inference flags.  Those flags over-predicted interior slices near the
        # first boundary after re-training, so protocol<2 is migrated to the
        # training-matched window (no context padding, 32-slice Z window).
        if protocol < 2:
            pad_raw = [0, 0, 0]
            full_z_window = False
        else:
            pad_raw = model_config.get(
                "inference_context_pad_zyx",
                DEFAULT_MODEL_CONFIG["inference_context_pad_zyx"],
            )
            full_z_window = bool(model_config.get(
                "inference_full_z_window", DEFAULT_MODEL_CONFIG["inference_full_z_window"],
            ))
        pad = tuple(int(v) for v in pad_raw)
        if len(pad) != 3 or any(v < 0 for v in pad):
            raise WorkbenchError("invalid_inference_padding", "推理上下文 padding 必须是非负的 ZYX 三元组。")
        mode = str(model_config.get(
            "inference_context_mode", DEFAULT_MODEL_CONFIG["inference_context_mode"],
        ))
        if mode not in ("reflect", "symmetric", "edge"):
            raise WorkbenchError("invalid_inference_padding", f"不支持的推理 padding 模式：{mode}")
        bn_mode = str(model_config.get("inference_bn_mode", DEFAULT_MODEL_CONFIG["inference_bn_mode"]))
        if bn_mode not in ("batch", "running"):
            raise WorkbenchError("invalid_inference_bn_mode", f"不支持的 BatchNorm 推理模式：{bn_mode}")
        return {
            "protocol_version": 2,
            "context_pad_zyx": list(pad),
            "context_pad_mode": mode,
            "full_z_window": full_z_window,
            "window_zyx": [32, 64, 64],
            "overlap": 0.25,
            "blend": "gaussian",
            "threshold": float(model_config.get("threshold", 0.5)),
            "bn_inference_mode": bn_mode,
        }

    @staticmethod
    def _inference_settings_digest(settings: Mapping[str, Any]) -> str:
        return hashlib.sha256(json.dumps(dict(settings), sort_keys=True).encode()).hexdigest()

    def _prediction_sidecar(self, version: str, roi_id: str) -> Path:
        return self._version_dir(version) / "predictions" / f"{roi_id}.inference.json"

    def prediction_cache_current(self, version: str, roi_ids: Sequence[str] | None = None) -> bool:
        """Whether predictions exist and match the current inference settings."""
        meta = self.state.get("versions", {}).get(version)
        if meta is None:
            return False
        settings = self._inference_settings(meta.get("model_config") or self.model_config)
        digest = self._inference_settings_digest(settings)
        ids = list(self.state.get("canvas", []) if roi_ids is None else roi_ids)
        ids = [rid for rid in ids if rid]
        if not ids:
            return False
        for rid in ids:
            rec = self.state.get("rois", {}).get(rid)
            if rec is None:
                return False
            shape = list(bbox_shape(rec["core_bbox_zyx"]))
            if not (self._version_dir(version) / "predictions" / f"{rid}.zarr").exists():
                return False
            try:
                side = json.loads(self._prediction_sidecar(version, rid).read_text(encoding="utf-8"))
            except Exception:
                return False
            if side.get("settings_sha256") != digest or side.get("shape") != shape:
                return False
        return True

    def predict_roi(self, version: str, roi_id: str, *, device: str | None = None) -> Path:
        """Compute absolute full 3D prediction for core ROI; cache in version dir.

        Inference uses 32-slice Z windows (training-matched, protocol 2).  The
        model's BatchNorm layers use per-window batch statistics with frozen
        running moments by default: the running-stat eval mode was verified to
        produce far more background false positives than the mode the model
        was trained in.  The cache sidecar records these settings so an older
        cache is never mistaken for the new prediction.
        """
        import torch
        from monai.inferers import SlidingWindowInferer
        rec = self._require_roi(roi_id)
        out_path = self._version_dir(version) / "predictions" / f"{roi_id}.zarr"
        shape = bbox_shape(rec["core_bbox_zyx"])
        model_cfg = self.state["versions"].get(version, {}).get("model_config") or self.model_config
        settings = self._inference_settings(model_cfg)
        settings_digest = self._inference_settings_digest(settings)
        sidecar = self._prediction_sidecar(version, roi_id)
        if out_path.exists():
            try:
                old_side = json.loads(sidecar.read_text(encoding="utf-8"))
            except Exception:
                old_side = {}
            if (old_side.get("settings_sha256") == settings_digest
                    and old_side.get("shape") == list(shape)
                    and _read_array(out_path, shape, np.uint8) is not None):
                return out_path
        dev = device or self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = self._load_model(version, dev)
        if settings.get("bn_inference_mode", "batch") == "batch":
            # Use the same batch statistics as training (batch=1, patch/tile
            # 32x64x64) while freezing running stats so inference cannot drift.
            model.train()
            for module in model.modules():
                if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                    module.momentum = 0.0
        else:
            model.eval()
        raw = self._normalize_volume(self._read_raw_core(self.full_root, self.channel, rec["core_bbox_zyx"]))
        factor = int(np.prod([int(s) for s in model_cfg.get("strides", DEFAULT_MODEL_CONFIG["strides"])]))
        # Context padding is only an inference aid; the returned/cached array
        # is cropped back to exactly the original core.
        context = []
        for n, p in zip(shape, settings["context_pad_zyx"]):
            p = max(0, int(p))
            if settings["context_pad_mode"] in ("reflect", "symmetric"):
                p = min(p, max(0, int(n) - 1))
            context.append(p)
        if any(context):
            raw = np.pad(raw, [(p, p) for p in context], mode=settings["context_pad_mode"])
        pads = [0 if n % factor == 0 else factor - n % factor for n in raw.shape]
        if any(pads):
            raw = np.pad(raw, [(0, p) for p in pads], mode="edge")
        z, y, x = raw.shape
        z_window = z if settings["full_z_window"] else min(z, 32)
        win = (min(z, z_window), min(y, 64), min(x, 64))
        win = tuple(max(factor, (int(v) // factor) * factor) for v in win)
        inferer = SlidingWindowInferer(roi_size=win, sw_batch_size=1, overlap=0.25, mode="gaussian")
        try:
            with torch.inference_mode():
                probs = torch.sigmoid(inferer(torch.from_numpy(raw)[None, None].to(dev), model))
            pred = (probs[0, 0].detach().to("cpu").numpy() >= float(settings["threshold"])).astype(np.uint8)
            z0, y0, x0 = context
            pred = pred[z0 : z0 + shape[0], y0 : y0 + shape[1], x0 : x0 + shape[2]]
            _write_array(out_path, pred, chunks=(min(32, shape[0]), min(128, shape[1]), min(128, shape[2])))
            _atomic_json(sidecar, {
                "version": version, "roi_id": roi_id, "shape": list(shape),
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "settings_sha256": settings_digest, "settings": settings,
            })
        finally:
            del model
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        return out_path

    def get_prediction(self, version: str, roi_id: str) -> np.ndarray:
        rec = self._require_roi(roi_id)
        shape = bbox_shape(rec["core_bbox_zyx"])
        path = self._version_dir(version) / "predictions" / f"{roi_id}.zarr"
        arr = _read_array(path, shape, np.uint8)
        if arr is None:
            raise WorkbenchError("prediction_missing", f"{roi_id} 在 {version} 无完整 3D 预测；请先运行预测。")
        return arr

    # ------------------------------------------------------------ references
    def confirm_reference(self, roi_id: str, *, update: bool = False) -> dict[str, Any]:
        """Save current active version's full prediction as confirmed reference revision."""
        self._require_roi(roi_id)
        version = self.state.get("active_version")
        if not version:
            raise WorkbenchError("no_active_version", "尚无模型版本，不能确认参考 Mask。")
        pred = self.get_prediction(version, roi_id)  # requires full 3D, not preview/MIP
        existing = self.state["references"].get(roi_id, {"revisions": [], "current": None})
        if existing.get("current") and not update:
            raise WorkbenchError("reference_exists", "该块已有参考 Mask；再确认需明确选择更新修订。")
        rev_no = len(existing.get("revisions", [])) + 1
        rev_id = f"r{rev_no:04d}"
        ref_dir = self.root / "references" / roi_id
        _write_array(ref_dir / f"{rev_id}.zarr", pred, chunks=None)
        model_cfg = self.state["versions"].get(version, {}).get("model_config") or self.model_config
        rec = {"revision": rev_id, "roi_id": roi_id, "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
               "source_version": version, "sha256": sha256_array(pred),
               "threshold": float(model_cfg.get("threshold", 0.5))}
        _atomic_json(ref_dir / f"{rev_id}.json", rec)
        revisions = list(existing.get("revisions", [])) + [rec]
        self.state["references"][roi_id] = {"current": rev_id, "revisions": revisions}
        self._save_state()
        return rec

    def get_reference(self, roi_id: str, revision: str | None = None) -> np.ndarray | None:
        rec = self.state["references"].get(roi_id)
        if not rec or not rec.get("current"):
            return None
        rev = revision or rec["current"]
        shape = bbox_shape(self._require_roi(roi_id)["core_bbox_zyx"])
        return _read_array(self.root / "references" / roi_id / f"{rev}.zarr", shape, np.uint8)

    def compare_to_reference(self, roi_id: str, version: str | None = None, revision: str | None = None) -> dict[str, Any]:
        """Same-grid 3D current prediction vs fixed reference: added=1, removed=2."""
        version = version or self.state.get("active_version")
        if not version:
            raise WorkbenchError("no_active_version", "尚无模型版本。")
        ref = self.get_reference(roi_id, revision)
        if ref is None:
            raise WorkbenchError("no_reference", "该块尚无确认参考 Mask。")
        pred = self.get_prediction(version, roi_id)
        added = (pred > 0) & (ref == 0)
        removed = (pred == 0) & (ref > 0)
        diff = np.zeros(ref.shape, dtype=np.uint8)
        diff[added] = 1
        diff[removed] = 2
        return {"added": added, "removed": removed, "diff": diff, "shape": list(ref.shape)}

    def reference_overlap_metrics(
        self, version: str | None = None, roi_ids: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Dice/IoU of a version's full predictions against saved current references."""
        version = version or self.state.get("active_version")
        if not version:
            raise WorkbenchError("no_active_version", "尚无模型版本，不能计算参考重叠指标。")
        ids = [str(r) for r in (roi_ids if roi_ids is not None else list(self.state.get("references", {}))) if r]
        rows: list[dict[str, Any]] = []
        missing: list[str] = []
        for rid in ids:
            ref = self.get_reference(rid)
            if ref is None:
                continue
            try:
                pred = self.get_prediction(version, rid)
            except WorkbenchError:
                missing.append(rid)
                continue
            p = pred > 0
            r = ref > 0
            inter = int(np.count_nonzero(p & r))
            pred_n = int(np.count_nonzero(p))
            ref_n = int(np.count_nonzero(r))
            union = int(np.count_nonzero(p | r))
            dice = 1.0 if (pred_n + ref_n) == 0 else float(2.0 * inter / (pred_n + ref_n))
            iou = 1.0 if union == 0 else float(inter / union)
            rows.append({
                "roi_id": rid, "revision": str((self.state.get("references", {}).get(rid) or {}).get("current") or ""),
                "intersection": inter, "predicted": pred_n, "reference": ref_n, "union": union,
                "dice": dice, "iou": iou,
            })
        sum_inter = sum(int(r["intersection"]) for r in rows)
        sum_pred = sum(int(r["predicted"]) for r in rows)
        sum_ref = sum(int(r["reference"]) for r in rows)
        sum_union = sum(int(r["union"]) for r in rows)
        return {
            "version": version,
            "roi_count": len(rows),
            "missing": missing,
            "dice_mean": float(np.mean([r["dice"] for r in rows])) if rows else None,
            "iou_mean": float(np.mean([r["iou"] for r in rows])) if rows else None,
            "dice_micro": 1.0 if (sum_pred + sum_ref) == 0 else float(2.0 * sum_inter / (sum_pred + sum_ref)),
            "iou_micro": 1.0 if sum_union == 0 else float(sum_inter / sum_union),
            "rois": rows,
        }

    # --------------------------------------------------------------- rollback
    def rollback(self, target_version: str | None = None) -> dict[str, Any]:
        """Switch model+annotation snapshot to previous successful version, draft first."""
        current = self.state.get("active_version")
        if not current:
            raise WorkbenchError("no_active_version", "尚无模型版本，无法回滚。")
        if target_version is None:
            target_version = self.state["versions"].get(current, {}).get("parent")
        if not target_version or target_version not in self.state["versions"]:
            raise WorkbenchError("no_previous_version", "当前分支没有可回滚的上一个成功版本。")
        if target_version == current:
            raise WorkbenchError("invalid_rollback_target", "回滚目标与当前版本相同。")
        # Save all current working annotations as a recoverable draft.
        draft_id = f"d{uuid.uuid4().hex[:10]}"
        draft_dir = self.root / "drafts" / draft_id
        (draft_dir / "annotations").mkdir(parents=True, exist_ok=True)
        draft_files = []
        for roi in sorted(self.state["rois"]):
            arr = self.get_annotations(roi)
            _write_array(draft_dir / "annotations" / f"{roi}.zarr", arr)
            draft_files.append({"roi_id": roi, "sha256": sha256_array(arr)})
        draft_rec = {"draft_id": draft_id, "created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "from_version": current,
                     "target_version": target_version, "annotations": draft_files}
        _atomic_json(draft_dir / "meta.json", draft_rec)
        self.state["drafts"].append(draft_rec)
        # Restore annotation snapshot from target version.
        src_dir = self._version_dir(target_version) / "annotations"
        for roi in sorted(self.state["rois"]):
            arr_path = src_dir / f"{roi}.zarr"
            arr = _read_array(arr_path)
            if arr is not None:
                _write_array(self.annotation_path(roi), arr)
            else:
                self.annotation_path(roi).exists() and shutil.rmtree(self.annotation_path(roi), ignore_errors=True)
            rec = self.state["rois"][roi]
            rec.pop("annotation_sha256", None)
        self.state["active_version"] = target_version
        self.state.setdefault("rollbacks", []).append({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "from": current, "to": target_version, "draft_id": draft_id})
        self._save_state()
        return {"active_version": target_version, "draft_id": draft_id, "draft": draft_rec}

    def restore_draft(self, draft_id: str, *, target_version: str | None = None) -> None:
        draft_dir = self.root / "drafts" / draft_id
        if not draft_dir.is_dir():
            raise WorkbenchError("unknown_draft", f"草稿不存在：{draft_id}")
        for roi in sorted(self.state["rois"]):
            arr = _read_array(draft_dir / "annotations" / f"{roi}.zarr")
            if arr is not None:
                _write_array(self.annotation_path(roi), arr)
        if target_version:
            self.state["active_version"] = target_version
        self._save_state()

    def export_version(self, version: str | None = None, out_dir: str | Path | None = None) -> dict[str, Any]:
        """Export an immutable model version for an existing full-sample runner.

        No inference/statistics platform is invented here: this writes the
        version weights, config and machine-readable manifest, including the
        exact prediction protocol, so existing batch/export pipelines can load
        it.  Confirmed references are recorded by hash only and are never
        overwritten or treated as official full-sample output.
        """
        version = version or self.state.get("active_version")
        if not version or version not in self.state["versions"]:
            raise WorkbenchError("unknown_version", "没有可导出的成功模型版本。")
        src_dir = self._version_dir(version)
        weights = src_dir / "model.pt"
        if not weights.is_file():
            raise WorkbenchError("version_corrupt", f"版本 {version} 缺少权重文件。")
        out = Path(out_dir) if out_dir is not None else self.root / "exports" / version
        out.mkdir(parents=True, exist_ok=True)
        dst = out / "model.pt"
        tmp = out / f"model.pt.tmp-{uuid.uuid4().hex[:6]}"
        shutil.copyfile(weights, tmp)
        os.replace(tmp, dst)
        weight_sha = hashlib.sha256(dst.read_bytes()).hexdigest()
        meta = dict(self.state["versions"][version])
        init = dict(meta.get("init") or {})
        manifest = {
            "schema": 2, "kind": "lsa_dl_model_version", "version": version,
            "parent": meta.get("parent"), "created_at": meta.get("created_at"),
            "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"), "channel": meta.get("channel", self.channel),
            "weights": {"file": "model.pt", "sha256": weight_sha},
            "init": {k: init.get(k) for k in ("init_mode", "pretrained_path")},
            "init_summary": {k: (len(v) if isinstance(v, list) else v) for k, v in init.items()},
            "model_config": meta.get("model_config"), "epochs": meta.get("epochs"),
            "threshold": (meta.get("model_config") or {}).get("threshold", 0.5),
            "inference": self._inference_settings(meta.get("model_config") or self.model_config),
            "preprocess": {"intensity": "percentile_1_99_per_volume_clip_0_1", "dtype": "float32", "orientation": "ZYX"},
            "input": {"in_channels": 1, "tensor_layout": "B,C,Z,Y,X", "spatial_dims": 3},
            "annotation_snapshot": meta.get("annotations", []),
            "annotation_snapshot_digest": meta.get("annotation_snapshot_digest"),
            "references_recorded_not_overwritten": {
                rid: {"current": r.get("current"), "revisions": [
                    {"revision": x.get("revision"), "source_version": x.get("source_version"), "sha256": x.get("sha256")}
                    for x in r.get("revisions", [])
                ]}
                for rid, r in self.state.get("references", {}).items() if r.get("current")
            },
        }
        _atomic_json(out / "meta.json", meta)
        _atomic_json(out / "manifest.json", manifest)
        return manifest


class TrainingTask:
    """Background single training task with stop/progress and atomic outcome."""

    def __init__(
        self, workbench: DeepWorkbench, *, init_mode: str, pretrained_path,
        epochs, learning_rate, patches_per_roi, seed, annotation_snapshot: Mapping[str, np.ndarray],
    ):
        self.workbench = workbench
        self.init_mode = init_mode
        self.pretrained_path = pretrained_path
        self.epochs = int(epochs if epochs is not None else workbench.model_config.get("epochs", 40))
        self.learning_rate = learning_rate
        self.patches_per_roi = int(
            patches_per_roi if patches_per_roi is not None
            else workbench.model_config.get("patches_per_roi", 1)
        )
        self.seed = seed
        self._snapshot = {k: np.array(v, copy=True) for k, v in annotation_snapshot.items()}
        self.cancel_event = threading.Event()
        self._done = threading.Event()
        self._lock = threading.Lock()
        self._progress: dict[str, Any] = {"phase": "queued", "epoch": 0, "epochs": self.epochs}
        self.result: dict[str, Any] | None = None
        self.error: BaseException | None = None
        self.cancelled = False
        self.started_at: float | None = None
        self.finished_at: float | None = None
        self.thread = threading.Thread(target=self._run, name="lsa-dl-train", daemon=True)

    def start(self) -> None:
        self.started_at = time.time()
        self.thread.start()

    def _on_progress(self, info: Mapping[str, Any]) -> None:
        with self._lock:
            self._progress = dict(info)

    def progress(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._progress)

    def is_running(self) -> bool:
        return not self._done.is_set()

    def wait(self, timeout: float | None = None) -> bool:
        return bool(self._done.wait(timeout))

    def stop(self) -> None:
        self.cancel_event.set()

    def raise_if_failed(self) -> None:
        if self.error is not None:
            raise self.error
        if self.cancelled:
            raise TrainingCancelled()

    def _run(self) -> None:
        try:
            self.result = self.workbench.train_version(
                init_mode=self.init_mode, pretrained_path=self.pretrained_path,
                epochs=self.epochs, progress=self._on_progress, cancel_event=self.cancel_event,
                learning_rate=self.learning_rate, patches_per_roi=self.patches_per_roi, seed=self.seed,
                annotation_snapshot=self._snapshot,
            )
        except TrainingCancelled:
            self.cancelled = True
        except BaseException as exc:  # preserve the concrete error for the caller/UI
            self.error = exc
        finally:
            self._snapshot = {}
            self.finished_at = time.time()
            self._done.set()
