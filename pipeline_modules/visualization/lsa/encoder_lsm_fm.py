"""Frozen LSM-FM UNet encoder runtime (lazy imports; only constructed when enabled).

Weights are the existing local checkpoint's ``student_encoder.*`` state
(MONAI 3D UNet, channels 32/64/128/256/512, strides 2/2/2/1, 2 residual units,
BatchNorm).  No weights are trained, downloaded or changed.  The dense output
has 128 channels and the same voxel shape as its 3D input (verified on GPU with
64^3 and 32x576x576 real ROI crops).
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict
from pathlib import Path
import hashlib
import threading
import time
from typing import Any

import numpy as np

from .core import LsaError, bbox_shape, sha256_array
from .encoder import EncoderSpec


_MODEL_CACHE: dict[tuple[str, str], Any] = {}
_MODEL_LOCK = threading.RLock()


def _torch():
    try:
        import torch
    except Exception as exc:  # pragma: no cover - optional dependency
        raise LsaError("encoder_dependencies_missing", f"Frozen Encoder 需要 PyTorch：{exc}") from exc
    return torch


def _load_model(spec: EncoderSpec):
    torch = _torch()
    key = (spec.artifact_path, spec.weight_version)
    with _MODEL_LOCK:
        cached = _MODEL_CACHE.get(key)
        if cached is not None:
            return cached
        try:
            from monai.networks.nets import Unet
        except Exception as exc:  # pragma: no cover
            raise LsaError("encoder_dependencies_missing", f"Frozen Encoder 需要 MONAI：{exc}") from exc
        if not torch.cuda.is_available():
            raise LsaError(
                "encoder_cuda_unavailable",
                "Frozen Encoder 需要 CUDA；不会隐式退回全量 CPU 推理。请关闭 Encoder 后继续原流程。",
            )
        try:
            ckpt = torch.load(str(spec.artifact_path), map_location="cpu", weights_only=False)
            state = ckpt.get("state_dict", ckpt)
            prefix = "student_encoder."
            mapped = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
            del ckpt, state
            if not mapped:
                raise ValueError("checkpoint has no student_encoder.* keys")
            model = Unet(
                spatial_dims=3,
                in_channels=1,
                out_channels=int(spec.feature_dim or 128),
                channels=(32, 64, 128, 256, 512),
                strides=(2, 2, 2, 1),
                num_res_units=2,
                norm="BATCH",
            )
            model.load_state_dict(mapped, strict=True)
            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)
            model = model.to("cuda")
            _MODEL_CACHE[key] = model
            return model
        except LsaError:
            raise
        except Exception as exc:
            raise LsaError(
                "encoder_load_failed",
                f"Frozen Encoder 权重加载失败：{exc}。已保存结果保留；可关闭 Encoder 后用原配置模型或重训。",
            ) from exc


def _release_model(spec: EncoderSpec | None) -> None:
    if spec is None:
        return
    torch = _torch()
    key = (spec.artifact_path, spec.weight_version)
    with _MODEL_LOCK:
        _MODEL_CACHE.pop(key, None)
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


def _normalize_percentile(raw: np.ndarray) -> np.ndarray:
    """Existing paper/repo preprocessing: 1/99 percentile rescale, clip [0,1]."""
    x = np.asarray(raw, dtype=np.float32)
    finite = x[np.isfinite(x)]
    if finite.size == 0:
        raise LsaError("encoder_empty_input", "Frozen Encoder 输入块为空或全为非有限值。")
    lo, hi = np.percentile(finite, (1.0, 99.0))
    if not np.isfinite(hi) or hi <= lo:
        hi = float(lo) + 1.0
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _pad_to_multiple8(x: np.ndarray) -> tuple[np.ndarray, tuple[tuple[int, int], ...]]:
    pads = []
    for size in x.shape:
        rem = int(size) % 8
        pads.append((0, 0 if rem == 0 else 8 - rem))
    if any(p != (0, 0) for p in pads):
        x = np.pad(x, pads, mode="edge")
    return x, tuple(pads)


class EncoderRuntime:
    """Current-block dense cache + sparse rows for frozen encoder features."""

    def __init__(self, spec: EncoderSpec, *, max_dense_entries: int = 2):
        self.spec = spec
        self.max_dense_entries = max(1, int(max_dense_entries))
        self._lock = threading.RLock()
        self._dense: "OrderedDict[tuple, Any]" = OrderedDict()
        self._sparse: "OrderedDict[tuple, tuple[np.ndarray, np.ndarray]]" = OrderedDict()
        self._closed = False
        self.calls = 0  # dense model forwards actually executed (tests/acceptance)

    def describe(self) -> dict[str, Any]:
        return {
            "spec": asdict(self.spec),
            "feature_dim": int(self.spec.feature_dim or 128),
            "preprocess": self.spec.preprocess_signature,
            "spatial_mapping": self.spec.spatial_mapping_signature,
        }

    def cache_key(self, block_id: str, channel: str, raw_hash: str) -> tuple:
        return (block_id, str(channel), str(raw_hash), self.spec.signature())

    def _prepare_tensor(self, raw_expanded: np.ndarray):
        torch = _torch()
        x = _normalize_percentile(raw_expanded)
        x, pads = _pad_to_multiple8(x)
        return torch.from_numpy(np.ascontiguousarray(x))[None, None].to("cuda", non_blocking=False), pads

    def _compute_core(self, raw_expanded: np.ndarray, core_bounds, expanded_bounds):
        torch = _torch()
        raw = np.asarray(raw_expanded)
        core = tuple(tuple(int(v) for v in span) for span in core_bounds)
        expanded = tuple(tuple(int(v) for v in span) for span in expanded_bounds)
        if raw.ndim != 3 or tuple(raw.shape) != bbox_shape(expanded):
            raise LsaError(
                "encoder_input_mismatch",
                f"Frozen Encoder 输入形状 {raw.shape} 与扩展块 {bbox_shape(expanded)} 不一致。",
            )
        with self._lock:
            if self._closed:
                raise LsaError("encoder_closed", "Frozen Encoder 已关闭。")
            model = _load_model(self.spec)
            tensor, pads = self._prepare_tensor(raw)
            try:
                with torch.inference_mode():
                    y = model(tensor)
                self.calls += 1
                # Remove edge padding, then crop expanded -> core.
                pz, py, px = pads
                y = y[:, :, : y.shape[2] - pz[1], : y.shape[3] - py[1], : y.shape[4] - px[1]]
                axis_slices = [
                    slice(int(a - ea), int(b - ea))
                    for (a, b), (ea, eb) in zip(core, expanded)
                ]
                out = y[0][:, axis_slices[0], axis_slices[1], axis_slices[2]].contiguous()
                return out
            except torch.cuda.OutOfMemoryError as exc:
                self._dense.clear()
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                raise LsaError(
                    "encoder_cuda_oom",
                    "Frozen Encoder 显存不足：已保留现有标注/模型/已保存结果。"
                    "请关闭 Encoder，或降低占用后用原配置模型或重训；不会静默丢弃特征。",
                ) from exc
            except LsaError:
                raise
            except Exception as exc:
                raise LsaError(
                    "encoder_inference_failed",
                    f"Frozen Encoder 冻结推理失败：{exc}。已保存结果保留；"
                    "请关闭 Encoder 后用原配置模型或重训。",
                ) from exc
            finally:
                try:
                    del tensor
                except Exception:
                    pass

    def extract_dense_core(self, raw_expanded: np.ndarray, core_bounds, expanded_bounds, *, cache_key=None):
        """Return a GPU tensor (128, Z, Y, X) float32 for the core."""
        torch = _torch()
        with self._lock:
            if cache_key is not None:
                cached = self._dense.get(cache_key)
                if cached is not None:
                    self._dense.move_to_end(cache_key)
                    return cached
            out = self._compute_core(raw_expanded, core_bounds, expanded_bounds)
            if cache_key is not None:
                self._dense[cache_key] = out
                self._dense.move_to_end(cache_key)
                while len(self._dense) > self.max_dense_entries:
                    old_key, old_val = self._dense.popitem(last=False)
                    del old_val
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            return out

    def gather_rows(self, dense, flat_indices: np.ndarray) -> np.ndarray:
        """Gather (N, 128) float32 rows from a (128,Z,Y,X) dense feature map."""
        torch = _torch()
        idx = np.asarray(flat_indices, dtype=np.int64).reshape(-1)
        if idx.size == 0:
            return np.zeros((0, int(self.spec.feature_dim or 128)), dtype=np.float32)
        if not (hasattr(dense, "shape") and len(dense.shape) == 4):
            raise LsaError("encoder_internal_error", "Frozen Encoder 稠密特征布局不是 (C,Z,Y,X)。")
        C, Z, Y, X = (int(v) for v in dense.shape)
        if np.any(idx < 0) or np.any(idx >= Z * Y * X):
            raise LsaError("encoder_index_out_of_range", "训练标注位置超出当前块核心区。")
        if isinstance(dense, np.ndarray):
            z = idx // (Y * X)
            rem = idx % (Y * X)
            y = rem // X
            x = rem % X
            return np.ascontiguousarray(dense[:, z, y, x].T, dtype=np.float32)
        ti = torch.as_tensor(idx, dtype=torch.long, device=dense.device)
        z = ti // (Y * X)
        rem = ti % (Y * X)
        y = rem // X
        x = rem % X
        rows = dense[:, z, y, x].transpose(0, 1).to(dtype=torch.float32, device="cpu").numpy()
        return np.ascontiguousarray(rows, dtype=np.float32)

    def labeled_rows(
        self,
        raw_expanded: np.ndarray,
        core_bounds,
        expanded_bounds,
        labels: np.ndarray,
        *,
        cache_key=None,
        source_key: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Rows for all nonzero label voxels (core flat order), sparse-cached."""
        labs = np.asarray(labels)
        core_shape = bbox_shape(tuple(tuple(int(v) for v in span) for span in core_bounds))
        if tuple(labs.shape) != tuple(core_shape):
            raise LsaError("encoder_label_shape_mismatch", f"标注形状 {labs.shape} != 核心区 {core_shape}")
        flat = np.flatnonzero(labs.reshape(-1) > 0).astype(np.int64)
        if flat.size == 0:
            return flat, np.zeros((0, int(self.spec.feature_dim or 128)), dtype=np.float32)
        sparse_key = None
        if source_key is not None and cache_key is None:
            raw_digest = hashlib.sha1(np.ascontiguousarray(raw_expanded).tobytes()).hexdigest()
            sparse_key = (str(source_key), raw_digest, self.spec.signature())
            with self._lock:
                cached = self._sparse.get(sparse_key)
                if cached is not None:
                    c_idx, c_rows = cached
                    pos = np.searchsorted(c_idx, flat)
                    if np.all(pos < c_idx.size) and np.all(c_idx[pos] == flat):
                        self._sparse.move_to_end(sparse_key)
                        return flat, np.array(c_rows[pos], dtype=np.float32, copy=True)
        dense = self.extract_dense_core(raw_expanded, core_bounds, expanded_bounds, cache_key=cache_key)
        rows = self.gather_rows(dense, flat)
        if cache_key is None:
            del dense
        if sparse_key is not None:
            with self._lock:
                self._sparse[sparse_key] = (flat.copy(), rows.copy())
                self._sparse.move_to_end(sparse_key)
                while len(self._sparse) > 32:
                    self._sparse.popitem(last=False)
        return flat, rows

    def clear_dense(self) -> None:
        with self._lock:
            self._dense.clear()
        torch = _torch()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._dense.clear()
            self._sparse.clear()
        _release_model(self.spec)
