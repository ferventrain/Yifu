"""LSA computation engine: block reads, local features, training, prediction.

All functions here are plain Python/NumPy and safe to call inside a worker
thread.  Nothing in this module touches Qt, napari layers or the viewer.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import zarr
from sklearn.ensemble import RandomForestClassifier

from .core import (
    BBox,
    DEFAULT_HALO_ZYX,
    FEATURE_VERSION,
    FEATURE_NAMES,
    LsaError,
    MAX_TRAIN_PER_CLASS,
    MIN_PIXELS_PER_CLASS,
    RF_PARAMS,
    GridConfig,
    bbox_shape,
    compile_binary_forest,
    core_slice_within_expanded,
    expand_bounds,
    feature_matrix,
    predict_foreground,
    predict_masks_and_scores,
    predict_masks_and_scores_split,
    predict_scores,
    sha256_array,
    STATUS_STALE,
)
from .store import ChannelFiles, LsaStore, now_string, read_zarr_array, write_zarr_atomic


class Cancelled(Exception):
    """Raised by a worker when its request is no longer the latest one."""


ProgressFn = Callable[[str], None] | None


def make_training_feature_layout(encoder_spec: Any = None) -> dict[str, Any]:
    """Explicit model-column layout recorded with newly trained models."""
    n_traditional = len(FEATURE_NAMES)
    traditional = list(range(n_traditional))
    if encoder_spec is None:
        encoder_columns: list[int] = []
        encoder_dim = 0
        encoder_signature = None
    else:
        encoder_dim = int(encoder_spec.feature_dim or 128)
        encoder_columns = list(range(n_traditional, n_traditional + encoder_dim))
        encoder_signature = encoder_spec.signature()
    return {
        "schema_version": 1,
        "n_features": len(traditional) + len(encoder_columns),
        "traditional_columns": traditional,
        "encoder_columns": encoder_columns,
        "traditional_dim": len(traditional),
        "encoder_dim": encoder_dim,
        "encoder_signature": encoder_signature,
    }


def resolve_feature_layout(model: Any, metadata: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Validate model columns from stored metadata; never guess arbitrary order.

    Legacy five-feature models (or older encoder models whose artifact metadata
    explicitly records ``feature_dim`` and ``encoder.feature_dim``) get the
    known contiguous layout; anything else falls back to the full matrix path.
    """
    meta = metadata if isinstance(metadata, Mapping) else {}
    n = int(getattr(model, "n_features_in_", -1) or -1)
    n_traditional = len(FEATURE_NAMES)
    layout = meta.get("feature_layout")
    if isinstance(layout, Mapping):
        try:
            trad = [int(v) for v in layout.get("traditional_columns", [])]
            enc = [int(v) for v in layout.get("encoder_columns", [])]
            total = int(layout.get("n_features", -1))
        except (TypeError, ValueError):
            return None
        if total != n or len(trad) + len(enc) != n:
            return None
        if (
            trad == list(range(n_traditional)) and enc == list(range(n_traditional, n))
            and int(layout.get("traditional_dim", len(trad))) == len(trad)
            and int(layout.get("encoder_dim", len(enc))) == len(enc)
        ):
            return {
                "n_features": n,
                "traditional_columns": trad,
                "encoder_columns": enc,
                "traditional_dim": len(trad),
                "encoder_dim": len(enc),
                "source": "metadata",
            }
        return None
    # Legacy artifacts: only the contiguous layouts produced by this engine.
    if n == n_traditional:
        return {
            "n_features": n,
            "traditional_columns": list(range(n_traditional)),
            "encoder_columns": [],
            "traditional_dim": n_traditional,
            "encoder_dim": 0,
            "source": "legacy_five_feature",
        }
    if n > n_traditional:
        encoder_meta = meta.get("encoder")
        if (
            meta.get("feature_dim") == n
            and isinstance(encoder_meta, Mapping)
            and int(encoder_meta.get("feature_dim", -1)) == n - n_traditional
        ):
            return {
                "n_features": n,
                "traditional_columns": list(range(n_traditional)),
                "encoder_columns": list(range(n_traditional, n)),
                "traditional_dim": n_traditional,
                "encoder_dim": n - n_traditional,
                "source": "legacy_encoder_contiguous",
            }
    return None


def _check_cancel(cancel_event: Any) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise Cancelled()


def raw_array_path(full_root: Path, channel: str) -> Path:
    return Path(full_root) / f"{channel}.zarr" / "0"


def open_raw_array(full_root: Path, channel: str):
    path = raw_array_path(full_root, channel)
    try:
        arr = zarr.open_array(str(path), mode="r")
    except Exception as exc:
        raise LsaError("raw_open_failed", f"无法打开原图数组 {path}：{exc}") from exc
    if int(arr.ndim) != 3:
        raise LsaError("raw_shape_invalid", f"原图通道 {channel} 必须是 3D (z,y,x)：{arr.shape}")
    return arr


def read_expanded_raw(
    grid: GridConfig,
    full_root: Path,
    channel: str,
    core: BBox,
    halo_zyx: Sequence[int] | None = None,
) -> tuple[np.ndarray, BBox]:
    halo = tuple(grid.halo_zyx if halo_zyx is None else halo_zyx)
    expanded = expand_bounds(core, halo, grid.full_shape_zyx)
    arr = open_raw_array(full_root, channel)
    if tuple(int(v) for v in arr.shape) != tuple(grid.full_shape_zyx):
        raise LsaError(
            "raw_shape_mismatch",
            f"原图 {channel} 形状 {tuple(int(v) for v in arr.shape)} 与网格 {grid.full_shape_zyx} 不一致。",
        )
    (ez0, ez1), (ey0, ey1), (ex0, ex1) = expanded
    raw = np.array(arr[ez0:ez1, ey0:ey1, ex0:ex1], copy=True)
    return raw, expanded


def raw_core_view(raw_expanded: np.ndarray, core: BBox, expanded: BBox) -> np.ndarray:
    zs, ys, xs = core_slice_within_expanded(core, expanded)
    return raw_expanded[zs, ys, xs]


@dataclass
class BlockBundle:
    block_id: str
    grid: GridConfig
    spec: dict[str, Any]
    core_bounds: BBox
    expanded_bounds: BBox
    raw: dict[str, np.ndarray]  # expanded crops, z,y,x
    raw_hash: dict[str, str]
    persisted: dict[str, ChannelFiles]
    loaded_at: str

    def core_raw(self, channel: str) -> np.ndarray:
        return raw_core_view(self.raw[channel], self.core_bounds, self.expanded_bounds)


def _read_channel_payload(
    store_root: Path, block_id: str, channel: str, core: BBox
) -> ChannelFiles:
    shape = bbox_shape(core)
    base = Path(store_root) / "blocks" / block_id / channel
    try:
        return ChannelFiles(
            annotations=read_zarr_array(base / "annotations.zarr", expected_shape=shape, expected_dtype="uint8"),
            auto=read_zarr_array(base / "auto.zarr", expected_shape=shape, expected_dtype="uint8"),
            prev_auto=read_zarr_array(base / "prev_auto.zarr", expected_shape=shape, expected_dtype="uint8"),
            correction=read_zarr_array(
                base / "correction.zarr", expected_shape=shape, expected_dtype="int8"
            ),
            final=read_zarr_array(base / "final.zarr", expected_shape=shape, expected_dtype="uint8"),
            score=read_zarr_array(base / "score.zarr", expected_shape=shape, expected_dtype="float16"),
            reviewed_final=read_zarr_array(
                base / "reviewed_final.zarr", expected_shape=shape, expected_dtype="uint8"
            ),
            meta=None,
        )
    except LsaError:
        raise
    except Exception as exc:
        raise LsaError("stored_read_failed", f"读取块 {block_id}/{channel} 失败：{exc}") from exc


def load_block_bundle(
    grid: GridConfig,
    store_root: Path,
    full_root: Path,
    block_id: str,
    spec: Mapping[str, Any],
    *,
    cancel_event: Any = None,
    progress: ProgressFn = None,
) -> BlockBundle:
    """Read raw expanded crops + persisted per-channel files (worker-safe)."""
    core = tuple(tuple(int(v) for v in span) for span in spec["core_bbox_zyx"])
    expanded = expand_bounds(core, grid.halo_zyx, grid.full_shape_zyx)
    raw: dict[str, np.ndarray] = {}
    hashes: dict[str, str] = {}
    persisted: dict[str, ChannelFiles] = {}
    for index, ch in enumerate(grid.channels):
        _check_cancel(cancel_event)
        if progress is not None:
            progress(f"载入 {block_id} · {ch} 原图（含邻域）…")
        raw_ch, exp2 = read_expanded_raw(grid, full_root, ch, core, grid.halo_zyx)
        if tuple(exp2) != tuple(expanded):
            raise LsaError("internal_halo_mismatch", "扩展块坐标不一致")
        raw[ch] = raw_ch
        hashes[ch] = sha256_array(raw_ch)
        persisted[ch] = _read_channel_payload(store_root, block_id, ch, core)  # type: ignore[arg-type]
    return BlockBundle(
        block_id=block_id,
        grid=grid,
        spec=dict(spec),
        core_bounds=core,  # type: ignore[arg-type]
        expanded_bounds=expanded,
        raw=raw,
        raw_hash=hashes,
        persisted=persisted,
        loaded_at=now_string(),
    )


def compute_block_source_hash(
    grid: GridConfig, full_root: Path, core: BBox, channel: str
) -> str:
    raw, _ = read_expanded_raw(grid, full_root, channel, core)
    return sha256_array(raw)


def export_raw_reader(store: LsaStore, full_root: Path) -> Callable[[str, str], str]:
    grid = store.grid

    def reader(block_id: str, channel: str) -> str:
        rec = store.block_record(block_id) or {}
        if rec.get("grid_hash") != grid.grid_hash:
            return "stale-grid"
        core = store.block_bounds(block_id)
        return compute_block_source_hash(grid, full_root, core, channel)

    return reader


# ---------------------------------------------------------------------------
# Training data: new blocks + current draft + legacy ROIs + cache
# ---------------------------------------------------------------------------


@dataclass
class TrainingSource:
    source_id: str
    core_bounds: BBox
    expanded_bounds: BBox
    labels: np.ndarray
    legacy: bool = False


def _legacy_roi_sources(
    grid: GridConfig, workspace: Path, channel: str
) -> list[TrainingSource]:
    """Read existing per-ROI annotations as training sources (never dropped)."""
    out: list[TrainingSource] = []
    rois_dir = Path(workspace) / "rois"
    if not rois_dir.is_dir():
        return out
    for roi_dir in sorted(rois_dir.iterdir()):
        if not roi_dir.is_dir():
            continue
        meta_path = roi_dir / "roi.json"
        ann_path = roi_dir / f"{channel}_annotations.zarr"
        if not meta_path.is_file() or not ann_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            bounds = meta.get("full_bounds_half_open_zyx")
            if not isinstance(bounds, list) or len(bounds) != 3:
                continue
            core: BBox = tuple((int(span[0]), int(span[1])) for span in bounds)  # type: ignore[assignment]
            if any(b <= a for a, b in core):
                continue
            shape = bbox_shape(core)
            spacing = meta.get("voxel_spacing_zyx_um")
            if spacing is not None:
                sx = tuple(float(v) for v in spacing)
                if len(sx) != 3 or not np.allclose(sx, grid.spacing_zyx_um, atol=1e-6, rtol=0):
                    # Different physical spacing: do not carry these labels onto
                    # the new grid silently.
                    continue
            ann = zarr.open_array(str(ann_path), mode="r")
            if tuple(int(v) for v in ann.shape) != shape:
                continue
            labels = np.array(ann[:], dtype=np.uint8, copy=True)
            if not np.any(labels > 0):
                continue
            out.append(
                TrainingSource(
                    source_id=f"legacy:{roi_dir.name}",
                    core_bounds=core,
                    expanded_bounds=core,  # old ROIs already include their own crop context
                    labels=labels,
                    legacy=True,
                )
            )
        except Exception:
            # A corrupt old ROI must not block training; report it through the
            # training info but continue with the remaining valid sources.
            continue
    return out


def collect_training_sources(
    grid: GridConfig,
    blocks_state: Mapping[str, Mapping[str, Any]],
    workspace: Path,
    store_root: Path,
    full_root: Path,
    channel: str,
    *,
    draft_block_id: str | None = None,
    draft_bounds: BBox | None = None,
    draft_annotations: np.ndarray | None = None,
    include_legacy: bool = True,
) -> list[TrainingSource]:
    """Gather saved annotations + current draft + legacy ROIs.

    Label changes never invalidate features; features are cached by raw slice
    hash under this feature signature.  Only annotated slices are touched.
    """
    sources: dict[str, TrainingSource] = {}
    for block_id, rec in sorted(blocks_state.items()):
        if rec.get("grid_hash") != grid.grid_hash or rec.get("status") == STATUS_STALE:
            continue
        ch_rec = (rec.get("channels") or {}).get(channel)
        if not ch_rec:
            continue
        try:
            core: BBox = tuple(tuple(int(v) for v in span) for span in rec["core_bbox_zyx"])  # type: ignore[assignment]
            ann_path = Path(store_root) / "blocks" / block_id / channel / "annotations.zarr"
            if not ann_path.exists():
                continue
            labels = np.array(zarr.open_array(str(ann_path), mode="r")[:], dtype=np.uint8, copy=True)
            if tuple(labels.shape) != bbox_shape(core) or not np.any(labels > 0):
                continue
            expanded = expand_bounds(core, grid.halo_zyx, grid.full_shape_zyx)
            sources[f"block:{block_id}"] = TrainingSource(
                source_id=f"block:{block_id}",
                core_bounds=core,
                expanded_bounds=expanded,
                labels=labels,
                legacy=False,
            )
        except Exception:
            continue
    if draft_block_id is not None and draft_annotations is not None:
        labels = np.asarray(draft_annotations, dtype=np.uint8)
        if draft_bounds is None:
            raise LsaError("missing_bounds", "当前草稿标注缺少块坐标")
        core = tuple(tuple(int(v) for v in span) for span in draft_bounds)  # type: ignore[assignment]
        if tuple(labels.shape) != bbox_shape(core):
            raise LsaError("mask_shape_mismatch", "当前草稿标注形状与块坐标不一致")
        if np.any(labels > 0):
            sources[f"block:{draft_block_id}"] = TrainingSource(
                source_id=f"block:{draft_block_id}",
                core_bounds=core,  # type: ignore[arg-type]
                expanded_bounds=expand_bounds(core, grid.halo_zyx, grid.full_shape_zyx),  # type: ignore[arg-type]
                labels=labels,
                legacy=False,
            )
    if include_legacy:
        for src in _legacy_roi_sources(grid, workspace, channel):
            sources.setdefault(src.source_id, src)
    return list(sources.values())


def _training_cache_file(
    store_root: Path,
    grid: GridConfig,
    channel: str,
    source: TrainingSource,
    local_z: int,
) -> Path:
    key_blob = json.dumps(
        {
            "source": source.source_id,
            "core": [list(s) for s in source.core_bounds],
            "expanded": [list(s) for s in source.expanded_bounds],
            "channel": channel,
            "signature": grid.feature_signature,
        },
        sort_keys=True,
    )
    key = hashlib.sha1(key_blob.encode("utf-8")).hexdigest()[:16]
    return Path(store_root) / "training_cache" / grid.feature_signature[:16] / key / f"z{int(local_z):04d}.npz"


def _core_features_for_training_slice(
    grid: GridConfig,
    full_root: Path,
    store_root: Path,
    channel: str,
    source: TrainingSource,
    local_z: int,
    raw_cache: dict[Any, Any] | None = None,
    *,
    cancel_event: Any = None,
) -> np.ndarray:
    """Return (core_h*core_w, 5) features, cached by raw hash + signature."""
    core = source.core_bounds
    expanded = source.expanded_bounds
    (cz0, cz1), _, _ = core
    (ez0, ez1), (ey0, ey1), (ex0, ex1) = expanded
    gz = int(cz0) + int(local_z)
    if not (0 <= gz < grid.full_shape_zyx[0]):
        raise LsaError("z_out_of_range", f"训练切片 z={gz} 超出原图")
    cache_path = _training_cache_file(store_root, grid, channel, source, local_z)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    # Raw hash is verified both from an in-memory crop (draft block) and disk.
    if raw_cache is not None and (source.source_id, local_z) in raw_cache:
        raw_slice = raw_cache[(source.source_id, local_z)]
    else:
        arr = open_raw_array(full_root, channel)
        raw_slice = np.array(arr[gz, ey0:ey1, ex0:ex1], copy=True)
    raw_hash = sha256_array(raw_slice)
    needed_shape = (bbox_shape(core)[1] * bbox_shape(core)[2], 5)
    if cache_path.is_file():
        try:
            with np.load(cache_path, allow_pickle=False) as saved:
                if (
                    str(saved["raw_hash"].item()) == raw_hash
                    and str(saved["feature_version"].item()) == FEATURE_VERSION
                    and tuple(saved["features"].shape) == needed_shape
                    and str(saved["channel"].item()) == channel
                ):
                    return np.array(saved["features"], dtype=np.float32, copy=True)
        except Exception:
            pass
    _check_cancel(cancel_event)
    matrix = feature_matrix(raw_slice)
    exp_h, exp_w = int(ey1 - ey0), int(ex1 - ex0)
    core_h, core_w = bbox_shape(core)[1], bbox_shape(core)[2]
    oy = int(core[1][0] - ey0)
    ox = int(core[2][0] - ex0)
    core_matrix = np.ascontiguousarray(
        matrix.reshape(exp_h, exp_w, 5)[oy : oy + core_h, ox : ox + core_w, :].reshape(-1, 5)
    )
    tmp = cache_path.with_name(cache_path.name + f".tmp-{os.getpid()}-{uuid.uuid4().hex[:6]}.npz")
    try:
        np.savez_compressed(
            tmp,
            features=core_matrix,
            raw_hash=np.asarray(raw_hash),
            feature_version=np.asarray(FEATURE_VERSION),
            channel=np.asarray(channel),
            local_z=np.asarray(int(local_z), dtype=np.int32),
        )
        os.replace(tmp, cache_path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
    return core_matrix


def _read_raw_bounds(full_root: Path, channel: str, bounds: BBox) -> np.ndarray:
    arr = open_raw_array(full_root, channel)
    (z0, z1), (y0, y1), (x0, x1) = bounds
    return np.array(arr[z0:z1, y0:y1, x0:x1], copy=True)


def build_training_arrays(
    grid: GridConfig,
    full_root: Path,
    store_root: Path,
    channel: str,
    sources: Sequence[TrainingSource],
    *,
    max_train_per_class: int = MAX_TRAIN_PER_CLASS,
    seed: int = 0,
    progress: ProgressFn = None,
    cancel_event: Any = None,
    raw_cache: dict[Any, Any] | None = None,
    encoder_runtime: Any = None,
    encoder_current_block_id: str | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build sampled (X,y) from every annotated slice, preserving old data."""
    total_counts: dict[int, int] = {}
    annotated: list[tuple[TrainingSource, list[int]]] = []
    for src in sources:
        labels = np.asarray(src.labels, dtype=np.uint8)
        if labels.ndim != 3 or tuple(labels.shape) != bbox_shape(src.core_bounds):
            raise LsaError("mask_shape_mismatch", f"训练源 {src.source_id} 标注形状不匹配")
        values, counts = np.unique(labels, return_counts=True)
        for value, count in zip(values, counts):
            cid = int(value)
            if cid in (1, 2):
                total_counts[cid] = total_counts.get(cid, 0) + int(count)
        if not np.any(labels > 0):
            continue
        zs = [int(z) for z in np.flatnonzero(np.any(labels > 0, axis=(1, 2)))]
        if zs:
            annotated.append((src, zs))
    valid_ids = sorted(cid for cid, count in total_counts.items() if count >= MIN_PIXELS_PER_CLASS)
    ignored = {cid: count for cid, count in total_counts.items() if cid not in valid_ids}
    if len(valid_ids) < 2:
        raise LsaError(
            "insufficient_training_labels",
            "整个样本至少需要前景和背景两类标注（每类≥5像素）；当前："
            + "，".join(f"类别{cid}={count} px" for cid, count in sorted(total_counts.items()))
            + "。请先在训练标注里涂前景和背景。",
            details={"counts": total_counts},
        )
    if not annotated:
        raise LsaError("no_training_annotations", "没有任何可训练标注。")
    rng = np.random.default_rng(int(seed))
    source_order = rng.permutation(len(annotated))
    budget = {cid: int(max_train_per_class) for cid in valid_ids}
    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    used_slices = 0
    used_sources: list[dict[str, Any]] = []
    encoder_rows_by_source: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    current_source_id = f"block:{encoder_current_block_id}" if encoder_current_block_id else None
    if encoder_runtime is not None:
        from .encoder import encoder_feature_signature

        if grid.encoder_signature != encoder_feature_signature(encoder_runtime.spec):
            raise LsaError(
                "encoder_feature_signature_mismatch",
                "Frozen Encoder 当前特征定义与网格签名不一致；已停止训练，保留标注/已保存结果。",
            )
    for order_index in source_order:
        src, zs = annotated[int(order_index)]
        zs_shuffled = [int(zs[i]) for i in rng.permutation(len(zs))]
        source_used = 0
        enc_flat = enc_rows = None
        if encoder_runtime is not None:
            if src.source_id not in encoder_rows_by_source:
                raw_src = _read_raw_bounds(full_root, channel, src.expanded_bounds)
                cache_key = None
                source_key = None
                if current_source_id is not None and src.source_id == current_source_id:
                    cache_key = encoder_runtime.cache_key(
                        str(encoder_current_block_id), channel, sha256_array(raw_src)
                    )
                else:
                    source_key = src.source_id
                encoder_rows_by_source[src.source_id] = encoder_runtime.labeled_rows(
                    raw_src,
                    src.core_bounds,
                    src.expanded_bounds,
                    src.labels,
                    cache_key=cache_key,
                    source_key=source_key,
                )
                del raw_src
            enc_flat, enc_rows = encoder_rows_by_source[src.source_id]
        for local_z in zs_shuffled:
            _check_cancel(cancel_event)
            if not any(budget[cid] > 0 for cid in valid_ids):
                break
            if progress is not None:
                progress(
                    f"准备训练 {channel}：{src.source_id} 切片 z={src.core_bounds[0][0] + local_z}"
                )
            matrix = _core_features_for_training_slice(
                grid,
                full_root,
                store_root,
                channel,
                src,
                local_z,
                raw_cache,
                cancel_event=cancel_event,
            )
            labels_flat = np.asarray(src.labels, dtype=np.uint8)[local_z].reshape(-1)
            for cid in valid_ids:
                if budget[cid] <= 0:
                    continue
                idx = np.flatnonzero(labels_flat == cid)
                if idx.size == 0:
                    continue
                if idx.size > budget[cid]:
                    idx = rng.choice(idx, size=int(budget[cid]), replace=False)
                if idx.size:
                    x_core = np.asarray(matrix[idx], dtype=np.float32)
                    if enc_rows is not None:
                        plane = int(bbox_shape(src.core_bounds)[1] * bbox_shape(src.core_bounds)[2])
                        gidx = int(local_z) * plane + idx
                        assert enc_flat is not None
                        pos = np.searchsorted(enc_flat, gidx)
                        if np.any(pos >= enc_flat.size) or not np.all(enc_flat[pos] == gidx):
                            raise LsaError(
                                "encoder_label_alignment_failed",
                                "Frozen Encoder 训练特征行与当前标注位置不对齐；已停止训练，原结果保留。",
                            )
                        x_core = np.concatenate([x_core, enc_rows[pos]], axis=1)
                    x_parts.append(np.array(x_core, dtype=np.float32, copy=True))
                    y_parts.append(np.full(idx.size, cid, dtype=np.uint8))
                    budget[cid] -= int(idx.size)
                    source_used += int(idx.size)
            used_slices += 1
        if source_used:
            used_sources.append({"source": src.source_id, "rows": source_used})
    if len(x_parts) < 2:
        raise LsaError("insufficient_training_labels", "有效训练标注不足两类，无法训练。")
    x_train = np.concatenate(x_parts, axis=0)
    y_train = np.concatenate(y_parts, axis=0)
    info = {
        "training_scope": "sample_all_annotations_block_local",
        "n_pixels_by_class": {int(k): int(v) for k, v in sorted(total_counts.items())},
        "n_training_samples": int(y_train.size),
        "n_training_slices": int(used_slices),
        "ignored_small_classes": {int(k): int(v) for k, v in ignored.items()},
        "sources": used_sources,
        "feature_version": FEATURE_VERSION,
        "feature_signature": grid.feature_signature,
        "max_train_per_class": int(max_train_per_class),
        "seed": int(seed),
    }
    if encoder_runtime is not None:
        info["encoder"] = encoder_runtime.describe()
        info["feature_dim"] = int(x_train.shape[1])
        info["feature_layout"] = make_training_feature_layout(encoder_runtime.spec)
    else:
        info["feature_dim"] = int(x_train.shape[1])
        info["feature_layout"] = make_training_feature_layout(None)
    return x_train, y_train, info


def make_training_snapshot(store: LsaStore) -> dict[str, Any]:
    return {"blocks": copy.deepcopy(store.state.get("blocks", {}))}


def fit_lsa_classifier(x_train: np.ndarray, y_train: np.ndarray):
    """Existing RF recipe (same trees), fitted sequentially for portability.

    sklearn's ``n_jobs=-1`` uses multiprocessing pipes for fitting on Windows;
    those pipes are unavailable to some sandboxed/worker contexts and never
    change the fitted forest.  Inference uses the exact Numba traversal.
    """
    params = dict(RF_PARAMS)
    params["n_jobs"] = 1
    model = RandomForestClassifier(**params)
    model.fit(np.asarray(x_train, dtype=np.float32), np.asarray(y_train))
    return model


def predict_with_model_arrays(
    raw_expanded: np.ndarray,
    core_bounds: BBox,
    expanded_bounds: BBox,
    model: Any,
    *,
    progress: ProgressFn = None,
    cancel_event: Any = None,
    label: str = "",
    feature_cache: dict[int, np.ndarray] | None = None,
    return_score: bool = False,
    encoder_features: Any = None,
    feature_layout: Mapping[str, Any] | None = None,
    timing: dict[str, Any] | None = None,
    encoder_chunk_z: int = 4,
    numba_threads: int | None = None,
):
    """Predict core mask/score; split encoder columns and process Z in chunks.

    Full-precision path only: no FP16, interpolation or network tiling.  The
    complete encoder tensor stays on GPU; only 4-slice feature chunks are
    copied to CPU.  The RF reads traditional and encoder columns separately
    when the model metadata confirms the explicit contiguous column layout.
    """
    if numba_threads is not None:
        try:
            import numba

            numba.set_num_threads(max(1, int(numba_threads)))
        except Exception:
            pass
    forest = compile_binary_forest(model)
    core = tuple(tuple(int(v) for v in span) for span in core_bounds)
    expanded = tuple(tuple(int(v) for v in span) for span in expanded_bounds)
    core_h, core_w = bbox_shape(core)[1], bbox_shape(core)[2]
    exp_h, exp_w = bbox_shape(expanded)[1], bbox_shape(expanded)[2]
    oy = int(core[1][0] - expanded[1][0])
    ox = int(core[2][0] - expanded[2][0])
    n_slices = int(raw_expanded.shape[0])
    n_rows = int(core_h * core_w)
    auto = np.zeros((bbox_shape(core)[0], core_h, core_w), dtype=np.uint8)
    score = np.zeros((bbox_shape(core)[0], core_h, core_w), dtype=np.float32) if return_score else None
    phase = {
        "traditional_s": 0.0,
        "encoder_pack_copy_s": 0.0,
        "encoder_slices_s": 0.0,
        "rf_s": 0.0,
    }
    encoder_transfer_bytes = 0
    path = "traditional_only"

    def _traditional_core(zi: int) -> np.ndarray:
        nonlocal phase
        core_matrix = None
        if feature_cache is not None:
            cached = feature_cache.get(zi)
            if cached is not None and tuple(cached.shape) == (n_rows, len(FEATURE_NAMES)):
                core_matrix = cached
        if core_matrix is None:
            t0 = time.perf_counter()
            matrix_exp = feature_matrix(raw_expanded[zi])
            core_matrix = np.ascontiguousarray(
                matrix_exp.reshape(exp_h, exp_w, len(FEATURE_NAMES))[oy : oy + core_h, ox : ox + core_w].reshape(
                    -1, len(FEATURE_NAMES)
                )
            )
            phase["traditional_s"] += time.perf_counter() - t0
            if feature_cache is not None:
                feature_cache[zi] = core_matrix
        return core_matrix

    split_ok = False
    enc_dim = 0
    if (
        encoder_features is not None
        and hasattr(encoder_features, "detach")
        and isinstance(feature_layout, Mapping)
    ):
        try:
            enc_dim = int(encoder_features.shape[0])
            n_trad = int(feature_layout.get("traditional_dim", -1))
            enc_cols = [int(v) for v in feature_layout.get("encoder_columns", [])]
            trad_cols = [int(v) for v in feature_layout.get("traditional_columns", [])]
            split_ok = (
                n_trad == len(FEATURE_NAMES)
                and trad_cols == list(range(len(FEATURE_NAMES)))
                and enc_cols == list(range(len(FEATURE_NAMES), len(FEATURE_NAMES) + enc_dim))
                and int(feature_layout.get("n_features", -1)) == len(FEATURE_NAMES) + enc_dim
            )
        except (TypeError, ValueError):
            split_ok = False

    if split_ok:
        path = "split_chunked_fp32"
        import torch

        chunk_size = max(1, int(encoder_chunk_z))
        start = 0
        while start < n_slices:
            _check_cancel(cancel_event)
            stop = min(n_slices, start + chunk_size)
            if progress is not None:
                progress(f"{label}整理 Encoder 特征分片 {start + 1}-{stop}/{n_slices}")
            t0 = time.perf_counter()
            # Only this chunk is packed/contiguous on GPU; the full dense
            # tensor is never copied to host or concatenated to [N,133].
            packed = (
                encoder_features[:, start:stop]
                .permute(1, 2, 3, 0)
                .contiguous()
            )
            host = packed.detach().to(device="cpu", dtype=torch.float32).numpy()
            phase["encoder_pack_copy_s"] += time.perf_counter() - t0
            phase["encoder_slices_s"] += time.perf_counter() - t0
            encoder_transfer_bytes += int(packed.numel() * 4)
            for zi in range(start, stop):
                _check_cancel(cancel_event)
                if progress is not None:
                    progress(f"{label}预测切片 {zi + 1}/{n_slices}")
                core_matrix = _traditional_core(zi)
                enc_slice = host[zi - start].reshape(n_rows, enc_dim)
                t_rf = time.perf_counter()
                if score is not None:
                    mask, prob = predict_masks_and_scores_split(
                        core_matrix, enc_slice, forest, n_traditional=len(FEATURE_NAMES)
                    )
                    auto[zi] = mask.reshape(core_h, core_w)
                    score[zi] = prob.reshape(core_h, core_w)
                else:
                    mask, _ = predict_masks_and_scores_split(
                        core_matrix, enc_slice, forest, n_traditional=len(FEATURE_NAMES)
                    )
                    auto[zi] = mask.reshape(core_h, core_w)
                phase["rf_s"] += time.perf_counter() - t_rf
            start = stop
            del packed, host
    else:
        if encoder_features is not None:
            path = "legacy_full_concat"
        if encoder_features is not None:
            import torch

        for zi in range(n_slices):
            _check_cancel(cancel_event)
            if progress is not None:
                progress(f"{label}预测切片 {zi + 1}/{n_slices}")
            core_matrix = _traditional_core(zi)
            if encoder_features is not None:
                if hasattr(encoder_features, "detach"):
                    t_enc = time.perf_counter()
                    enc = (
                        encoder_features[:, zi]
                        .permute(1, 2, 0)
                        .reshape(n_rows, int(encoder_features.shape[0]))
                        .detach()
                        .to(dtype=torch.float32, device="cpu")
                        .numpy()
                    )
                    core_matrix = np.ascontiguousarray(
                        np.concatenate([core_matrix, enc], axis=1), dtype=np.float32
                    )
                    phase["encoder_pack_copy_s"] += time.perf_counter() - t_enc
                    encoder_transfer_bytes += int(enc.size * 4)
                else:
                    arr = np.asarray(encoder_features)
                    if arr.ndim != 4 or arr.shape[:3] != (n_slices, core_h, core_w):
                        raise LsaError("encoder_feature_layout", "Frozen Encoder 特征布局与当前核心区不符。")
                    enc = arr[zi].reshape(n_rows, arr.shape[-1]).astype(np.float32, copy=False)
                    core_matrix = np.ascontiguousarray(
                        np.concatenate([core_matrix, enc], axis=1), dtype=np.float32
                    )
            t_rf = time.perf_counter()
            if score is not None:
                mask, prob = predict_masks_and_scores(core_matrix, forest)
                auto[zi] = mask.reshape(core_h, core_w)
                score[zi] = prob.reshape(core_h, core_w)
            else:
                mask = predict_foreground(core_matrix, forest)
                auto[zi] = mask.reshape(core_h, core_w)
            phase["rf_s"] += time.perf_counter() - t_rf
    if timing is not None:
        timing.update(phase)
        timing.update({
            "feature_path": path,
            "encoder_chunk_z": int(max(1, int(encoder_chunk_z))),
            "encoder_transfer_bytes": int(encoder_transfer_bytes),
            "z_slices": n_slices,
            "core_shape": [int(v) for v in bbox_shape(core)],
            "numba_threads": int(numba_threads) if numba_threads is not None else None,
        })
    return (auto, score) if return_score else auto


def predict_channel_block(
    grid: GridConfig,
    full_root: Path,
    channel: str,
    model: Any,
    core_bounds: BBox,
    *,
    raw_expanded: np.ndarray | None = None,
    expanded_bounds: BBox | None = None,
    progress: ProgressFn = None,
    cancel_event: Any = None,
    feature_cache: dict[int, np.ndarray] | None = None,
    encoder_features: Any = None,
    feature_layout: Mapping[str, Any] | None = None,
    timing: dict[str, Any] | None = None,
    encoder_chunk_z: int = 4,
    numba_threads: int | None = None,
) -> dict[str, Any]:
    core = tuple(tuple(int(v) for v in span) for span in core_bounds)
    if raw_expanded is None:
        raw_expanded, expanded = read_expanded_raw(grid, full_root, channel, core)  # type: ignore[arg-type]
    else:
        expanded = (
            tuple(tuple(int(v) for v in span) for span in expanded_bounds)
            if expanded_bounds is not None
            else expand_bounds(core, grid.halo_zyx, grid.full_shape_zyx)
        )
    auto, score = predict_with_model_arrays(
        raw_expanded,
        core,  # type: ignore[arg-type]
        expanded,  # type: ignore[arg-type]
        model,
        progress=progress,
        cancel_event=cancel_event,
        label=f"{channel} ",
        feature_cache=feature_cache,
        return_score=True,
        encoder_features=encoder_features,
        feature_layout=feature_layout,
        timing=timing,
        encoder_chunk_z=encoder_chunk_z,
        numba_threads=numba_threads,
    )
    return {
        "auto": auto,
        "score": score,
        "source_hash": sha256_array(raw_expanded),
        "auto_updated_at": now_string(),
    }


def train_and_predict_current_block(
    grid: GridConfig,
    workspace: Path,
    store_root: Path,
    full_root: Path,
    channel: str,
    *,
    draft_block_id: str,
    draft_bounds: BBox,
    draft_annotations: np.ndarray,
    blocks_state: Mapping[str, Mapping[str, Any]],
    progress: ProgressFn = None,
    cancel_event: Any = None,
    feature_cache: dict[int, np.ndarray] | None = None,
    encoder_runtime: Any = None,
    numba_threads: int | None = None,
) -> dict[str, Any]:
    """Full worker job: collect all sample labels -> new model -> current ROI."""
    sources = collect_training_sources(
        grid,
        blocks_state,
        workspace,
        store_root,
        full_root,
        channel,
        draft_block_id=draft_block_id,
        draft_bounds=draft_bounds,
        draft_annotations=draft_annotations,
    )
    x_train, y_train, info = build_training_arrays(
        grid,
        full_root,
        store_root,
        channel,
        sources,
        progress=progress,
        cancel_event=cancel_event,
        encoder_runtime=encoder_runtime,
        encoder_current_block_id=draft_block_id,
    )
    _check_cancel(cancel_event)
    if progress is not None:
        progress(f"训练 {channel} 随机森林（{int(y_train.size)} 个标注样本）…")
    model = fit_lsa_classifier(x_train, y_train)
    info["trained_at"] = now_string()
    info["class_ids"] = [int(c) for c in model.classes_]
    info["n_estimators"] = int(getattr(model, "n_estimators", RF_PARAMS["n_estimators"]))
    raw_expanded, expanded = read_expanded_raw(grid, full_root, channel, draft_bounds)
    encoder_dense = None
    if encoder_runtime is not None:
        cache_key = encoder_runtime.cache_key(
            draft_block_id, channel, sha256_array(raw_expanded)
        )
        encoder_dense = encoder_runtime.extract_dense_core(
            raw_expanded, draft_bounds, expanded, cache_key=cache_key
        )
    pred = predict_channel_block(
        grid,
        full_root,
        channel,
        model,
        draft_bounds,
        raw_expanded=raw_expanded,
        expanded_bounds=expanded,
        progress=progress,
        cancel_event=cancel_event,
        feature_cache=feature_cache,
        encoder_features=encoder_dense,
        feature_layout=info.get("feature_layout"),
        numba_threads=numba_threads,
    )
    return {
        "channel": channel,
        "block_id": draft_block_id,
        "model": model,
        "info": info,
        "auto": pred["auto"],
        "score": pred["score"],
        "source_hash": pred["source_hash"],
        "auto_updated_at": pred["auto_updated_at"],
    }


def predict_current_block_job(
    grid: GridConfig,
    full_root: Path,
    store_root: Path,
    channel: str,
    model_version: str,
    block_id: str,
    core_bounds: BBox,
    *,
    raw_expanded: np.ndarray | None = None,
    expanded_bounds: BBox | None = None,
    progress: ProgressFn = None,
    cancel_event: Any = None,
    feature_cache: dict[int, np.ndarray] | None = None,
    encoder_runtime: Any = None,
    timing: dict[str, Any] | None = None,
    encoder_chunk_z: int = 4,
    numba_threads: int | None = None,
) -> dict[str, Any]:
    """Load one pinned model version and predict this block's core."""
    # `store_root` is passed explicitly so the worker never reads live state.
    from joblib import load as joblib_load

    path = Path(store_root) / "models" / channel / f"{model_version}.joblib"
    try:
        artifact = joblib_load(path)
    except Exception as exc:
        raise LsaError("model_load_failed", f"加载 {path} 失败：{exc}") from exc
    model = artifact.get("model") if isinstance(artifact, dict) else None
    if model is None:
        raise LsaError("model_load_failed", f"模型文件没有分类器：{path}")
    feature_layout = resolve_feature_layout(model, artifact.get("metadata") if isinstance(artifact, dict) else None)
    encoder_dense = None
    if encoder_runtime is not None:
        core = tuple(tuple(int(v) for v in span) for span in core_bounds)
        if raw_expanded is None:
            raw_expanded, expanded = read_expanded_raw(grid, full_root, channel, core)  # type: ignore[arg-type]
        else:
            expanded = (
                tuple(tuple(int(v) for v in span) for span in expanded_bounds)
                if expanded_bounds is not None
                else expand_bounds(core, grid.halo_zyx, grid.full_shape_zyx)
            )
        cache_key = encoder_runtime.cache_key(
            block_id, channel, sha256_array(raw_expanded)
        )
        encoder_dense = encoder_runtime.extract_dense_core(
            raw_expanded, core, expanded, cache_key=cache_key
        )
    result = predict_channel_block(
        grid,
        full_root,
        channel,
        model,
        core_bounds,
        raw_expanded=raw_expanded,
        expanded_bounds=expanded_bounds,
        progress=progress,
        cancel_event=cancel_event,
        feature_cache=feature_cache,
        encoder_features=encoder_dense,
        feature_layout=feature_layout,
        timing=timing,
        encoder_chunk_z=encoder_chunk_z,
        numba_threads=numba_threads,
    )
    result.update({"channel": channel, "block_id": block_id, "model_version": model_version})
    return result


def preview_channel_block(
    grid: GridConfig,
    full_root: Path,
    store_root: Path,
    channel: str,
    model_version: str,
    block_id: str,
    core_bounds: BBox,
    *,
    raw_expanded: np.ndarray | None = None,
    expanded_bounds: BBox | None = None,
    encoder_runtime: Any = None,
    sample_fraction: float = 0.01,
    reuse_saved_full: bool = True,
    progress: ProgressFn = None,
    cancel_event: Any = None,
) -> dict[str, Any]:
    """Preview-only sampled recommendation; never writes masks or state.

    Existing complete saved results are reused first.  Otherwise the original
    network still runs on the complete expanded block; only ~1% of core
    features are gathered on GPU, transferred to CPU and passed through the
    existing RF.  Traditional features keep their original neighborhood math.
    """
    from . import smart_next

    core = tuple(tuple(int(v) for v in span) for span in core_bounds)
    core_shape = bbox_shape(core)
    coords = smart_next.preview_coordinates(
        core_shape, sample_id=grid.sample_id, block_id=block_id,
        sample_fraction=sample_fraction,
    )
    base = {
        "block_id": block_id,
        "channel": channel,
        "model_version": model_version,
        "mode": "preview",
        "sample_fraction": float(sample_fraction),
        "n_sampled": int(coords.size),
        "notice": smart_next.PREVIEW_NOTICE,
        "formal_mask_written": False,
    }
    payload = None
    if reuse_saved_full:
        try:
            payload = _read_channel_payload(store_root, block_id, channel, core)
        except LsaError:
            payload = None
    if (
        payload is not None
        and payload.score is not None
        and payload.auto is not None
        and tuple(payload.score.shape) == tuple(core_shape)
        and tuple(payload.auto.shape) == tuple(core_shape)
    ):
        _check_cancel(cancel_event)
        sampled_probs = np.asarray(payload.score.reshape(-1)[coords], dtype=np.float32)
        uncertainty = smart_next.preview_uncertainty(sampled_probs)
        disagreement = smart_next.preview_disagreement(payload.prev_auto, payload.auto, coords)
        base.update({
            "source": "saved_full",
            "uncertainty": uncertainty,
            "disagreement": disagreement,
        })
        return base
    _check_cancel(cancel_event)
    model, metadata = load_model_file_with_metadata(store_root, channel, model_version)
    layout = resolve_feature_layout(model, metadata)
    if layout is None:
        raise LsaError(
            "preview_layout_unsupported",
            "Preview 无法确定该模型的实际特征列顺序；未生成推荐分数，正式路径不受影响。",
        )
    if raw_expanded is None:
        raw_expanded, expanded = read_expanded_raw(grid, full_root, channel, core)  # type: ignore[arg-type]
    else:
        expanded = (
            tuple(tuple(int(v) for v in span) for span in expanded_bounds)
            if expanded_bounds is not None
            else expand_bounds(core, grid.halo_zyx, grid.full_shape_zyx)
        )
    Z, H, W = core_shape
    n_trad = int(layout.get("traditional_dim", 0))
    enc_dim = int(layout.get("encoder_dim", 0))
    if n_trad != len(FEATURE_NAMES):
        raise LsaError("preview_layout_unsupported", "Preview 只支持 5 个传统特征 + 连续 Encoder 列布局。")
    if enc_dim > 0 and encoder_runtime is None:
        raise LsaError(
            "preview_encoder_required",
            "该模型需要 Frozen Encoder；Preview 未启用 Encoder 时不能估计该模型分数。",
        )
    dense = None
    if enc_dim > 0:
        if progress is not None:
            progress(f"{channel} Preview：完整块冻结前向…")
        dense = encoder_runtime.extract_dense_core(
            raw_expanded, core, expanded, cache_key=None
        )
        if int(dense.shape[0]) != enc_dim:
            raise LsaError("preview_encoder_dim_mismatch", "Frozen Encoder 输出通道与模型列布局不一致。")
    _check_cancel(cancel_event)
    trad_rows = np.zeros((int(coords.size), n_trad), dtype=np.float32)
    z_idx, yx = np.divmod(coords, H * W)
    y_idx, x_idx = np.divmod(yx, W)
    eh, ew = int(expanded[1][1] - expanded[1][0]), int(expanded[2][1] - expanded[2][0])
    oy = int(core[1][0] - expanded[1][0])
    ox = int(core[2][0] - expanded[2][0])
    # Only the sampled coordinates' traditional feature rows are retained;
    # feature_matrix still computes the original neighborhood for each slice.
    for zi in np.unique(z_idx):
        zi = int(zi)
        _check_cancel(cancel_event)
        if progress is not None:
            progress(f"{channel} Preview：传统特征切片 {zi + 1}/{Z}")
        matrix_exp = feature_matrix(raw_expanded[zi])
        core_matrix = np.ascontiguousarray(
            matrix_exp.reshape(eh, ew, n_trad)[oy : oy + H, ox : ox + W].reshape(-1, n_trad)
        )
        take = np.flatnonzero(z_idx == zi)
        local_flat = y_idx[take] * W + x_idx[take]
        trad_rows[take] = core_matrix[local_flat]
    parts = [trad_rows]
    if enc_dim > 0:
        import torch

        _check_cancel(cancel_event)
        if progress is not None:
            progress(f"{channel} Preview：GPU 抽样 {coords.size} 个 Encoder 坐标…")
        tt = torch.as_tensor(coords, dtype=torch.int64, device=dense.device)
        tt_z, tt_rem = torch.div(tt, H * W, rounding_mode="floor"), torch.remainder(tt, H * W)
        tt_y, tt_x = torch.div(tt_rem, W, rounding_mode="floor"), torch.remainder(tt_rem, W)
        enc_rows = (
            dense[:, tt_z, tt_y, tt_x]
            .transpose(0, 1)
            .detach()
            .to(device="cpu", dtype=torch.float32)
            .numpy()
        ).astype(np.float32, copy=False)
        # Explicit layout validation: the encoded rows are columns 5..132 in
        # the original model order; no guessed columns.
        if [int(v) for v in layout.get("encoder_columns", [])] != list(range(n_trad, n_trad + enc_dim)):
            raise LsaError("preview_layout_unsupported", "Preview 的 Encoder 列布局不是已验证的连续顺序。")
        parts.append(enc_rows)
        del dense
    rows = np.ascontiguousarray(np.concatenate(parts, axis=1), dtype=np.float32)
    if rows.shape[1] != int(getattr(model, "n_features_in_", -1) or -1):
        raise LsaError("preview_layout_unsupported", "Preview 特征列数与模型不一致。")
    forest = compile_binary_forest(model)
    _check_cancel(cancel_event)
    if progress is not None:
        progress(f"{channel} Preview：{coords.size} 个抽样点 RF 评分…")
    mask, prob = predict_masks_and_scores(rows, forest)
    old_auto = payload.auto if payload is not None and payload.auto is not None else None
    old_sampled = (
        np.asarray(old_auto).reshape(-1)[coords] if old_auto is not None and tuple(old_auto.shape) == tuple(core_shape)
        else None
    )
    base.update({
        "source": "computed_full_forward_sampled_features",
        "uncertainty": smart_next.preview_uncertainty(prob),
        "disagreement": smart_next.preview_disagreement(old_sampled, mask),
    })
    return base


def load_model_file_with_metadata(store_root: Path, channel: str, version: str) -> tuple[Any, Mapping[str, Any]]:
    """Load a version's fitted estimator plus its explicit feature layout metadata."""
    from joblib import load as joblib_load

    path = Path(store_root) / "models" / channel / f"{version}.joblib"
    try:
        artifact = joblib_load(path)
    except Exception as exc:
        raise LsaError("model_load_failed", f"加载 {path} 失败：{exc}") from exc
    model = artifact.get("model") if isinstance(artifact, dict) else None
    if model is None:
        raise LsaError("model_load_failed", f"模型文件没有分类器：{path}")
    metadata = artifact.get("metadata") if isinstance(artifact, dict) else None
    return model, metadata if isinstance(metadata, Mapping) else {}


def load_model_file(store_root: Path, channel: str, version: str) -> Any:
    """Load a version's fitted estimator for an explicit apply-to-blocks job."""
    return load_model_file_with_metadata(store_root, channel, version)[0]
