"""Persistent LSA workspace: blocks, model versions, review state and export."""
from __future__ import annotations

import csv
import json
import os
import shutil
import time
import traceback
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import zarr
from numcodecs import Blosc

from .core import (
    ALL_STATUSES,
    BBox,
    DEFAULT_HALO_ZYX,
    FEATURE_NAMES,
    FEATURE_VERSION,
    LsaError,
    SCHEMA_VERSION,
    STATUS_FAILED,
    STATUS_NEEDS_REVIEW,
    STATUS_PENDING,
    STATUS_REVIEWED,
    STATUS_STALE,
    GridConfig,
    auto_difference,
    bbox_shape,
    colocalization_counts,
    grid_config_from_dict,
    mask_counts,
    parse_block_id,
    sha256_array,
    sha256_json,
    spec_for_indices,
)
from .ranking import (
    CLASSIFICATION_THRESHOLD,
    UNCERTAINTY_BAND,
    disagreement_summary,
    summary_from_finals,
    uncertainty_summary,
)


def now_string() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def atomic_write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}-{uuid.uuid4().hex[:6]}")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _remove_path(path: Path) -> None:
    path = Path(path)
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def write_zarr_atomic(
    path: Path,
    array: np.ndarray,
    *,
    dtype: np.dtype | str | None = None,
    fill_value: int = 0,
    level: int = 1,
) -> None:
    """Write a complete zarr array and atomically swap the directory."""
    path = Path(path)
    arr = np.asarray(array, dtype=dtype) if dtype is not None else np.asarray(array)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}-{uuid.uuid4().hex[:6]}")
    backup = path.with_name(path.name + f".old-{os.getpid()}-{uuid.uuid4().hex[:6]}")
    _remove_path(tmp)
    chunks = tuple(min(64, max(1, int(v))) for v in arr.shape)
    try:
        store = zarr.open_array(
            str(tmp),
            mode="w",
            shape=arr.shape,
            chunks=chunks,
            dtype=arr.dtype,
            fill_value=fill_value,
            compressor=Blosc(cname="zstd", clevel=int(level), shuffle=Blosc.SHUFFLE),
            zarr_format=2,
        )
        store[:] = arr
        if path.exists():
            os.replace(path, backup)
        os.replace(tmp, path)
        _remove_path(backup)
    except Exception:
        _remove_path(tmp)
        if not path.exists() and backup.exists():
            try:
                os.replace(backup, path)
            except OSError:
                pass
        raise


def read_zarr_array(
    path: Path,
    *,
    expected_shape: Sequence[int] | None = None,
    expected_dtype: np.dtype | str | None = None,
) -> np.ndarray | None:
    path = Path(path)
    if not path.exists():
        return None
    try:
        store = zarr.open_array(str(path), mode="r")
        shape = tuple(int(v) for v in store.shape)
        if expected_shape is not None and shape != tuple(int(v) for v in expected_shape):
            raise LsaError(
                "stored_shape_mismatch",
                f"存储数组形状不匹配：{path} {shape} != {tuple(expected_shape)}",
            )
        if expected_dtype is not None and store.dtype != np.dtype(expected_dtype):
            raise LsaError(
                "stored_dtype_mismatch",
                f"存储数组 dtype 不匹配：{path} {store.dtype} != {np.dtype(expected_dtype)}",
            )
        return np.array(store[:], copy=True)
    except LsaError:
        raise
    except Exception as exc:
        raise LsaError("stored_read_failed", f"读取 {path} 失败：{exc}") from exc


@dataclass
class ChannelFiles:
    annotations: np.ndarray | None = None
    auto: np.ndarray | None = None
    prev_auto: np.ndarray | None = None
    correction: np.ndarray | None = None
    final: np.ndarray | None = None
    score: np.ndarray | None = None
    reviewed_final: np.ndarray | None = None
    meta: dict[str, Any] | None = None


class LsaStore:
    """Central persistent state for one sample.

    ``root`` is the dedicated state directory (normally ``<workspace>/lsa``),
    never the raw image directory.  All indices are original-grid voxel
    coordinates, half-open.  Auto masks and corrections are kept per channel
    and per block; the final mask is always stored after applying corrections.
    """

    def __init__(self, root: Path, grid: GridConfig | None = None):
        self.root = Path(root)
        self.state_path = self.root / "state.json"
        self.blocks_dir = self.root / "blocks"
        self.models_dir = self.root / "models"
        self.cache_dir = self.root / "training_cache"
        self.exports_dir = self.root / "exports"
        self.root.mkdir(parents=True, exist_ok=True)
        self.state: dict[str, Any] = {}
        self.grid: GridConfig
        self._load_or_init(grid)

    # -- state -------------------------------------------------------------
    def _fresh_state(self, grid: GridConfig) -> dict[str, Any]:
        now = now_string()
        return {
            "schema_version": SCHEMA_VERSION,
            "created_at": now,
            "updated_at": now,
            "grid": grid.as_dict(include_runtime=True),
            "grid_hash": grid.grid_hash,
            "models": {ch: {"active": None, "versions": []} for ch in grid.channels},
            "blocks": {},
            "last_position": {},
        }

    def _load_or_init(self, requested: GridConfig | None) -> None:
        if self.state_path.is_file():
            try:
                state = json.loads(self.state_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise LsaError("state_read_failed", f"无法读取工作区状态 {self.state_path}：{exc}") from exc
            if int(state.get("schema_version", -1)) != SCHEMA_VERSION:
                raise LsaError(
                    "state_schema_unsupported",
                    f"LSA 状态 schema_version={state.get('schema_version')} 不受支持；不会覆盖旧工作区。",
                )
            stored_grid = grid_config_from_dict(state["grid"])
            if requested is not None:
                # Explicit runtime flag OR the persisted project choice.
                allow = stored_grid.allow_independent_block_training or requested.allow_independent_block_training
                if requested.grid_hash != stored_grid.grid_hash:
                    self._apply_changed_grid(state, requested, stored_grid)
                    stored_grid = requested
                else:
                    # Same geometry: preserve the persisted independent-block
                    # choice, but honour a changed feature definition (halo or
                    # optional encoder signature).  Old models are then
                    # incompatible, while annotations/blocks stay valid.
                    stored_grid = replace(
                        requested,
                        allow_independent_block_training=allow,
                    )
                    state["grid"] = stored_grid.as_dict(include_runtime=True)
                self.grid = stored_grid
            else:
                self.grid = stored_grid
            state.setdefault("models", {})
            for ch in self.grid.channels:
                state["models"].setdefault(ch, {"active": None, "versions": []})
            state.setdefault("blocks", {})
            state.setdefault("last_position", {})
            self.state = state
            if requested is not None:
                self.save_state()
        else:
            if requested is None:
                raise LsaError("state_missing", f"没有 LSA 状态且未提供网格配置：{self.state_path}")
            self.grid = requested
            self.state = self._fresh_state(requested)
            self.save_state()

    def _apply_changed_grid(
        self, state: dict[str, Any], requested: GridConfig, stored: GridConfig
    ) -> None:
        # A geometry change invalidates every old block; never reinterpret its
        # annotation/correction voxels on the new grid.
        for rec in state.get("blocks", {}).values():
            if rec.get("grid_hash") != requested.grid_hash:
                rec["status"] = STATUS_STALE
                rec["stale_reason"] = "grid_changed"
                rec["updated_at"] = now_string()
        state["grid"] = requested.as_dict(include_runtime=True)
        state["grid_hash"] = requested.grid_hash
        state["updated_at"] = now_string()
        # Old models are kept as files for audit, but are not active on the
        # new feature signature.  `active_model_record` also rejects mismatch.
        for ch in requested.channels:
            state.setdefault("models", {}).setdefault(ch, {"active": None, "versions": []})
        self.state = state

    def save_state(self) -> None:
        self.state["updated_at"] = now_string()
        atomic_write_json(self.state_path, self.state)

    def set_last_position(self, **values: Any) -> None:
        self.state["last_position"] = dict(values)
        self.save_state()

    def close_timestamp(self) -> None:
        self.state["updated_at"] = now_string()

    # -- grid / block addressing -------------------------------------------
    def spec_for(self, block_id: str) -> dict[str, Any]:
        parsed = parse_block_id(block_id)
        if parsed is not None:
            spec = spec_for_indices(self.grid, parsed)
            if spec is not None:
                return spec
        rec = self.state.get("blocks", {}).get(block_id)
        if rec is not None and rec.get("core_bbox_zyx") is not None:
            return {
                "block_id": block_id,
                "indices_zyx": list(rec.get("indices_zyx") or []),
                "core_bbox_zyx": tuple(tuple(int(v) for v in span) for span in rec["core_bbox_zyx"]),
                "grid_shape_zyx": self.grid.grid_shape,
                "spacing_zyx_um": self.grid.spacing_zyx_um,
                "grid_hash": self.grid.grid_hash,
            }
        raise LsaError("unknown_block", f"未知块 {block_id!r}（不在当前网格/状态中）")

    def block_record(self, block_id: str) -> dict[str, Any] | None:
        return self.state.get("blocks", {}).get(block_id)

    def is_current_grid_block(self, block_id: str) -> bool:
        parsed = parse_block_id(block_id)
        return parsed is not None and spec_for_indices(self.grid, parsed) is not None

    def block_status(self, block_id: str) -> str:
        rec = self.block_record(block_id)
        if rec is None:
            return STATUS_PENDING
        status = str(rec.get("status") or STATUS_PENDING)
        return status if status in ALL_STATUSES else STATUS_PENDING

    def block_bounds(self, block_id: str) -> BBox:
        rec = self.block_record(block_id)
        if rec is not None and rec.get("core_bbox_zyx") is not None:
            return tuple(tuple(int(v) for v in span) for span in rec["core_bbox_zyx"])  # type: ignore[return-value]
        if self.is_current_grid_block(block_id):
            return self.spec_for(block_id)["core_bbox_zyx"]
        raise LsaError("unknown_block", f"未知块 {block_id!r}")

    def all_grid_block_ids(self) -> list[str]:
        nz, ny, nx = self.grid.grid_shape
        return [f"z{bz:04d}_y{by:04d}_x{bx:04d}" for bz in range(nz) for by in range(ny) for bx in range(nx)]

    def blocks_in_slab(self, slab: int) -> list[str]:
        nz, ny, nx = self.grid.grid_shape
        if not (0 <= int(slab) < nz):
            return []
        return [f"z{int(slab):04d}_y{by:04d}_x{bx:04d}" for by in range(ny) for bx in range(nx)]

    def next_block_id(self, after: str | None = None, *, only_pending: bool = True) -> str | None:
        ids = self.all_grid_block_ids()
        if not ids:
            return None
        start = 0
        if after is not None and after in ids:
            start = ids.index(after) + 1
        order = ids[start:] + ids[:start]
        for candidate in order:
            if candidate == after:
                continue
            if not only_pending or self.block_status(candidate) != STATUS_REVIEWED:
                return candidate
        return None

    # -- per-block files ----------------------------------------------------
    def channel_dir(self, block_id: str, channel: str) -> Path:
        return self.blocks_dir / block_id / str(channel)

    def channel_paths(self, block_id: str, channel: str) -> dict[str, Path]:
        base = self.channel_dir(block_id, channel)
        return {
            "annotations": base / "annotations.zarr",
            "auto": base / "auto.zarr",
            "prev_auto": base / "prev_auto.zarr",
            "correction": base / "correction.zarr",
            "final": base / "final.zarr",
            "score": base / "score.zarr",
            "reviewed_final": base / "reviewed_final.zarr",
            "meta": base / "meta.json",
            "previous": base / "previous",
        }

    def read_channel_files(self, block_id: str, channel: str, core: BBox) -> ChannelFiles:
        paths = self.channel_paths(block_id, channel)
        shape = bbox_shape(core)
        rec = (self.block_record(block_id) or {}).get("channels", {}).get(channel) or {}
        meta = rec.get("meta") if isinstance(rec.get("meta"), Mapping) else None
        try:
            return ChannelFiles(
                annotations=read_zarr_array(paths["annotations"], expected_shape=shape, expected_dtype="uint8"),
                auto=read_zarr_array(paths["auto"], expected_shape=shape, expected_dtype="uint8"),
                prev_auto=read_zarr_array(paths["prev_auto"], expected_shape=shape, expected_dtype="uint8"),
                correction=read_zarr_array(
                    paths["correction"], expected_shape=shape, expected_dtype="int8"
                ),
                final=read_zarr_array(paths["final"], expected_shape=shape, expected_dtype="uint8"),
                score=read_zarr_array(paths["score"], expected_shape=shape, expected_dtype="float16"),
                reviewed_final=read_zarr_array(
                    paths["reviewed_final"], expected_shape=shape, expected_dtype="uint8"
                ),
                meta=dict(meta) if meta else None,
            )
        except LsaError:
            raise
        except Exception as exc:
            raise LsaError("stored_read_failed", f"读取块 {block_id}/{channel} 失败：{exc}") from exc

    def _write_staging_channel(
        self,
        stage_dir: Path,
        payload: Mapping[str, Any],
        shape: tuple[int, int, int],
    ) -> None:
        stage_dir.mkdir(parents=True, exist_ok=True)
        write_zarr_atomic(stage_dir / "annotations.zarr", np.asarray(payload["annotations"], dtype=np.uint8))
        write_zarr_atomic(stage_dir / "auto.zarr", np.asarray(payload["auto"], dtype=np.uint8))
        prev = payload.get("prev_auto")
        if prev is not None:
            write_zarr_atomic(stage_dir / "prev_auto.zarr", np.asarray(prev, dtype=np.uint8))
        write_zarr_atomic(
            stage_dir / "correction.zarr",
            np.asarray(payload["correction"], dtype=np.int8),
            fill_value=0,
        )
        write_zarr_atomic(stage_dir / "final.zarr", np.asarray(payload["final"], dtype=np.uint8))
        score = payload.get("score")
        if score is not None:
            score_arr = np.asarray(score)
            if tuple(score_arr.shape) != tuple(shape):
                raise LsaError("score_shape_mismatch", f"评分形状 {score_arr.shape} != {shape}")
            write_zarr_atomic(stage_dir / "score.zarr", score_arr, dtype=np.float16, fill_value=0)
        reviewed = payload.get("reviewed_final")
        if reviewed is not None:
            write_zarr_atomic(stage_dir / "reviewed_final.zarr", np.asarray(reviewed, dtype=np.uint8))

    def commit_review(
        self,
        spec: Mapping[str, Any],
        payloads: Mapping[str, Mapping[str, Any]],
        *,
        status: str = STATUS_REVIEWED,
    ) -> dict[str, Any]:
        """Atomically stage all channel arrays, then commit state.

        Each payload must hold ``annotations, auto, prev_auto, correction,
        final, auto_model_version, review_model_version, source_hash``.
        If any staging write fails, the previous block directory and state
        remain untouched so the caller can keep edits and retry.
        """
        block_id = str(spec["block_id"])
        core = tuple(tuple(int(v) for v in span) for span in spec["core_bbox_zyx"])
        shape = bbox_shape(core)  # type: ignore[arg-type]
        missing = [ch for ch in self.grid.channels if ch not in payloads]
        if missing:
            raise LsaError("incomplete_block", f"块 {block_id} 缺少通道结果：{missing}")
        stage_root = self.blocks_dir / f".{block_id}.stage-{uuid.uuid4().hex[:8]}"
        channel_meta: dict[str, Any] = {}
        try:
            for ch in self.grid.channels:
                payload = payloads[ch]
                for key in ("annotations", "auto", "correction", "final"):
                    arr = np.asarray(payload[key])
                    if tuple(arr.shape) != tuple(shape):
                        raise LsaError(
                            "mask_shape_mismatch",
                            f"块 {block_id}/{ch} 的 {key} 形状 {arr.shape} != {shape}",
                        )
                final = np.asarray(payload["final"], dtype=np.uint8)
                stage_payload = dict(payload)
                score_src = payload.get("score")
                score_store = None
                score_f32 = None
                if score_src is not None:
                    score_arr = np.asarray(score_src)
                    if tuple(score_arr.shape) != tuple(shape):
                        raise LsaError(
                            "score_shape_mismatch",
                            f"块 {block_id}/{ch} 的评分形状 {score_arr.shape} != {shape}",
                        )
                    try:
                        finite = np.asarray(score_arr, dtype=np.float32)
                    except (TypeError, ValueError):
                        finite = None
                    if (
                        finite is not None
                        and np.all(np.isfinite(finite))
                        and finite.size > 0
                        and float(finite.min()) >= -1e-4
                        and float(finite.max()) <= 1.0 + 1e-4
                    ):
                        score_f32 = np.clip(finite, 0.0, 1.0).astype(np.float32)
                        score_store = score_f32.astype(np.float16)
                        stage_payload["score"] = score_store
                    else:
                        # Optional score of the wrong scale/format is never
                        # coerced or used for Uncertainty; review/save stays
                        # available without it.
                        stage_payload["score"] = None
                stage_payload["reviewed_final"] = final if status == STATUS_REVIEWED else None
                self._write_staging_channel(stage_root / ch, stage_payload, shape)
                auto = np.asarray(payload["auto"], dtype=np.uint8)
                for value in np.unique(auto):
                    if int(value) not in (0, 1):
                        raise LsaError("invalid_auto_mask", f"自动 Mask 仅允许 0/1，得到 {int(value)}")
                corr = np.asarray(payload["correction"], dtype=np.int8)
                if not np.all(np.isin(corr, [-1, 0, 1])):
                    raise LsaError("invalid_correction", "修正层只允许 -1/0/1")
                if not np.all(np.isin(final, [0, 1])):
                    raise LsaError("invalid_final_mask", "最终 Mask 仅允许 0/1")
                prev = payload.get("prev_auto")
                auto_version = str(payload.get("auto_model_version") or "")
                review_version = str(payload.get("review_model_version") or auto_version)
                if not auto_version:
                    raise LsaError("missing_model_version", f"块 {block_id}/{ch} 没有自动 Mask 模型版本")
                counts = mask_counts(final)
                disagreement = disagreement_summary(prev, auto)
                channel_meta[ch] = {
                    "auto_model_version": auto_version,
                    "review_model_version": review_version,
                    "source_hash": str(payload.get("source_hash") or ""),
                    "annotations_sha256": sha256_array(np.asarray(payload["annotations"], dtype=np.uint8)),
                    "auto_sha256": sha256_array(auto),
                    "prev_auto_sha256": sha256_array(np.asarray(prev, dtype=np.uint8)) if prev is not None else None,
                    "correction_sha256": sha256_array(corr),
                    "final_sha256": sha256_array(final),
                    "reviewed_final_sha256": sha256_array(final) if status == STATUS_REVIEWED else None,
                    "score_sha256": sha256_array(score_store) if score_store is not None else None,
                    "uncertainty": uncertainty_summary(score_f32),
                    "classification_threshold": CLASSIFICATION_THRESHOLD,
                    "uncertainty_band": UNCERTAINTY_BAND,
                    "disagreement": disagreement,
                    **counts,
                    "auto_updated_at": str(payload.get("auto_updated_at") or now_string()),
                    "reviewed_at": now_string() if status == STATUS_REVIEWED else None,
                    "meta": dict(payload.get("meta") or {}),
                }
        except Exception:
            shutil.rmtree(stage_root, ignore_errors=True)
            raise

        # Swap staged channel directories into place.  Previous directories
        # are kept until all swaps succeed.
        backups: list[tuple[Path, Path]] = []
        moved_channels: list[str] = []
        try:
            for ch in self.grid.channels:
                dest = self.channel_dir(block_id, ch)
                dest.parent.mkdir(parents=True, exist_ok=True)
                backup = dest.with_name(dest.name + f".bak-{uuid.uuid4().hex[:8]}")
                if dest.exists():
                    os.replace(dest, backup)
                    backups.append((dest, backup))
                os.replace(stage_root / ch, dest)
                moved_channels.append(ch)
            shutil.rmtree(stage_root, ignore_errors=True)
        except Exception:
            # Best-effort rollback of directories moved during this attempt.
            for ch in moved_channels:
                dest = self.channel_dir(block_id, ch)
                _remove_path(dest)
            for dest, backup in backups:
                if backup.exists():
                    if dest.exists():
                        _remove_path(dest)
                    os.replace(backup, dest)
            shutil.rmtree(stage_root, ignore_errors=True)
            raise

        block_summary = summary_from_finals(
            {ch: np.asarray(payloads[ch]["final"], dtype=np.uint8) for ch in self.grid.channels}
        )
        now = now_string()
        old_rec = self.state.setdefault("blocks", {}).get(block_id)
        rec = dict(old_rec or {})
        old_channels = dict(rec.get("channels") or {})
        old_channels.update(channel_meta)
        rec.update(
            {
                "block_id": block_id,
                "indices_zyx": list(spec.get("indices_zyx") or []),
                "core_bbox_zyx": [list(span) for span in core],
                "grid_hash": str(spec.get("grid_hash") or self.grid.grid_hash),
                "spacing_zyx_um": list(spec.get("spacing_zyx_um") or self.grid.spacing_zyx_um),
                "status": status,
                "updated_at": now,
                "created_at": rec.get("created_at") or now,
                "channels": old_channels,
                "failed_error": None,
                "stale_reason": None,
                "current_summary": block_summary,
                "baseline_summary": block_summary if status == STATUS_REVIEWED else rec.get("baseline_summary"),
            }
        )
        try:
            self.state["blocks"][block_id] = rec
            self.save_state()
        except Exception:
            # State persistence is the commit point.  If it fails, restore
            # both the in-memory record and the channel directories so the
            # caller can legitimately keep edits and retry the same commit.
            if old_rec is None:
                self.state.get("blocks", {}).pop(block_id, None)
            else:
                self.state["blocks"][block_id] = old_rec
            for ch in moved_channels:
                dest = self.channel_dir(block_id, ch)
                _remove_path(dest)
            for dest, backup in backups:
                if backup.exists():
                    if dest.exists():
                        _remove_path(dest)
                    os.replace(backup, dest)
            raise
        for _dest, backup in backups:
            shutil.rmtree(backup, ignore_errors=True)
        return rec

    def mark_failed(self, block_id: str, message: str, *, channel: str | None = None) -> None:
        """Show failure on the map only when no reviewed data would be masked."""
        rec = self.block_record(block_id)
        if rec is not None and rec.get("status") == STATUS_REVIEWED:
            return
        spec = self.spec_for(block_id)
        now = now_string()
        rec = dict(rec or {})
        rec.update(
            {
                "block_id": block_id,
                "indices_zyx": list(spec.get("indices_zyx") or []),
                "core_bbox_zyx": [list(span) for span in spec["core_bbox_zyx"]],
                "grid_hash": self.grid.grid_hash,
                "spacing_zyx_um": list(self.grid.spacing_zyx_um),
                "status": STATUS_FAILED,
                "updated_at": now,
                "created_at": rec.get("created_at") or now,
                "channels": dict(rec.get("channels") or {}),
                "failed_error": str(message),
                "failed_channel": channel,
            }
        )
        self.state["blocks"][block_id] = rec
        self.save_state()

    def clear_failed(self, block_id: str) -> None:
        rec = self.block_record(block_id)
        if rec is not None and rec.get("status") == STATUS_FAILED and not rec.get("channels"):
            # A failed placeholder is still the same pending logical block.
            self.state["blocks"][block_id] = {**rec, "status": STATUS_PENDING, "failed_error": None}
            self.save_state()

    def mark_stale(self, block_id: str, reason: str) -> None:
        rec = self.block_record(block_id)
        if rec is None:
            return
        rec["status"] = STATUS_STALE
        rec["stale_reason"] = str(reason)
        rec["updated_at"] = now_string()
        self.save_state()

    def read_coverable_legacy_blocks(self) -> list[dict[str, Any]]:
        """Return old-grid blocks still known to the store (for map auditing)."""
        out = []
        for block_id, rec in self.state.get("blocks", {}).items():
            if rec.get("status") == STATUS_STALE and not self.is_current_grid_block(block_id):
                out.append(rec)
        return out

    # -- model registry -----------------------------------------------------
    def _channel_model_registry(self, channel: str) -> dict[str, Any]:
        reg = self.state.setdefault("models", {}).setdefault(channel, {"active": None, "versions": []})
        reg.setdefault("versions", [])
        return reg

    def active_model_record(self, channel: str) -> dict[str, Any] | None:
        if channel not in self.grid.channels:
            return None
        reg = self._channel_model_registry(channel)
        active = reg.get("active")
        if not active:
            return None
        for rec in reg.get("versions", []):
            if rec.get("version") == active:
                if rec.get("feature_signature") != self.grid.feature_signature:
                    return None
                return rec
        return None

    def active_model_disabled_reason(self, channel: str) -> str | None:
        reg = self._channel_model_registry(channel)
        active = reg.get("active")
        if not active:
            return None
        if self.active_model_record(channel) is not None:
            return None
        return "当前模型的特征配置与样本网格不匹配，已禁用；请重训后再用。"

    def model_record(self, channel: str, version: str | None) -> dict[str, Any] | None:
        if not version:
            return None
        for rec in self._channel_model_registry(channel).get("versions", []):
            if rec.get("version") == version:
                return rec
        return None

    def model_path(self, channel: str, version: str) -> Path:
        return self.models_dir / str(channel) / f"{version}.joblib"

    def register_model(self, channel: str, model: Any, info: Mapping[str, Any]) -> dict[str, Any]:
        reg = self._channel_model_registry(channel)
        versions = reg.setdefault("versions", [])
        highest = 0
        for rec in versions:
            try:
                highest = max(highest, int(str(rec.get("version", "v0")).lstrip("v")))
            except ValueError:
                pass
        version = f"v{highest + 1:04d}"
        created = now_string()
        meta = {
            "schema_version": 1,
            "version": version,
            "channel": channel,
            "created_at": created,
            "trained_at": str(info.get("trained_at") or created),
            "feature_signature": self.grid.feature_signature,
            "feature_version": FEATURE_VERSION,
            "grid_hash": self.grid.grid_hash,
            "halo_zyx": list(self.grid.halo_zyx),
            "feature_names": list(FEATURE_NAMES),
            **{
                k: v
                for k, v in info.items()
                if k
                not in {
                    "model",
                    "feature_signature",
                    "feature_version",
                    "grid_hash",
                    "halo_zyx",
                    "feature_names",
                    "trained_at",
                }
            },
        }
        model_path = self.model_path(channel, version)
        meta_path = self.models_dir / channel / f"{version}.json"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_model = model_path.with_name(model_path.name + f".tmp-{uuid.uuid4().hex[:6]}")
        joblib.dump(
            {
                "schema_version": 1,
                "channel": channel,
                "version": version,
                "model": model,
                "metadata": meta,
            },
            tmp_model,
            compress=3,
        )
        os.replace(tmp_model, model_path)
        atomic_write_json(meta_path, meta)
        record = {
            "version": version,
            "path": str(model_path),
            "meta_path": str(meta_path),
            "created_at": created,
            "trained_at": meta["trained_at"],
            "feature_signature": self.grid.feature_signature,
            "grid_hash": self.grid.grid_hash,
            "class_ids": [int(v) for v in np.asarray(getattr(model, "classes_", ()))],
            "n_training_samples": int(info.get("n_training_samples") or 0),
            "n_pixels_by_class": dict(info.get("n_pixels_by_class") or {}),
            "sources": list(info.get("sources") or []),
            "n_training_slices": int(info.get("n_training_slices") or 0),
            "ignored_small_classes": dict(info.get("ignored_small_classes") or {}),
        }
        versions.append(record)
        reg["active"] = version
        self.save_state()
        return record

    def set_active_model(self, channel: str, version: str) -> dict[str, Any]:
        rec = self.model_record(channel, version)
        if rec is None:
            raise LsaError("unknown_model_version", f"{channel} 没有模型版本 {version!r}")
        if rec.get("feature_signature") != self.grid.feature_signature:
            raise LsaError("model_incompatible", f"{channel} {version} 与当前特征配置不匹配，不能启用。")
        self._channel_model_registry(channel)["active"] = version
        self.save_state()
        return rec

    def load_model(self, channel: str, version: str | None = None) -> tuple[Any, dict[str, Any]]:
        if version is None:
            rec = self.active_model_record(channel)
        else:
            rec = self.model_record(channel, version)
        if rec is None:
            if version is None and self.active_model_disabled_reason(channel):
                raise LsaError("model_incompatible", self.active_model_disabled_reason(channel) or "")
            raise LsaError("no_model", f"{channel} 尚无可用模型" + (f"版本 {version}" if version else ""))
        if rec.get("feature_signature") != self.grid.feature_signature:
            raise LsaError("model_incompatible", f"{channel} {rec.get('version')} 与当前特征配置不匹配。")
        path = self.model_path(channel, str(rec["version"]))
        try:
            artifact = joblib.load(path)
        except Exception as exc:
            raise LsaError("model_load_failed", f"加载 {path} 失败：{exc}") from exc
        if not isinstance(artifact, dict) or artifact.get("channel") != channel:
            raise LsaError("model_load_failed", f"模型文件身份不符：{path}")
        model = artifact.get("model")
        if model is None:
            raise LsaError("model_load_failed", f"模型文件没有分类器：{path}")
        return model, rec

    # -- previous snapshot / explicit model apply ---------------------------
    def replace_channel_after_apply(
        self,
        block_id: str,
        channel: str,
        *,
        auto: np.ndarray,
        prev_auto: np.ndarray | None,
        correction: np.ndarray,
        final: np.ndarray,
        score: np.ndarray | None = None,
        annotations: np.ndarray,
        auto_model_version: str,
        auto_changed: bool = True,
        final_changed: bool | None = None,
        source_hash: str,
        meta: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Explicitly apply a new model result to one already saved block.

        Old arrays are copied under ``<channel>/previous/`` before any swap.
        Corrections are kept; the new final mask is compared with the old one
        by the caller.  A changed final becomes ``needs_review``; an unchanged
        final keeps ``reviewed`` and pins the new model version.
        """
        rec = self.block_record(block_id)
        if rec is None:
            raise LsaError("unknown_block", f"块 {block_id} 尚未保存，不能应用模型。")
        old_ch = dict((rec.get("channels") or {}).get(channel) or {})
        if not old_ch:
            raise LsaError("block_channel_missing", f"块 {block_id}/{channel} 尚未保存。")
        core = tuple(tuple(int(v) for v in span) for span in rec["core_bbox_zyx"])
        shape = bbox_shape(core)  # type: ignore[arg-type]
        paths = self.channel_paths(block_id, channel)
        old_arrays = self.read_channel_files(block_id, channel, core)  # type: ignore[arg-type]
        previous_dir = paths["previous"]
        previous_dir.mkdir(parents=True, exist_ok=True)
        # Preserve the old result before overwriting anything.
        for key, arr in (
            ("auto", old_arrays.auto),
            ("prev_auto", old_arrays.prev_auto),
            ("correction", old_arrays.correction),
            ("final", old_arrays.final),
            ("score", old_arrays.score),
            ("reviewed_final", old_arrays.reviewed_final),
            ("annotations", old_arrays.annotations),
        ):
            if arr is not None:
                write_zarr_atomic(previous_dir / f"{key}.zarr", arr)
        atomic_write_json(previous_dir / "meta.json", old_ch)

        stage = self.channel_dir(block_id, channel).with_name(
            self.channel_dir(block_id, channel).name + f".apply-{uuid.uuid4().hex[:6]}"
        )
        reviewed_base = old_arrays.reviewed_final
        reviewed_sha = old_ch.get("reviewed_final_sha256")
        if reviewed_base is None and reviewed_sha is not None:
            candidate = read_zarr_array(previous_dir / "final.zarr", expected_shape=shape, expected_dtype="uint8")
            if candidate is not None and sha256_array(candidate) == reviewed_sha:
                reviewed_base = candidate
        if reviewed_base is None and (reviewed_sha is None or (old_arrays.final is not None and sha256_array(old_arrays.final) == reviewed_sha)):
            reviewed_base = old_arrays.final

        score_store = None
        score_f32 = None
        if score is not None:
            score_arr = np.asarray(score)
            if tuple(score_arr.shape) != tuple(shape):
                raise LsaError("score_shape_mismatch", f"评分形状 {score_arr.shape} != {shape}")
            try:
                finite = np.asarray(score_arr, dtype=np.float32)
            except (TypeError, ValueError):
                finite = None
            if (
                finite is not None
                and finite.size > 0
                and np.all(np.isfinite(finite))
                and float(finite.min()) >= -1e-4
                and float(finite.max()) <= 1.0 + 1e-4
            ):
                score_f32 = np.clip(finite, 0.0, 1.0).astype(np.float32)
                score_store = score_f32.astype(np.float16)
        payload = {
            "annotations": annotations,
            "auto": auto,
            "prev_auto": prev_auto,
            "correction": correction,
            "final": final,
            "score": score_store,
            "reviewed_final": reviewed_base,
        }
        try:
            self._write_staging_channel(stage, payload, shape)
            backup = paths["auto"].parent.with_name(paths["auto"].parent.name + f".bak-{uuid.uuid4().hex[:6]}")
            # Move only the array entries, not the previous/ history folder.
            old_copy = paths["auto"].parent.with_name(paths["auto"].parent.name + f".old-{uuid.uuid4().hex[:6]}")
            os.replace(paths["auto"].parent, old_copy)
            os.replace(stage, paths["auto"].parent)
            # Restore previous snapshot folder from the old copy.
            if (old_copy / "previous").exists():
                if (paths["auto"].parent / "previous").exists():
                    shutil.rmtree(paths["auto"].parent / "previous")
                shutil.move(str(old_copy / "previous"), str(paths["auto"].parent / "previous"))
            shutil.rmtree(old_copy, ignore_errors=True)
        except Exception:
            _remove_path(stage)
            raise

        now = now_string()
        old_reviewed_sha = old_ch.get("reviewed_final_sha256") or old_ch.get("final_sha256")
        new_final_sha = sha256_array(np.asarray(final, dtype=np.uint8))
        final_changed_vs_reviewed = new_final_sha != old_reviewed_sha
        final_changed = bool(final_changed_vs_reviewed)
        new_ch = dict(old_ch)
        new_ch.update(
            {
                "auto_model_version": str(auto_model_version),
                "review_model_version": str(auto_model_version)
                if not final_changed
                else old_ch.get("review_model_version"),
                "auto_sha256": sha256_array(np.asarray(auto, dtype=np.uint8)),
                "prev_auto_sha256": sha256_array(np.asarray(prev_auto, dtype=np.uint8)) if prev_auto is not None else None,
                "correction_sha256": sha256_array(np.asarray(correction, dtype=np.int8)),
                "final_sha256": new_final_sha,
                "annotations_sha256": sha256_array(np.asarray(annotations, dtype=np.uint8)),
                "source_hash": str(source_hash),
                **mask_counts(final),
                "auto_updated_at": now,
                "applied_at": now,
                "reviewed_at": now if not final_changed else old_ch.get("reviewed_at"),
                "reviewed_final_sha256": old_reviewed_sha,
                "apply_previous_auto_model_version": old_ch.get("auto_model_version"),
                "apply_final_changed": bool(final_changed),
                "apply_auto_changed": bool(auto_changed),
                "score_sha256": sha256_array(score_store) if score_store is not None else None,
                "uncertainty": uncertainty_summary(score_f32),
                "classification_threshold": CLASSIFICATION_THRESHOLD,
                "uncertainty_band": UNCERTAINTY_BAND,
                "disagreement": disagreement_summary(prev_auto, auto),
                "meta": dict(meta or old_ch.get("meta") or {}),
            }
        )
        # Compact High Impact summaries: current working finals vs the last
        # human-reviewed baseline.  Other channels are held at their current
        # saved finals (only this explicit channel was changed).
        baseline_summary = rec.get("baseline_summary")
        if baseline_summary is None and reviewed_base is not None:
            baseline_finals = {channel: reviewed_base}
            for other in self.grid.channels:
                if other == channel:
                    continue
                other_paths = self.channel_paths(block_id, other)
                baseline_finals[other] = read_zarr_array(
                    other_paths["reviewed_final"], expected_shape=shape, expected_dtype="uint8"
                )
            if any(mask is None for mask in baseline_finals.values()):
                baseline_summary = None
            else:
                baseline_summary = summary_from_finals(baseline_finals)
        current_finals: dict[str, np.ndarray | None] = {channel: np.asarray(final, dtype=np.uint8)}
        for other in self.grid.channels:
            if other != channel:
                current_finals[other] = read_zarr_array(
                    self.channel_paths(block_id, other)["final"],
                    expected_shape=shape,
                    expected_dtype="uint8",
                )
        current_summary = (
            summary_from_finals(current_finals)
            if all(mask is not None for mask in current_finals.values())
            else None
        )
        if current_summary is not None and baseline_summary is not None and not final_changed:
            # Nothing changed for the human-confirmed final; use the exact
            # reviewed summary (including its colocalization count) as current.
            current_summary = json.loads(json.dumps(baseline_summary))
        old_ch_status = rec.get("status")
        other_channels = dict(rec.get("channels") or {})
        other_channels[channel] = new_ch
        # A block is reviewed only if every channel's latest auto model is the
        # one that a human confirmed and the current final matches that review.
        any_needs_review = any(
            (c_rec.get("review_model_version") != c_rec.get("auto_model_version"))
            or (c_rec.get("apply_final_changed") is True)
            or (
                c_rec.get("reviewed_final_sha256") is not None
                and c_rec.get("final_sha256") != c_rec.get("reviewed_final_sha256")
            )
            for c_rec in other_channels.values()
        )
        if old_ch_status in (STATUS_REVIEWED, STATUS_NEEDS_REVIEW):
            rec_status = STATUS_NEEDS_REVIEW if any_needs_review else STATUS_REVIEWED
        else:
            rec_status = STATUS_NEEDS_REVIEW if final_changed else old_ch_status
        rec["channels"] = other_channels
        rec["status"] = rec_status
        if baseline_summary is not None:
            rec["baseline_summary"] = baseline_summary
        if current_summary is not None:
            rec["current_summary"] = current_summary
        rec["updated_at"] = now
        self.save_state()
        return new_ch

    # -- formal export ------------------------------------------------------
    def check_export_blockers(
        self, block_ids: Sequence[str] | None = None
    ) -> tuple[list[dict[str, Any]], list[str], list[str]]:
        """Return (structured blockers, scope, reasons).

        Scope defaults to every touched (non-pending) block in the workspace.
        Pending blocks inside an explicit scope block export.  The check is
        performed afresh on every call; nothing is exported on failure.
        """
        if block_ids is None:
            scope = sorted(
                bid
                for bid, rec in self.state.get("blocks", {}).items()
                if rec.get("status") != STATUS_PENDING and rec.get("status") is not None
            )
        else:
            scope = sorted(dict.fromkeys(str(b) for b in block_ids))
        blockers: list[dict[str, Any]] = []
        if not scope:
            blockers.append(
                {"code": "empty_scope", "block_id": None, "message": "导出范围为空：没有已审块。"}
            )
            return blockers, scope, ["导出范围为空：没有已审块。"]

        version_sets: dict[str, set[str | None]] = {ch: set() for ch in self.grid.channels}
        for block_id in scope:
            rec = self.block_record(block_id)
            status = self.block_status(block_id)
            if rec is None:
                blockers.append(
                    {"code": "unconfirmed_block", "block_id": block_id, "message": "待审/未确认"}
                )
                continue
            if rec.get("grid_hash") != self.grid.grid_hash:
                blockers.append(
                    {"code": "stale_grid", "block_id": block_id, "message": "网格已变更，块过期"}
                )
                continue
            if status != STATUS_REVIEWED:
                code = {
                    STATUS_PENDING: "unconfirmed_block",
                    STATUS_NEEDS_REVIEW: "needs_review",
                    STATUS_STALE: "stale",
                    STATUS_FAILED: "failed",
                }.get(status, "blocked_status")
                blockers.append(
                    {
                        "code": code,
                        "block_id": block_id,
                        "message": f"状态为「{status}」",
                    }
                )
                continue
            core = self.block_bounds(block_id)
            shape = bbox_shape(core)
            for ch in self.grid.channels:
                ch_rec = (rec.get("channels") or {}).get(ch) or {}
                if not ch_rec:
                    blockers.append(
                        {"code": "missing_channel", "block_id": block_id, "channel": ch, "message": "缺少该通道最终 Mask"}
                    )
                    continue
                auto_v = ch_rec.get("auto_model_version")
                review_v = ch_rec.get("review_model_version")
                version_sets[ch].add(str(review_v) if review_v is not None else None)
                if not review_v or review_v != auto_v:
                    blockers.append(
                        {
                            "code": "version_not_reviewed",
                            "block_id": block_id,
                            "channel": ch,
                            "message": "自动 Mask 已换模型版本但尚未重新确认",
                        }
                    )
                if self.model_record(ch, str(review_v)) is None and review_v:
                    blockers.append(
                        {
                            "code": "missing_model_version",
                            "block_id": block_id,
                            "channel": ch,
                            "message": f"块引用的模型版本 {review_v} 不存在",
                        }
                    )
                if ch_rec.get("apply_final_changed") is True:
                    blockers.append(
                        {
                            "code": "needs_review",
                            "block_id": block_id,
                            "channel": ch,
                            "message": "应用模型后最终 Mask 改变，仍需复核",
                        }
                    )
                elif (
                    ch_rec.get("reviewed_final_sha256") is not None
                    and ch_rec.get("final_sha256") != ch_rec.get("reviewed_final_sha256")
                ):
                    blockers.append(
                        {
                            "code": "needs_review",
                            "block_id": block_id,
                            "channel": ch,
                            "message": "最终 Mask 与最近一次人工确认不一致，仍需复核",
                        }
                    )
                if not (ch_rec.get("source_hash") or ""):
                    blockers.append(
                        {
                            "code": "missing_source_hash",
                            "block_id": block_id,
                            "channel": ch,
                            "message": "缺少原图数据版本，无法证明块未过期",
                        }
                    )
                try:
                    final = read_zarr_array(
                        self.channel_paths(block_id, ch)["final"],
                        expected_shape=shape,
                        expected_dtype="uint8",
                    )
                    if final is None:
                        raise LsaError("missing_final", "最终 Mask 不存在")
                    if sha256_array(final) != ch_rec.get("final_sha256"):
                        raise LsaError("final_changed", "最终 Mask 与已审记录不一致")
                except LsaError as exc:
                    blockers.append(
                        {
                            "code": "final_mask_invalid",
                            "block_id": block_id,
                            "channel": ch,
                            "message": exc.message,
                        }
                    )
        for ch, versions in version_sets.items():
            if len(versions) > 1 and not self.grid.allow_independent_block_training:
                labels = sorted(str(v) for v in versions)
                blockers.append(
                    {
                        "code": "mixed_model_versions",
                        "block_id": None,
                        "channel": ch,
                        "versions": labels,
                        "message": f"{ch} 混用模型版本 {labels}；当前项目要求同通道统一模型版本。",
                    }
                )
        reasons = _dedupe_messages(blockers)
        return blockers, scope, reasons

    def export_reviewed(
        self,
        block_ids: Sequence[str] | None = None,
        *,
        out_dir: Path | None = None,
        verify_raw: bool = False,
        raw_reader: Any = None,
    ) -> dict[str, Any]:
        """Formal export using only committed final masks + version manifest.

        Returns ``{"ok": False, "blockers": [...], "scope": [...]}`` without
        creating output on any blocker.  On success returns the manifest.
        """
        blockers, scope, reasons = self.check_export_blockers(block_ids)
        if not blockers and verify_raw and raw_reader is not None:
            for block_id in scope:
                rec = self.block_record(block_id) or {}
                for ch in self.grid.channels:
                    ch_rec = (rec.get("channels") or {}).get(ch) or {}
                    try:
                        actual = raw_reader(block_id, ch)
                        if actual != ch_rec.get("source_hash"):
                            blockers.append(
                                {
                                    "code": "stale_raw",
                                    "block_id": block_id,
                                    "channel": ch,
                                    "message": "原图数据已变化，块过期",
                                }
                            )
                            self.mark_stale(block_id, "raw_changed")
                    except Exception as exc:
                        blockers.append(
                            {
                                "code": "raw_verify_failed",
                                "block_id": block_id,
                                "channel": ch,
                                "message": f"原图版本核验失败：{exc}",
                            }
                        )
            reasons = _dedupe_messages(blockers)
        if blockers:
            return {
                "ok": False,
                "blockers": blockers,
                "scope": scope,
                "reasons": reasons,
                "message": "正式导出被阻塞：" + "；".join(reasons[:12]),
            }

        stamp = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:4]
        final_dir = Path(out_dir) if out_dir is not None else self.exports_dir / f"export_{stamp}"
        if out_dir is not None and final_dir.exists() and any(final_dir.iterdir()):
            raise LsaError("export_target_not_empty", f"导出目录已存在且非空：{final_dir}")
        stage = final_dir.with_name(final_dir.name + f".staging-{uuid.uuid4().hex[:6]}")
        stage.mkdir(parents=True, exist_ok=False)
        try:
            blocks_manifest: list[dict[str, Any]] = []
            totals = {ch: {"positive_voxels": 0, "voxels": 0} for ch in self.grid.channels}
            coloc_tot = {"colocalized_voxels": 0, "voxels": 0}
            version_rows: list[dict[str, Any]] = []
            for block_id in scope:
                rec = self.block_record(block_id) or {}
                core = self.block_bounds(block_id)
                channels_out: dict[str, Any] = {}
                finals: dict[str, np.ndarray] = {}
                for ch in self.grid.channels:
                    ch_rec = (rec.get("channels") or {}).get(ch) or {}
                    final = read_zarr_array(
                        self.channel_paths(block_id, ch)["final"],
                        expected_shape=bbox_shape(core),
                        expected_dtype="uint8",
                    )
                    if final is None:
                        raise LsaError("missing_final", f"块 {block_id}/{ch} 的最终 Mask 不存在")
                    # Re-apply only 0/1, then export exactly this final mask.
                    final = (final > 0).astype(np.uint8)
                    rel_mask = Path("masks") / ch / f"{block_id}.zarr"
                    write_zarr_atomic(stage / rel_mask, final, level=1)
                    counts = mask_counts(final)
                    totals[ch]["positive_voxels"] += counts["positive_voxels"]
                    totals[ch]["voxels"] += counts["voxels"]
                    version = str(ch_rec.get("review_model_version") or ch_rec.get("auto_model_version") or "")
                    channels_out[ch] = {
                        "model_version": version,
                        "auto_model_version": str(ch_rec.get("auto_model_version") or ""),
                        "source_hash": ch_rec.get("source_hash"),
                        "final_sha256": sha256_array(final),
                        "positive_voxels": counts["positive_voxels"],
                        "voxels": counts["voxels"],
                        "positive_fraction": counts["positive_fraction"],
                        "mask_path": rel_mask.as_posix(),
                    }
                    finals[ch] = final
                    version_rows.append(
                        {
                            "block_id": block_id,
                            "channel": ch,
                            "model_version": version,
                            "core_bbox_zyx": json.dumps([list(s) for s in core]),
                            "final_sha256": channels_out[ch]["final_sha256"],
                            "positive_voxels": counts["positive_voxels"],
                            "voxels": counts["voxels"],
                        }
                    )
                coloc = colocalization_counts(finals) if finals else {}
                if coloc:
                    coloc_tot["colocalized_voxels"] += int(coloc["colocalized_voxels"])
                    coloc_tot["voxels"] += int(coloc["voxels"])
                blocks_manifest.append(
                    {
                        "block_id": block_id,
                        "core_bbox_zyx": [list(span) for span in core],
                        "shape_zyx": list(bbox_shape(core)),
                        "status_at_export": STATUS_REVIEWED,
                        "channels": channels_out,
                        "colocalized_voxels": int(coloc.get("colocalized_voxels", 0)),
                        "colocalization_voxels": int(coloc.get("voxels", 0)),
                        "colocalized_fraction": float(coloc.get("colocalized_fraction", 0.0)),
                    }
                )
            stats = {
                "scope": "core_only_half_open_original_zyx",
                "basis": "final_mask_only",
                "voxel_volume_um3": self.grid.voxel_volume_um3,
                "channels": {
                    ch: {
                        **totals[ch],
                        "positive_fraction": (float(totals[ch]["positive_voxels"]) / totals[ch]["voxels"])
                        if totals[ch]["voxels"]
                        else 0.0,
                    }
                    for ch in self.grid.channels
                },
                "colocalization": {
                    **coloc_tot,
                    "fraction": (float(coloc_tot["colocalized_voxels"]) / coloc_tot["voxels"])
                    if coloc_tot["voxels"]
                    else 0.0,
                },
            }
            manifest = {
                "schema_version": SCHEMA_VERSION,
                "plugin": "lsa",
                "display_name": "Lightseekr Annotator",
                "sample_id": self.grid.sample_id,
                "created_at": now_string(),
                "grid": self.grid.as_dict(include_runtime=True),
                "grid_hash": self.grid.grid_hash,
                "feature_signature": self.grid.feature_signature,
                "allow_independent_block_training": self.grid.allow_independent_block_training,
                "uniform_model_version_per_channel": not self.grid.allow_independent_block_training,
                "scope_block_ids": scope,
                "blocks": blocks_manifest,
                "stats": stats,
                "mask_dtype": "uint8",
                "mask_meaning": {"0": "negative/not positive", "1": "positive", "2_never_written": "not present"},
                "version_manifest_csv": "block_versions.csv",
            }
            atomic_write_json(stage / "manifest.json", manifest)
            with open(stage / "block_versions.csv", "w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "block_id",
                        "channel",
                        "model_version",
                        "core_bbox_zyx",
                        "final_sha256",
                        "positive_voxels",
                        "voxels",
                    ],
                )
                writer.writeheader()
                writer.writerows(version_rows)
            if final_dir.exists():
                if any(final_dir.iterdir()):
                    raise LsaError("export_target_not_empty", f"导出目录已存在且非空：{final_dir}")
                final_dir.rmdir()
            final_dir.parent.mkdir(parents=True, exist_ok=True)
            os.replace(stage, final_dir)
            manifest["output_dir"] = str(final_dir)
            return {"ok": True, "blockers": [], "scope": scope, "manifest": manifest, "output_dir": str(final_dir)}
        except Exception:
            shutil.rmtree(stage, ignore_errors=True)
            raise


def _dedupe_messages(blockers: Sequence[Mapping[str, Any]]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for blocker in blockers:
        bid = blocker.get("block_id")
        ch = blocker.get("channel")
        prefix = ""
        if bid:
            prefix = str(bid) + (f"/{ch}" if ch else "") + "："
        elif ch:
            prefix = f"{ch}："
        msg = prefix + str(blocker.get("message") or blocker.get("code"))
        if msg not in seen:
            seen.add(msg)
            out.append(msg)
    return out
