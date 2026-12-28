"""LSA (Lightseekr Annotator) core: grid, labels, features, forest, masks.

The pixel feature pipeline and the 64-tree random forest are ported from the
existing cFos annotation toys in
``S:/Arivis_Analysis/_active/YF2026072101/Temp``
(``full_inference_rf.py`` / ``cumulative_rf.py``).  They keep the same five
features, normalisation, forest parameters and exact Numba tree traversal; the
new part is that each ROI block is the unit of prediction and versioning.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter, sobel


SCHEMA_VERSION = 1
FEATURE_VERSION = "lsa-rf-local-v1"
FEATURE_NAMES = ("raw", "gauss1.5", "gauss4", "dog", "grad")
MIN_PIXELS_PER_CLASS = 5
MAX_TRAIN_PER_CLASS = 30000
DEFAULT_HALO_ZYX = (0, 32, 32)

# Exact existing classifier parameters (cumulative_rf.fit_cumulative_model).
RF_PARAMS: dict[str, Any] = {
    "n_estimators": 64,
    "max_depth": 18,
    "min_samples_leaf": 2,
    "n_jobs": -1,
    "class_weight": "balanced",
    "random_state": 0,
}

STATUS_PENDING = "pending"
STATUS_REVIEWED = "reviewed"
STATUS_NEEDS_REVIEW = "needs_review"
STATUS_STALE = "stale"
STATUS_FAILED = "failed"
ALL_STATUSES = (
    STATUS_PENDING,
    STATUS_REVIEWED,
    STATUS_NEEDS_REVIEW,
    STATUS_STALE,
    STATUS_FAILED,
)
STATUS_LABELS = {
    STATUS_PENDING: "待审",
    STATUS_REVIEWED: "已审",
    STATUS_NEEDS_REVIEW: "待复核",
    STATUS_STALE: "过期",
    STATUS_FAILED: "失败",
}
STATUS_COLORS = {
    STATUS_PENDING: "#8a96a3",
    STATUS_REVIEWED: "#36a269",
    STATUS_NEEDS_REVIEW: "#e6a23c",
    STATUS_STALE: "#9a7bd4",
    STATUS_FAILED: "#e05252",
}

CORRECTION_FOLLOW = 0
CORRECTION_FORCE_POSITIVE = 1
CORRECTION_FORCE_NEGATIVE = -1

RGB_ADDED = (0.16, 0.48, 1.0)       # blue
RGB_REMOVED = (1.0, 0.22, 0.22)     # red


class LsaError(RuntimeError):
    """User-actionable error with a stable code for tests and the status bar."""

    def __init__(self, code: str, message: str, *, details: Any = None):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.details = details

    def as_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


BBox = tuple[tuple[int, int], tuple[int, int], tuple[int, int]]


def _triple_int(value: Sequence[int], name: str, *, positive: bool = True) -> tuple[int, int, int]:
    if len(value) != 3:
        raise LsaError("invalid_shape", f"{name} 必须为三个整数 (z,y,x)：{value!r}")
    out = tuple(int(v) for v in value)
    if positive and any(v <= 0 for v in out):
        raise LsaError("invalid_shape", f"{name} 必须为正数：{out}")
    return out  # type: ignore[return-value]


def _triple_float(value: Sequence[float], name: str) -> tuple[float, float, float]:
    if len(value) != 3:
        raise LsaError("invalid_spacing", f"{name} 必须为三个正数 (z,y,x) µm：{value!r}")
    out = tuple(float(v) for v in value)
    if not all(np.isfinite(out)) or any(v <= 0 for v in out):
        raise LsaError("invalid_spacing", f"{name} 必须是有限正数：{out}")
    return out  # type: ignore[return-value]


def default_transform(spacing_zyx: Sequence[float]) -> tuple[tuple[float, ...], ...]:
    sz, sy, sx = _triple_float(spacing_zyx, "spacing")
    return (
        (sz, 0.0, 0.0, 0.0),
        (0.0, sy, 0.0, 0.0),
        (0.0, 0.0, sx, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    )


@dataclass(frozen=True)
class GridConfig:
    """Immutable geometry/model contract for one sample workspace.

    ``channel_transforms`` are complete local-voxel-index -> physical-µm 4x4
    matrices; spacing is never multiplied again.  P0 accepts an explicitly
    asserted, shared, axis-aligned physical grid.  Anything else is rejected
    instead of silently assuming alignment.
    """

    sample_id: str
    full_shape_zyx: tuple[int, int, int]
    block_shape_zyx: tuple[int, int, int]
    spacing_zyx_um: tuple[float, float, float]
    channels: tuple[str, ...]
    channel_transforms: Mapping[str, tuple[tuple[float, ...], ...]]
    allow_independent_block_training: bool = False
    halo_zyx: tuple[int, int, int] = DEFAULT_HALO_ZYX
    # Optional P1 Frozen Encoder feature-definition signature.  ``None`` is the
    # default/off path and deliberately leaves the feature hash byte-identical
    # to the P0 five-feature path so existing classifiers stay reusable.
    encoder_signature: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "sample_id", str(self.sample_id))
        object.__setattr__(
            self, "full_shape_zyx", _triple_int(self.full_shape_zyx, "full_shape_zyx")
        )
        object.__setattr__(
            self, "block_shape_zyx", _triple_int(self.block_shape_zyx, "block_shape_zyx")
        )
        object.__setattr__(self, "spacing_zyx_um", _triple_float(self.spacing_zyx_um, "spacing_zyx_um"))
        object.__setattr__(self, "channels", tuple(str(c) for c in self.channels))
        object.__setattr__(
            self,
            "halo_zyx",
            tuple(max(0, int(v)) for v in _triple_int(self.halo_zyx, "halo_zyx", positive=False)),
        )
        if not self.channels or len(set(self.channels)) != len(self.channels):
            raise LsaError("invalid_channels", f"通道列表为空或重复：{self.channels!r}")
        expected = default_transform(self.spacing_zyx_um)
        norm: dict[str, tuple[tuple[float, ...], ...]] = {}
        for ch in self.channels:
            raw = self.channel_transforms.get(ch) if self.channel_transforms else None
            if raw is None:
                raise LsaError(
                    "missing_channel_transform",
                    f"缺少通道 {ch} 到统一物理坐标的 transform；不会猜测通道对齐。",
                )
            arr = np.asarray(raw, dtype=np.float64)
            if arr.shape != (4, 4) or not np.all(np.isfinite(arr)):
                raise LsaError(
                    "invalid_channel_transform",
                    f"通道 {ch} 的 transform 必须是有限的 4×4 矩阵。",
                )
            if not np.allclose(arr[3], [0.0, 0.0, 0.0, 1.0], atol=1e-9):
                raise LsaError(
                    "invalid_channel_transform",
                    f"通道 {ch} 的 transform 最后一行必须为 [0,0,0,1]。",
                )
            if not np.allclose(arr, expected, rtol=0.0, atol=1e-9):
                raise LsaError(
                    "unsupported_channel_transform",
                    f"通道 {ch} 的 transform 不是声明的共享轴对齐体素网格。"
                    "P0 不猜测旋转或错位通道；请先统一到同一物理网格。",
                )
            norm[ch] = tuple(tuple(float(v) for v in row) for row in arr)
        object.__setattr__(self, "channel_transforms", norm)
        object.__setattr__(self, "allow_independent_block_training", bool(self.allow_independent_block_training))
        object.__setattr__(
            self, "encoder_signature", str(self.encoder_signature) if self.encoder_signature else None
        )

    @property
    def grid_shape(self) -> tuple[int, int, int]:
        nz = int(np.ceil(self.full_shape_zyx[0] / self.block_shape_zyx[0]))
        ny = int(np.ceil(self.full_shape_zyx[1] / self.block_shape_zyx[1]))
        nx = int(np.ceil(self.full_shape_zyx[2] / self.block_shape_zyx[2]))
        return nz, ny, nx

    @property
    def voxel_volume_um3(self) -> float:
        sz, sy, sx = self.spacing_zyx_um
        return float(sz * sy * sx)

    def as_dict(self, *, include_runtime: bool = False) -> dict[str, Any]:
        payload = {
            "sample_id": self.sample_id,
            "full_shape_zyx": list(self.full_shape_zyx),
            "block_shape_zyx": list(self.block_shape_zyx),
            "spacing_zyx_um": list(self.spacing_zyx_um),
            "channels": list(self.channels),
            "channel_transforms": {
                ch: [list(row) for row in self.channel_transforms[ch]] for ch in self.channels
            },
        }
        if include_runtime:
            payload["allow_independent_block_training"] = self.allow_independent_block_training
            payload["halo_zyx"] = list(self.halo_zyx)
            if self.encoder_signature is not None:
                payload["encoder_signature"] = self.encoder_signature
        return payload

    @property
    def grid_hash(self) -> str:
        blob = json.dumps(self.as_dict(include_runtime=False), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    @property
    def feature_signature(self) -> str:
        payload = {
            "feature_version": FEATURE_VERSION,
            "grid_hash": self.grid_hash,
            "halo_zyx": list(self.halo_zyx),
            "feature_names": list(FEATURE_NAMES),
            "rf_params": RF_PARAMS,
        }
        if self.encoder_signature is not None:
            payload["encoder_signature"] = self.encoder_signature
        blob = json.dumps(payload, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def with_allow_independent(self, allowed: bool) -> "GridConfig":
        return GridConfig(
            sample_id=self.sample_id,
            full_shape_zyx=self.full_shape_zyx,
            block_shape_zyx=self.block_shape_zyx,
            spacing_zyx_um=self.spacing_zyx_um,
            channels=self.channels,
            channel_transforms=self.channel_transforms,
            allow_independent_block_training=bool(allowed),
            halo_zyx=self.halo_zyx,
            encoder_signature=self.encoder_signature,
        )


def grid_config_from_dict(data: Mapping[str, Any]) -> GridConfig:
    transforms = data.get("channel_transforms")
    if not isinstance(transforms, Mapping):
        raise LsaError(
            "missing_channel_transform",
            "配置缺少 channel_transforms；不会猜测通道对齐。",
        )
    return GridConfig(
        sample_id=str(data.get("sample_id") or "sample"),
        full_shape_zyx=tuple(data["full_shape_zyx"]),
        block_shape_zyx=tuple(data["block_shape_zyx"]),
        spacing_zyx_um=tuple(data["spacing_zyx_um"]),
        channels=tuple(data["channels"]),
        channel_transforms={
            str(ch): tuple(tuple(float(v) for v in row) for row in mat)
            for ch, mat in transforms.items()
        },
        allow_independent_block_training=bool(data.get("allow_independent_block_training", False)),
        halo_zyx=tuple(data.get("halo_zyx", DEFAULT_HALO_ZYX)),
        encoder_signature=data.get("encoder_signature"),
    )


def block_id_for(indices: Sequence[int]) -> str:
    bz, by, bx = (int(v) for v in indices)
    return f"z{bz:04d}_y{by:04d}_x{bx:04d}"


def parse_block_id(block_id: str) -> tuple[int, int, int] | None:
    parts = str(block_id).split("_")
    if len(parts) != 3:
        return None
    try:
        z = int(parts[0][1:]) if parts[0].startswith("z") else None
        y = int(parts[1][1:]) if parts[1].startswith("y") else None
        x = int(parts[2][1:]) if parts[2].startswith("x") else None
    except ValueError:
        return None
    if z is None or y is None or x is None:
        return None
    return z, y, x


def spec_for_indices(grid: GridConfig, indices: Sequence[int]) -> dict[str, Any] | None:
    bz, by, bx = (int(v) for v in indices)
    gz, gy, gx = grid.grid_shape
    if not (0 <= bz < gz and 0 <= by < gy and 0 <= bx < gx):
        return None
    bsz, bsy, bsx = grid.block_shape_zyx
    fz, fy, fx = grid.full_shape_zyx
    bounds: BBox = (
        (bz * bsz, min((bz + 1) * bsz, fz)),
        (by * bsy, min((by + 1) * bsy, fy)),
        (bx * bsx, min((bx + 1) * bsx, fx)),
    )
    return {
        "block_id": block_id_for((bz, by, bx)),
        "indices_zyx": [bz, by, bx],
        "core_bbox_zyx": bounds,
        "grid_shape_zyx": grid.grid_shape,
        "spacing_zyx_um": grid.spacing_zyx_um,
        "grid_hash": grid.grid_hash,
    }


def grid_blocks(grid: GridConfig) -> list[dict[str, Any]]:
    """All blocks in original queue order: z-block, y-block, x-block."""
    return [
        spec
        for bz, by, bx in np.ndindex(grid.grid_shape)  # np.ndindex is row-major C order
        for spec in (spec_for_indices(grid, (bz, by, bx)),)
        if spec is not None
    ]


def bbox_shape(bounds: BBox) -> tuple[int, int, int]:
    return tuple(int(b - a) for a, b in bounds)  # type: ignore[return-value]


def expand_bounds(core: BBox, halo_zyx: Sequence[int], full_shape: Sequence[int]) -> BBox:
    out = []
    for axis, (a, b) in enumerate(core):
        h = int(halo_zyx[axis])
        out.append((max(0, int(a) - h), min(int(full_shape[axis]), int(b) + h)))
    return tuple(out)  # type: ignore[return-value]


def core_slice_within_expanded(core: BBox, expanded: BBox) -> tuple[slice, slice, slice]:
    return tuple(slice(int(a - ea), int(b - ea)) for (a, b), (ea, eb) in zip(core, expanded))  # type: ignore[return-value]


def zoom_lookalike_bbox(bounds: Any) -> BBox:
    """Coerce persisted ``[[a,b],...]`` into a validated half-open bounding box."""
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 3:
        raise LsaError("invalid_bbox", f"坏块坐标：{bounds!r}")
    out = []
    for span in bounds:
        if not isinstance(span, (list, tuple)) or len(span) != 2:
            raise LsaError("invalid_bbox", f"坏块坐标：{bounds!r}")
        a, b = int(span[0]), int(span[1])
        if b <= a:
            raise LsaError("invalid_bbox", f"坏块坐标（左闭右开为空）：{bounds!r}")
        out.append((a, b))
    return tuple(out)  # type: ignore[return-value]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_array(array: np.ndarray) -> str:
    arr = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(arr.dtype).encode("ascii"))
    digest.update(str(tuple(int(v) for v in arr.shape)).encode("ascii"))
    digest.update(memoryview(arr).cast("B"))
    return digest.hexdigest()


def sha256_json(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    ).hexdigest()


# ---------------------------------------------------------------------------
# Existing five-feature pipeline (exact port)
# ---------------------------------------------------------------------------


def normalize_image(image: np.ndarray) -> np.ndarray:
    """log1p -> per-slice finite percentile (0.5, 99.5) -> [0,1] float32."""
    work = np.log1p(np.asarray(image, dtype=np.float32))
    finite = np.isfinite(work)
    if not finite.any():
        return np.zeros_like(work, dtype=np.float32)
    lo, hi = np.percentile(work[finite], (0.5, 99.5))
    if not np.isfinite(hi) or hi <= lo:
        hi = lo + 1.0
    return np.clip((work - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def feature_matrix(raw_slice: np.ndarray) -> np.ndarray:
    """Return (H*W, 5) float32: raw, gauss1.5, gauss4, DoG, Sobel magnitude."""
    arr = np.asarray(raw_slice)
    if arr.ndim != 2:
        raise LsaError("invalid_slice", f"特征仅处理二维切片，得到 {arr.shape}")
    x = normalize_image(arr)
    g1 = gaussian_filter(x, sigma=1.5)
    g4 = gaussian_filter(x, sigma=4.0)
    grad = np.hypot(sobel(g1, axis=0), sobel(g1, axis=1))
    h, w = x.shape
    matrix = np.empty((h * w, 5), dtype=np.float32)
    matrix[:, 0] = x.reshape(-1)
    matrix[:, 1] = g1.reshape(-1)
    matrix[:, 2] = g4.reshape(-1)
    matrix[:, 3] = g1.reshape(-1)
    matrix[:, 3] -= g4.reshape(-1)
    matrix[:, 4] = grad.reshape(-1)
    return matrix


def feature_matrix_for_halo(
    raw_expanded: np.ndarray, core: BBox, expanded: BBox
) -> np.ndarray:
    """Features of a 2-D expanded crop, cropped to the half-open core."""
    matrix = feature_matrix(raw_expanded)
    shape_exp = tuple(int(b - a) for a, b in expanded)
    core_slices = tuple(slice(int(a - ea), int(b - ea)) for (a, b), (ea, eb) in zip(core, expanded))
    view = matrix.reshape(shape_exp + (5,))[core_slices + (slice(None),)]
    return np.ascontiguousarray(view.reshape(-1, 5))


# ---------------------------------------------------------------------------
# Exact Numba forest traversal (ported from full_inference_rf.py)
# ---------------------------------------------------------------------------


def compile_binary_forest(model: Any) -> dict[str, Any]:
    classes = [int(c) for c in np.asarray(model.classes_)]
    if set(classes) != {1, 2}:
        raise LsaError(
            "unsupported_model_classes",
            f"LSA 的自动 Mask 仅支持类别 {{1:前景, 2:背景}} 的随机森林；得到 {classes}",
        )
    class1_column = classes.index(1)
    lefts, rights, features, thresholds, class1_probs, roots = [], [], [], [], [], []
    offset = 0
    for estimator in model.estimators_:
        tree = estimator.tree_
        count = int(tree.node_count)
        left = tree.children_left.astype(np.int32).copy()
        right = tree.children_right.astype(np.int32).copy()
        left[left >= 0] += offset
        right[right >= 0] += offset
        roots.append(offset)
        offset += count
        lefts.append(left)
        rights.append(right)
        features.append(tree.feature.astype(np.int32))
        thresholds.append(tree.threshold.astype(np.float64))
        class1_probs.append(tree.value[:, 0, class1_column].astype(np.float64))
    return {
        "lefts": np.concatenate(lefts),
        "rights": np.concatenate(rights),
        "features": np.concatenate(features),
        "thresholds": np.concatenate(thresholds),
        "class1_probs": np.concatenate(class1_probs),
        "roots": np.asarray(roots, dtype=np.int32),
        "n_trees": len(roots),
        "total_nodes": offset,
        "class_ids": classes,
    }


try:  # Numba is optional for pure unit tests, required for fast GUI prediction.
    from numba import config as _numba_config, njit, prange

    @njit(parallel=False, fastmath=False, cache=False)
    def _rf_loop_kernel(
        features_matrix,
        lefts,
        rights,
        split_features,
        thresholds,
        class1_probs,
        roots,
        n_trees,
        out,
    ):
        n_rows = features_matrix.shape[0]
        for i in prange(n_rows):
            x0 = features_matrix[i, 0]
            x1 = features_matrix[i, 1]
            x2 = features_matrix[i, 2]
            x3 = features_matrix[i, 3]
            x4 = features_matrix[i, 4]
            total = 0.0
            for tree_index in range(n_trees):
                node = roots[tree_index]
                while lefts[node] >= 0:
                    split_feature = split_features[node]
                    if split_feature == 0:
                        value = x0
                    elif split_feature == 1:
                        value = x1
                    elif split_feature == 2:
                        value = x2
                    elif split_feature == 3:
                        value = x3
                    else:
                        value = x4
                    if value <= thresholds[node]:
                        node = lefts[node]
                    else:
                        node = rights[node]
                total += class1_probs[node]
            if total >= 0.5 * n_trees:
                out[i] = 1
            else:
                out[i] = 0

    @njit(parallel=False, fastmath=False, cache=False)
    def _rf_proba_kernel(
        features_matrix,
        lefts,
        rights,
        split_features,
        thresholds,
        class1_probs,
        roots,
        n_trees,
        out,
    ):
        n_rows = features_matrix.shape[0]
        for i in prange(n_rows):
            x0 = features_matrix[i, 0]
            x1 = features_matrix[i, 1]
            x2 = features_matrix[i, 2]
            x3 = features_matrix[i, 3]
            x4 = features_matrix[i, 4]
            total = 0.0
            for tree_index in range(n_trees):
                node = roots[tree_index]
                while lefts[node] >= 0:
                    split_feature = split_features[node]
                    if split_feature == 0:
                        value = x0
                    elif split_feature == 1:
                        value = x1
                    elif split_feature == 2:
                        value = x2
                    elif split_feature == 3:
                        value = x3
                    else:
                        value = x4
                    if value <= thresholds[node]:
                        node = lefts[node]
                    else:
                        node = rights[node]
                total += class1_probs[node]
            out[i] = total / n_trees

    @njit(parallel=True, fastmath=False, cache=False)
    def _rf_loop_kernel_generic(
        features_matrix,
        lefts,
        rights,
        split_features,
        thresholds,
        class1_probs,
        roots,
        n_trees,
        out,
    ):
        n_rows = features_matrix.shape[0]
        for i in prange(n_rows):
            total = 0.0
            for tree_index in range(n_trees):
                node = roots[tree_index]
                while lefts[node] >= 0:
                    if features_matrix[i, split_features[node]] <= thresholds[node]:
                        node = lefts[node]
                    else:
                        node = rights[node]
                total += class1_probs[node]
            if total >= 0.5 * n_trees:
                out[i] = 1
            else:
                out[i] = 0

    @njit(parallel=True, fastmath=False, cache=False)
    def _rf_proba_kernel_generic(
        features_matrix,
        lefts,
        rights,
        split_features,
        thresholds,
        class1_probs,
        roots,
        n_trees,
        out,
    ):
        n_rows = features_matrix.shape[0]
        for i in prange(n_rows):
            total = 0.0
            for tree_index in range(n_trees):
                node = roots[tree_index]
                while lefts[node] >= 0:
                    if features_matrix[i, split_features[node]] <= thresholds[node]:
                        node = lefts[node]
                    else:
                        node = rights[node]
                total += class1_probs[node]
            out[i] = total / n_trees

    @njit(parallel=True, fastmath=False, cache=False)
    def _rf_fused_kernel_generic(
        features_matrix,
        lefts,
        rights,
        split_features,
        thresholds,
        class1_probs,
        roots,
        n_trees,
        out_mask,
        out_probs,
    ):
        n_rows = features_matrix.shape[0]
        for i in prange(n_rows):
            total = 0.0
            for tree_index in range(n_trees):
                node = roots[tree_index]
                while lefts[node] >= 0:
                    if features_matrix[i, split_features[node]] <= thresholds[node]:
                        node = lefts[node]
                    else:
                        node = rights[node]
                total += class1_probs[node]
            out_probs[i] = total / n_trees
            if total >= 0.5 * n_trees:
                out_mask[i] = 1
            else:
                out_mask[i] = 0

    @njit(parallel=True, fastmath=False, cache=False)
    def _rf_fused_split_kernel(
        trad_matrix,
        enc_matrix,
        lefts,
        rights,
        split_features,
        thresholds,
        class1_probs,
        roots,
        n_trees,
        n_traditional,
        out_mask,
        out_probs,
    ):
        n_rows = trad_matrix.shape[0]
        for i in prange(n_rows):
            total = 0.0
            for tree_index in range(n_trees):
                node = roots[tree_index]
                while lefts[node] >= 0:
                    feature = split_features[node]
                    if feature < n_traditional:
                        value = trad_matrix[i, feature]
                    else:
                        value = enc_matrix[i, feature - n_traditional]
                    if value <= thresholds[node]:
                        node = lefts[node]
                    else:
                        node = rights[node]
                total += class1_probs[node]
            out_probs[i] = total / n_trees
            if total >= 0.5 * n_trees:
                out_mask[i] = 1
            else:
                out_mask[i] = 0

    _HAS_NUMBA = True
except Exception:  # pragma: no cover - exercised only without numba
    _HAS_NUMBA = False
    _numba_config = None
    _rf_loop_kernel = None
    _rf_proba_kernel = None
    _rf_loop_kernel_generic = None
    _rf_proba_kernel_generic = None
    _rf_fused_kernel_generic = None
    _rf_fused_split_kernel = None


def _predict_numpy(
    matrix: np.ndarray,
    forest: Mapping[str, Any],
    *,
    chunk_rows: int = 131072,
) -> np.ndarray:
    n_rows = int(matrix.shape[0])
    out = np.zeros(n_rows, dtype=np.uint8)
    lefts = forest["lefts"]
    rights = forest["rights"]
    features = forest["features"]
    thresholds = forest["thresholds"]
    probs = forest["class1_probs"]
    roots = forest["roots"]
    n_trees = int(forest["n_trees"])
    for start in range(0, n_rows, chunk_rows):
        stop = min(n_rows, start + chunk_rows)
        block = np.asarray(matrix[start:stop])
        totals = np.zeros(stop - start, dtype=np.float64)
        for tree_index in range(n_trees):
            nodes = np.full(stop - start, int(roots[tree_index]), dtype=np.int64)
            active = np.ones(stop - start, dtype=bool)
            while np.any(active):
                left = lefts[nodes[active]]
                internal = left >= 0
                if not np.any(internal):
                    break
                idx = np.flatnonzero(active)[internal]
                nd = nodes[idx]
                feat = features[nd]
                vals = block[idx, feat]
                go_left = vals <= thresholds[nd]
                nodes[idx] = np.where(go_left, lefts[nd], rights[nd])
                still = lefts[nodes[idx]] >= 0
                new_active = np.zeros(stop - start, dtype=bool)
                new_active[idx[still]] = True
                active = new_active
            totals += probs[nodes]
        out[start:stop] = (totals >= 0.5 * n_trees).astype(np.uint8)
    return out


def predict_foreground(
    matrix: np.ndarray,
    forest: Mapping[str, Any],
    *,
    use_fast: bool = True,
    use_legacy_serial: bool = False,
) -> np.ndarray:
    """Exact binary RF prediction (class-1 forest probability >= 0.5)."""
    n_rows = int(matrix.shape[0])
    if _HAS_NUMBA and use_fast:
        out = np.zeros(n_rows, dtype=np.uint8)
        m = np.ascontiguousarray(matrix, dtype=np.float32)
        # The old five-feature serial kernel is retained only as an explicit
        # validation/rollback path; the generic parallel kernel is the default
        # for both 5 and 133 feature matrices.
        kernel = (
            _rf_loop_kernel
            if use_legacy_serial and m.shape[1] == 5
            else _rf_loop_kernel_generic
        )
        kernel(
            m, forest["lefts"], forest["rights"], forest["features"],
            forest["thresholds"], forest["class1_probs"], forest["roots"],
            int(forest["n_trees"]), out,
        )
        return out
    return _predict_numpy(matrix, forest)


def _predict_scores_numpy(matrix: np.ndarray, forest: Mapping[str, Any], chunk_rows: int = 131072) -> np.ndarray:
    n_rows = int(matrix.shape[0])
    out = np.zeros(n_rows, dtype=np.float32)
    lefts, rights = forest["lefts"], forest["rights"]
    features, thresholds, probs, roots = forest["features"], forest["thresholds"], forest["class1_probs"], forest["roots"]
    n_trees = int(forest["n_trees"])
    for start in range(0, n_rows, chunk_rows):
        stop = min(n_rows, start + chunk_rows)
        block = np.asarray(matrix[start:stop])
        totals = np.zeros(stop - start, dtype=np.float64)
        for tree_index in range(n_trees):
            nodes = np.full(stop - start, int(roots[tree_index]), dtype=np.int64)
            active = np.ones(stop - start, dtype=bool)
            while np.any(active):
                idx = np.flatnonzero(active)
                nd = nodes[idx]
                left = lefts[nd]
                internal = left >= 0
                if not np.any(internal):
                    break
                idx, nd, left = idx[internal], nd[internal], left[internal]
                vals = block[idx, features[nd]]
                nodes[idx] = np.where(vals <= thresholds[nd], left, rights[nd])
                active = np.zeros(stop - start, dtype=bool)
                active[idx[lefts[nodes[idx]] >= 0]] = True
            totals += probs[nodes]
        out[start:stop] = (totals / n_trees).astype(np.float32)
    return out


def predict_scores(
    matrix: np.ndarray,
    forest: Mapping[str, Any],
    *,
    use_fast: bool = True,
    use_legacy_serial: bool = False,
) -> np.ndarray:
    """Exact binary RF class-1 probability in [0,1] from existing trees only.

    This is an existing-forest inference product for the optional P1
    Uncertainty score; it is never used to add extra inference when a stored
    score is absent.
    """
    n_rows = int(matrix.shape[0])
    if _HAS_NUMBA and use_fast:
        out = np.zeros(n_rows, dtype=np.float32)
        m = np.ascontiguousarray(matrix, dtype=np.float32)
        kernel = (
            _rf_proba_kernel
            if use_legacy_serial and m.shape[1] == 5
            else _rf_proba_kernel_generic
        )
        kernel(
            m, forest["lefts"], forest["rights"], forest["features"],
            forest["thresholds"], forest["class1_probs"], forest["roots"],
            int(forest["n_trees"]), out,
        )
        return out
    return _predict_scores_numpy(matrix, forest)


def predict_masks_and_scores(
    matrix: np.ndarray,
    forest: Mapping[str, Any],
    *,
    use_fast: bool = True,
    use_legacy_serial: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """One forest traversal accumulating both hard mask and class-1 score.

    The hard mask uses the exact old ``total >= 0.5 * n_trees`` rule on the
    same per-tree accumulation as the score; it is not recomputed by
    thresholding a rounded probability.  When Numba is unavailable or the
    explicit legacy serial path is requested, the two old functions run
    separately so outputs remain identical.
    """
    if use_legacy_serial or not use_fast:
        mask = predict_foreground(
            matrix, forest, use_fast=use_fast, use_legacy_serial=use_legacy_serial
        )
        scores = predict_scores(
            matrix, forest, use_fast=use_fast, use_legacy_serial=use_legacy_serial
        )
        return mask, scores
    if not _HAS_NUMBA:
        return _predict_numpy(matrix, forest), _predict_scores_numpy(matrix, forest)
    n_rows = int(matrix.shape[0])
    m = np.ascontiguousarray(matrix, dtype=np.float32)
    mask = np.zeros(n_rows, dtype=np.uint8)
    scores = np.zeros(n_rows, dtype=np.float32)
    _rf_fused_kernel_generic(
        m, forest["lefts"], forest["rights"], forest["features"],
        forest["thresholds"], forest["class1_probs"], forest["roots"],
        int(forest["n_trees"]), mask, scores,
    )
    return mask, scores


def predict_masks_and_scores_split(
    trad_matrix: np.ndarray,
    enc_matrix: np.ndarray,
    forest: Mapping[str, Any],
    *,
    n_traditional: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Fused traversal reading traditional and encoder columns separately.

    The caller must validate the model's explicit feature layout: columns
    ``[0, n_traditional)`` are traditional features and the remaining model
    columns are encoder features in their existing order.  No full
    ``[N,133]`` concatenation is created.
    """
    if not (_HAS_NUMBA and _rf_fused_split_kernel is not None):
        trad = np.asarray(trad_matrix, dtype=np.float32)
        enc = np.asarray(enc_matrix, dtype=np.float32)
        full = np.concatenate([trad, enc], axis=1)
        return predict_masks_and_scores(full, forest, use_fast=False)
    n_rows = int(trad_matrix.shape[0])
    trad = np.ascontiguousarray(trad_matrix, dtype=np.float32)
    enc = np.ascontiguousarray(enc_matrix, dtype=np.float32)
    if trad.ndim != 2 or enc.ndim != 2 or trad.shape[0] != n_rows or enc.shape[0] != n_rows:
        raise ValueError("split feature matrices must share row count and be 2D")
    if int(trad.shape[1]) != int(n_traditional):
        raise ValueError("traditional matrix column count does not match layout")
    mask = np.zeros(n_rows, dtype=np.uint8)
    scores = np.zeros(n_rows, dtype=np.float32)
    _rf_fused_split_kernel(
        trad, enc, forest["lefts"], forest["rights"], forest["features"],
        forest["thresholds"], forest["class1_probs"], forest["roots"],
        int(forest["n_trees"]), int(n_traditional), mask, scores,
    )
    return mask, scores


# ---------------------------------------------------------------------------
# Masks, corrections, differences and statistics
# ---------------------------------------------------------------------------


def binary_mask_from_auto(auto_mask: np.ndarray) -> np.ndarray:
    return (np.asarray(auto_mask) > 0).astype(np.uint8, copy=False)


def apply_corrections(auto_mask: np.ndarray, correction: np.ndarray) -> np.ndarray:
    """0=follow auto, +1=force positive, -1=force negative; last write wins."""
    auto = np.asarray(auto_mask)
    corr = np.asarray(correction)
    if auto.shape != corr.shape:
        raise LsaError(
            "mask_shape_mismatch",
            f"自动 Mask {auto.shape} 与修正层 {corr.shape} 形状不一致",
        )
    final = binary_mask_from_auto(auto).copy()
    final[corr == CORRECTION_FORCE_POSITIVE] = 1
    final[corr == CORRECTION_FORCE_NEGATIVE] = 0
    return final


def auto_difference(previous: np.ndarray | None, current: np.ndarray) -> np.ndarray | None:
    """Return 0=unchanged, 1=added, 2=removed; None on first prediction."""
    if previous is None:
        return None
    prev = np.asarray(previous) > 0
    curr = np.asarray(current) > 0
    if prev.shape != curr.shape:
        raise LsaError(
            "mask_shape_mismatch",
            f"前后自动 Mask 形状不一致：{prev.shape} vs {curr.shape}",
        )
    diff = np.zeros(curr.shape, dtype=np.uint8)
    diff[curr & ~prev] = 1
    diff[~curr & prev] = 2
    return diff


def correction_display_from_signed(correction: np.ndarray) -> np.ndarray:
    """Napari Labels display encoding: 0=none, 1=force+, 2=force- (uint8)."""
    corr = np.asarray(correction)
    display = np.zeros(corr.shape, dtype=np.uint8)
    display[corr == CORRECTION_FORCE_POSITIVE] = 1
    display[corr == CORRECTION_FORCE_NEGATIVE] = 2
    return display


def correction_signed_from_display(display: np.ndarray) -> np.ndarray:
    """Inverse of correction_display_from_signed; unknown values become 0."""
    disp = np.asarray(display)
    corr = np.zeros(disp.shape, dtype=np.int8)
    corr[disp == 1] = CORRECTION_FORCE_POSITIVE
    corr[disp == 2] = CORRECTION_FORCE_NEGATIVE
    return corr


def mask_counts(mask: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(mask)
    total = int(arr.size)
    positive = int(np.count_nonzero(arr > 0))
    return {
        "positive_voxels": positive,
        "voxels": total,
        "positive_fraction": (float(positive) / float(total)) if total else 0.0,
    }


def colocalization_counts(finals_by_channel: Mapping[str, np.ndarray]) -> dict[str, Any]:
    if not finals_by_channel:
        return {"channels": [], "colocalized_voxels": 0, "voxels": 0, "colocalized_fraction": 0.0}
    arrays = {ch: np.asarray(mask) > 0 for ch, mask in finals_by_channel.items()}
    first = next(iter(arrays.values()))
    for arr in arrays.values():
        if arr.shape != first.shape:
            raise LsaError(
                "mask_shape_mismatch",
                f"共标通道形状不一致：{[(c, a.shape) for c, a in arrays.items()]}",
            )
    all_positive = np.ones(first.shape, dtype=bool)
    for arr in arrays.values():
        all_positive &= arr
    total = int(first.size)
    count = int(np.count_nonzero(all_positive))
    return {
        "channels": list(finals_by_channel),
        "colocalized_voxels": count,
        "voxels": total,
        "colocalized_fraction": (float(count) / float(total)) if total else 0.0,
    }
