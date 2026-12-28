"""P1 Frozen Encoder gate (default off; no inference is claimed or loaded).

The task contract allows only existing runnable encoder code with local
weights and a reliable mapping to classifier sampling points.  This checkout
has no such registered provider/adapter, so the switch is reported unavailable
with a concrete reason.  Off is the unchanged five-feature RF path.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


ENCODER_ENTRYPOINT_GROUP = "lsa.encoder_providers"
DEFAULT_LSM_FM_CKPT = Path(r"S:\Yifu_data\models\foundation\unet_image_text_best.ckpt")
_HASH_CACHE: dict[tuple[str, int, int], str] = {}


@dataclass(frozen=True)
class EncoderSpec:
    """Metadata a future existing provider must expose before wiring."""

    name: str
    code_version: str
    weight_version: str
    output_layer: str
    preprocess_signature: str
    spatial_mapping_signature: str
    channels: tuple[str, ...] = ()
    artifact_path: str = ""
    feature_dim: int = 128

    def signature(self) -> str:
        return hashlib.sha256(
            json.dumps(asdict(self), sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()


@dataclass(frozen=True)
class EncoderStatus:
    available: bool
    enabled: bool
    reason_code: str
    message: str
    spec: EncoderSpec | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "available": bool(self.available),
            "enabled": bool(self.enabled),
            "reason_code": self.reason_code,
            "message": self.message,
            "spec": None if self.spec is None else asdict(self.spec),
        }


def default_status() -> EncoderStatus:
    """Status shown while the optional switch stays off (no provider loaded)."""
    return EncoderStatus(
        available=False,
        enabled=False,
        reason_code="disabled_by_default",
        message=(
            "Frozen Encoder 默认关闭：不加载权重/不占用显存，不改变五特征 + 随机森林路径。"
            "可在提供已有本地权重路径（--encoder-ckpt）后显式启用；保持关闭即可继续原流程。"
        ),
    )


def file_sha256(path: Path) -> str:
    path = Path(path)
    st = path.stat()
    key = (str(path.resolve()), int(st.st_mtime_ns), int(st.st_size))
    cached = _HASH_CACHE.get(key)
    if cached is not None:
        return cached
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    value = digest.hexdigest()
    _HASH_CACHE[key] = value
    return value


def lsm_fm_spec(ckpt_path: str | Path) -> EncoderSpec:
    """Describe the frozen LSM-FM UNet image+text student encoder weights.

    The checkpoint contains ``student_encoder.*`` for a MONAI 3D UNet with
    channels (32,64,128,256,512), strides (2,2,2,1), two residual units and
    BatchNorm; the dense output is 128 channels at the same voxel shape.
    Weight identity is the SHA-256 of the local checkpoint file.
    """
    path = Path(ckpt_path)
    if not path.is_file():
        raise FileNotFoundError(str(path))
    digest = file_sha256(path)
    st = path.stat()
    return EncoderSpec(
        name="lsm_fm_unet_image_text",
        code_version="lsm_fm_public_pretrain_module_unet_v1",
        weight_version=f"sha256:{digest}:size:{st.st_size}",
        output_layer="student_encoder.dense128_fullres",
        preprocess_signature="percentile_1_99_per_volume_float32_clip_0_1",
        spatial_mapping_signature="identity_pad_edge_to_multiple8_crop_to_core",
        channels=("ch0", "ch1"),
        artifact_path=str(path.resolve()),
        feature_dim=128,
    )


def discover_provider_specs() -> tuple[list[EncoderSpec], list[str]]:
    """Inspect installed metadata only when the user explicitly opts in."""
    specs: list[EncoderSpec] = []
    errors: list[str] = []
    try:
        entries = importlib.metadata.entry_points(group=ENCODER_ENTRYPOINT_GROUP)
    except TypeError:  # pragma: no cover - old importlib.metadata API
        entries = importlib.metadata.entry_points().get(ENCODER_ENTRYPOINT_GROUP, [])
    except Exception as exc:
        return [], [f"entry_points: {exc}"]
    for entry in entries:
        try:
            loaded = entry.load()
            provider = getattr(loaded, "ENCODER_SPEC", loaded)
            if callable(provider) and not isinstance(provider, EncoderSpec):
                provider = provider()
            if not isinstance(provider, EncoderSpec):
                raise TypeError(f"{entry.name}: ENCODER_SPEC is not EncoderSpec")
            if not all(
                [
                    provider.name,
                    provider.code_version,
                    provider.weight_version,
                    provider.output_layer,
                    provider.preprocess_signature,
                    provider.spatial_mapping_signature,
                ]
            ):
                raise ValueError(f"{entry.name}: incomplete EncoderSpec")
            specs.append(provider)
        except Exception as exc:
            errors.append(f"{entry.name}: {exc}")
    return specs, errors


def _configured_ckpt_path() -> Path | None:
    env = os.environ.get("LSA_ENCODER_CKPT", "").strip()
    if env:
        return Path(env)
    try:
        if DEFAULT_LSM_FM_CKPT.is_file():
            return DEFAULT_LSM_FM_CKPT
    except OSError:
        pass
    return None


def check_encoder(
    enabled: bool,
    *,
    spec: EncoderSpec | None = None,
    ckpt_path: str | Path | None = None,
) -> EncoderStatus:
    """Return whether the optional encoder feature can run.

    The default/off call performs no provider discovery or weight loading.
    Even a complete metadata registration is refused here because the current
    Feature Engine has no verified extractor/spatial-mapping adapter; the
    original feature path and saved labels remain usable.
    """
    if not enabled:
        return default_status()
    specs: list[EncoderSpec] = []
    errors: list[str] = []
    if spec is None:
        candidate = Path(ckpt_path) if ckpt_path else _configured_ckpt_path()
        if candidate is not None:
            if not candidate.is_file():
                return EncoderStatus(
                    available=False, enabled=True, reason_code="encoder_weights_missing",
                    message=f"无法启用 Frozen Encoder：本地权重不存在：{candidate}；不会下载或新建模型，已有标注/模型保留。",
                )
            try:
                spec = lsm_fm_spec(candidate)
            except Exception as exc:
                return EncoderStatus(
                    available=False, enabled=True, reason_code="encoder_weights_unreadable",
                    message=f"无法启用 Frozen Encoder：读取本地权重失败（{exc}）；已有标注/模型保留。",
                )
        else:
            specs, errors = discover_provider_specs()
            if not specs:
                detail = f"（发现错误：{'; '.join(errors[:3])}）" if errors else ""
                return EncoderStatus(
                    available=False,
                    enabled=True,
                    reason_code="no_existing_encoder_provider",
                    message=(
                        "无法启用 Frozen Encoder：当前没有提供本地权重路径，也没有已注册的现有可运行 provider"
                        "（不会下载或新建模型，未加载任何权重）；请用 --encoder-ckpt 指向已有权重，"
                        "或保持关闭继续原五特征 + 随机森林流程；已有标注与模型保留。"
                        + detail
                    ),
                )
            spec = specs[0]
    missing = [
        field
        for field in (
            "name", "code_version", "weight_version", "output_layer",
            "preprocess_signature", "spatial_mapping_signature", "artifact_path",
        )
        if not getattr(spec, field, "")
    ]
    if missing:
        return EncoderStatus(
            available=False, enabled=True, reason_code="incomplete_encoder_mapping",
            message="无法启用 Frozen Encoder：缺少 " + "、".join(missing)
            + "；不会猜测空间映射或权重版本，已有标注与模型保留。",
            spec=spec,
        )
    artifact = Path(spec.artifact_path)
    if not artifact.is_file():
        return EncoderStatus(
            available=False, enabled=True, reason_code="encoder_weights_missing",
            message=f"无法启用 Frozen Encoder：本地权重不存在：{artifact}；不会下载/新建模型，原流程保留。",
            spec=spec,
        )
    missing_deps = [name for name in ("torch", "monai") if importlib.util.find_spec(name) is None]
    if missing_deps:
        return EncoderStatus(
            available=False, enabled=True, reason_code="encoder_dependencies_missing",
            message="无法启用 Frozen Encoder：缺少运行依赖 " + "、".join(missing_deps)
            + "；不会下载/安装，未加载权重，原流程保留。",
            spec=spec,
        )
    try:
        import torch

        if not torch.cuda.is_available():
            return EncoderStatus(
                available=False, enabled=True, reason_code="encoder_cuda_unavailable",
                message="无法启用 Frozen Encoder：当前 PyTorch 没有可用 CUDA；显存/内存守卫不允许隐式退回全量 CPU 推理。"
                "未加载权重，原流程保留。",
                spec=spec,
            )
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        min_free_gb = float(os.environ.get("LSA_ENCODER_MIN_FREE_GB", "22"))
        if free_bytes / 1024**3 < min_free_gb:
            return EncoderStatus(
                available=False, enabled=True, reason_code="insufficient_gpu_memory",
                message=f"无法启用 Frozen Encoder：GPU 空闲显存 {free_bytes/1024**3:.1f} GB < 所需 {min_free_gb:.1f} GB"
                f"（总 {total_bytes/1024**3:.1f} GB）；未加载权重，原流程保留。",
                spec=spec,
            )
        gpu_name = torch.cuda.get_device_name(0)
    except Exception as exc:
        return EncoderStatus(
            available=False, enabled=True, reason_code="encoder_runtime_probe_failed",
            message=f"无法启用 Frozen Encoder：运行时探测失败（{exc}）；未加载权重，原流程保留。",
            spec=spec,
        )
    return EncoderStatus(
        available=True,
        enabled=True,
        reason_code="available",
        message=(
            f"可用：本地权重 {artifact.name}（{spec.weight_version.split(':')[1][:12]}…）· "
            f"MONAI 3D UNet 学生编码器 · 128 通道同尺寸稠密特征 · 冻结推理 · {gpu_name}。"
            "默认关闭；启用将生成新特征定义，旧分类器需重训，标注/已审结果保留。"
        ),
        spec=spec,
    )


def encoder_feature_signature(spec: EncoderSpec) -> str:
    """Feature-definition signature to mix into ``GridConfig.feature_signature``."""
    return "frozen-encoder-v1:" + spec.signature()


def grid_with_encoder_definition(grid, spec: EncoderSpec):
    """Return a GridConfig with a new feature definition, keeping annotations.

    Geometry/grid_hash stays identical; only the model feature signature
    changes so old incompatible classifiers are rejected, not silently mixed.
    """
    from dataclasses import replace

    return replace(grid, encoder_signature=encoder_feature_signature(spec))
