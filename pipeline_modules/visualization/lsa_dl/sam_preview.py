"""Local, read-only SAM box-prompt previews for the v2 annotation workbench.

This module is deliberately independent of Qt/napari and of the U-Net model.
It exposes a small synchronous wrapper around micro-SAM and keeps the image
embedding for the last 2D slice, so moving/resizing a box on one slice only
reruns the lightweight mask decoder.

A result is only an annotation aid: the caller decides whether to write it to
the editable training-label layer. It never changes a U-Net version, its
prediction, or a confirmed reference.
"""
from __future__ import annotations

import threading
from typing import Any

import numpy as np

DEFAULT_SAM_MODEL = "vit_b_lm"


class SamPreviewError(RuntimeError):
    """A user-facing SAM loading or inference error."""


class SamBoxPredictor:
    """Run SAM with a rectangle prompt on one grayscale 2D slice.

    Parameters
    ----------
    model_type:
        Any model name understood by ``micro_sam.util.get_sam_model``.  The
        default ``vit_b_lm`` is micro-SAM's light-microscopy generalist model.
    device:
        ``"cuda"``, ``"cpu"`` or ``None`` (micro-SAM's automatic choice).
    checkpoint_path:
        Optional local micro-SAM checkpoint. When omitted, micro-SAM uses its
        normal cache (downloading only if that model is not cached yet).
    """

    def __init__(
        self,
        model_type: str = DEFAULT_SAM_MODEL,
        device: str | None = None,
        checkpoint_path: str | None = None,
    ) -> None:
        self.model_type = str(model_type)
        self.device = device
        self.checkpoint_path = str(checkpoint_path) if checkpoint_path else None
        self._predictor: Any | None = None
        self._image_key: Any | None = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._predictor is not None

    def _get_predictor(self):
        if self._predictor is not None:
            return self._predictor
        # Windows/torchvision: importing Pillow's image module first avoids a
        # repeat of the JPEG/PNG DLL load failure when torchvision is imported.
        try:
            import PIL.Image  # noqa: F401
        except Exception as exc:  # pragma: no cover - environment dependent
            raise SamPreviewError(f"无法加载 Pillow：{exc}") from exc
        try:
            from micro_sam.util import get_sam_model
        except ModuleNotFoundError as exc:
            raise SamPreviewError(
                "未安装 micro-sam；请在 yifu 环境安装后再使用 SAM 框选。"
            ) from exc
        try:
            self._predictor = get_sam_model(
                model_type=self.model_type,
                device=self.device,
                checkpoint_path=self.checkpoint_path,
            )
        except Exception as exc:
            raise SamPreviewError(
                f"加载 SAM 模型失败（{self.model_type}）：{exc}"
            ) from exc
        return self._predictor

    def predict(
        self,
        image_u8: np.ndarray,
        box_xyxy: np.ndarray | list[float] | tuple[float, float, float, float],
        *,
        image_key: Any | None = None,
    ) -> dict[str, Any]:
        """Segment ``image_u8`` inside an XYXY box.

        ``image_u8`` must be a non-empty 2D uint8 grayscale slice.  The three
        SAM mask candidates are returned sorted by predicted IoU in ``order``;
        candidates without any foreground are omitted.  The image embedding
        is reused while ``image_key`` matches.
        """
        arr = np.asarray(image_u8)
        if arr.ndim != 2 or arr.size == 0:
            raise SamPreviewError(f"SAM 需要非空 2D 灰度切片，收到形状 {arr.shape}。")
        if arr.dtype != np.uint8:
            raise SamPreviewError(f"SAM 预览切片必须是 uint8，收到 {arr.dtype}。")
        h, w = (int(v) for v in arr.shape)
        box = np.asarray(box_xyxy, dtype=np.float32).reshape(-1)
        if box.shape != (4,) or not np.isfinite(box).all():
            raise SamPreviewError("SAM 框选坐标无效。")
        box[[0, 2]] = np.clip(box[[0, 2]], 0, max(0, w - 1))
        box[[1, 3]] = np.clip(box[[1, 3]], 0, max(0, h - 1))
        if float(box[2] - box[0]) <= 0 or float(box[3] - box[1]) <= 0:
            raise SamPreviewError("SAM 框选范围太小，请拖出一个更大的矩形。")

        rgb = np.repeat(np.ascontiguousarray(arr)[..., None], 3, axis=2)
        with self._lock:
            predictor = self._get_predictor()
            try:
                image_set = bool(getattr(predictor, "is_image_set", False))
                if image_set and image_key is not None and image_key == self._image_key:
                    pass
                else:
                    predictor.set_image(np.ascontiguousarray(rgb), image_format="RGB")
                    self._image_key = image_key
                masks, scores, _logits = predictor.predict(
                    box=box, multimask_output=True, return_logits=False
                )
            except SamPreviewError:
                raise
            except Exception as exc:
                raise SamPreviewError(f"SAM 分割失败：{exc}") from exc

        mask_arr = np.asarray(masks, dtype=bool)
        score_arr = np.asarray(scores, dtype=float).reshape(-1)
        if mask_arr.ndim != 3 or mask_arr.shape[0] != score_arr.shape[0]:
            raise SamPreviewError("SAM 返回了无法识别的候选 mask 形状。")
        if tuple(mask_arr.shape[1:]) != (h, w):
            raise SamPreviewError(
                f"SAM 返回 mask 形状 {mask_arr.shape[1:]} 与原切片 {(h, w)} 不一致。"
            )
        order = [int(i) for i in np.argsort(-score_arr, kind="stable") if bool(mask_arr[i].any())]
        if not order:
            raise SamPreviewError("SAM 未返回非空候选，请调整框选范围后重试。")
        return {
            "masks": mask_arr,
            "scores": score_arr,
            "order": order,
            "box_xyxy": [float(v) for v in box],
        }
