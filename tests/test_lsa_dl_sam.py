from __future__ import annotations

import PIL.Image  # noqa: F401  # Windows: import Pillow before torchvision
import numpy as np
import pytest

from pipeline_modules.visualization.lsa_dl.sam_preview import SamBoxPredictor, SamPreviewError


class _FakeUnderlyingSam:
    def __init__(self):
        self.is_image_set = False
        self.set_calls = []
        self.predict_calls = []

    def set_image(self, image, image_format="RGB"):
        self.is_image_set = True
        self.set_calls.append((np.array(image, copy=True), image_format))

    def predict(self, box, multimask_output=True, return_logits=False):
        self.predict_calls.append((np.array(box, copy=True), multimask_output, return_logits))
        masks = np.zeros((3, 4, 5), dtype=bool)
        masks[0] = True
        masks[1, 1:3, 2:4] = True
        # third candidate is deliberately empty and should not be offered
        return masks, np.array([0.5, 0.8, 0.1]), None


def test_sam_box_predictor_reuses_embedding_and_returns_sorted_candidates(monkeypatch):
    pytest.importorskip("micro_sam")
    fake = _FakeUnderlyingSam()
    calls = []

    def fake_get_sam_model(**kwargs):
        calls.append(kwargs)
        return fake

    monkeypatch.setattr("micro_sam.util.get_sam_model", fake_get_sam_model)
    predictor = SamBoxPredictor(model_type="vit_b_lm", device="cpu")
    image = np.arange(20, dtype=np.uint8).reshape(4, 5)
    out1 = predictor.predict(image, [-2, -1, 10, 3], image_key=("roi-a", 3))
    assert calls == [{"model_type": "vit_b_lm", "device": "cpu", "checkpoint_path": None}]
    assert predictor.is_loaded is True
    # Coordinates are clamped to the slice; RGB repeats the grayscale slice.
    assert len(fake.set_calls) == 1
    rgb, image_format = fake.set_calls[0]
    assert image_format == "RGB" and rgb.shape == (4, 5, 3)
    assert np.array_equal(rgb[..., 0], image) and np.array_equal(rgb[..., 1], image) and np.array_equal(rgb[..., 2], image)
    assert fake.predict_calls[-1][0].tolist() == [0.0, 0.0, 4.0, 3.0]
    assert fake.predict_calls[-1][1] is True and fake.predict_calls[-1][2] is False
    assert out1["order"] == [1, 0]  # score order; empty candidate omitted
    assert out1["scores"].tolist() == [0.5, 0.8, 0.1]
    assert out1["masks"].dtype == bool
    assert out1["masks"].shape == (3, 4, 5)
    assert out1["box_xyxy"] == [0.0, 0.0, 4.0, 3.0]

    # A new box on the same slice only reruns the decoder, reusing embeddings.
    predictor.predict(image, [1, 1, 4, 3], image_key=("roi-a", 3))
    assert len(fake.set_calls) == 1 and len(fake.predict_calls) == 2
    # A different slice gets a fresh image embedding.
    predictor.predict(image, [1, 1, 4, 3], image_key=("roi-a", 4))
    assert len(fake.set_calls) == 2 and len(fake.predict_calls) == 3


def test_sam_box_predictor_rejects_invalid_or_empty_results(monkeypatch):
    pytest.importorskip("micro_sam")

    class EmptySam(_FakeUnderlyingSam):
        def predict(self, box, multimask_output=True, return_logits=False):
            return np.zeros((3, 4, 5), dtype=bool), np.array([0.9, 0.2, 0.1]), None

    monkeypatch.setattr("micro_sam.util.get_sam_model", lambda **kwargs: EmptySam())
    predictor = SamBoxPredictor(device="cpu")
    image = np.zeros((4, 5), dtype=np.uint8)
    with pytest.raises(SamPreviewError):
        predictor.predict(image, [0, 0, 0, 0])
    with pytest.raises(SamPreviewError):
        predictor.predict(image, [0, 0, 4, 3])
    with pytest.raises(SamPreviewError):
        predictor.predict(np.zeros((4, 5), dtype=np.float32), [0, 0, 4, 3])
