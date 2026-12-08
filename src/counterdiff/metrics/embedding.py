"""Compare photos using CLIP and DINO image features.
Load their libraries only when a metric is used.
"""

from __future__ import annotations

from pathlib import Path

from counterdiff.metrics.base import Metric


def _pick_device() -> str:
    # Prefer CUDA, then Apple Silicon, then CPU.
    # Choose automatically when no device is supplied.
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class CLIPSimilarityMetric(Metric):
    name = "clip_similarity"
    higher_score_means_more_similar = True

    def __init__(self, model_name: str = "ViT-B-32", pretrained: str = "openai", device: str | None = None) -> None:
        import open_clip
        import torch

        self._device = device or _pick_device()
        model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self._model = model.to(self._device).eval()
        self._preprocess = preprocess
        self._torch = torch

    def score(self, before_image: Path, after_image: Path, instruction: str | None = None) -> float:
        from PIL import Image

        before = self._preprocess(Image.open(before_image).convert("RGB")).unsqueeze(0).to(self._device)
        after = self._preprocess(Image.open(after_image).convert("RGB")).unsqueeze(0).to(self._device)
        with self._torch.no_grad():
            before_features = self._model.encode_image(before)
            after_features = self._model.encode_image(after)
            before_features /= before_features.norm(dim=-1, keepdim=True)
            after_features /= after_features.norm(dim=-1, keepdim=True)
            similarity = (before_features @ after_features.T).item()
        return float(similarity)


class DINOSimilarityMetric(Metric):
    """Compare photos using DINO, which learns image features without text.
    It can respond differently from CLIP, which learns from images and text.
    Using both helps compare how the two methods handle edits.
    """

    name = "dino_similarity"
    higher_score_means_more_similar = True

    def __init__(self, model_name: str = "facebook/dino-vitb16", device: str | None = None) -> None:
        from transformers import ViTImageProcessor, ViTModel

        self._device = device or _pick_device()
        self._processor = ViTImageProcessor.from_pretrained(model_name)
        self._model = ViTModel.from_pretrained(model_name).to(self._device).eval()

    def score(self, before_image: Path, after_image: Path, instruction: str | None = None) -> float:
        before_features = self._embed(before_image)
        after_features = self._embed(after_image)
        similarity = (before_features @ after_features.T).item()
        return float(similarity)

    def _embed(self, image_path: Path):
        import torch
        from PIL import Image

        image = Image.open(image_path).convert("RGB")
        inputs = self._processor(images=image, return_tensors="pt").to(self._device)
        with torch.no_grad():
            # Use DINO's final CLS token to represent the whole image.
            # Do not average the separate image patches.
            features = self._model(**inputs).last_hidden_state[:, 0, :]
        return features / features.norm(dim=-1, keepdim=True)
