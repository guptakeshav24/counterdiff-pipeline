"""Use CLIP to compare two photo regions.
The replacement checker uses this to check whether the object looks different.
Load a separate CLIP model from the one used by the embedding metrics.
"""

from __future__ import annotations

from pathlib import Path

from counterdiff.checkers._detection import Box

_model = None
_preprocess = None
_DEVICE = "cpu"


def _get_model():
    global _model, _preprocess
    if _model is None:
        import open_clip

        model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
        _model = model.to(_DEVICE).eval()
        _preprocess = preprocess
    return _model, _preprocess


def _load_crop(path: Path, box: Box | None):
    from PIL import Image

    image = Image.open(path).convert("RGB")
    return image.crop(box) if box is not None else image


def region_similarity(image_a: Path, box_a: Box | None, image_b: Path, box_b: Box | None) -> float:
    """Compare how similar two photo regions look.
    Scores closer to 1 mean more similar; scores closer to -1 mean less similar.
    """
    import torch

    model, preprocess = _get_model()
    crop_a = preprocess(_load_crop(image_a, box_a)).unsqueeze(0).to(_DEVICE)
    crop_b = preprocess(_load_crop(image_b, box_b)).unsqueeze(0).to(_DEVICE)

    with torch.no_grad():
        features_a = model.encode_image(crop_a)
        features_b = model.encode_image(crop_b)
        features_a /= features_a.norm(dim=-1, keepdim=True)
        features_b /= features_b.norm(dim=-1, keepdim=True)
        similarity = (features_a @ features_b.T).item()

    return float(similarity)
