"""Calculate SAMScore by comparing SAM features at matching image locations.
Average these local similarities to score how well structure was preserved.
Reuse the SAM model already loaded by the detection helpers.
"""

from __future__ import annotations

from pathlib import Path

from counterdiff.metrics.base import Metric


class SAMScoreMetric(Metric):
    name = "sam_score"
    higher_score_means_more_similar = True

    def __init__(self) -> None:
        from counterdiff.checkers._detection import _get_sam_model, _pick_device

        self._model, self._processor = _get_sam_model()
        self._device = _pick_device()

    def _embedding_grid(self, image_path: Path):
        import torch
        from PIL import Image

        image = Image.open(image_path).convert("RGB")
        inputs = self._processor(image, return_tensors="pt").to(self._device)
        with torch.no_grad():
            embedding = self._model.get_image_embeddings(inputs["pixel_values"])
        # Flatten the feature grid so each column represents one image patch.
        # SAM resizes inputs to a fixed size, so both photos have matching grids.
        return embedding[0].flatten(start_dim=1)

    def score(self, before_image: Path, after_image: Path, instruction: str | None = None) -> float:
        import torch.nn.functional as F

        before_grid = self._embedding_grid(before_image)
        after_grid = self._embedding_grid(after_image)
        per_patch_similarity = F.cosine_similarity(before_grid, after_grid, dim=0)
        return float(per_patch_similarity.mean().item())
