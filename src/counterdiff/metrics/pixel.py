"""Score photo preservation with SSIM and LPIPS.
Neither metric needs training here.
Load their libraries only when a metric is used.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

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


def _load_rgb_pair(before_path: Path, after_path: Path) -> tuple[np.ndarray, np.ndarray]:
    before_image = Image.open(before_path).convert("RGB")
    after_image = Image.open(after_path).convert("RGB")
    if after_image.size != before_image.size:
        # Older saved edits may have a different size from the original photo.
        # Resize the edited photo to match so pixel-based metrics can compare them.
        after_image = after_image.resize(before_image.size, Image.LANCZOS)
    return np.array(before_image), np.array(after_image)


class SSIMMetric(Metric):
    name = "ssim"
    higher_score_means_more_similar = True

    def score(self, before_image: Path, after_image: Path, instruction: str | None = None) -> float:
        from skimage.metrics import structural_similarity

        before, after = _load_rgb_pair(before_image, after_image)
        return float(structural_similarity(before, after, channel_axis=-1))


class LPIPSMetric(Metric):
    name = "lpips"
    higher_score_means_more_similar = False

    def __init__(self, net: str = "alex", device: str | None = None) -> None:
        import lpips

        self._device = device or _pick_device()
        self._model = lpips.LPIPS(net=net).to(self._device)

    def score(self, before_image: Path, after_image: Path, instruction: str | None = None) -> float:
        import torch

        before_array, after_array = _load_rgb_pair(before_image, after_image)
        before = self._to_lpips_tensor(before_array)
        after = self._to_lpips_tensor(after_array)
        with torch.no_grad():
            distance = self._model(before, after)
        return float(distance.item())

    def _to_lpips_tensor(self, array: np.ndarray) -> "torch.Tensor":
        import torch

        array = array.astype(np.float32) / 127.5 - 1.0
        tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
        return tensor.to(self._device)
