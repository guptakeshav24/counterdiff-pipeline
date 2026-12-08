"""Edit photos with the Qwen-Image-Edit 2509 or 2511 model.
Both versions use the same diffusers pipeline and require CUDA.
These large models need plenty of memory and disk space.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from counterdiff.editing_model.editor import EditingModel

QWEN_2509 = "Qwen/Qwen-Image-Edit-2509"
QWEN_2511 = "Qwen/Qwen-Image-Edit-2511"


class QwenImageEditModel(EditingModel):
    def __init__(
        self,
        output_dir: Path,
        model_name: str = QWEN_2511,
        device: str | None = None,
        num_inference_steps: int = 40,
        true_cfg_scale: float = 4.0,
        negative_prompt: str = "",
    ) -> None:
        self._device = self._pick_device(device)
        self._model_name = model_name
        self._output_dir = output_dir
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._num_inference_steps = num_inference_steps
        self._true_cfg_scale = true_cfg_scale
        # An empty negative prompt turns on classifier-free guidance.
        # Without it, the pipeline ignores true_cfg_scale.
        self._negative_prompt = negative_prompt
        self._pipe = None  # Load the model only when first needed.

    @staticmethod
    def _pick_device(device: str | None = None) -> str:
        import torch

        selected_device = device or "cuda"
        if torch.device(selected_device).type != "cuda":
            raise ValueError("Qwen-Image-Edit requires a CUDA device; CPU and MPS are not supported.")
        if not torch.cuda.is_available():
            raise RuntimeError("Qwen-Image-Edit requires an available CUDA GPU and a CUDA-enabled PyTorch build.")
        return selected_device

    def _get_pipe(self):
        if self._pipe is None:
            import torch
            from diffusers import QwenImageEditPlusPipeline

            pipe = QwenImageEditPlusPipeline.from_pretrained(self._model_name, torch_dtype=torch.bfloat16)
            self._pipe = pipe.to(self._device)
        return self._pipe

    def _output_path_for(self, image: Path, instruction: str) -> Path:
        # Build the filename from the image, instruction, and model.
        # Reuse saved edits without mixing results from different model versions.
        key = f"{self._model_name}::{image}::{instruction}".encode()
        digest = hashlib.sha256(key).hexdigest()[:16]
        return self._output_dir / f"{digest}.png"

    def edit(self, image: Path, instruction: str) -> Path:
        output_path = self._output_path_for(image, instruction)
        if output_path.exists():
            return output_path

        from PIL import Image

        pipe = self._get_pipe()
        source = Image.open(image).convert("RGB")
        result = pipe(
            image=source,
            prompt=instruction,
            negative_prompt=self._negative_prompt,
            num_inference_steps=self._num_inference_steps,
            true_cfg_scale=self._true_cfg_scale,
        ).images[0]
        # Resize the edited photo to match the original.
        # Pixel-based metrics need both photos to have the same size.
        if result.size != source.size:
            result = result.resize(source.size, Image.LANCZOS)
        result.save(output_path)
        return output_path
