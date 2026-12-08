"""Edit photos with InstructPix2Pix through the diffusers library.
This is a smaller model for machines with limited memory.
Choose CUDA, Apple Silicon, or CPU based on what is available.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from counterdiff.editing_model.editor import EditingModel

_MODEL_NAME = "timbrooks/instruct-pix2pix"


class InstructPix2PixEditingModel(EditingModel):
    def __init__(
        self,
        output_dir: Path,
        device: str | None = None,
        num_inference_steps: int = 20,
        image_guidance_scale: float = 1.5,
        guidance_scale: float = 7.0,
    ) -> None:
        self._output_dir = output_dir
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._num_inference_steps = num_inference_steps
        self._image_guidance_scale = image_guidance_scale
        self._guidance_scale = guidance_scale
        self._device = device or self._pick_device()
        self._pipe = None  # Load the model only when first needed.

    @staticmethod
    def _pick_device() -> str:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _get_pipe(self):
        if self._pipe is None:
            import torch
            from diffusers import StableDiffusionInstructPix2PixPipeline

            use_fp16 = self._device != "cpu"
            dtype = torch.float16 if use_fp16 else torch.float32
            # Download the smaller half-precision weights when using a GPU.
            # Use full-precision weights on CPU.
            pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
                _MODEL_NAME,
                dtype=dtype,
                variant="fp16" if use_fp16 else None,
                safety_checker=None,
            )
            self._pipe = pipe.to(self._device)
        return self._pipe

    def _output_path_for(self, image: Path, instruction: str) -> Path:
        # Use the same filename for the same image and instruction.
        # Later runs can reuse the saved edit.
        key = f"{image}::{instruction}".encode()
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
            instruction,
            image=source,
            num_inference_steps=self._num_inference_steps,
            image_guidance_scale=self._image_guidance_scale,
            guidance_scale=self._guidance_scale,
        ).images[0]
        # The model may produce a different image size.
        # Resize the result to match the original so pixel-based metrics can compare them.
        if result.size != source.size:
            result = result.resize(source.size, Image.LANCZOS)
        result.save(output_path)
        return output_path
