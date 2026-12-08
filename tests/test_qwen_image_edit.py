import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from counterdiff.editing_model.qwen_image_edit import QWEN_2511, QwenImageEditModel


@pytest.mark.parametrize("device", [None, "cuda", "cuda:1"])
def test_accepts_cuda_devices(tmp_path, device):
    with patch("torch.cuda.is_available", return_value=True):
        QwenImageEditModel(tmp_path, device=device)


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_rejects_non_cuda_devices(tmp_path, device):
    with patch("torch.cuda.is_available", return_value=True):
        with pytest.raises(ValueError, match="CPU and MPS are not supported"):
            QwenImageEditModel(tmp_path, device=device)


@pytest.mark.parametrize("device", [None, "cuda:0"])
def test_requires_available_cuda(tmp_path, device):
    with patch("torch.cuda.is_available", return_value=False):
        with pytest.raises(RuntimeError, match="available CUDA GPU"):
            QwenImageEditModel(tmp_path, device=device)


def test_loads_cuda_pipeline_in_bfloat16(tmp_path):
    pipeline_class = Mock()
    pipeline = pipeline_class.from_pretrained.return_value
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch.dict(sys.modules, {"diffusers": SimpleNamespace(QwenImageEditPlusPipeline=pipeline_class)}),
    ):
        model = QwenImageEditModel(tmp_path, device="cuda:1")
        pipeline_class.from_pretrained.assert_not_called()
        loaded = model._get_pipe()
        assert model._get_pipe() is loaded

    pipeline_class.from_pretrained.assert_called_once_with(QWEN_2511, torch_dtype=torch.bfloat16)
    pipeline.to.assert_called_once_with("cuda:1")
    assert loaded is pipeline.to.return_value
