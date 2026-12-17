import torch

from captcha.model import CaptchaCNN
from scripts.benchmark_inference import model_parameter_count


def test_model_output_shape():
    model = CaptchaCNN(width=16, dropout=0.0)
    logits = model(torch.randn(2, 3, 58, 90))
    assert logits.shape == (2, 4, 10)


def test_model_has_four_heads():
    model = CaptchaCNN(width=16)
    assert len(model.heads) == 4


def test_model_parameter_count_is_positive():
    assert model_parameter_count(CaptchaCNN(width=16)) > 0
