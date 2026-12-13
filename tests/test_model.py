import torch

from captcha.model import CaptchaCNN


def test_model_output_shape():
    model = CaptchaCNN(width=16, dropout=0.0)
    logits = model(torch.randn(2, 3, 58, 90))
    assert logits.shape == (2, 3, 10)


def test_model_has_three_heads():
    model = CaptchaCNN(width=16)
    assert len(model.heads) == 3
