import torch

from captcha.metrics import confusion_matrices, per_digit_accuracy, sequence_accuracy


def test_sequence_accuracy():
    logits = torch.zeros(2, 4, 10)
    logits[0, :, 3] = 10  # digits 3,3,3,3
    logits[1, :, 7] = 10  # digits 7,7,7,7
    targets = torch.tensor([[3, 3, 3, 3], [7, 7, 7, 0]])
    assert sequence_accuracy(logits, targets) == 0.5


def test_per_digit_accuracy():
    logits = torch.zeros(1, 4, 10)
    for position, digit in enumerate([1, 2, 3, 4]):
        logits[0, position, digit] = 5
    targets = torch.tensor([[1, 2, 3, 9]])
    assert per_digit_accuracy(logits, targets) == [1.0, 1.0, 1.0, 0.0]


def test_confusion_shape():
    logits = torch.zeros(1, 4, 10)
    targets = torch.tensor([[1, 2, 3, 4]])
    matrices = confusion_matrices(logits, targets)
    assert len(matrices) == 4
    assert len(matrices[0]) == 10
    assert len(matrices[0][0]) == 10
