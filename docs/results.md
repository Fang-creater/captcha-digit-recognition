# Results

Two hand-labelled real sets were collected and labelled by the author:

- **300 samples**: 210 train / 45 val / **45 test**
- **1500 samples**: 1050 train / 225 val / **225 test**

The real test split is never used for training or model selection. All figures are in
`docs/figures/`.

## Main table

| Model / training data | Whole-string | Per-digit accuracy (pos 1→4) | Test set | Notes |
|---|---|---|---|---|
| iOS Vision OCR | TBD | TBD | real | baseline, to measure on device |
| Tesseract | TBD | TBD | real | optional baseline |
| CNN, synthetic only (300-set, 8 epochs) | 0.0% (0/45) | 13% / 44% / 44% / 62% | 45 | strong synthetic→real gap |
| CNN, synthetic pre-train → real fine-tune (300-set) | 6.7% (3/45) | 56% / 56% / 64% / 69% | 45 | insufficient real signal |
| CNN, real only (300 labels, 80 epochs) | 66.7% (30/45) | 91% / 93% / 84% / 91% | 45 | previous baseline |
| CNN, real only (1500 labels, raw labels, 60 epochs) | 97.8% (220/225) | 99.6% / 100% / 99.6% / 98.7% | 225 | raw-label estimate |
| **CNN, real only (1500 labels, after label QA + 12-epoch fine-tune)** | **100% (225/225)** | **100% / 100% / 100% / 100%** | **225** | see caveat |

## Label QA (human-in-the-loop)

The 60-epoch model's predictions on all 1500 labelled images were reviewed against the averaged
frames. 14 disagreements were found:

- **11 label typos** were corrected, e.g. `captcha_01424` 4005→4050, `captcha_00977` 6511→9511,
  `captcha_00698` 1541→1511;
- **2 labels were actually correct** and the model was wrong (`captcha_00781`, `captcha_01162`); the
  model's original predictions were kept as truth;
- **1 genuine model error** on the raw model (`captcha_00827`: predicted 4125, true 1125).

After correcting labels and a 12-epoch fine-tune from the 60-epoch checkpoint on the corrected
train/val splits, the model makes **0 errors on all 1500** images (including 225/225 test).

**Caveat:** because the 225 test labels were part of the QA review, the 100% number is not a pristine
held-out estimate — it is an upper-bound/consistency check. The conservative estimate is the
**raw-label 97.8% (220/225)**. A fresh untouched holdout (and optionally more labels) is the next
measurement step.

Lessons:

- **Data volume matters most here**: 300 → 1500 labels moved real-test accuracy 66.7% → 97.8%.
- **Synthetic pre-training did not transfer** (0% real-test); static synthetic renders do not match
  the blur/ghosting of averaged GIF frames. Real labels were the decisive factor.
- **Model-assisted QA works**: the 60-epoch model surfaced label typos that manual labelling missed;
  each disagreement was checked visually rather than trusted blindly.

## Ablations

| Variant | Whole-string | Comment |
|---|---|---|
| synthetic-only pre-training | 0.0% | domain gap vs averaged frames |
| synthetic + real fine-tune (300) | 6.7% | better than synthetic-only, far below real-only |
| real-only, 300 labels | 66.7% | 45 test images; wide CI |
| real-only, 1500 labels | 97.8% | 225 test images; raw labels |
| real-only, 1500 labels, QA + fine-tune | 100% | test labels were QA-reviewed (caveat) |
| shift/scale TTA (7 views, 300-label model) | no gain | dropped |

## Figures

- `docs/figures/frame_averaging.png` — animated GIF frames + averaged composite (the key insight).
- `docs/figures/dataset_examples.png` — labeled real examples after averaging.
- `docs/figures/training_curves.png` — loss / validation accuracy across runs.
- `docs/figures/confusion_matrices.png` — per-position 10×10 confusion matrix on the real test set.
- `docs/figures/error_examples.png` — lowest-confidence predictions after label QA (hard cases).
- `docs/figures/architecture.png` — CaptchaCNN block diagram.
- `docs/figures/real_vs_synthetic.png` — real averaged frames vs synthetic renders.

## Deployment

| Item | Value |
|---|---|
| Core ML package size | TBD |
| iPhone latency (per image) | TBD |
| Quantised size / accuracy | TBD |

## Reproduction

```bash
python scripts/split_dataset.py
python -m captcha.train --config configs/real1500.yaml          # 60 epochs, 1050 real train
python -m captcha.train --config configs/final.yaml --init runs/real1500_qa/best.pt
python -m captcha.evaluate --config configs/final.yaml --checkpoint runs/final/best.pt --output runs/eval_final.json
python scripts/make_figures.py --checkpoint runs/final/best.pt --eval runs/eval_final.json
```

Report the commit hash, config, seed and dataset size alongside any number. The raw labels and the
QA-corrected labels differ by 12 entries; both live locally in `data/labels.csv` history and are not
committed (privacy).
