# Results

All numbers below are on the **real held-out test set** (45 images, never used for training or
tuning). The local dataset contains 300 hand-labelled real captchas; the split is deterministic
(210 train / 45 val / 45 test).

One label was corrected during model review: `captcha_00113.gif` (7202 → 7207). This is part of the
human-in-the-loop QA workflow: the model's highest-loss samples are shown to the labeller, and
disagreements are checked against the averaged image.

## Main table

| Model / training data | Whole-string | Per-digit accuracy (pos 1→4) | Test set | Notes |
|---|---|---|---|---|
| iOS Vision OCR | TBD | TBD | real | baseline (to measure on device) |
| Tesseract | TBD | TBD | real | optional baseline |
| CNN, synthetic only (3k samples, 8 epochs) | 0.0% (0/45) | 13% / 44% / 44% / 62% | real | strong synthetic→real gap |
| CNN, synthetic pre-train → real fine-tune (30 epochs) | 6.7% (3/45) | 56% / 56% / 64% / 69% | real | 210 real samples are too few for fine-tuning from this prior |
| **CNN, real only (80 epochs)** | **66.7% (30/45)** | **91% / 93% / 84% / 91%** | real | target model |

Caveat: n=45 → the 95% Wilson interval around 66.7% is roughly 52–79%. More labels are needed before
quoting a headline accuracy for the site.

## Ablations

| Variant | Whole-string | Comment |
|---|---|---|
| synthetic-only pre-training | 0.0% | averaged-frame appearance differs from static synthetic renders |
| + real fine-tune | 6.7% | improves over synthetic-only, still far below real-only |
| real-only | 66.7% | augmentation + 80 epochs on 210 labels is the current best |
| real-only + shift/scale TTA (7 views) | 66.7% | no gain at this model size; dropped |

## Figures

- `docs/figures/frame_averaging.png` — the GIF is animated; frames are averaged to expose 4 digits.
- `docs/figures/dataset_examples.png` — labelled real examples after averaging.
- `docs/figures/training_curves.png` — loss / validation accuracy for the three runs.
- `docs/figures/confusion_matrices.png` — per-position 10×10 confusion matrices on the real test set.
- `docs/figures/error_examples.png` — real failure cases (true vs predicted).
- `docs/figures/architecture.png` — CaptchaCNN block diagram.
- `docs/figures/real_vs_synthetic.png` — real averaged frames vs synthetic renders.

## Error analysis

The model is strongest on positions 2–4 and weakest on position 3; typical confusions are
`8↔5`, `6↔8`, `9↔4` when digits overlap the hollow-ellipse noise. Motion-ghosting after frame
averaging is the main source of position 3 errors. Example failures are in
`docs/figures/error_examples.png`.

## Deployment

| Item | Value |
|---|---|
| Core ML package size | TBD |
| iPhone latency (per image) | TBD |
| Quantised size / accuracy | TBD |

## Reproduction

```bash
python scripts/split_dataset.py
python -m captcha.train --config configs/realonly.yaml
python -m captcha.evaluate --config configs/realonly.yaml --checkpoint runs/realonly/best.pt --output runs/eval.json
python scripts/make_figures.py --checkpoint runs/realonly/best.pt --eval runs/eval.json
```

Report the commit hash, config file, seed and dataset size alongside any number.
