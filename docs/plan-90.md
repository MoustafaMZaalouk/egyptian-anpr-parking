# Plan: reader above 90% plate-exact, honestly

Target: >= 90% whole-plate exact. Baseline at the start: 70.2% test / 72.6% validation
(greedy CTC + grammar repair, shipped 2026-12-28).

## The rule

The 228 test plates (EALPR image ids >= 1800) are evaluated **once**, at the end, with
whatever configuration won on validation. Nothing is tuned, selected, early-stopped or
eyeballed against them. Every experiment below reports **validation** (168 plates,
ids 1600-1800) until the final run. If 90% is not reached, the number reached is the
number reported, with what it would take.

## Why decoding is finished

Decoding work is exhausted: greedy 67.5%, grammar-constrained beam 46.9%, grammar repair
with best-path scoring 69.7%, with forward-sum scoring 70.2%. The remaining errors are
perception errors - the character is not in the model's output distribution at all - so
more decoding cannot recover them. Only a better reader or more data can.

## Levers, in the order they will be tried

1. **Architecture and input resolution** (`tools/train_crnn2.py`).
   Current: small CNN -> CTC at 32x256. New: 4 conv blocks with batch norm -> 2-layer
   BiLSTM (256) -> CTC, at 48x320, with augmentation (shift, scale, contrast, blur,
   noise, small rotation). ~100 epochs at ~12 s/epoch on CPU, checkpoint every epoch so
   a run can be resumed. Best-by-validation checkpoint only.
2. **Preprocessing variants** measured on validation: 32x256 (current), 48x320, 64x400,
   plus a deskew step. The registration-row band is where the characters live; the
   current 32 px height may be throwing away the dots that separate ب/ن/ت and ج/ح/خ.
3. **More real Egyptian plate data.** Train split only (ids < 1600) is 984 plates.
   Additional real crops that are allowed because they are not part of EALPR's test
   split: the 70 hand-labelled ContactCars listing crops (already in the repo's bench
   set) and any further hand-labelled crops from the same source. No synthetic renders
   (they hurt before).
4. **Test-time augmentation**, measured on validation: 3-5 variants per plate (small
   shifts/scales), each decoded, the highest-scoring legal candidate wins.

## What is not allowed

- Training on validation or test images.
- Choosing the epoch or the config by test performance.
- Reporting a test number produced by a config that was picked after seeing test results.

## Measurement protocol

Every experiment: train on ids < 1600, evaluate on 1600-1800 with the shipped decoder
(greedy + grammar repair, forward-sum), report plate-exact and letters-exact. The test
run happens once, after the last configuration is frozen, and the result goes into
`docs/metrics.json` and the README whatever it says.

## Progress log

**2026-12-29 00:15 - first architecture experiment, no improvement yet.**
`tools/train_crnn2.py` (4 conv blocks + 2-layer BiLSTM, 32x256 to keep epochs at ~29 s)
trained 18 epochs on the 984 training plates, evaluated on the 168 validation plates:
plate-exact 3.0% at best (epoch 16), character accuracy 33% on validation and 42% on
200 training plates. So it is still underfitting, not overfitting, but it converges far
more slowly per epoch than the shipped small CNN, which reaches 67.5% at epoch 30 at
12 s/epoch. The checkpoint is not kept in this repo (16 MB, and the model underfits).

Reading of this: with 984 training plates the constraint is not model capacity. A bigger
model needs many more epochs to pay off, and may still overfit once it does. The cheaper
levers to try first are augmentation and test-time augmentation on the shipped
architecture (12 s/epoch, so a full 100-epoch run is ~20 minutes), and more real
labelled plates. The BiLSTM run should be resumed to ~80 epochs in the background of
those experiments before it is judged.

**2026-12-29 00:42 - augmentation works, TTA does not, extra data did not help yet.**
All numbers are the 168 validation plates. Test still untouched.

| Experiment | Val plate exact |
| Shipped model (no augmentation) | 72.62% |
| Same architecture + augmentation (strength 1.0), cosine LR, 24 epochs | **76.19%** (reproduced twice) |
| ... with test-time augmentation (5 shifts/scales, best-scoring wins) | 76.19% (no change) |
| ... with stronger augmentation (1.6x ranges) | 75.00% |
| ... plus the 70 hand-labelled listing crops in training | 48.81% at epoch 26, still climbing |

Notes:
- The augmented run peaks around epoch 22-24 and then declines (73.2% at epoch 40), so
  the best-by-validation checkpoint is the one to keep: `models/crnn_aug_best.pt`.
  Character accuracy at that checkpoint is 90.9% (was 91.2% for the shipped model).
- TTA is a dead end here: it fixed one plate and broke two on the shipped model, and
  changed nothing on the augmented one. Not shipped.
- The 70 listing crops are out of domain (photo crops with background) and at equal
  weight they slow learning badly. If they are used at all it has to be with a much
  lower mixing weight or as a fine-tune stage, not mixed into every batch.

Next: (a) try the listing crops as a low-weight fine-tune of the augmented model,
(b) resume the BiLSTM to 80 epochs, (c) then freeze the config and spend the single
test evaluation.
