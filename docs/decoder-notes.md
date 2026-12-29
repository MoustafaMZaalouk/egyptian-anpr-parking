# Decoder work, 2026-12-29

Same model (`models/crnn.pt`), same 228 held-out test plates, same metric
(whole plate string exact). Everything below was measured, not estimated.

| Decoder | Val (168) | Test (228) |
| --- | --- | --- |
| greedy CTC | 113 = 67.26% | 154 = 67.54% |
| + one-edit grammar repair, forward-sum scoring (previous shipped) | 122 = 72.62% | 160 = 70.18% |
| grammar-constrained prefix beam search | 0% - no legal prefix survives the beam | 0% |
| alignment beam alone | 125 = 74.40% | 159 = 69.74% |
| + plate-length prior, no beam | 124 = 73.81% | 162 = 71.05% |
| + alignment beam + length prior + one-edit repair (**shipped**) | **127 = 75.60%** | **163 = 71.49%** |
| + two-edit search on top | 127 = 75.60% | not run (no val gain) |

## Why the prefix beam search fails here

The model spends 84% of its frames on the blank class, so the probability mass
sits on short prefixes. A beam of 24-64 prefixes is filled by 2-3 character
prefixes and no legal complete plate (3-4 digits then 2-3 letters) survives to
the end. Widening it does not help; the alignment beam avoids the problem by
keeping whole frame paths and collapsing them.

## Why the remaining errors are not a decoding problem

Of the 68 remaining test failures, the model assigns the true string a lower CTC
forward-sum than its own wrong read in **68 of 68 cases**. Where the truth is
less probable than the error, no search over strings recovers it.

- 46 of the 68 are one edit away from the truth (25 are one character short).
- 31 of the 68 are within one edit of the greedy decode, so the repair search
  already had them as candidates and scored them lower.
- All 68 truths are legal Egyptian layouts.

So the ceiling is the acoustic model, not the search: the reader would need
better training data (more plates, more letter variety) or a different
architecture, not a cleverer decoder.

## Multi-frame voting

Measured on the same 228 plates, grouping reads of the same plate (no ground
truth used for the algorithm; the grouping here is by read similarity, which is
what a tracker gives you in deployment):

| Aggregator | Per image | Per unique plate (161) |
| --- | --- | --- |
| no voting | 160/228 = 70.18% | 122/161 = 75.78% (best frame, oracle) |
| summed CTC score over the group | 164/228 = 71.93% | 119/161 = 73.91% |
| majority vote over reads | - | 115/161 = 71.43% |
| confidence-weighted majority | - | 119/161 = 73.91% |

Voting improves the per-image read by 4 plates, but no aggregator reaches the
best-single-frame oracle, and every aggregator loses unique plates against it.
The reason is the same as above: the model is wrong in the same way on every
frame of a plate, so repeats reinforce the error instead of averaging it out.
