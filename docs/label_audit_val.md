# Label audit: the 168 validation plates

Date: 2026-12-29. Question raised: the three plates shown as WRONG in the
correct/wrong figure were said to be read correctly, with the labels at fault.
This is the audit.

## What was done

1. Every validation plate was read by the shipped model (greedy + grammar repair).
   122 matched their label, 46 did not.
2. For each of the 46, the dataset's own per-character boxes were drawn on the
   plate and the image inspected at 2.6x-6x, comparing the label glyph by glyph
   with what is printed.
3. An objective check on all 46: the ink density inside every annotated box. A
   phantom (empty) annotation would show up as a box with no ink. Result: 0 of
   46 plates had any box without ink - there are no empty annotations.
4. Both strings were normalised for Arabic variant forms before comparing
   (ھ/ه, ة/ه, ا/أ, ي/ى). Result: 0 further matches - no mismatch is a
   variant-only difference.

## Result

No label needed correcting. Every one of the 46 is a model error.

Breakdown of the 46 after normalisation:
- 25 are exactly one character short (the model dropped a character, almost
  always the last letter of the letters field);
- 14 are the same length but with one or more characters substituted;
- 1 is longer than the label;
- 6 are further off.

The most common single substitution is ه read as ق (3 cases), then أ read as ١
and ه read as د. That matches the known weakness: the letters field, where
ه / م / ف / د / ق are visually close in this font.

## What was actually wrong: the figure, not the labels

The first version of the figure dropped the character U+06BE (ھ, an Arabic
variant of ه) from both the Arabic and the Latin line, because the display
helper only kept characters in the 17-letter plate alphabet. 23 of the 168
labels contain a variant character, so in the figure those labels looked
shorter than they are - which is what made the reads look right and the labels
look wrong.

Example, plate [1623, 1]: the label is ٥٣٦ ف أ أ (536-AAF), the dataset has a
box on each of the three letters, and the zoomed photo shows three glyphs; the
model read 536-AF. The label was right and the figure showed it as 536-AF-ish.

The display now folds variant forms to the printed letter (ھ -> ه) and shows
every character. The scores do not change: 122/168 = 72.62% for the shipped
model, 128/168 = 76.19% for the augmented one.

## Files

- the correct/wrong figure is built by `tools/make_figures.py` from the test
  split of the shipped model.
