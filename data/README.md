# Data in this repository

Two sets, both included as files:

## `listing-set/` - 70 plate crops from 65 cars

Crops cut from Egyptian car-listing photos (ContactCars), each one labelled by
hand with the plate it shows. `labels.json` has one row per crop:

| field | meaning |
| --- | --- |
| `file` | crop filename under `crops/` |
| `gt_digits` | the digit field, Arabic-Indic digits, reading order |
| `gt_letters` | the letter field, Arabic letters, reading order (right to left) |
| `plate_latin` | the same plate as printed in Latin, digits then letters |

These crops are what `tools/bench_listings.py` measures against. Only the plate
crops are here, not the source listing photos: those are other people's
photographs and are not redistributed. The crops are low-resolution, often
blurred, and several plates are painted over or partly hidden by the seller.

## `own-photos/` - two real photos of one car

`front.jpg` and `rear.jpg`: the same car photographed front and rear, plate
4931-LTG / ٤٩٣١ لطج. These are the photos `demo/cycle_demo.py` runs on. They are
the author's own photographs.

## Not included

The EALPR dataset (Youssef, Sayed, Ali, ACIRS 2022) is what the reader was
trained and evaluated on. It is not redistributed here; download it from the
authors and point the training and benchmark scripts at it
(`--data /path/to/EALPR`, default `data/EALPR`). Every accuracy number in the
README comes from that dataset's held-out splits.
