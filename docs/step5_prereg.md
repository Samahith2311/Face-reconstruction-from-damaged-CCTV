# Step 5 pre-registration: evidence / confidence map

Committed before any confidence map was scored against a clean frame. Map definitions do not
change after results are seen.

## Inputs

The fusion-v1 outputs of the last Step 4b iteration, `medium` and `severe`, clips 1 and 2, seeds
42-46, the runs judged there. fusion-v1 is used whether or not it passed Step 4b, and every table
and overlay says which. A development set, not a test.

## Maps (all as uncertainty: higher = less trustworthy), computed without clean data

- (a) `support_count`: minus the number of frames contributing to the pixel.
- (b) `fusion_std`: weighted std of the aligned gray values. Where fewer than 2 frames contribute
  the spread is unknown, so it takes the largest value (stored std there is 0).
- (c) `restorer_disagreement`: per-pixel std across the GFPGAN v1.4 and CodeFormer w = 0.0, 0.5,
  1.0 outputs on the anchor crop, averaged over the colour channels.
- (d) `combined`: the mean of the three maps' ranks (average ranks for ties, scaled to 0-1) over
  the evaluated pixels. Equal weights, fixed now.

## Evaluation (clean data used here only)

- Evaluated pixels: the anchor's inside-frame area.
- Pixel error: |final fusion-v1 output - clean anchor crop|, mean over the colour channels.
- AUROC: uncertainty as the score for "pixel is among the 20% with the highest error".
- Sparsification: mean error of the fraction f most confident pixels, f = 0.1 ... 1.0. Ties are
  broken at random with a fixed seed.
- Spearman correlation of confidence (minus uncertainty) with error.
- A cell value is the mean over its runs.

## Hypotheses

- **H5.** For `combined`, AUROC >= 0.65 in at least 3 of 4 cells.
- **H6.** For `combined`, the mean error of the 50% most confident pixels is lower than the mean
  error of all evaluated pixels in at least 3 of 4 cells.

Single maps are reported and decide nothing. In fallback runs the output is the anchor while the
maps describe the discarded fusion; they are included, and their number is reported.

## Overlay (presentation only, not evaluated)

Marked "inferred" (desaturated and hatched): the 25% of inside pixels with the highest `combined`
uncertainty, pixels with no contributing frame, and everything outside the anchor's frame. The rest
is marked "observed". "Observed" means relatively better supported, not verified.
