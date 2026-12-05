# Step 4b pre-registration: fusion-v1 (development round)

Committed before any fusion-v1 code was run on footage. Deviations go in an amendment here, dated
before the run they affect, and in `docs/step4b_variants.md`.

## What was already known (this is a development set, not a test)

All Step 4 (`fusion-v0`) results on these runs: bicubic resampling of the single anchor frame kept
identity best, fused-v0 lost to it in all four cells. The design below is a response to that.
Nothing here is an unseen test. Clips 1 and 2 show the same person.

## Data

Clips 1 and 2, `medium` and `severe`, seeds 42-46, the existing `selector-v1` K=16 sweep runs.
A cell is one clip and preset. Abstained runs and runs with no clean reference are excluded and
counted. No other footage is opened.

## Hypotheses and decision rules

Identity = cosine similarity to the clean anchor crop, mean over a cell's seeds, no face = 0.
glintr100 is primary and decides. w600k is secondary, reported only. w600k is also **not
independent** in fusion-v1: it computes the frame weights and the fallback check.

- **H1'.** `fused_v1` (k=16) >= each of `bicubic_128`, `gfpgan_v1.4`, `codeformer_w0.0/0.5/1.0`
  AND >= `denoised_anchor`, in at least 3 of 4 cells. (Also reported, not deciding: the same with
  the raw `damaged_input` added to the comparison.)
- **H2'.** `fused_v1` mean identity is non-decreasing (each step may drop at most 0.02) over
  k = 1, 2, 4, 8, 16, in at least 3 of 4 cells.
- **H3.** `fused_v1` LPIPS is higher (worse) than each generative restorer. Report only.
- **H4 (do no harm).** Over all judged runs, at most 15% have a final `fused_v1` identity lower
  than `bicubic_128` of the anchor ("the anchor") by more than 0.05.
- Success needs H1' and H4. At most two iterations. If either still fails after the second, the
  result is reported as negative and the work on fusion stops.

## Method, iteration 1 (all parameters fixed now, none chosen on clean data)

- Frames, pose gate and flow registration: as `fusion-v0`.
- Final output: `bicubic_128` applied to the fused image (`fused_v1`), so it is compared like with
  like with the anchor and the denoised anchor. The image before resampling is reported as
  `fused_v1_raw`.
- Inside-frame mask: everything except exactly-black areas connected to the crop border. Pixels
  outside the anchor's inside area are copied from the anchor. A warped frame is used only inside
  its own inside area (eroded 5x5) and where flow confidence >= 0.5.
- Damage masks: block mask dilated 9x9, crack mask dilated 11x11 (at 512), salt-and-pepper as v0.
- Photometric matching: per frame and channel, gain = ratio of interquartile ranges (clipped to
  0.7-1.4), offset = difference of medians after gain (clipped to +-40), computed on blurred
  (sigma 2) pixels valid in both crops and with flow confidence >= 0.5. Fewer than 1000 such
  pixels: the frame is dropped.
- Identity weights: w600k embedding of each damaged crop (template points, no detection). s_i =
  cosine to the leave-one-out mean of the other frames' embeddings. A non-anchor frame is dropped
  if s_i < median(s) - 1.5 * 1.4826 * MAD(s). Weight = v0 quality x max(s_i, 0.05).
- Temporal outliers: with at least 3 usable values at a pixel, a value whose gray level differs
  from the median of the usable values by more than max(25, 3 * 1.4826 * MAD) is excluded.
- Operator: weighted mean (weight = frame weight x flow confidence), then a 5-level Laplacian
  pyramid blend of the frames with Gaussian pyramids of their weights; unusable pixels of a frame
  are first filled with the weighted mean.
- Fallback to the anchor (`bicubic_128` of the anchor), marked `fallback`, if any of:
  fewer than 2 frames used; fewer than 50% of inside-anchor pixels have support >= 2; median over
  used non-anchor frames of the largest |gain-1| > 0.25 or of the largest |offset| > 30; the w600k
  cosine between the candidate output and the template of the used non-anchor damaged frames is
  lower than that of the anchor output.
- `denoised_anchor`: `cv2.fastNlMeansDenoisingColored(h=10, hColor=10, template 7, search 21)` on
  the anchor crop, then `bicubic_128`.
- `template` (embedding fusion) stays as reported in `fusion-v0`.

## Reported ablations (never decide a verdict; all go in the variant log)

`v1_median` (weighted median instead of mean + pyramid), `v1_nopyramid`, `v1_noidweight`,
`v1_nophoto`, `fused_v1_raw`, `v1_candidate` (before the fallback).

## Also reported

`valid_*` columns: PSNR, SSIM and glintr100 identity with both output and reference restricted to
the anchor's inside-frame area. Baseline values (restorers, `fused_only` of v0, template) are read
from the unchanged `outputs/step4/` runs.
