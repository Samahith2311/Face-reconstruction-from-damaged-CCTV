# Step 4 pre-registration: multi-frame fusion

Written and committed before any fusion code was run on footage. Nothing below changes after
results are seen. Any deviation is listed in the README with its reason.

## What was already known

- Step 3 (seed 42, K = 8) showed bicubic resampling keeping identity better than GFPGAN and
  CodeFormer on both clips. H1 is not a blind guess about the baselines.
- Both clips show the same person. Clip 2 is new footage, not a new identity.

## Hypotheses

- **H1.** The fused image has higher identity similarity than the bicubic version of the anchor
  frame and than every single-frame restorer (GFPGAN v1.4, CodeFormer w = 0.0, 0.5, 1.0), on
  `medium` and `severe`, on both clips.
- **H2.** Identity similarity of the fused image increases with the number of frames (k = 1, 2, 4,
  8, 16).
- **H3.** The fused image has worse LPIPS than the generative restorers (an expected trade-off).

## Decision rules

A **cell** is one clip and preset: clip1/medium, clip1/severe, clip2/medium, clip2/severe. Each
cell is the mean over the seeds 42-46 that did not abstain. The **primary fused image** is
`fused_only` (weighted median) at k = 16.

| | PASS only if, in all four cells |
|---|---|
| H1 | mean glintr100 similarity of `fused_only` is greater than that of each of `bicubic_128`, `gfpgan_v1.4`, `codeformer_w0.0`, `codeformer_w0.5`, `codeformer_w1.0` |
| H2 | mean glintr100 similarity of `fused_only` rises strictly at every step 1, 2, 4, 8, 16 |
| H3 | mean LPIPS of `fused_only` is greater than that of each of `gfpgan_v1.4`, `codeformer_w0.0`, `codeformer_w0.5`, `codeformer_w1.0` |

- H1 and H2 are decided on glintr100. The same rules on w600k are reported as secondary and do not
  change the verdict.
- Step 4 succeeds only if H1 passes. Otherwise it is reported as a negative result.
- `fused_mean`, `fused_bicubic`, `fused_then_codeformer_w1.0` and `template` are reported but
  cannot turn a FAIL into a PASS.

## Handling failures

- No face found in an image: the value is NaN in `metrics.csv` and counted. In the means used for
  H1, H2, paired tests and the "worse than single frame" list it counts as similarity 0.
- No clean face for the anchor frame: the run has no reference; it is excluded and counted.
- Abstained runs are excluded and counted.
- A run with fewer than k selected frames uses all it has for that k.
- `destroyed` is run only for seeds that did not abstain, reported separately, excluded from every
  verdict, and flagged: with a nearly invisible face the comparison means little.

## Metrics (fixed list)

PSNR, SSIM, LPIPS (alex), identity similarity with glintr100 and w600k, the "sharp but wrong"
count (Laplacian variance at least the reference's and glintr100 similarity below 0.3), no-face
count, no-reference count.

- Primary reference: the clean aligned 512 crop of the anchor frame.
- Secondary identity reference: the mean unit embedding of the clean crops of the frames fused.

## Statistics

Paired Wilcoxon signed-rank test, two-sided, one pair per run: `fused_only` (k = 16) minus the best
of the five H1 baselines on that run's anchor, glintr100. Per cell (at most 5 pairs, so the
smallest possible p is 0.0625) and pooled over the four cells. Neighbouring frames are not
independent, and seeds reuse the same footage, so p-values are descriptive only.

## Method parameters (fixed now)

- Selection: `selector-v1`, K = 16, minimum gap 3. Rank order is the selector's: ungated first,
  by score (gated frames by weighted sum), ties by source frame. The anchor is rank 1.
- Pose gate: drop a frame whose `frontalness` differs from the anchor's by more than 0.25.
- Registration: the existing 5-point aligned 512 crops, then OpenCV DIS optical flow (medium
  preset) on gray images after a 5x5 median and a Gaussian of sigma 2.
- Flow confidence: forward-backward error e in pixels gives exp(-(e / 1.5)^2), and 0 above 4.
- Invalid pixels: the selector's block mask; its crack-line mask computed on the crop at 256 and
  dilated 7x7 at 512; pixels outside the frame (exactly black); salt-and-pepper outliers (gray
  differs from its 5x5 median by more than 60), dilated 3x3.
- Frame weight q = max(0.05, 0.5 x embed_norm + 0.5 x sharpness), from the damaged frame.
- Pixel weight = q x validity x flow confidence. Where it is 0 for every frame, the anchor pixel.
- `support_count`: frames with weight above 0. `fusion_std`: weighted standard deviation of the
  aligned gray values.
- `fused_only`: weighted median. `fused_mean`: weighted mean. `fused_bicubic`: `bicubic_128` applied
  to `fused_only`. `fused_then_codeformer_w1.0`: CodeFormer w = 1.0 applied to `fused_only`.
  `anchor_only`: `fused_only` at k = 1.
- `template`: per recognition model, the q-weighted mean of the unit embeddings of the k damaged
  crops (aligned by the FFHQ template points, no detection), compared with the reference embedding.

Parameters are developed on synthetic images only. One visual check of the masks on a real crop is
allowed to find bugs; no parameter is chosen by identity, PSNR, SSIM or LPIPS on the clips.

## Amendment 1, before any run on footage

Found with the synthetic test: where the anchor itself is damaged (a lost block), optical flow has
nothing to match, every other frame is rejected and the damaged anchor pixel survives. So flow on
and within 4 pixels of a damaged pixel of either crop is now replaced by a smooth average
(Gaussian, sigma 24) of the flow at undamaged pixels, before the forward-backward check.
Hypotheses, decision rules, metrics and all other parameters are unchanged. No clip had been
fused when this was written.

