# Step 4b: fusion-v1 results and variant log

Rules: `docs/step4b_prereg.md`. Development set only (clips 1 and 2, same person). Identity is cosine similarity to the clean anchor crop; no face counts as 0. Cell values are mean ± std over seeds (n = 5, 4, 5, 5).

One iteration was run. H1' and H4 passed, so the second iteration was not used. No variant was dropped.

## Verdicts, iteration 1

| criterion | clip1/medium | clip1/severe | clip2/medium | clip2/severe | overall |
|---|---|---|---|---|---|
| H1' | PASS | FAIL | PASS | PASS | **PASS** (3 of 4 cells, needs 3) |
| H1' incl. damaged input (info) | PASS | FAIL | PASS | PASS | **PASS** (3 of 4 cells, needs 3) |
| H2' | PASS | PASS | PASS | PASS | **PASS** (4 of 4 cells, needs 3) |
| H1' secondary (w600k) | PASS | FAIL | PASS | PASS | **PASS** (3 of 4 cells, needs 3) |
| H1' incl. damaged input (info) secondary (w600k) | PASS | FAIL | PASS | PASS | **PASS** (3 of 4 cells, needs 3) |
| H2' secondary (w600k) | PASS | PASS | PASS | PASS | **PASS** (4 of 4 cells, needs 3) |
| H3 (report only) | PASS | PASS | PASS | PASS | **PASS** (4 of 4 cells, needs 4) |
| H4 | - | - | - | - | **PASS** (0 of 19 runs worse by > 0.05 (0%)) |
| H4 secondary (w600k) | - | - | - | - | **PASS** (0 of 19 runs worse by > 0.05 (0%)) |

H3 PASS means the expected trade-off was observed (v1 LPIPS worse than each generative restorer).

## How to read the pass

- 15 of 19 runs fell back to the anchor, so `fused_v1` is pixel-identical to `bicubic_128` there. The median per-run difference is 0.000.
- All of the gain comes from 4 runs (+0.055, +0.030, +0.109, +0.047 glintr100). No run is below the anchor.
- The cell margins over the best comparison method are small: +0.011 (clip1/medium), +0.006 (clip2/medium), +0.031 (clip2/severe). Not all four cells pass: `denoised_anchor` beats v1 on clip1/severe (0.532 vs 0.492), where all 4 runs fell back.
- H2' passes largely because fallback makes the curve flat. On clip1/severe it is exactly flat, so it says nothing about more frames helping there.
- `denoised_anchor` has better PSNR and LPIPS than `fused_v1` in every cell.
- w600k is not independent in v1 (frame weights, fallback check).

## k = 16, glintr100 (primary)

| method | clip1/medium | clip1/severe | clip2/medium | clip2/severe |
|---|---|---|---|---|
| `bicubic_128` | 0.842 ± 0.04 | 0.492 ± 0.18 | 0.833 ± 0.10 | 0.526 ± 0.24 |
| `denoised_anchor` | 0.832 ± 0.03 | 0.532 ± 0.11 | 0.790 ± 0.09 | 0.515 ± 0.23 |
| `fused_v0` | 0.644 ± 0.26 | 0.257 ± 0.27 | 0.790 ± 0.16 | 0.465 ± 0.31 |
| `fused_v1` | 0.853 ± 0.05 | 0.492 ± 0.18 | 0.839 ± 0.11 | 0.557 ± 0.28 |
| `template` | 0.780 ± 0.01 | 0.376 ± 0.14 | 0.731 ± 0.09 | 0.450 ± 0.16 |
| `gfpgan_v1.4` | 0.546 ± 0.04 | 0.286 ± 0.18 | 0.542 ± 0.19 | 0.383 ± 0.22 |
| `codeformer_w1.0` | 0.537 ± 0.09 | 0.394 ± 0.14 | 0.598 ± 0.21 | 0.462 ± 0.26 |
| `codeformer_w0.5` | 0.360 ± 0.06 | 0.232 ± 0.07 | 0.446 ± 0.15 | 0.308 ± 0.11 |
| `codeformer_w0.0` | 0.160 ± 0.03 | 0.121 ± 0.06 | 0.256 ± 0.06 | 0.187 ± 0.06 |
| `damaged_input` | 0.846 ± 0.02 | 0.502 ± 0.16 | 0.675 ± 0.01 | 0.403 ± 0.13 |

## k = 16, w600k (secondary)

| method | clip1/medium | clip1/severe | clip2/medium | clip2/severe |
|---|---|---|---|---|
| `bicubic_128` | 0.838 ± 0.03 | 0.526 ± 0.15 | 0.823 ± 0.13 | 0.549 ± 0.27 |
| `denoised_anchor` | 0.846 ± 0.02 | 0.555 ± 0.11 | 0.789 ± 0.12 | 0.543 ± 0.27 |
| `fused_v0` | 0.633 ± 0.19 | 0.296 ± 0.25 | 0.796 ± 0.14 | 0.522 ± 0.26 |
| `fused_v1` | 0.847 ± 0.04 | 0.526 ± 0.15 | 0.830 ± 0.13 | 0.571 ± 0.30 |
| `template` | 0.749 ± 0.02 | 0.497 ± 0.10 | 0.742 ± 0.11 | 0.487 ± 0.13 |
| `gfpgan_v1.4` | 0.565 ± 0.05 | 0.282 ± 0.17 | 0.524 ± 0.18 | 0.441 ± 0.26 |
| `codeformer_w1.0` | 0.566 ± 0.08 | 0.394 ± 0.13 | 0.617 ± 0.21 | 0.476 ± 0.24 |
| `codeformer_w0.5` | 0.358 ± 0.05 | 0.261 ± 0.07 | 0.436 ± 0.15 | 0.315 ± 0.14 |
| `codeformer_w0.0` | 0.156 ± 0.02 | 0.137 ± 0.05 | 0.241 ± 0.05 | 0.171 ± 0.07 |
| `damaged_input` | 0.830 ± 0.02 | 0.495 ± 0.17 | 0.675 ± 0.01 | 0.465 ± 0.06 |

## k = 16, other metrics

### psnr

| method | clip1/medium | clip1/severe | clip2/medium | clip2/severe |
|---|---|---|---|---|
| `bicubic_128` | 21.654 ± 3.32 | 15.194 ± 2.48 | 20.412 ± 2.29 | 17.916 ± 4.03 |
| `denoised_anchor` | 21.752 ± 3.28 | 15.268 ± 2.53 | 20.480 ± 2.29 | 17.995 ± 4.05 |
| `fused_v0` | 19.393 ± 2.00 | 14.326 ± 1.97 | 16.571 ± 5.10 | 13.364 ± 3.35 |
| `fused_v1` | 21.660 ± 3.31 | 15.194 ± 2.48 | 20.410 ± 2.29 | 17.936 ± 4.05 |
| `gfpgan_v1.4` | 20.397 ± 2.76 | 14.826 ± 2.16 | 19.321 ± 2.18 | 17.321 ± 3.64 |
| `codeformer_w1.0` | 20.801 ± 2.87 | 14.761 ± 2.31 | 19.712 ± 2.09 | 17.250 ± 3.85 |

### ssim

| method | clip1/medium | clip1/severe | clip2/medium | clip2/severe |
|---|---|---|---|---|
| `bicubic_128` | 0.770 ± 0.05 | 0.543 ± 0.05 | 0.768 ± 0.07 | 0.688 ± 0.13 |
| `denoised_anchor` | 0.824 ± 0.04 | 0.649 ± 0.06 | 0.804 ± 0.06 | 0.739 ± 0.11 |
| `fused_v0` | 0.645 ± 0.09 | 0.340 ± 0.06 | 0.631 ± 0.06 | 0.486 ± 0.12 |
| `fused_v1` | 0.774 ± 0.05 | 0.543 ± 0.05 | 0.769 ± 0.07 | 0.697 ± 0.14 |
| `gfpgan_v1.4` | 0.707 ± 0.04 | 0.601 ± 0.03 | 0.601 ± 0.05 | 0.553 ± 0.05 |
| `codeformer_w1.0` | 0.716 ± 0.04 | 0.563 ± 0.06 | 0.689 ± 0.03 | 0.626 ± 0.08 |

### lpips

| method | clip1/medium | clip1/severe | clip2/medium | clip2/severe |
|---|---|---|---|---|
| `bicubic_128` | 0.402 ± 0.02 | 0.659 ± 0.05 | 0.422 ± 0.08 | 0.485 ± 0.19 |
| `denoised_anchor` | 0.295 ± 0.02 | 0.566 ± 0.08 | 0.374 ± 0.09 | 0.441 ± 0.17 |
| `fused_v0` | 0.577 ± 0.04 | 0.715 ± 0.02 | 0.560 ± 0.09 | 0.636 ± 0.11 |
| `fused_v1` | 0.392 ± 0.03 | 0.659 ± 0.05 | 0.419 ± 0.08 | 0.473 ± 0.20 |
| `gfpgan_v1.4` | 0.363 ± 0.03 | 0.579 ± 0.07 | 0.342 ± 0.04 | 0.391 ± 0.18 |
| `codeformer_w1.0` | 0.377 ± 0.04 | 0.591 ± 0.08 | 0.317 ± 0.03 | 0.414 ± 0.19 |

### valid_psnr

| method | clip1/medium | clip1/severe | clip2/medium | clip2/severe |
|---|---|---|---|---|
| `bicubic_128` | 23.057 ± 2.80 | 15.872 ± 2.17 | 20.082 ± 3.06 | 15.827 ± 3.58 |
| `denoised_anchor` | 23.230 ± 2.75 | 15.963 ± 2.23 | 20.161 ± 3.06 | 15.906 ± 3.61 |
| `fused_v0` | 22.014 ± 2.86 | 14.966 ± 1.83 | 19.792 ± 3.00 | 15.203 ± 3.13 |
| `fused_v1` | 23.073 ± 2.79 | 15.872 ± 2.17 | 20.081 ± 3.07 | 15.849 ± 3.60 |
| `gfpgan_v1.4` | 21.589 ± 2.44 | 15.460 ± 1.89 | 18.745 ± 2.50 | 15.213 ± 3.15 |
| `codeformer_w1.0` | 22.118 ± 2.52 | 15.416 ± 2.09 | 19.235 ± 2.62 | 15.136 ± 3.34 |

### valid_ssim

| method | clip1/medium | clip1/severe | clip2/medium | clip2/severe |
|---|---|---|---|---|
| `bicubic_128` | 0.774 ± 0.04 | 0.539 ± 0.05 | 0.719 ± 0.05 | 0.545 ± 0.09 |
| `denoised_anchor` | 0.830 ± 0.04 | 0.650 ± 0.06 | 0.767 ± 0.06 | 0.620 ± 0.08 |
| `fused_v0` | 0.654 ± 0.09 | 0.333 ± 0.05 | 0.628 ± 0.06 | 0.380 ± 0.06 |
| `fused_v1` | 0.778 ± 0.04 | 0.539 ± 0.05 | 0.720 ± 0.05 | 0.565 ± 0.11 |
| `gfpgan_v1.4` | 0.727 ± 0.04 | 0.609 ± 0.04 | 0.653 ± 0.04 | 0.556 ± 0.07 |
| `codeformer_w1.0` | 0.727 ± 0.04 | 0.562 ± 0.06 | 0.649 ± 0.04 | 0.492 ± 0.17 |

### valid_identity_glintr100

| method | clip1/medium | clip1/severe | clip2/medium | clip2/severe |
|---|---|---|---|---|
| `bicubic_128` | 0.841 ± 0.04 | 0.494 ± 0.18 | 0.833 ± 0.10 | 0.527 ± 0.24 |
| `denoised_anchor` | 0.832 ± 0.03 | 0.532 ± 0.11 | 0.793 ± 0.08 | 0.518 ± 0.22 |
| `fused_v0` | 0.645 ± 0.26 | 0.258 ± 0.27 | 0.807 ± 0.11 | 0.477 ± 0.33 |
| `fused_v1` | 0.852 ± 0.05 | 0.494 ± 0.18 | 0.840 ± 0.11 | 0.560 ± 0.28 |
| `gfpgan_v1.4` | 0.547 ± 0.04 | 0.285 ± 0.17 | 0.536 ± 0.20 | 0.382 ± 0.22 |
| `codeformer_w1.0` | 0.538 ± 0.09 | 0.393 ± 0.14 | 0.605 ± 0.20 | 0.464 ± 0.26 |

## Variant log (every variant tried, iteration 1)

`fused_v1` is the pre-registered method. The `v1_*` and `_raw` rows are ablations before the fallback and decide nothing.

### glintr100

| method | clip1/medium | clip1/severe | clip2/medium | clip2/severe |
|---|---|---|---|---|
| `fused_v1` | 0.853 ± 0.05 | 0.492 ± 0.18 | 0.839 ± 0.11 | 0.557 ± 0.28 |
| `v1_candidate` | 0.867 ± 0.03 | 0.533 ± 0.17 | 0.822 ± 0.12 | 0.574 ± 0.28 |
| `fused_v1_raw` | 0.858 ± 0.03 | 0.502 ± 0.19 | 0.702 ± 0.03 | 0.545 ± 0.32 |
| `v1_median` | 0.857 ± 0.06 | 0.519 ± 0.18 | 0.825 ± 0.11 | 0.557 ± 0.30 |
| `v1_nopyramid` | 0.847 ± 0.05 | 0.514 ± 0.16 | 0.816 ± 0.10 | 0.575 ± 0.27 |
| `v1_noidweight` | 0.853 ± 0.03 | 0.518 ± 0.17 | 0.821 ± 0.11 | 0.571 ± 0.29 |
| `v1_nophoto` | 0.674 ± 0.19 | 0.318 ± 0.20 | 0.798 ± 0.13 | 0.547 ± 0.27 |
| `fused_v0` | 0.644 ± 0.26 | 0.257 ± 0.27 | 0.790 ± 0.16 | 0.465 ± 0.31 |
| `bicubic_128` | 0.842 ± 0.04 | 0.492 ± 0.18 | 0.833 ± 0.10 | 0.526 ± 0.24 |
| `denoised_anchor` | 0.832 ± 0.03 | 0.532 ± 0.11 | 0.790 ± 0.09 | 0.515 ± 0.23 |

### w600k

| method | clip1/medium | clip1/severe | clip2/medium | clip2/severe |
|---|---|---|---|---|
| `fused_v1` | 0.847 ± 0.04 | 0.526 ± 0.15 | 0.830 ± 0.13 | 0.571 ± 0.30 |
| `v1_candidate` | 0.837 ± 0.05 | 0.554 ± 0.15 | 0.823 ± 0.14 | 0.572 ± 0.29 |
| `fused_v1_raw` | 0.839 ± 0.04 | 0.513 ± 0.18 | 0.701 ± 0.02 | 0.556 ± 0.27 |
| `v1_median` | 0.837 ± 0.07 | 0.550 ± 0.15 | 0.821 ± 0.12 | 0.562 ± 0.32 |
| `v1_nopyramid` | 0.810 ± 0.07 | 0.552 ± 0.16 | 0.820 ± 0.12 | 0.571 ± 0.29 |
| `v1_noidweight` | 0.819 ± 0.04 | 0.557 ± 0.17 | 0.827 ± 0.13 | 0.569 ± 0.30 |
| `v1_nophoto` | 0.646 ± 0.17 | 0.349 ± 0.21 | 0.807 ± 0.14 | 0.553 ± 0.29 |
| `fused_v0` | 0.633 ± 0.19 | 0.296 ± 0.25 | 0.796 ± 0.14 | 0.522 ± 0.26 |
| `bicubic_128` | 0.838 ± 0.03 | 0.526 ± 0.15 | 0.823 ± 0.13 | 0.549 ± 0.27 |
| `denoised_anchor` | 0.846 ± 0.02 | 0.555 ± 0.11 | 0.789 ± 0.12 | 0.543 ± 0.27 |

Observations (post hoc, not claims):

- `v1_candidate` (no fallback) is above `fused_v1` in clip1/medium, clip1/severe and clip2/severe, and below `bicubic_128` only on clip2/medium. It has no run worse than the anchor by more than 0.05 (12 of 19 higher). The fallback as pre-registered is too eager, mostly through `large_offset`. It was not changed after seeing this.
- `v1_nophoto` is far worse on clip1: photometric matching is the change that matters most.
- `fused_v1_raw` (no bicubic resampling) loses 0.12 on clip2/medium against the candidate.
- Median, no-pyramid and no-identity-weight variants differ from the candidate by 0.02 or less: this data does not separate them.

## Fallbacks and runs worse than the anchor

```
fallback rate per cell (k=16)
  clip1/medium: 4 of 5 (no reference, excluded: 0)
  clip1/severe: 4 of 4 (no reference, excluded: 0)
  clip2/medium: 4 of 5 (no reference, excluded: 0)
  clip2/severe: 3 of 5 (no reference, excluded: 0)
runs where fused_v1 is below the anchor (bicubic_128), glintr100
fallback reasons
  clip1_medium_seed42: large_offset template_disagrees
  clip1_medium_seed43: large_offset
  clip1_medium_seed44: large_offset template_disagrees
  clip1_medium_seed46: large_offset template_disagrees
  clip1_severe_seed42: large_gain large_offset template_disagrees
  clip1_severe_seed43: low_support large_offset
  clip1_severe_seed45: too_few_frames low_support
  clip1_severe_seed46: large_gain large_offset template_disagrees
  clip2_medium_seed42: low_support
  clip2_medium_seed44: low_support template_disagrees
  clip2_medium_seed45: low_support template_disagrees
  clip2_medium_seed46: low_support large_gain large_offset
  clip2_severe_seed43: low_support template_disagrees
  clip2_severe_seed44: low_support
  clip2_severe_seed45: low_support
```

No run has `fused_v1` below the anchor.

## Synthetic test development (no footage)

A test assertion of my own was replaced: with gains and offsets scattered around the anchor, switching photometric matching off scored 0.15 dB higher, because the errors average out. The test now checks matching on a one-sided brightness bias, where it must gain more than 3 dB.

## Limitations

- Crack masks are the frozen black-hat detector, which finds dark lines only. White cracks are not masked; temporal rejection removed them in the two fused severe runs inspected by eye, and they stay wherever v1 fell back.
- Two clips of one person, seeds reuse the same footage, n = 4 or 5 per cell. No significance is claimed.
- The inside-frame mask treats any exactly-black area touching the crop border as outside, including a lost block there.
- Outputs (images, maps, grids, k-sweep plot) are in `outputs/step4b/`, which git ignores.
