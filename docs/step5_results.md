# Step 5: evidence / confidence map results

Rules and map definitions: `docs/step5_prereg.md`, committed before any map was scored; nothing was changed afterwards. Inputs: `fusion-v1` iteration 1 (which passed Step 4b mostly by falling back to the anchor). 19 runs, 15 of them fallback runs. Development set.

**H5 FAIL** (AUROC >= 0.65 in 1 of 4 cells, needs 3). **H6 PASS** (4 of 4 cells).

| criterion | clip1/medium | clip1/severe | clip2/medium | clip2/severe | overall |
|---|---|---|---|---|---|
| H5 | FAIL (AUROC 0.645) | FAIL (AUROC 0.639) | FAIL (AUROC 0.632) | PASS (AUROC 0.667) | **FAIL** |
| H6 | PASS (top-50% error 8.18 vs all 10.61) | PASS (top-50% error 22.63 vs all 25.89) | PASS (top-50% error 11.79 vs all 13.44) | PASS (top-50% error 20.93 vs all 25.94) | **PASS** |

## All maps, per cell

| cell | map | runs (fallback) | AUROC | Spearman | error, 50% most confident | error, all |
|---|---|---|---|---|---|---|
| clip1/medium | `support_count` | 5 (4) | 0.518 | -0.084 | 10.10 | 10.61 |
| clip1/medium | `fusion_std` | 5 (4) | 0.552 | -0.102 | 9.16 | 10.61 |
| clip1/medium | `restorer_disagreement` | 5 (4) | 0.716 | -0.228 | 7.59 | 10.61 |
| clip1/medium | `combined` | 5 (4) | 0.645 | -0.209 | 8.18 | 10.61 |
| clip1/severe | `support_count` | 4 (4) | 0.562 | -0.072 | 24.68 | 25.89 |
| clip1/severe | `fusion_std` | 4 (4) | 0.538 | -0.060 | 24.76 | 25.89 |
| clip1/severe | `restorer_disagreement` | 4 (4) | 0.685 | -0.295 | 20.01 | 25.89 |
| clip1/severe | `combined` | 4 (4) | 0.639 | -0.202 | 22.63 | 25.89 |
| clip2/medium | `support_count` | 5 (4) | 0.522 | +0.007 | 13.02 | 13.44 |
| clip2/medium | `fusion_std` | 5 (4) | 0.517 | +0.012 | 13.16 | 13.44 |
| clip2/medium | `restorer_disagreement` | 5 (4) | 0.727 | -0.293 | 8.75 | 13.44 |
| clip2/medium | `combined` | 5 (4) | 0.632 | -0.139 | 11.79 | 13.44 |
| clip2/severe | `support_count` | 5 (3) | 0.601 | -0.153 | 22.80 | 25.94 |
| clip2/severe | `fusion_std` | 5 (3) | 0.573 | -0.108 | 23.31 | 25.94 |
| clip2/severe | `restorer_disagreement` | 5 (3) | 0.668 | -0.243 | 21.11 | 25.94 |
| clip2/severe | `combined` | 5 (3) | 0.667 | -0.240 | 20.93 | 25.94 |

## What it means

- The combined map ranks error better than chance but not well enough: it misses the 0.65 bar in three cells, two of them by under 0.02.
- `restorer_disagreement` alone scores higher than `combined` in every cell on AUROC (0.668 to 0.727). That is a post-hoc observation: it was not the pre-registered map, and it needs testing on unseen footage before any claim.
- `support_count` and `fusion_std` are close to chance (AUROC 0.52 to 0.60). One likely reason, not tested: in 15 of 19 runs they describe a fusion that was thrown away, not the anchor that was output.
- Spearman correlations are weak (at most 0.30 in size).
- The overlay must not be read as proof that "observed" pixels are right.

## Limitations

- Error is a raw pixel difference to the clean crop, so it includes brightness and alignment differences, not only wrong content.
- Same two clips and one person as Step 4b. n = 4 or 5 per cell.
- In the overlay legend the "observed" swatch is a flat colour; observed pixels keep their own colour.

## Outputs

Per run in `outputs/step5/runs/<run>/` (git-ignored): four maps (`.npy`, `.png`), `overlay.png`, `scores.json`. Table, verdicts and sparsification plot in `outputs/step5/summary/`.
