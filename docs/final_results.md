# Final test: results

Pre-registration: `docs/final_test_prereg.md` (tag `prereg-final`). Scorer: `scripts/score_final.py`
(tag `scoring-v1`). Official output: `docs/final_test_results.md`. Every number below is copied from
that file or from `outputs/final/manifest.json`. No number here was computed separately.

**Headline.** The main claim fails. Fusion-v1 does not beat the bicubic anchor by the
pre-registered margin. **F1 FAILS**: the gain is +0.004, the criterion needs >= +0.03, and the 95% CI
is [-0.002, +0.014]. F2 (no harm), F3 (versus the denoised anchor), R1 (generative restorers lower
identity) and C1 (confidence map AUROC) pass. R2 has no pass threshold and is reported only.

## Data

| Subject | Label | File | Resolution | fps | Duration (s) | SHA-256 |
|---|---|---|---|---|---|---|
| S1 | clip3 | data/raw/clip3_original.mp4 | 848x478 | 28.92 | 12.205922 | d6a24bf2c945bc96b307a51234b6d6de3a278c8551149659e93aa7c5977a863a |
| S2 | person2 | data/raw/person2_original.mp4 | 720x1280 | 30.012 | 6.039583 | 2ee3f6784647992d64ace34289989b00d18e32d5b86fbd6eb943f1d54265afaf |
| S3 | person3 | data/raw/person3_original.mp4 | 478x850 | 29.926 | 4.735917 | 92e1db84a468ff8c36efbe106b1b2e0496dfca374444704016a007ac427cffc0 |

All three are H.264 (manifest). None needed the 720p conversion. S1 is the same person as the
development clips. S2 and S3 are other people. Their consent is recorded in
`docs/DATA_AND_ETHICS.md`. Presets medium and severe, seeds 42-46, K=16. Runs scored: 30.
Abstained: 0. Not scored (no clean reference): 0.

## Criteria (primary metric glintr100)

| Criterion | Pre-registered rule (short) | Verdict | Result |
|---|---|---|---|
| F1 | fusion-v1 beats bicubic anchor by >= +0.03 mean identity, bootstrap 95% CI excludes 0 | **FAIL** | gain +0.004, 95% CI [-0.002, +0.014], n=30 runs, 3 subjects |
| F2 | at most 15% of runs worse than the anchor by > 0.05 | PASS | 0.0% of runs |
| F3 | fusion-v1 mean identity >= denoised anchor, pooled | PASS | fused_v1 0.675 vs denoised anchor 0.661 |
| R1 | GFPGAN and every CodeFormer weight lower than the bicubic anchor, pooled | PASS | anchor 0.671; gfpgan_v1.4 0.544, codeformer_w0.0 0.375, codeformer_w0.5 0.478, codeformer_w1.0 0.550 |
| R2 | false-match rate at a clean-crop threshold (FMR 0.1%); report only | REPORT | threshold 0.292; table below |
| C1 | restorer-disagreement AUROC >= 0.65 for both presets | PASS | medium 0.704 (n=15), severe 0.678 (n=15) |

Secondary metric (w600k, not part of the verdict): F1 FAIL (gain +0.006, 95% CI [-0.000, +0.017]).
F2 PASS (0.0%). F3 PASS (0.668 vs 0.659). R1 PASS (anchor 0.662; gfpgan_v1.4 0.541,
codeformer_w0.0 0.343, codeformer_w0.5 0.452, codeformer_w1.0 0.543).

## Per subject and preset (glintr100 identity, mean +- std over 5 seeds)

| Subject | Preset | bicubic_128 | denoised_anchor | fused_v1 | gfpgan_v1.4 | codeformer_w0.0 | codeformer_w0.5 | codeformer_w1.0 |
|---|---|---|---|---|---|---|---|---|
| clip3 | medium | 0.853 +- 0.018 | 0.841 +- 0.032 | 0.851 +- 0.021 | 0.722 +- 0.054 | 0.436 +- 0.012 | 0.593 +- 0.028 | 0.692 +- 0.038 |
| clip3 | severe | 0.609 +- 0.092 | 0.612 +- 0.090 | 0.632 +- 0.103 | 0.464 +- 0.170 | 0.266 +- 0.095 | 0.364 +- 0.142 | 0.474 +- 0.127 |
| person2 | medium | 0.921 +- 0.007 | 0.899 +- 0.013 | 0.917 +- 0.010 | 0.860 +- 0.027 | 0.686 +- 0.024 | 0.825 +- 0.025 | 0.882 +- 0.016 |
| person2 | severe | 0.527 +- 0.164 | 0.514 +- 0.184 | 0.527 +- 0.164 | 0.360 +- 0.186 | 0.284 +- 0.120 | 0.356 +- 0.165 | 0.423 +- 0.176 |
| person3 | medium | 0.860 +- 0.011 | 0.870 +- 0.011 | 0.865 +- 0.017 | 0.652 +- 0.019 | 0.473 +- 0.020 | 0.569 +- 0.023 | 0.641 +- 0.037 |
| person3 | severe | 0.256 +- 0.305 | 0.231 +- 0.312 | 0.256 +- 0.305 | 0.203 +- 0.218 | 0.107 +- 0.163 | 0.163 +- 0.196 | 0.187 +- 0.231 |

fused_v1 gain per subject, both presets (10 runs each):

| Subject | vs bicubic anchor (F1) | vs denoised anchor (F3) |
|---|---|---|
| clip3 | +0.011 | +0.015 |
| person2 | -0.002 | +0.015 |
| person3 | +0.002 | +0.010 |

No subject reaches the +0.03 F1 margin. For person2 the gain over the anchor is negative.

## Per preset: confidence map (C1)

| Preset | restorer_disagreement (C1) | combined (reported only, pre-registered) |
|---|---|---|
| medium | 0.704 (n=15) | 0.483 (n=15) |
| severe | 0.678 (n=15) | 0.613 (n=15) |

AUROC for detecting the 20% highest-error pixels, mean of per-run AUROCs. The pixel errors are not
saved, so pixels are not pooled. The combined map is below 0.65 for both presets. It was reported
only and was never a criterion.

## R2: false matches

Threshold 0.292 from 300 clean impostor pairs between 3 subjects (FMR 0.1%). With under 1000 pairs,
this threshold is about the largest impostor similarity. The pairs share crops of the same people, so
they are not independent.

| Method | False match (any other subject) | Matches own subject | Outputs with a face |
|---|---|---|---|
| fused_v1 | 6.7% | 90.0% | 28 of 30 |
| denoised_anchor | 6.7% | 86.7% | 28 of 30 |
| bicubic_128 | 6.7% | 90.0% | 28 of 30 |
| gfpgan_v1.4 | 3.3% | 73.3% | 30 of 30 |
| codeformer_w0.0 | 0.0% | 63.3% | 29 of 30 |
| codeformer_w0.5 | 3.3% | 73.3% | 28 of 30 |
| codeformer_w1.0 | 3.3% | 80.0% | 28 of 30 |

## Limitations

- Only 3 subjects. The F1 bootstrap resamples subjects, so its interval rests on 3 independent
  units. Neighbouring frames and seeds of one subject are not independent, so the subject's 10 runs
  are worth far fewer.
- S1 (clip3) is the same person as the development clips, and thresholds were tuned on that person.
  S1 is therefore not fully held out at the person level.
- The damage is synthetic (medium and severe presets). Real degradations may behave differently.
- person3 severe is close to the floor and highly variable (bicubic 0.256 +- 0.305). Outputs with no
  face count as identity 0 (pre-registered). 28 of 30 bicubic, denoised and fused outputs had a face.
- In person2 severe and person3 severe, fused_v1 equals bicubic_128 to three decimals. fusion-v1
  falls back to a single frame in most development runs (README). This report does not check
  whether that happened here.
- The R2 threshold comes from 300 non-independent pairs. A false-match rate of 6.7% or 3.3% is a
  handful of outputs out of 30.
- C1 averages per-run AUROCs; pixel errors were not saved, so no pooled-pixel AUROC exists.
- Not sufficient for identification without expert review.

## Deviations

- **Memory interruption (environment).** The first run started 2026-12-06T12:18:38+05:30 at commit
  4c24bc4. The harness killed it at 12:48:13 because system memory was critically low. clip3 was
  complete; person2 had its selection sweep only. After memory was freed, the SAME command was
  rerun unchanged from 16:29:59 and finished at 17:00:51 with exit code 0. `final_test.py` skips
  finished steps and overwrites nothing. Before the resume, the input SHA-256 values were re-checked
  against the manifest (match) and the frozen diffs were re-checked (clean). Commits between 4c24bc4
  and the resume touched documentation only. Details: `docs/final_deviations.md`,
  `outputs/final/run_log.txt`.
- No parameter, threshold, weight, subject or criterion was changed. The optional fourth subject
  (person4) was not used. The exploratory fusion-v1b variant was not run.

## EXPLORATORY (not pre-registered, not part of any verdict)

Copied from the EXPLORATORY section of `docs/final_test_results.md`: AUROC of other uncertainty
signals for the same 20% highest-error pixels.

| Preset | support_count AUROC | fusion_std AUROC |
|---|---|---|
| medium | 0.356 | 0.429 |
| severe | 0.513 | 0.505 |

No threshold was set for these signals, so they get no verdict.
