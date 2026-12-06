# Final test results

Scored by `scripts/score_final.py` from `outputs\final_test` against `docs/final_test_prereg.md`. Primary metric glintr100. Subjects: clip3, person2, person3. Runs scored: 30. Abstained (excluded, reported separately): 0. Not scored (no clean reference): 0.

Neighbouring frames and seeds are not independent, so the runs of one subject are far fewer than they look.

## PASS / FAIL

| Criterion | Verdict | Detail |
|---|---|---|
| F1 | FAIL | gain +0.004 (needs >= +0.03), 95% CI [-0.002, +0.014], n=30 runs; only 3 subject(s): the interval is very wide and rests on few independent units |
| F2 | PASS | 0.0% of runs worse than the anchor by > 0.05 (allowed 15%) |
| F3 | PASS | fused_v1 0.675 vs denoised anchor 0.661 |
| R1 | PASS | anchor 0.671; gfpgan_v1.4 0.544, codeformer_w0.0 0.375, codeformer_w0.5 0.478, codeformer_w1.0 0.550 |
| C1 | PASS | medium 0.704 (n=15); severe 0.678 (n=15); needs >= 0.65 for both |
| R2 | REPORT | see the false-match table (no pass threshold pre-registered) |

## Per subject and preset: identity, mean +- std over seeds

| subject | preset | seeds | bicubic_128 | denoised_anchor | fused_v1 | gfpgan_v1.4 | codeformer_w0.0 | codeformer_w0.5 | codeformer_w1.0 |
|---|---|---|---|---|---|---|---|---|---|
| clip3 | medium | 5 | 0.853 +- 0.018 | 0.841 +- 0.032 | 0.851 +- 0.021 | 0.722 +- 0.054 | 0.436 +- 0.012 | 0.593 +- 0.028 | 0.692 +- 0.038 |
| clip3 | severe | 5 | 0.609 +- 0.092 | 0.612 +- 0.090 | 0.632 +- 0.103 | 0.464 +- 0.170 | 0.266 +- 0.095 | 0.364 +- 0.142 | 0.474 +- 0.127 |
| person2 | medium | 5 | 0.921 +- 0.007 | 0.899 +- 0.013 | 0.917 +- 0.010 | 0.860 +- 0.027 | 0.686 +- 0.024 | 0.825 +- 0.025 | 0.882 +- 0.016 |
| person2 | severe | 5 | 0.527 +- 0.164 | 0.514 +- 0.184 | 0.527 +- 0.164 | 0.360 +- 0.186 | 0.284 +- 0.120 | 0.356 +- 0.165 | 0.423 +- 0.176 |
| person3 | medium | 5 | 0.860 +- 0.011 | 0.870 +- 0.011 | 0.865 +- 0.017 | 0.652 +- 0.019 | 0.473 +- 0.020 | 0.569 +- 0.023 | 0.641 +- 0.037 |
| person3 | severe | 5 | 0.256 +- 0.305 | 0.231 +- 0.312 | 0.256 +- 0.305 | 0.203 +- 0.218 | 0.107 +- 0.163 | 0.163 +- 0.196 | 0.187 +- 0.231 |

## Per subject: fused_v1 gain, both presets

| subject | runs | vs bicubic anchor (F1) | vs denoised anchor (F3) |
|---|---|---|---|
| clip3 | 10 | +0.011 | +0.015 |
| person2 | 10 | -0.002 | +0.015 |
| person3 | 10 | +0.002 | +0.010 |

## C1 detail: AUROC for the 20% highest-error pixels (mean of per-run AUROCs)

| preset | restorer_disagreement (C1) | combined (reported only) |
|---|---|---|
| medium | 0.704 (n=15) | 0.483 (n=15) |
| severe | 0.678 (n=15) | 0.613 (n=15) |

## R2: false matches

Threshold 0.292 from 300 clean impostor pairs between 3 subjects (FMR 0.1%). Under 1000 pairs: the threshold is about the largest impostor similarity. Pairs share crops of the same people, so they are not independent.

| method | false match (any other subject) | matches own subject | outputs with a face |
|---|---|---|---|
| fused_v1 | 6.7% | 90.0% | 28 of 30 |
| denoised_anchor | 6.7% | 86.7% | 28 of 30 |
| bicubic_128 | 6.7% | 90.0% | 28 of 30 |
| gfpgan_v1.4 | 3.3% | 73.3% | 30 of 30 |
| codeformer_w0.0 | 0.0% | 63.3% | 29 of 30 |
| codeformer_w0.5 | 3.3% | 73.3% | 28 of 30 |
| codeformer_w1.0 | 3.3% | 80.0% | 28 of 30 |

## Secondary metric (w600k), same rules, not part of the verdict

| Criterion | Verdict | Detail |
|---|---|---|
| F1 | FAIL | gain +0.006 (needs >= +0.03), 95% CI [-0.000, +0.017], n=30 runs; only 3 subject(s): the interval is very wide and rests on few independent units |
| F2 | PASS | 0.0% of runs worse than the anchor by > 0.05 (allowed 15%) |
| F3 | PASS | fused_v1 0.668 vs denoised anchor 0.659 |
| R1 | PASS | anchor 0.662; gfpgan_v1.4 0.541, codeformer_w0.0 0.343, codeformer_w0.5 0.452, codeformer_w1.0 0.543 |

## EXPLORATORY (not in the pre-registration)

| preset | support_count AUROC | fusion_std AUROC |
|---|---|---|
| medium | 0.356 | 0.429 |
| severe | 0.513 | 0.505 |
