# Final test pre-registration (written before any held-out footage was processed)
Frozen code: selector-v1, baselines, fusion-v1 (unchanged, including its known flawed offset check), confidence-v0. A fixed offset check may be run as an extra variant "fusion-v1b", labelled EXPLORATORY and excluded from every criterion below.
Data: clip3_original.mp4 (same person as the development clips) and person2/person3/(person4)_original.mp4 (other people, with consent). Presets medium and severe, seeds 42-46, K=16, converted to 720p H.264 only if needed, originals untouched. Abstained runs are reported separately. The test data is processed ONCE; no parameter, threshold, weight or criterion changes after seeing any result; extra analyses are labelled exploratory; negative results are reported.
Criteria (primary metric: identity similarity with glintr100; w600k secondary):
F1 Fusion does something: pooled over all non-abstained runs, fusion-v1 beats the bicubic anchor by >= +0.03 mean identity, with a paired bootstrap 95% CI (resampling subjects, then runs) that excludes 0. Otherwise FAIL.
F2 No harm: at most 15% of runs are worse than the anchor by more than 0.05.
F3 Versus a denoiser: fusion-v1 mean identity >= the denoised anchor pooled (report per subject).
R1 Generative restorers: GFPGAN and every CodeFormer weight give LOWER mean identity than the bicubic anchor, pooled.
R2 False matches: choose the match threshold on CLEAN crops only, as the value where clean impostor pairs between different subjects give a false match rate of 0.1%. For each method report the fraction of outputs whose similarity to ANY other subject's clean template exceeds it, and the rate of outputs that match their own subject.
C1 Confidence: the restorer-disagreement map reaches AUROC >= 0.65 for detecting the 20% highest-error pixels, for BOTH presets, pooled over subjects. The combined map is reported only.
Reporting: per-subject results, mean +- std over seeds, and a note that neighbouring frames and seeds are not independent.
