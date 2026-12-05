# Report: Step 4b, Step 5, tooling

Development set only (clips 1 and 2, one person). No new footage was opened. Nothing was pushed.

## Phase 1, fusion-v1 (`docs/step4b_variants.md`): criteria pass, evidence is thin

| glintr100, k=16 | c1 medium | c1 severe | c2 medium | c2 severe |
|---|---|---|---|---|
| anchor (`bicubic_128`) | 0.842 | 0.492 | 0.833 | 0.526 |
| denoised anchor | 0.832 | 0.532 | 0.790 | 0.515 |
| fusion-v0 | 0.644 | 0.257 | 0.790 | 0.465 |
| fusion-v1 | 0.853 | 0.492 | 0.839 | 0.557 |
| H1' | PASS | FAIL | PASS | PASS |

H1' **PASS** (3 of 4), H2' **PASS**, H3 as expected, H4 **PASS** (0 of 19 harmed). One iteration.

- 15 of 19 runs fell back, so v1 *is* the anchor there. All gain comes from 4 runs. Cell margins
  0.006 to 0.031. This does not show that fusion works in general.
- The `large_offset` check is probably badly defined (my design flaw): the offset is measured at
  intensity 0, so a gain change alone inflates it. Not changed after seeing results. Without any
  fallback (`v1_candidate`, post hoc) identity is higher in 3 of 4 cells.
- Denoised anchor beats v1 on c1 severe, and on PSNR and LPIPS everywhere.
- White cracks are invisible to the crack mask.

## Phase 2, confidence map (`docs/step5_results.md`): H5 FAIL, H6 PASS

| combined map | c1 medium | c1 severe | c2 medium | c2 severe |
|---|---|---|---|---|
| AUROC (H5 needs 0.65) | 0.645 FAIL | 0.639 FAIL | 0.632 FAIL | 0.667 PASS |
| H6 | PASS | PASS | PASS | PASS |

Restorer disagreement alone scores 0.67 to 0.73 (post hoc, needs unseen data). Support count and
spread are near chance. On the synthetic smoke clip support count pointed the wrong way (n=1).

## Phase 3

`scripts/final_test.py` (smoke-tested on a jittered `skimage` astronaut image only),
`scripts/make_paper_tables.py`, `docs/DATA_AND_ETHICS.md` (licence notes **not verified** against
the licence texts).

## Assumptions and deviations

- The session started in the stale clone `C:\projectt\forensiface`; all work was in `C:/forensiface`.
- `fused_v1` is bicubic-resampled (pre-registered). "Anchor" = `bicubic_128` of the anchor frame.
- Template numbers come from the stored v0 runs; restorer and v0 images were re-scored.
- One synthetic test assertion of mine was replaced (logged in the variant log).
- Docs-only commits relied on the previous full test pass. `confidence-v0` was moved once to
  include a wording fix. No separate model review of the diff was done.

## Tags

`selector-v1`, `fusion-v0` (both unchanged), `fusion-v1`, `confidence-v0`.

## Commands (PowerShell, in `C:\forensiface`, venv active)

```powershell
pytest -q
# resume: tell Claude "read PROGRESS.md and continue"
# final test, only after a new pre-registration is committed:
python scripts/final_test.py --videos data/raw/clip3_original.mp4 data/raw/person2_original.mp4 `
    --labels clip3 person2 --out outputs/final_test
python scripts/make_paper_tables.py --out outputs/paper_tables2
git remote -v   # check before you push
```
