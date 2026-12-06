# PROGRESS (unattended run)

Resume: "read PROGRESS.md and continue". Work in `C:/forensiface` only, with
`C:/forensiface/venv/Scripts/python`. Never push. Frozen check (must print nothing):
`git diff selector-v1 -- src/forensiface/select src/forensiface/detect src/forensiface/damage`.

## Done
- Earlier: fusion-v1, confidence-v0, final-test tooling, `prereg-final` (annotated tag, `77ba0e5`).
- `scripts/score_final.py` + `tests/test_score_final.py`, tag `scoring-v1` (commit `cfbe9b2`).
  Dry run on `outputs/final_test_dry` executes; its numbers mean nothing.
- Phase 1 code: `src/forensiface/app/` (custody log with hash chain, evidence intake, watermark,
  analysis, enhance, report), `app/streamlit_app.py`, `.streamlit/config.toml`. Tests pass.
  End-to-end run on `data/raw/me_walk_half.mp4` (case DEMO-1, 99 s): custody log verified.

- Phase 1 committed `da468e8`, tag `dashboard-v0`.
- Phase 2: `src/forensiface/recover/` (corrupt.py, recover.py), `tests/test_recover.py` (16 tests),
  `scripts/eval_recovery.py`, `docs/recovery_eval.md` + `.png` (dev clip, 67 runs), Recover tab.
  Full suite 216 passed. End-to-end: corrupted .h264 -> recovery -> Analysis, log verifies.
  Uses the ffmpeg binary on PATH only to ENCODE test/eval streams (not needed at run time); decoding
  is OpenCV's bundled FFmpeg. No new Python package.

## In progress
- Phase 2: commit, tag `recover-v0`.

## Next
- Phase 3: README (install, dashboard, frozen, limitations, licences), check licence notes in
  `docs/DATA_AND_ETHICS.md`, `REPORT2.md` (max 1 page), final PROGRESS.md.

## Problems / assumptions
- The held-out clips (`clip3_original.mp4`, `person*_original.mp4`) do not exist; never opened.
- GateGuard hook refuses the first write of each new file; each is retried once with the facts.
- Installed `streamlit==1.68.0` (+ pandas, pyarrow, altair, ...); pinned in requirements.txt. No other
  new package. PDF export is not built (no PDF library); HTML only.
- Phase 1 screenshots to docs/screenshots/ skipped: no browser-capture dependency installed, and the
  exports show the user's face (DATA_AND_ETHICS.md: do not commit faces).
- Real evidence has no clean video, so the dashboard runs fusion-v1 directly on the damaged crops
  (`enhance.py`) instead of `run_fusion*.py`, which score against clean frames. Same functions.
- The confidence map needs GFPGAN and CodeFormer outputs (restorer disagreement), so they run
  internally; their images are shown/exported only if the user enables them.
- Generative restorers: OFF by default. The demo tab's comparison grid always contains them, so it
  is always stamped with the AI warning.
- C1 in score_final.py averages per-run AUROCs (pixel errors are not saved).
- Scratch: `outputs/final_test_dry`, `outputs/cases/DEMO-1`, `evidence/DEMO-1` (git-ignored).
