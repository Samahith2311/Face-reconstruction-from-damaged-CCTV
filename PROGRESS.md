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

- Phase 2 committed `78c768d`, tag `recover-v0`.
- Phase 3: README section (install, run, tabs, recovery, frozen, limitations, licences),
  `docs/DATA_AND_ETHICS.md` licence table checked against the files (LPIPS, FFmpeg, Streamlit rows
  marked UNVERIFIED), `REPORT2.md`.

- Phase 3 committed `44aff1f`.
- UI task (presentation only): dark theme + CSS, `src/forensiface/app/ui.py` (banners, stepper,
  custody filters, reopen), rewritten `app/streamlit_app.py`, `run_dashboard.bat`,
  `tests/test_ui_helpers.py`, 3 screenshots in `docs/screenshots/`, REPORT2 "UI changes". 225 passed.
  Tag `ui-v1`.

## UI task: choices and assumptions
- ui-ux-pro-max skill used (design-system query). Its suggested Inter font (Google Fonts) was NOT
  used: offline rule; system fonts instead. Its marketing "pattern" (hero/testimonials) was ignored.
  `/ui-ux-pro-max:design` and `/web-artifacts-builder` were not run: the first overlaps the skill used,
  the second builds claude.ai React artifacts, not a Streamlit page.
- Kept `st.tabs` (existing UI test unchanged) and added `?step=` deep links via `st.tabs(default=)`.
- Integrity status is "last checked" (re-hashing on every rerun would be slow on large evidence);
  it is checked automatically when a case is opened or reopened, and each check is logged.
- Screenshots: no playwright; used the installed Edge via its DevTools protocol (scratch script, not
  committed). Analysis screenshot cropped so no face is committed (DATA_AND_ETHICS.md).
- Scratch case DEMO-1 holds several contact-sheet exports from smoke tests (git-ignored).

## In progress
- Nothing.

## Next (for the user)
- Put `clip3_original.mp4` and `person*_original.mp4` in `data/raw/`, then run the pre-registered final
  test once: `final_test.py`, `score_final.py`, `make_paper_tables.py` (commands in REPORT2.md).
- Click through the dashboard in a browser (only a headless smoke test exists).
- `origin/main` was updated by a push I did not make (reflog); check `git remote -v` and the tags.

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

## UI v2
- DESIGN.md (7758eb7), redesign, tests/test_ui_v2.py, docs/UI_REVIEW.md. Skills ui-ux-pro-max:design and :brand loaded; their scripts (logo/Gemini, node token sync into assets/) not used: out of scope.
- test_app_ui.py: tab count 8 -> 4 (only change to an existing test).
- DEMO-1 got real actions through the app: confidence maps computed, output rebuilt (fallback recorded).
- Left: header button baseline, see docs/UI_REVIEW.md round 3.
