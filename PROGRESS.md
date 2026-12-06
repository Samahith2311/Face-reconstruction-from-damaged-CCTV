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

## Final test (done 2026-12-06)
- Run once on clip3, person2, person3 (30 runs, 0 abstained); interrupted by low memory at 12:48,
  resumed unchanged 16:29-17:00, exit 0. Log: `outputs/final/run_log.txt` (git-ignored).
- Scored with `score_final.py` (scoring-v1): `docs/final_test_results.md` (4e705bc).
  F1 FAIL (gain +0.004, needs +0.03); F2, F3, R1, C1 PASS; R2 reported.
- Report `docs/final_results.md` (863d9e0), deviations updated (99963b7), README results (99e956b).
- Copies in `outputs/final/` (results, report, summary CSVs and plots; no face images).
- Tag `final-v1` (local, not pushed).

## Next (for the user)
- `make_paper_tables.py` was not run for the final test (no paper work wanted).

## Docs-only session after final-v1 (2026-12-06)
- REPORT2.md: "Remaining" replaced by the final-test section (criteria table, limitations, memory
  interruption and resume, conclusion, what the pre-registration covers and does not) (dad9213).
- `docs/DATA_AND_ETHICS.md` licence rows re-checked against files on disk (f78e602): LPIPS BSD
  2-clause (full text), FFmpeg binary GPL v3, OpenCV's bundled FFmpeg LGPL 2.1, Streamlit Apache 2.0
  from metadata only. Still UNVERIFIED: Streamlit full text, OpenCV FFmpeg build flags, torchvision
  backbone weights for LPIPS, and every downloaded weight file.
- Read-only selector check on `data/raw/me_walk_half.mp4` (`select_frames.py --k 16`, the dashboard's
  settings, output in the session scratchpad): same 16 frames and scores as case DEMO-1. MISMATCH:
  the selector's top-ranked frame is #219 (score 0.720); the dashboard verdict says "best frame #0
  (score 0.682)". `app/streamlit_app.py:180` takes `selection.json["selected"][0]`, and that list is
  in frame order, not score order. Frame #0 is the earliest selected frame and ranks 16th (last) of
  16 by score. Fusion is not affected: `enhance.py` uses `ranked_frames` (score order), so its
  anchor is #219. Numbering is 0-based in both (`index` from `enumerate`, csv starts at 0, crop
  names `frame_000000_*`); the verdict prints that index unchanged. Not fixed.
- Frozen code, prereg and scoring files unchanged (diffs against selector-v1, prereg-final,
  scoring-v1 are empty). pytest: 237 passed before each commit.
- Click through the dashboard in a browser (only a headless smoke test exists).
- `origin/main` was updated by a push I did not make (reflog); check `git remote -v` and the tags.

## Problems / assumptions
- The held-out clips now exist (clip3, person2, person3) and were processed once by the final test.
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

## Final test: memory freed before resume (2026-12-06, user-authorised)
Free RAM 5.67 GB before, 7.09 GB 20 s after. MB = working set at stop time (shared pages are
counted more than once, so the sum overstates the real gain). Kept: this session's tree (claude.exe
3860, its MCP node servers 15808/18840/27272/1572, shells), VS Code main 8852 and pty host 12516
(this terminal's ancestors), the VS Code window, system processes, Defender, explorer.
No Edge/Chrome browser, WhatsApp, Wispr Flow or streamlit/python process was running.

| Name | PID | MB | Note |
|---|---|---|---|
| agy.exe (Antigravity) | 4204 | 169 | stopped |
| node.exe (Antigravity sidecars/MCP) | 29660, 29608, 18236, 7760, 28872 | 36, 41, 85, 87, 128 | stopped |
| node.exe | 21016 | 72 | ended with its parent 18236 |
| cmd.exe / conhost.exe wrappers | 29684, 29456, 29504, 28132, 28080 | 8 each (conhost 7) | stopped or ended with parent |
| Code.exe extension host | 6064 | 319 | stopped (VS Code restarted it as 19100) |
| Code.exe Pylance / language server | 29252, 28020 | 358, 106 | stopped |
| pet.exe, conhost.exe (ext-host children) | 28600, 28620 | 9, 7 | stopped |
| Claude.exe desktop app (main + 6 children) | 22588, 22840, 22932, 22940, 23408, 23728, 28256 | 229, 36, 192, 75, 532, 119, 118 | stopped |

Respawned on their own after the stop: VS Code extension host (19100, 1816) and agy (11360).
Not stopped again: free RAM was above 6 GB.

## UI v2
- DESIGN.md (7758eb7), redesign, tests/test_ui_v2.py, docs/UI_REVIEW.md. Skills ui-ux-pro-max:design and :brand loaded; their scripts (logo/Gemini, node token sync into assets/) not used: out of scope.
- test_app_ui.py: tab count 8 -> 4 (only change to an existing test).
- DEMO-1 got real actions through the app: confidence maps computed, output rebuilt (fallback recorded).
- Left: header button baseline, see docs/UI_REVIEW.md round 3.

## ui-v2.1: best-frame fix (2026-12-06)
- `ui.ranked_selection` / `ui.best_frame` / `ui.best_text` (score high to low, ties by lower frame
  index). Used by the verdict line, the default viewer frame, the A/B anchor caption ("frame #219
  (rank 1)"), the selected-frame picker and inspector table (by rank) and the HTML report
  ("Selector ranking: best frame #..."). Timeline markers and its jump list stay in frame order.
- Tests: `tests/test_best_frame.py` (unsorted, ties, single, empty, DEMO-1 verdict #219 0.720);
  fixture `tests/data/demo1_selection.json` (DEMO-1 `selected` list only: indices and scores).
- Headless AppTest on DEMO-1: verdict "best frame #219 (score 0.720)", default frame 219, picker
  rank 1 #219, anchor caption #219, new report says #219. The report click wrote
  `report_20261206T134851199842Z.html` into DEMO-1 (scratch case, git-ignored) and logged it.
- Anchor image itself was already #219: `enhance.selected_crops` uses fusion's `ranked_frames`.
  It differs from `best_frame` only if every selected frame is gated (score 0): fusion then ranks
  by weighted_sum, `best_frame` by lower index. Not changed (fusion code is frozen).
- Frozen code untouched. Tag `ui-v2.1` (local).


## S5 consent record (2026-12-06, docs only)
- docs/DATA_AND_ETHICS.md: one line for S5 (extra_01.mp4), subject ID only. Consent yes, verbal
  in person, 2026-12-06, direct file, dashboard demo only; file stays on the developer's laptop.
- S5 is not part of final-v1 and is in no result in docs/final_results.md. No code, frozen file
  or video touched.

## ui-v2.2: round-3 dashboard defects (2026-12-06)
- Header: Streamlit's markdown container has margin-bottom -14px; header text sat ~9 px below the
  button text. Set to 0 in the header CSS. Measured midlines within 0.6 px (1440x900, 1280x720).
- Chain rail: state word moved from the label ("[done]") to the radio caption, same row,
  right-aligned, coloured per state by `ui.rail_state_css` (word kept: never colour alone).
- Short screens: Case shows chain states, exports, last 6 custody entries; Demo shows what runs
  and earlier run folders (names only, no images: no faces on these screens).
- Timeline: current frame 3 px wide + triangle head, clamped inside the image (visible at frame 0).
- Decision: the docs/screenshots/ PNGs were not retaken. Checks: headless Chrome via DevTools on
  DEMO-1 (page loads logged verify_integrity entries in DEMO-1's log, as before). AppTest suite
  and new tests in tests/test_ui_v2.py. Safety behaviour (watermarks, generative off by default,
  offline, custody logging, report disclaimer) untouched. Frozen diff vs selector-v1 empty.

## CI workflow (2026-12-06)
- .github/workflows/tests.yml: ubuntu-latest, Python 3.11, CPU torch/torchvision and CPU
  onnxruntime instead of the cu130 / -gpu pins (filtered out of requirements.txt, same versions),
  apt libgl1, libglib2.0-0 and ffmpeg, `pytest -q -rs`, no secrets, read-only token.
- Decision: no new markers. The existing skipif markers already cover weights, third_party/ and
  local clips. Simulated locally: fresh clone (tracked files only), CUDA_VISIBLE_DEVICES="",
  PYTHONPATH=clone/src: 238 passed, 7 skipped in 83 s.
- Not verified on GitHub: nothing was pushed. Linux install of insightface 2.1 (builds from sdist)
  and the pinned CPU wheels are unverified until the first run.

## Synthetic sample + Quick start (2026-12-06)
- scripts/make_sample_clip.py -> data/sample/sample_no_face.mp4 (781,098 bytes, sha256
  440b646f09132638242077a7b325c229c31731352931d8ce4fe37a70ccbe942e; 180 frames, 15 fps, 640x360;
  drawn shapes + caption, nothing face-shaped). .gitignore negation commits only this one video.
- Verified through the real dashboard (headless Chrome): case SAMPLE-1, Detect/Track ->
  STOP insufficient evidence, 180/180 abstained, Fuse/Confidence locked; report written with the
  verdict and the disclaimer. SAMPLE-1 is left in evidence/ and outputs/cases/ (git-ignored); the
  developer may delete it. README uses QUICKSTART-1 so the walkthrough does not collide.
- Decision: README step 3 fetches buffalo_l explicitly (insightface downloads it on first use),
  so the dashboard run itself stays offline. run_dashboard.bat takes no clip argument; the sample
  is added through the Case tab upload.

## Report format + REPORT2 (2026-12-06)
- Decision: HTML only. Checked the venv: no reportlab, fpdf2, WeasyPrint, xhtml2pdf, pdfkit,
  PyMuPDF, pypdf, matplotlib or borb; only Pillow (raster PDF only, would make hashes
  unselectable). Nothing installed. The dashboard's existing "print the HTML to PDF" caption stays.
- REPORT2.md: new section (ui-v2.2, CI, sample, HTML only) and limitations: simulated damage
  only, no real DVR formats tested, three held-out subjects.
- Frozen code untouched in this whole session; `git diff selector-v1` on select/detect/damage empty.
  Nothing pushed.

## README brought up to date (2026-12-06, docs only)
- Intro: replaced "Confidence maps and a dashboard are not built yet" with the current state
  (steps 1-5, final-v1 F1 FAIL, recovery, dashboard ui-v2.2, simulated damage only).
- Tests: `venv\Scripts\python -m pytest -q`, the 7 self-skipping tests, the CI workflow.
- selector-v1: K=16 used from Step 4 on; limitations no longer say "not tested: a second clip" /
  "nothing validated on a second clip" (Step 3A and the final test exist).
- Step 4b / Step 5 headings name their tags. Final test: "write a pre-registration before" ->
  done once (prereg-final, final-v1); new footage needs consent + a new pre-registration;
  make_paper_tables.py not run for the final test.
- Dashboard: old ui-v1 tab list (Analysis, Evidence output, ...) replaced by the ui-v2.2 layout
  (Workstation, Custody, Case, Demo); run_dashboard.bat; first-detection model download noted.
- Frozen list adds final-v1; UI tags marked presentation only. Limitations: simulated damage, no
  real DVR formats, one laptop. Licences: buffalo_l/glintr100, LPIPS, Streamlit, OpenCV/FFmpeg,
  weights not redistributed, sample clip shows no person.

## Screenshots retaken for ui-v2.2 (2026-12-06)
- docs/screenshots/ 1_case_first_run.png (1440x900), 2_demo_1280.png (1280x720),
  3_custody_integrity.png (1440x900, after Verify integrity: 21 files, 124 entries, chain intact).
  Headless Chrome via DevTools on DEMO-1, same file names. Face-free screens only (no viewer).
- Page loads and the Verify click added verify_integrity entries to DEMO-1's log (git-ignored).

## Showcase website, Phase 1: plan (2026-12-06)
- docs/WEBSITE_PLAN.md written before any site code. Concept: the page is its own custody log
  (each section stamped with the SHA-256 of its text and the previous link; a verifier re-hashes
  in the browser). Rejected: light-table hero, dark one-accent page, cream broadsheet.
- Decision: fonts Archivo (display, variable width), Public Sans (text), IBM Plex Mono (mono), all
  SIL OFL 1.1, latin WOFF2 taken from the Fontsource npm packages (npm pack, one-time fetch at
  build time; the site itself makes no request). No fontTools in the venv, so no own subsetting.
- Decision: the damage demo draws a synthetic test chart, not a face, and is labelled a toy model
  that knows the clean chart (the real selector does not).
- Pending dashboard-screenshot work from the previous session was checked face-free and committed
  first (4981f5f).

## Showcase website, Phases 2-4 (2026-12-06, tag site-v1)
- website/: index.html, css/site.css, js/{site,demo-core,sha256}.js, fonts/ (3 OFL families,
  licence files), img/ (3 face-free dashboard screenshots as WebP), tools/stamp.py. 414 KB
  without tools/
  Opened from disk; no request leaves the page (checked in Edge: none recorded).
- Decision: the page is hash-chained like the custody log. stamp.py writes the stamps; the
  browser re-hashes with a plain-JS SHA-256 (crypto.subtle is not on every file:// page).
  Verifier buttons and demo output are marked data-unhashed (UI chrome).
- Decision: the demo is a toy selector on a drawn test chart, labelled as knowing the clean
  frame. Tuned so light/medium pass, severe depends on the seed, destroyed abstains.
- Decision: Puloka described in one neutral sentence, marked as our summary, not legal advice.
- tests/test_website.py (22 tests): no external URLs/CDNs, local refs exist, OFL licences,
  only the 3 allowed images, no restricted footage names, no blue/purple gradients, glass,
  glow, bounce; reduced motion; every Results number in docs/final_results.md (recovery block in
  REPORT2.md and recovery_eval.md); chart geometry matches the numbers; stamps current; JS SHA-256
  equals hashlib (needs node, else skipped); toy demo behaviour (needs node).
- Review: 4 Edge rounds at 360/768/1280 (+1920 in round 4), docs/WEBSITE_REVIEW.md; 21 defects
  found, fixed except two judgement calls. Committed face-free site screenshots in
  docs/screenshots/site/. Scratch screenshot script not committed.
- Not verified: Firefox, Safari, real phones, screen readers, keyboard-only use, rendered contrast.
- Frozen code and docs untouched. Nothing pushed.
