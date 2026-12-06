# REPORT2: dashboard, chain of custody, recovery

**Built.** (1) A local Streamlit dashboard (`app/streamlit_app.py`, logic in `src/forensiface/app/`):
evidence intake (read-only copy, SHA-256), analysis with selector-v1, evidence output (bicubic anchor,
denoised anchor, fusion-v1 and its fallback), confidence-v0 overlay with a slider, a demo on a clean
video, a hash-chained append-only custody log with an integrity check, and an HTML report. Generative
restorers are off by default and stamped when on; every export is stamped. (2) Corrupted-video recovery
(`src/forensiface/recover/`): a seeded corruption simulator and a GOP-by-GOP recoverer for H.264 Annex B
and MP4, with a Recover tab. Frozen code is unchanged (`git diff selector-v1 -- ...` is empty).
Tags: `scoring-v1`, `dashboard-v0`, `recover-v0`.

**Tests.** `pytest -q`: 216 passed (last full run, before the docs-only commits). New: custody append-only
and tamper detection (modified, missing file; edited log line), ingest (original untouched, copy
read-only, no overwrite), watermark on every export, report (hashes, warnings, required sentence, escaped
input), no network (import scan + blocked sockets), UI smoke (Streamlit AppTest), fusion on CPU with a fake
embedder, and 16 recovery tests (known GOPs, exact frame counts for each corruption type, honest empty
result, original never modified, hashes logged). Real run on the development clip: dashboard modules
end to end in 99 s; recover then analyse on a damaged stream in 25 s, custody log verified.

**Recovery on the development clip** (402 frames, GOP 30; `docs/recovery_eval.md` has all 31 rows):

| damage | recovered | bit-identical | frames with a face (vs clean) |
|---|---|---|---|
| tail cut, 50% kept | 52% | 52% | 54% |
| header 16 KB zeroed | 93% | 93% | 92% |
| MP4 index destroyed | 100% | 100% | 100% |
| 100 bytes flipped | 100% | 13% | 69% |
| 1000 bytes flipped | 98% | 0% | 1% |
| 20 x 4 KB zeroed | 93% | 50% | 81% |
| 80 x 4 KB deleted (MP4) | 64% | 10% | 33% |

Frames that "decode" are often damaged: with heavy byte flips almost every frame decodes and almost none
is right. Bit-identical and face-bearing shares are the honest numbers.

**Untested / not done.** The UI was only smoke-tested headless and its modules run by script; no real
browser session, no upload through the browser, the generative toggle and the Demo tab were not clicked
through. No screenshots (no capture dependency; exports show a face). No PDF (no library). Recovery: one
clip, one x264 setting, Windows only; B-frames, open GOPs, multi-slice pictures, other encoders and MP4s
without in-band SPS/PPS (only shown to fail) are untested. Licence rows were re-checked on
2026-12-06; what is still unverified is marked in `docs/DATA_AND_ETHICS.md`. The docs-only commits after the last full run did not re-run the suite.

**Commands.** `venv\Scripts\streamlit run app\streamlit_app.py` |
`venv\Scripts\python scripts\eval_recovery.py --video data/raw/me_walk_half.mp4 --work outputs/recover_eval --report docs/recovery_eval.md` |
`venv\Scripts\python scripts\score_final.py --test outputs/final_test --out docs/final_test_results.md`.

**Final test (done, tag `final-v1`).** The pre-registered final test (`docs/final_test_prereg.md`,
tag `prereg-final`) ran once on clip3 (S1), person2 (S2) and person3 (S3): medium and severe, seeds
42-46, K=16, 30 runs, 0 abstained. It was scored with `score_final.py` (tag `scoring-v1`). Numbers
below are copied from `docs/final_test_results.md`; the full report is `docs/final_results.md`.
`make_paper_tables.py` was not run.

| Criterion | Verdict | Result (glintr100) |
|---|---|---|
| F1 fusion-v1 beats bicubic anchor by >= +0.03, CI excludes 0 | **FAIL** | gain +0.004, 95% CI [-0.002, +0.014] |
| F2 at most 15% of runs worse than anchor by > 0.05 | PASS | 0.0% of runs |
| F3 fusion-v1 >= denoised anchor | PASS | 0.675 vs 0.661 |
| R1 GFPGAN and every CodeFormer weight below anchor | PASS | anchor 0.671; GFPGAN 0.544; CodeFormer 0.375 to 0.550 |
| R2 false-match rate (report only) | REPORTED | fusion-v1 6.7% at threshold 0.292 |
| C1 restorer-disagreement AUROC >= 0.65, both presets | PASS | medium 0.704, severe 0.678 |

Conclusion: fusion-v1 gives no measurable identity gain over the bicubic anchor. Generative
restorers (GFPGAN, CodeFormer) lower identity similarity. Disagreement between restorers is a
usable warning signal for high-error pixels.

Limitations: only three subjects, so the subject-level bootstrap rests on three independent units;
S1 is the same person as the development clips; damage is synthetic. Deviation: the first run was
killed by the session harness at 12:48 on 2026-12-06 because system memory was critically low
(clip3 done, person2 partly done). After memory was freed, the same command was rerun unchanged
from 16:29 to 17:00 (exit 0); finished steps were reused, inputs re-hashed and frozen diffs
re-checked first (`docs/final_deviations.md`).

The pre-registration covers: the frozen pipeline (selector-v1, baselines, fusion-v1, confidence-v0)
on the held-out subjects, the six criteria F1, F2, F3, R1, R2 and C1, glintr100 as primary metric
(w600k secondary), presets, seeds, K and the rule to process the data once. It does not cover:
the dashboard, chain of custody or corrupted-video recovery; real (non-synthetic) damage; the
combined confidence map (reported only); the exploratory support_count and fusion_std AUROCs; the
fusion-v1b variant (not run); any claim about identifying a person.

## UI changes (tag `ui-v1`, presentation only)

**Before:** default Streamlit light theme, 8 plain tabs, verdicts as generic success/error boxes,
enhanced images with the watermark only inside the picture, custody as an unfiltered table, a
"Deploy" (cloud) button in the toolbar. **After:** dark workstation theme (`.streamlit/config.toml`,
one accent `#5B5FEF`, body text 14.5:1, accent 3.7:1 against the background, system fonts, no font
downloads) plus a small CSS block; a sidebar with the case ID, the evidence SHA-256 (short and
full, copyable), the integrity status and a workflow stepper whose states are words (done / ready
/ optional / locked); status banners with icon + word + colour (PASS: RELIABLE FACE FOUND,
STOP: INSUFFICIENT EVIDENCE, INTEGRITY VERIFIED/FAILED, FUSION FELL BACK); an "ENHANCED - NOT
ORIGINAL EVIDENCE" tag next to every enhanced image and a red alert panel for AI output; original vs
enhanced side by side with a view toggle; confidence legend in words; custody filters, a full-width
Verify button and a mismatch list; tooltips, stage-named progress bars, empty states, a first-run
help panel, alt text on images; reopen an existing case from the sidebar or a link
(`?case=<ID>&step=analysis`); toolbar without "Deploy"; `run_dashboard.bat`. Integrity checks are now
logged in the custody log too. Safety behaviour is unchanged (watermarks, generative off by default,
offline, custody, disclaimer); no pipeline logic changed.

**Verified:** 225 tests pass (9 new helper tests: banner words and roles, escaping, hash shortening,
verdict and integrity texts, stepper words, custody filters, reopen and bad IDs). Headless Streamlit
AppTest with a reopened development case (DEMO-1, from `me_walk_half.mp4`) rendered Analysis,
Evidence output, Custody and Report without errors. Three screenshots (`docs/screenshots/`) were taken
with the installed Edge through its DevTools protocol on 127.0.0.1; the Analysis one is cropped above
the contact sheet so no face is committed. **Not verified:** nothing was clicked in a real browser
(upload, Run analysis/recovery/demo, the generative toggle, the confidence slider, Verify after a real
tampering, report download); keyboard-only navigation and screen-reader output were not tested; the
contrast numbers were computed for the theme colours, not measured on rendered pages.

## UI v2 (tag ui-v2)

Redesign per docs/DESIGN.md (neutral greys, Okabe-Ito state colours, system fonts, no cards or gradients): header strip, processing chain rail with parameters and snapshot, viewer per step (A/B compare, zoom, frame scrubber), inspector with metrics and examiner notes, face-presence timeline (colour + height + pattern, frame/second axis), viridis confidence map with scale bar, ledger-style custody table. Three screenshot critique rounds in docs/UI_REVIEW.md. Verified: headless AppTest of every screen and step on DEMO-1; screenshots at 1440x900 and 1280x720. Not verified: clicking in a real browser, keyboard-only use, screen readers. Streamlit limits: images are not clickable, so the timeline jump is a slider and a selected-frame picker; radio labels cannot be partly styled; st.dataframe cannot be monospace, so the ledger is an HTML table with sort/filter controls. test_app_ui tab count changed from 8 to 4 (new screen structure).

## ui-v2.2, CI, sample clip, report format (2026-12-06)

**Dashboard (tag `ui-v2.2`).** The four round-3 defects in docs/UI_REVIEW.md are fixed. Header text
and buttons now share a midline (within 0.6 px). The chain states are captions, not "[done]" in the
label. Case and Demo no longer end in a large empty area. The timeline's current-frame marker shows
at frame 0. Checked in headless Chrome at 1440x900 and 1280x720 and by the test suite. Watermarks,
generative-off default, local-only binding, custody logging and the report disclaimer are unchanged.

**CI.** `.github/workflows/tests.yml` runs `pytest -q` on Python 3.11, CPU only, without secrets.
Tests that need model weights, `third_party/` or local clips skip themselves. A fresh clone without
them and without a GPU gave 238 passed, 7 skipped. The workflow itself has not run on GitHub yet
(nothing pushed).

**Sample clip.** `data/sample/sample_no_face.mp4` (0.74 MB) is drawn by
`scripts/make_sample_clip.py` and contains no real person. The selector abstains on it, as it
should. README "Quick start (5 minutes)" walks through it.

**Report format: HTML only.** No PDF export was added. The venv has no PDF library (checked:
reportlab, fpdf2, WeasyPrint, xhtml2pdf, pdfkit, PyMuPDF, pypdf, matplotlib, borb are all absent;
nothing was installed). Pillow is present, but it only writes raster images into a PDF. Hashes in
such a report could not be selected or searched, so it was not used. To get a PDF, open the HTML
report in a browser and print it to PDF.

**Limitations (unchanged by this work).**
- Damage is simulated only. The simulator's noise, blur, block artefacts, cracks and dropped frames
  are not real CCTV damage, and every result here, the final test included, is on simulated damage.
- No real DVR formats were tested. Recovery was evaluated on H.264 streams made with one x264
  setting. Proprietary DVR containers, other codecs (H.265, MJPEG), B-frames, open GOPs and
  multi-slice pictures are untested.
- Three held-out subjects (S1 to S3) in the final test, so the subject-level bootstrap rests on three
  independent units. S1 is the same person as the development clips. S5 is not part of it.
- The dashboard has only been checked on this one Windows laptop.
