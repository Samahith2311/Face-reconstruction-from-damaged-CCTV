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
without in-band SPS/PPS (only shown to fail) are untested. Licence rows for LPIPS, FFmpeg, Streamlit are
unverified. The docs-only commits after the last full run did not re-run the suite.

**Commands.** `venv\Scripts\streamlit run app\streamlit_app.py` |
`venv\Scripts\python scripts\eval_recovery.py --video data/raw/me_walk_half.mp4 --work outputs/recover_eval --report docs/recovery_eval.md` |
`venv\Scripts\python scripts\score_final.py --test outputs/final_test --out docs/final_test_results.md`.

**Remaining.** Run the pre-registered final test once `clip3_original.mp4` and the `person*_original.mp4`
videos exist: `final_test.py` on them (medium and severe, seeds 42-46), then `score_final.py`, then
`make_paper_tables.py`. Nothing in the criteria may change after the first result.
