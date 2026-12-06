# Final test: deviations and environment events

## 1. Run interrupted by low system memory (environment)

- Command (unchanged from `outputs/final/run_log.txt`): `venv/Scripts/python scripts/final_test.py --videos data/raw/clip3_original.mp4 data/raw/person2_original.mp4 data/raw/person3_original.mp4 --labels clip3 person2 person3 --out outputs/final_test`
- Started 2026-12-06T12:18:38+05:30 at commit 4c24bc4. Killed 2026-12-06T12:48:13+05:30 by the Claude Code session
  harness because the machine was critically low on memory. This is an environment event, not a
  pipeline error: no exit code and no traceback.
- State when killed: clip3 (S1) all 10 runs complete. person2 (S2) selection sweep complete, but
  restorers, fusion and confidence not started. person3 (S3) not started. No results were inspected.
- Plan: rerun the SAME command unchanged. `final_test.py` skips finished steps and overwrites
  nothing. No parameter, threshold, subject or file changes.
- Resume: with the developer's approval, other applications were stopped to free memory (free RAM
  5.67 GB to 7.09 GB; list in PROGRESS.md). Inputs were re-hashed against `outputs/final/manifest.json`
  (match) and the frozen diffs were re-checked (clean). The SAME command was then rerun unchanged
  from 2026-12-06T16:29:59+05:30. It finished at 17:00:51+05:30 with exit code 0: 30/30 runs,
  0 abstained. The 10 clip3 runs from the first attempt were reused, not recomputed.
- Status: resolved. No parameter, threshold, subject or file was changed.
