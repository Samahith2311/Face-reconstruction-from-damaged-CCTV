# PROGRESS (unattended run)

Resume: "read PROGRESS.md and continue". Work in `C:/forensiface` only. Never push.

## Done
- Setup: baseline `pytest -q` 165 passed; selector-v1 diff empty.

## In progress
- Phase 1 (fusion-v1): prereg committed, code next.

## Next
- Phase 1 code, tests, runs, outputs, tag fusion-v1. Then Phase 2, Phase 3, REPORT.md.

## Problems / assumptions
- Session started in the stale clone `C:\projectt\forensiface` (`rev-parse` there prints that).
  Taken as: run the check in `C:/forensiface` (prints `C:/forensiface`) and work only there. The
  stale clone was not touched.
- No subagents used despite the global routing policy: token budget.
- "The anchor" in H4 = `bicubic_128` of the anchor frame (also the fallback output).
- Commits that only add docs rely on the last full `pytest -q` pass.
