# PROGRESS (unattended run)

Resume: "read PROGRESS.md and continue". Work in `C:/forensiface` only. Never push.

## Done
- Setup: baseline `pytest -q` 165 passed; selector-v1 diff empty.
- Phase 1: iteration 1 run (19 runs), H1' H2' H4 PASS (15/19 fallback), iteration 2 not used,
  tag `fusion-v1`. Details: `docs/step4b_variants.md`.
- Phase 2: H5 FAIL (1/4), H6 PASS, tag `confidence-v0`. Details: `docs/step5_results.md`.

## In progress
- Phase 3 (tooling): final_test.py, make_paper_tables.py, DATA_AND_ETHICS.md.

## Next
- REPORT.md.

## Problems / assumptions
- Session started in the stale clone `C:\projectt\forensiface` (`rev-parse` there prints that).
  Taken as: run the check in `C:/forensiface` (prints `C:/forensiface`) and work only there. The
  stale clone was not touched.
- No subagents used despite the global routing policy: token budget.
- "The anchor" in H4 = `bicubic_128` of the anchor frame (also the fallback output).
- Commits that only add docs rely on the last full `pytest -q` pass.
