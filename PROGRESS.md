# PROGRESS (unattended run)

Resume: "read PROGRESS.md and continue". Work in `C:/forensiface` only. Never push.

## Done
- Phase 1: fusion-v1, one iteration, H1' H2' H4 PASS (15/19 fallback), tag `fusion-v1`.
- Phase 2: H5 FAIL (1/4), H6 PASS, tag `confidence-v0`.
- Phase 3: `final_test.py` (synthetic smoke only), `make_paper_tables.py`, `DATA_AND_ETHICS.md`.
- `REPORT.md`.

## In progress / next
- Nothing. For the user: decide on a pre-registration for the final test; check licence notes.

## Problems / assumptions
- See `REPORT.md`. A write gate (GateGuard hook) refused first writes of new files; each was
  retried once with the requested facts.
- No subagents used despite the global routing policy: token budget.
- Scratch helpers left in `outputs/` (git-ignored): `step4b/*.py`, `it1_recheck`,
  `step5/recheck`, `smoke_input`, `final_test_smoke`.
