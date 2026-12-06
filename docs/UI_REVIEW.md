# UI review (ui-v2): screenshot critique rounds

Method: real Edge (headless) driven over DevTools by a scratch script, every screen and chain step
of the development case DEMO-1 (`me_walk_half.mp4`) at 1440x900 and 1280x720, screenshots read and
checked against docs/DESIGN.md and its ban list.

## Round 1 (defects -> fixes)
1. Header strip clipped under Streamlit's toolbar on every screen -> top padding.
2. Header Copy / Verify buttons cut off -> same fix.
3. 1280 px: integrity time truncated -> time as HH:MM UTC, wider column.
4. Rail parameters rendered as wrapped prose, not monospace (`<pre>` inside markdown) -> key/value tables.
5. Rail listed all 7 steps' parameters (too long) -> selected step only, others in an expander.
6. Fuse said "build the output" although outputs existed (old exports without fallback status)
   -> "FALLBACK STATUS NOT RECORDED" plus a Rebuild button (DEMO-1 was rebuilt through it).
7. Custody ledger broke words mid-token ("export_ancho r") and wrapped the time -> nowrap except
   hash/parameter columns.
8. Ledger parameters shown as Python dict syntax -> `key=value; ...`.

## Round 2
1. Parameters duplicated in rail and inspector -> inspector shows measured values per step
   (size/frames/fps/duration, recovered pictures, outputs and fallback, map coverage, report state).
2. Key/value values right-aligned across the full width on the Case screen -> left-aligned.
3. Rail values broke mid-word at 1280 px -> `overflow-wrap: anywhere` instead of `break-all`.
4. Per-frame quality table too wide (columns cut) -> 5 columns.
5. Header buttons about 6 px off the text baseline; too much space above -> smaller padding, button
   height and text offset.
6. Open-case screen gave no next action -> one line on what to do.

## Round 3 (remaining, not fixed)
- Header buttons still sit a few px above the text line (Streamlit column alignment).
- Large empty area below short screens (Case, Demo) at 1440x900; acceptable for one-task screens.
- Chain states are bracketed words in radio labels ("[done]"); Streamlit radios cannot style part
  of a label.
- Timeline current-frame line is hidden when it falls on frame 0 under a selected-frame mark.

Committed screenshots (docs/screenshots/) are the face-free ones: Custody, Case, Demo. The viewer
screens show the examiner's face (development clip) and were not committed.

Bug fixed in ui-v2.1: the verdict's "best frame" was `selection.json["selected"][0]`, which is in frame order (DEMO-1 showed #0, score 0.682, the lowest-scoring kept frame). Now `ui.best_frame` picks the highest score (ties: lower frame index) for the verdict, default viewer frame, anchor caption and report; the selected-frame picker and inspector table list frames by rank. The timeline keeps frame order. DEMO-1 now shows #219 (score 0.720).
