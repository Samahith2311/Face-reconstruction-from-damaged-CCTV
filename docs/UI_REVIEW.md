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

## Round 3 (open after ui-v2.1; fixed in ui-v2.2, see below)
- Header buttons still sit a few px above the text line (Streamlit column alignment).
- Large empty area below short screens (Case, Demo) at 1440x900; acceptable for one-task screens.
- Chain states are bracketed words in radio labels ("[done]"); Streamlit radios cannot style part
  of a label.
- Timeline current-frame line is hidden when it falls on frame 0 under a selected-frame mark.

## Round 3 fixes (ui-v2.2)
Checked in headless Chrome (DevTools) on DEMO-1 at 1440x900 and 1280x720. Text midlines were
measured with DOM ranges.
- Header buttons: the cause was Streamlit's `margin-bottom: -14px` on the markdown container,
  which put the header text about 9 px below the button text. The header CSS sets it to 0. Text
  and button midlines are now within 0.6 px at both widths.
- Short screens: Case (open case) now shows the chain states, the latest exports and the last 6
  custody entries beside and below the case table. Demo shows what the demo runs and the earlier
  runs (folder names only, no images). On Demo the empty area shrank from about 450 px to about
  200 px at 1440x900; Case now fills the 900 px screen.
- Chain states: the radio label is only the step name. The state word is the option's caption,
  on the same row, right-aligned, monospace, coloured by state (done blue, ready text, skipped and
  locked muted). It is still a word, never colour alone. No wrapping at 1280 px.
- Timeline: the current frame is a 3 px white line with a triangle head, kept inside the image,
  so it shows at frame 0 under a selected-frame mark (DEMO-1 frame 0 is selected). Tested at
  frame 0, the middle and the last frame.
- Screenshots in docs/screenshots/ retaken for ui-v2.2 (headless Chrome, DEMO-1): Case 1440x900,
  Demo 1280x720, Custody 1440x900 after "Verify integrity". Same file names.

Committed screenshots (docs/screenshots/) are the face-free ones: Custody, Case, Demo. The viewer
screens show the examiner's face (development clip) and were not committed.

Bug fixed in ui-v2.1: the verdict's "best frame" was `selection.json["selected"][0]`, which is in frame order (DEMO-1 showed #0, score 0.682, the lowest-scoring kept frame). Now `ui.best_frame` picks the highest score (ties: lower frame index) for the verdict, default viewer frame, anchor caption and report; the selected-frame picker and inspector table list frames by rank. The timeline keeps frame order. DEMO-1 now shows #219 (score 0.720).
