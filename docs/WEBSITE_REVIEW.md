# Website review (site-v1)

Screenshots were taken with the installed Microsoft Edge, headless, through its DevTools
protocol, by a scratch script that was not committed. The page was opened from disk
(`file:///C:/forensiface/website/index.html`). Each run also recorded: horizontal overflow,
loaded fonts, network requests that were not `file:`/`data:`, JavaScript exceptions and the
result of "Verify this page". Committed screenshots of the site are in `docs/screenshots/site/`
(all face-free: drawn test chart, text, and the three face-free dashboard screenshots).

## Round 1 (360, 768, 1280)

Checks: no overflow at 768 and 1280; at 360 the copy buttons and code blocks overflowed. No
external requests, no exceptions. Verify: PASS, 8 links (the JS hashes equal the Python stamps).

Defects found:
1. Console: the two `<link rel="preload" crossorigin>` fonts fail on `file://` (CORS, origin
   `null`); `@font-face` itself loads all four faces. Fixed: preloads removed.
2. Wordmark read "Forensi Face": the flex gap applied between the text and an inner span.
3. Demo, desktop: the controls column (four stacked presets, seed, verdict) was twice as tall as
   the frame strip, leaving a large empty dark area under the strip.
4. Demo verdict "PASS · RELIABLE CHART FOUND" wrapped mid-phrase at 1280.
5. Run, desktop: the code blocks were wider than their grid column and ran under the repository
   tree (grid items with long `pre` lines had `min-width: auto`).
6. Git tags table split 50/50, so the tag column was far too wide.
7. Criteria table: the F1 row header was indented 12 px (for its red rule) and the other row
   headers were not, so the first column did not line up.
8. Vertical rhythm: 128 px section padding plus 64 px above each stamp read as dead space.
9. Phone nav: a scrolling row showed only four of seven links with no sign that more existed.
10. Phone hero: the button note "the main claim failed" wrapped beside the label.
11. Phone: the criteria table needed sideways scrolling and its caption was cut off.
12. Phone: bar chart axis labels collided ("0 0.20.40.60.81.0").
13. Phone: demo tiles were laid out at the canvas's intrinsic 160 px and their labels overlapped.
14. F1 interval: the zero line ran through the "+0.004" label.
15. Dashboard screenshots appeared black in the capture.

## Round 2

Fixes for 1-14: preloads removed; wordmark one text node; demo regrouped (presets in one row of
four on desktop, two by two below; strip and verdict side by side under it); verdict size fixed
at 1.125rem; `min-width: 0` and a one-column track for the run columns; tags table first column
13rem; row headers all indented; section padding `clamp(56px, 8vw, 112px)`, stamp gap 56 px; nav
wraps onto two rows under 700 px; button note stacks under 480 px; criteria table becomes one
block per criterion under 700 px (id + verdict, rule, result); bar labels go above their bars
under 480 px; tiles get `min-width: 0` and show only the state word under 560 px; zero line
starts below the label.

Checks: no overflow at any width, no external requests, no exceptions, Verify PASS.

Still wrong:
16. Item 15 persisted. The images had loaded (`naturalWidth` 1280); Edge's full-page capture
    does not paint off-screen images. Not a site defect; the harness now scrolls through the
    page before capturing. `loading="lazy"` was removed anyway (166 KB of images in total).
17. With the images visible, three screenshots side by side were too small to read anything.
18. The copy button sat on top of the longest command line.
19. Preset cards stretched to equal height and their descriptions floated to different heights.

## Round 3

Fixes: custody screenshot full width, case and demo screenshots half width, each linked to the
full-size file; copy button moved above its code block as a tab; preset cards `align-content:
start`.

Checks at 360, 768, 1280: no overflow, no requests, no exceptions, Verify PASS. Interaction run
(preset `destroyed`, then "Flip F1 from FAIL to PASS"): the demo shows STOP · INSUFFICIENT
EVIDENCE with 0 reliable frames, but the ledger showed link 4 **and link 5** as CHANGED.

20. Real bug: the flip button's own label ("Restore FAIL") is text inside link 5, so pressing it
    changed link 5's text. Fixed: both verifier buttons carry `data-unhashed` (UI chrome, like
    the demo output), and the stamps were rewritten.
21. Nav kept "Run it" underlined after scrolling back to the top (the opening section has no nav
    entry). Fixed: entering the opening section clears the marker.

## Round 4 (360, 768, 1280, 1920)

Interaction run with flip and restore: after the flip the ledger reads
`OK,OK,OK,OK,CHANGED,BROKEN,BROKEN,BROKEN` (link 4 changed, later links no longer chain); after
restore, `PASS: INTEGRITY VERIFIED. 8 links, chain intact.` at all four widths. No overflow, no
requests, no exceptions. 1920 keeps the 1200 px measure centred; nothing stretches.

Left as is (judgement calls): the pipeline's custody chips make the seven columns end at
different heights on desktop; the disclaimer rule is narrower than the limitations list on
purpose (20ch measure).

## Not verified

- Browsers other than Edge (Chromium engine): Firefox and Safari were not run. `:has()` styles
  the selected preset card; without it the native radio still shows the choice.
- Screen readers (NVDA, JAWS, VoiceOver) and real keyboard-only use were not tested; focus
  styles and tab order were checked only by reading the code.
- `prefers-reduced-motion: no-preference` was not screenshotted mid-animation; the review
  captures used reduced motion so every element is in its final state.
- Touch devices and real phones (only emulated widths).
- Contrast was computed for the palette (docs/WEBSITE_PLAN.md), not measured on rendered pixels.
