# Website plan (site-v1)

A static showcase for ForensiFace in `website/`: HTML, CSS and vanilla JS, opened straight from
disk (`website/index.html`). No framework, no build step, no network requests.

## Subject, audience, job

- Subject: ForensiFace, research software that selects reliable frames from damaged CCTV video,
  abstains when no reliable face exists, and warns when enhancement cannot be trusted.
- Audience: forensic examiners, researchers and reviewers who will check the claims.
- Job of the page: state what the system does and does not do, show the pre-registered result
  (including the failed main claim) and show how to run it.

## Concept: "the page is its own custody log"

The project's core artefact is the hash-chained, append-only custody log. The page borrows it.

- A vertical **chain rule** runs down the left edge of the content. Each section is one link.
- Each section ends with a **custody stamp** in mono: its number, the SHA-256 of its own text and
  the hash of the previous link. The stamps are written by `website/tools/stamp.py` and checked
  by the tests, so a text edit without re-stamping fails the suite.
- In the browser, "Verify this page" re-hashes every section (SHA-256 in plain JS, no network)
  and compares with the stamps. "Change one character" edits a word in the Results section so
  the reader sees the chain break from that link onward. "Restore" puts it back.
- The pipeline section uses the same chain: seven links that join in order on scroll.

This is the one bold element. Everything else stays quiet: one paper colour, one ink, one
signal yellow used only for chain markers and selected frames.

Rejected alternatives: a light-table / film-strip hero (reads like a photo-app landing page);
a dark terminal page with one bright accent (a default look); a cream paper broadsheet (a
default look).

## Colour

| Token | Hex | Use |
|---|---|---|
| paper | `#E6E9EB` | page background (cool card stock, not cream) |
| sheet | `#F4F5F3` | tables, code blocks, the stamp strip |
| ink | `#15191D` | body text, headings |
| ink-2 | `#4A535B` | secondary text, captions, axis labels |
| rule | `#A9B1B7` | hairlines (decorative only, never the only boundary of a control) |
| marker | `#F2C200` | chain markers, selected frames; always with ink text, never as text |
| verified | `#0B5C8E` | PASS, VERIFIED words |
| stop | `#A63F0A` | FAIL, STOP, INSUFFICIENT EVIDENCE words |
| bench | `#181C20` | background of the damage demo only |
| bench-ink / bench-ink-2 | `#E6E9EB` / `#A9B3BB` | text on bench |
| bench-verified / bench-stop | `#6CB6E8` / `#F08A4B` | state words on bench |

Contrast (WCAG 2.x, computed with the relative-luminance formula):

| Pair | Ratio |
|---|---|
| ink on paper / sheet | 14.49 / 16.15 |
| ink-2 on paper / sheet | 6.43 / 7.17 |
| verified on paper / sheet | 5.87 / 6.54 |
| stop on paper / sheet | 5.16 / 5.75 |
| ink on marker | 10.51 |
| bench-ink / bench-ink-2 on bench | 14.05 / 8.04 |
| bench-verified / bench-stop on bench | 7.75 / 6.89 |
| marker on bench | 10.19 |

Every text pair is at least 4.5:1. State is never colour alone: each verdict carries a word
(PASS, FAIL, REPORT, STOP) and a shape (filled square, hollow square, diamond).

## Typography

All three faces are SIL OFL 1.1, bundled in `website/fonts/` as latin-subset WOFF2 with their
licence files (taken from the Fontsource packages). No CDN, no Google Fonts link.

| Role | Face | Why |
|---|---|---|
| Display | Archivo (variable, width 62-125, weight 100-900) | headlines in condensed width (wdth 72, wght 760): reads like an evidence label, not a magazine |
| Text | Public Sans (variable weight) | designed for US government forms; plain and institutional, fits a court register |
| Mono | IBM Plex Mono 400 / 500 | hashes, tags, verdict words, stamps, code |

Scale (rem, fluid between 360 and 1280 px with `clamp`): display 2.6-5.2, h2 2.0-3.2,
h3 1.15-1.35, body 1.0-1.0625 (line height 1.6, measure 68ch max), small 0.875, mono label
0.8125 with +0.02em tracking. Verdict words are mono 500 caps; headlines are sentence case.

## Space, radius, grid

- Spacing scale (px): 4, 8, 12, 16, 24, 32, 48, 64, 96, 128. Section padding 64 (phone) to
  128 (desktop) top and bottom.
- Radius: 2 px on buttons, inputs and verdict tags; 4 px on screenshots; 0 on tables and rules.
- Grid: 12 columns, 24 px gutters, content max 1200 px. Side margins 20 / 40 / 64 px at phone /
  tablet / desktop. The chain rule sits in a 48 px left rail (desktop and tablet) or a 16 px
  rail (phone).
- No card inside a card; tables and code sit directly on the page or on one sheet.

## Layout per section

| Section | Desktop (>= 1100) | Tablet (700-1099) | Phone (< 700) |
|---|---|---|---|
| Header | wordmark left, 7 anchors right | wordmark + anchors in one scrollable row | wordmark, anchors in a horizontally scrollable row below |
| 0 Hero | headline cols 1-9, statement cols 1-7, verdict specimen (two real dashboard verdict lines) cols 8-12 | stacked, specimen below | stacked |
| 1 Problem | heading cols 1-4, two numbered notes cols 5-12 | heading on top, notes side by side | single column |
| 2 Pipeline | 7 links in one row joined by the chain; custody entries under each | 2 rows (4 + 3) | vertical list, chain down the left |
| 3 Demo (bench) | canvas strip 8 x 3 frames cols 1-8, controls and verdict cols 9-12 | controls above, strip 6 x 4 | controls above, strip 4 x 6 |
| 4 Results | criteria table full width; F1 interval chart and pooled identity chart side by side; per-subject table | charts stacked | table scrolls horizontally inside its own region; charts full width |
| 5 Custody | text cols 1-5, page verifier cols 6-12; three screenshots in a 3-column row | screenshots 2 + 1 | screenshots stacked |
| 6 Limits | list cols 1-8, disclaimer set large across 12 | same, narrower | single column |
| 7 Run | commands cols 1-7, repo tree cols 8-12, tags table full width | stacked | stacked; code scrolls horizontally |
| Footer | stamp head hash, "no analytics, no external requests" | same | same |

## Motion

- Reveal: sections and figures fade from 0 to 1 and rise 12 px, 420 ms,
  `cubic-bezier(0.2, 0.7, 0.2, 1)`, started by IntersectionObserver at 15% visibility, once.
- Pipeline: the chain line draws (scaleX or scaleY 0 to 1, 700 ms), then each link's marker
  and custody entries appear with a 90 ms stagger.
- Results: bars grow from the axis (480 ms) and the F1 interval draws from its point estimate
  outward, once, when visible.
- Demo: changing a preset swaps frames with an 160 ms opacity cross-fade; nothing bounces.
- Hover and focus: colour and underline-offset transitions, 150 ms ease-out. Focus ring always
  visible (2 px ink outline, 2 px offset; marker yellow on bench).
- Chain verify: links turn from grey to verified (or stop) one after another, 60 ms apart.
- `prefers-reduced-motion: reduce`: no transitions, no transforms, no staggering; everything is
  shown in its final state. Without JS, every section is visible (the hidden start state is
  only applied by a class that the script adds).

## Accessibility

- Skip link to `#main`; landmarks `header`, `nav`, `main`, `footer`; one `h1`, then `h2` per
  section and `h3` inside, in order.
- Keyboard: all controls are native (`button`, `input type=radio`, `a`). The preset selector is
  a radio group; seed is a pair of buttons with a live value. Tab order follows the reading order.
- Visible focus on every interactive element; no `outline: none` without a replacement.
- Charts are inline SVG with `role="img"`, `<title>` and `<desc>`, and the same numbers are in a
  table next to them. Axes are labelled with units.
- Demo canvas has a text label, and its verdict is written to an `aria-live="polite"` region.
- Screenshots have alt text that describes what they show.
- Targets at least 44 x 44 px on touch layouts. Text resizes to 200% without loss.
- `lang="en"`, `meta viewport`, no zoom lock, colour never the only signal.
- Images have `width` and `height` set, fonts use `font-display: swap` with metric-close
  fallbacks, so there is no layout shift.

## Content rules

- Every number in the Results section is copied from `docs/final_results.md`; recovery numbers
  from `docs/recovery_eval.md` / `REPORT2.md`. A test checks the Results numbers.
- The site never says the system reconstructs or recovers faces. "Recover" refers only to
  rebuilding a damaged video file.
- No real person's face, frame or crop. The demo draws a synthetic test chart. Screenshots
  come only from `docs/screenshots/` (all three checked face-free on 2026-12-06).
- The Puloka ruling is summarised neutrally and marked as our summary.

## Ban list

No purple-blue gradients. No glassmorphism or `backdrop-filter`. No glow (no coloured or blurred
`box-shadow`, no `text-shadow`). No card inside a card. No identical three-icon feature rows. No
stock hero with a floating dashboard mockup. No emoji icons. No bounce or elastic easing. No
lorem ipsum or placeholder names. No fake testimonials, logos or fabricated stats. No external
URLs, CDNs, analytics or tracking. No gradient text.

## Changes made while building (see docs/WEBSITE_REVIEW.md)

- Phone rail is 32 px, not 16 px: a 16 px rail left no room for the link marker.
- Pipeline on tablet is the same vertical list as on phone, not 4 + 3 rows: one horizontal
  chain per row would have broken the chain metaphor.
- Charts are HTML/CSS (positioned elements with real text), not inline SVG: SVG text scaled
  down to about 7 px on phones. The F1 interval has `role="img"` and an `aria-label` with the
  numbers; the bar chart shows its values as text.
- Demo layout: presets in one row above the strip on desktop (two by two below), strip and
  verdict side by side, instead of a tall controls column.
- Dashboard screenshots: custody full width, case and demo half width, each linked to the
  full-size file, instead of three in a row (unreadable at one third width).
- Font preloads were dropped: `crossorigin` preloads fail on `file://`.
