# ForensiFace workstation: design decisions

Written before any styling of `ui-v2`. Models: Amped FIVE (processing chain with the parameters of
each step, before/after at any step, project snapshot, an assistant that explains but never
decides) and Magnet AXIOM (timeline explorer, short evidence summary, examiner tags). The tool is a
workstation for one examiner, not a product page: dense, quiet, tables and rules instead of cards.

## Palette (cool neutral greys, colour only for state)

| Token | Hex | Use | Contrast on bg #111418 | on surface #1A1E23 |
|---|---|---|---|---|
| bg | `#111418` | page | - | - |
| surface | `#1A1E23` | inputs, table header, rail | - | - |
| rule | `#2B3138` | 1 px hairlines between groups | 1.41 (decorative only) | - |
| text | `#E3E6EA` | body, values | 14.75 | 13.38 |
| muted | `#A3ABB5` | labels, captions, units | 7.96 | 7.22 |
| control | `#C9CED6` | focus ring, slider, selected tab (Streamlit primaryColor) | 11.68 | 10.59 |
| state-pass | `#56B4E9` | PASS / VERIFIED / done | 8.00 | 7.26 |
| state-warn | `#F0E442` | WARNING / fallback | 13.97 | 12.67 |
| state-stop | `#EE7733` | STOP / INSUFFICIENT / MISMATCH | 6.44 | 5.84 |
| state-info | `#A3ABB5` | NOTE / not checked | 7.96 | 7.22 |
| ai-text on ai-bg | `#FFC2A8` on `#2A1510` | AI-generated warning panel (rule `#D55E00`, 4.78 against bg) | 11.16 | - |

Ratios are WCAG 2.x relative-luminance ratios, computed by `forensiface.app.ui.contrast` and checked
in `tests/test_ui_v2.py`. All text pairs are >= 4.5:1. State colours come from the Okabe-Ito
colour-blind-safe set (blue / yellow / vermillion): pass and stop differ in hue AND lightness, and
every state is also written as a word (PASS, WARNING, STOP, NOTE), so nothing depends on colour.
There is no decorative accent. Never: the old indigo `#5B5FEF`, any purple-blue, any gradient.

## Type

- Faces: system fonts only, nothing downloaded or bundled. UI: "Segoe UI", system-ui, sans-serif
  (ships with Windows). Data: Consolas, "Cascadia Mono", ui-monospace. No Inter. No runtime network
  fonts (offline rule); so no font licence to record.
- Scale (px): 12 caption / 14 body and tables / 16 section label / 20 verdict line / 28 case header.
  Weights 400 and 600 only.
- Tabular numerals (`font-variant-numeric: tabular-nums`) everywhere. Monospace for hashes, frame
  numbers, timestamps, parameters and custody rows.

## Space, borders, shape

- 4 px base: 4, 8, 12, 16, 24, 32. Within a group 4-8; between groups 24-32; a 1 px rule separates
  groups.
- Radius 2 px (Streamlit `baseRadius`), hairline 1 px borders, no shadows.

## Layout (one primary task per screen)

- Screens (top tabs): **Workstation** (the chain), **Custody**, **Case** (open or reopen),
  **Demo** (training only).
- Workstation: one-line header strip (case, examiner, SHA-256 short + copy, integrity word);
  verdict line; then three columns: left rail = processing chain (Ingest, Recover, Detect/Track,
  Select, Fuse, Confidence, Report) with state words and each step's parameters in monospace, plus
  Snapshot; centre = viewer for the chosen step (original vs this step, A/B and side by side, zoom,
  frame scrubber); right = inspector (metrics, parameters with tooltips, per-frame quality, examiner
  notes and tags). Bottom: face-presence timeline over the whole video.
- Assistant: one collapsible note per step, two sentences: what the step does, when not to trust
  it. It never suggests an identification.
- Enhanced images carry "ENHANCED - NOT ORIGINAL EVIDENCE" on the image (the stamp) and beside it;
  AI output adds the red-orange AI-generated panel. Confidence uses viridis (perceptually uniform)
  with a labelled scale bar from observed to inferred.

## Voice

Plain, specific, examiner to examiner. State the fact and the next action. No exclamation marks,
no emoji, no marketing words, no filler. Empty states say exactly what to do next. Numbers carry
units. Never "AI-powered", never "identify".

## Ban list (checked before finishing, and by a test on the CSS)

No gradients; no glassmorphism or `backdrop-filter`; no glow; no `box-shadow` cards; no card inside
card; no large rounded containers; no pill badges; no emoji or emoji-style icons; no bounce or
fade-in animations; no centred hero text; no placeholder names or lorem ipsum; no `#5B5FEF`.
