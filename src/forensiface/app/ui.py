"""Presentation helpers for the dashboard (see docs/DESIGN.md). Pure functions, no Streamlit.

Every state is a word plus a colour (plus a shape where it is drawn): never colour alone.
"""

import html
import json
from pathlib import Path

import cv2
import numpy as np

from forensiface.app.custody import CaseLog
from forensiface.app.evidence import case_dirs
from forensiface.app.watermark import AI_GENERATED, BANNER_HEIGHT, ENHANCED
from forensiface.detect.detector import PROJECT_ROOT

# ---------------------------------------------------------------- palette (docs/DESIGN.md)
PALETTE = {"bg": "#111418", "surface": "#1A1E23", "rule": "#2B3138", "text": "#E3E6EA",
           "muted": "#A3ABB5", "control": "#C9CED6", "pass": "#56B4E9", "warn": "#F0E442",
           "stop": "#EE7733", "info": "#A3ABB5", "ai_text": "#FFC2A8", "ai_bg": "#2A1510",
           "ai_rule": "#D55E00"}
TEXT_PAIRS = [(fg, bg) for fg in ("text", "muted", "control", "pass", "warn", "stop", "info")
              for bg in ("bg", "surface")] + [("ai_text", "ai_bg")]


def contrast(a: str, b: str) -> float:
    """WCAG 2.x contrast ratio of two #RRGGBB colours."""
    def luminance(colour: str) -> float:
        channels = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        r, g, b = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
        return 0.2126 * r + 0.7152 * g + 0.0722 * b
    high, low = sorted((luminance(a), luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def _bgr(name: str) -> tuple[int, int, int]:
    h = PALETTE[name]
    return int(h[5:7], 16), int(h[3:5], 16), int(h[1:3], 16)


CSS = """<style>
:root {--bg: #111418; --surface: #1A1E23; --rule: #2B3138; --text: #E3E6EA; --muted: #A3ABB5;
  --pass: #56B4E9; --warn: #F0E442; --stop: #EE7733;
  --mono: Consolas, "Cascadia Mono", ui-monospace, monospace;}
html, body, .stApp {font-variant-numeric: tabular-nums;}
* {animation-duration: 0s !important; transition-duration: 0s !important;}
.block-container {padding-top: 44px; padding-bottom: 24px; max-width: none;}
h1, h2, h3, h4 {font-weight: 600; letter-spacing: 0;}
code, pre, .ff-mono {font-family: var(--mono);}
.st-key-header {border-bottom: 1px solid var(--rule); padding-bottom: 8px; margin-bottom: 4px;}
.st-key-header p {margin: 0; padding-top: 0;}
.st-key-header [data-testid="stMarkdownContainer"] {margin-bottom: 0;}
.st-key-header button {min-height: 30px; padding-top: 2px; padding-bottom: 2px;}
.ff-hdr {font-size: 14px; color: var(--muted); white-space: nowrap; overflow: hidden;
  text-overflow: ellipsis;}
.ff-hdr b {color: var(--text); font-weight: 600;}
.ff-hdr .ff-mono {color: var(--text);}
.ff-verdict {font-size: 20px; line-height: 28px; margin: 8px 0 16px; padding-bottom: 12px;
  border-bottom: 1px solid var(--rule); color: var(--text);}
.ff-word {font-weight: 600; margin-right: 8px; font-family: var(--mono); font-size: 16px;}
.ff-pass {color: var(--pass);} .ff-warn {color: var(--warn);} .ff-stop {color: var(--stop);}
.ff-info {color: var(--muted);}
.ff-section {font-size: 12px; color: var(--muted); margin: 16px 0 4px; letter-spacing: .02em;
  border-bottom: 1px solid var(--rule); padding-bottom: 2px;}
.ff-banner {display: flex; gap: 8px; align-items: flex-start; border-left: 3px solid currentColor;
  padding: 4px 0 4px 12px; margin: 4px 0 16px;}
.ff-banner svg {width: 18px; height: 18px; flex: none; margin-top: 3px;}
.ff-banner-title {font-weight: 600; font-size: 16px; font-family: var(--mono);}
.ff-banner-body {color: var(--text); font-size: 14px; margin-top: 2px;}
.ff-banner.ff-ok {color: var(--pass);} .ff-banner.ff-stop {color: var(--stop);}
.ff-banner.ff-warn {color: var(--warn);} .ff-banner.ff-info {color: var(--muted);}
.ff-banner.ff-ai {color: #FFC2A8; background: #2A1510; border-left-color: #D55E00;
  padding: 8px 12px;}
.ff-tag {display: block; font-family: var(--mono); font-size: 12px; color: var(--text);
  border-top: 1px solid var(--rule); border-bottom: 1px solid var(--rule); padding: 2px 0;
  margin: 4px 0;}
.ff-tag-original {color: var(--pass);}
.ff-step {display: flex; justify-content: space-between; padding: 4px 0; font-size: 14px;
  border-bottom: 1px solid var(--rule);}
.ff-step-current {font-weight: 600;}
.ff-step-state {color: var(--muted); font-family: var(--mono); font-size: 12px;}
table.ff-kv {width: 100%; border-collapse: collapse; font-size: 13px; margin: 0 0 8px;}
table.ff-kv td {padding: 3px 8px 3px 0; border-bottom: 1px solid var(--rule); vertical-align: top;}
table.ff-kv td:first-child {color: var(--muted); white-space: nowrap;}
table.ff-kv td:last-child {font-family: var(--mono); overflow-wrap: anywhere; width: 100%;}
table.ff-ledger {width: 100%; border-collapse: collapse; font-family: var(--mono); font-size: 12px;}
table.ff-ledger th {text-align: left; color: var(--muted); font-weight: 400;
  border-bottom: 1px solid var(--muted); padding: 4px 8px 4px 0; position: sticky; top: 0;
  background: var(--bg);}
table.ff-ledger td {padding: 3px 12px 3px 0; border-bottom: 1px solid var(--rule);
  vertical-align: top; white-space: nowrap;}
table.ff-ledger td.ff-wrap {white-space: normal; word-break: break-all; min-width: 160px;}
.st-key-ledger {max-height: 520px; overflow-y: auto;}
pre.ff-params {font-size: 12px; color: var(--text); background: none; margin: 0 0 4px 16px;
  padding: 0; white-space: pre-wrap;}
.st-key-rail [data-testid="stRadio"] label p {font-size: 14px;}
.st-key-rail [data-testid="stElementContainer"]:has([data-testid="stRadio"]),
.st-key-rail [data-testid="stRadio"], .st-key-rail [role="radiogroup"] {width: 100%;}
.st-key-rail [role="radiogroup"] > div {flex-direction: row; align-items: center;
  justify-content: space-between; gap: 8px; width: 100%; border-bottom: 1px solid var(--rule);}
.st-key-rail [data-testid="stRadioCaption"] {padding: 0; margin: 0;}
.st-key-rail [data-testid="stCaptionContainer"] {opacity: 1;}
.st-key-rail [data-testid="stCaptionContainer"] p {font-family: var(--mono); font-size: 12px; margin: 0;
  color: var(--muted);}
</style>"""

# ---------------------------------------------------------------- icons and status lines
_SVG = ('<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">{}</svg>')
ICONS = {  # Lucide-style outlines
    "ok": _SVG.format('<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/>'),
    "stop": _SVG.format('<polygon points="7.86 2 16.14 2 22 7.86 22 16.14 16.14 22 7.86 22 2 16.14 '
                        '2 7.86 7.86 2"/><path d="m15 9-6 6"/><path d="m9 9 6 6"/>'),
    "warn": _SVG.format('<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 '
                        '1.73-3Z"/><path d="M12 9v4"/><path d="M12 17h.01"/>'),
    "info": _SVG.format('<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>'),
}
ICONS["ai"] = ICONS["warn"]
PREFIX = {"ok": "PASS", "stop": "STOP", "warn": "WARNING", "info": "NOTE", "ai": "WARNING"}
WORD_CLASS = {"ok": "ff-pass", "stop": "ff-stop", "warn": "ff-warn", "info": "ff-info", "ai": "ff-stop"}
ORIGINAL = "ORIGINAL - cropped from the evidence, not enhanced"


def short_hash(digest: str | None, head: int = 12, tail: int = 4) -> str:
    """'96d2f834b7a0...4c1e' for display; the full value is always offered for copying."""
    if not digest:
        return "none"
    return digest if len(digest) <= head + tail + 3 else f"{digest[:head]}...{digest[-tail:]}"


def banner(kind: str, title: str, body: str = "") -> str:
    """A status line: left rule + icon + PREFIX word + title (+ body), with an ARIA role."""
    role = "alert" if kind in ("stop", "ai") else "status"
    text = f"{PREFIX[kind]}: {title}" if not title.startswith(PREFIX[kind]) else title
    extra = f'<div class="ff-banner-body">{html.escape(body)}</div>' if body else ""
    return (f'<div class="ff-banner ff-{kind}" role="{role}">{ICONS[kind]}<div>'
            f'<div class="ff-banner-title">{html.escape(text)}</div>{extra}</div></div>')


def tag(text: str, original: bool = False) -> str:
    return f'<div class="ff-tag{" ff-tag-original" if original else ""}" role="note">{html.escape(text)}</div>'


def image_labels(ai: bool) -> list[str]:
    """HTML beside an enhanced image: the ENHANCED label, and for AI output the red panel."""
    labels = [tag(ENHANCED)]
    if ai:
        labels.append(banner("ai", AI_GENERATED, "Invented by a generative restorer. It can look "
                             "convincing and belong to another person. Never use it to identify."))
    return labels


def verdict(found: dict) -> tuple[str, str, str]:
    stats = found.get("stats", {})
    if found.get("abstained"):
        return ("stop", "INSUFFICIENT EVIDENCE",
                "No reliable face was found. No face image is shown or produced for this case.")
    faces = found.get("counts", {}).get("face", stats.get("frames_with_face", "?"))
    return ("ok", "RELIABLE FACE FOUND",
            f"{stats.get('selected', 0)} frames selected; {faces} of {stats.get('frames_total', '?')} "
            "frames show a face (rejected false faces not counted).")


def ranked_selection(selected: list[dict]) -> list[dict]:
    """Selected frames best first (score high to low, ties by lower frame index), with ``rank`` from 1.

    selection.json lists them in frame order, so its first entry is not the best frame.
    """
    ranked = sorted(selected, key=lambda s: (-float(s["score"]), int(s["index"])))
    return [{**s, "rank": n} for n, s in enumerate(ranked, 1)]


def best_frame(selected: list[dict]) -> dict | None:
    """The highest-scoring selected frame (ties: lower frame index), or None if nothing was selected."""
    ranked = ranked_selection(selected)
    return ranked[0] if ranked else None


def best_text(best: dict) -> str:
    return f"best frame #{best['index']} (score {float(best['score']):.3f})"


def verdict_line(found: dict | None, best: dict | None = None) -> tuple[str, str]:
    """(state word class, one plain sentence) for the workstation's verdict line."""
    if not found:
        return "info", "Not analysed yet: run Detect/Track in the chain."
    if found.get("abstained"):
        return "stop", "Insufficient evidence: no reliable face. Nothing is enhanced or shown as a face."
    counts, stats = found.get("counts", {}), found.get("stats", {})
    text = (f"Reliable face found in {counts.get('face', 0):,} of {stats.get('frames_total', 0):,} "
            f"frames")
    if best:
        text += f"; {best_text(best)}"
    return "ok", text + "."


def verdict_html(found: dict | None, best: dict | None = None) -> str:
    kind, text = verdict_line(found, best)
    return (f'<p class="ff-verdict" role="status"><span class="ff-word {WORD_CLASS[kind]}">'
            f'{PREFIX[kind]}</span>{html.escape(text)}</p>')


def integrity(result: dict | None) -> tuple[str, str, str]:
    if result is None:
        return "info", "INTEGRITY NOT CHECKED", "Press Verify integrity to re-hash every logged file."
    if result["ok"]:
        return ("ok", "INTEGRITY VERIFIED", f"{result['files_checked']} files re-hashed, all match; "
                f"{result['entries']} log entries, chain intact.")
    return ("stop", "INTEGRITY FAILED", f"{len(result['problems'])} problem(s): a logged file changed "
            "or is missing, or the log itself was edited.")


def integrity_word(result: dict | None) -> tuple[str, str]:
    """(state class, word) for the header strip: VERIFIED / NOT VERIFIED / MISMATCH."""
    if result is None:
        return "info", "NOT VERIFIED"
    return ("ok", "VERIFIED") if result["ok"] else ("stop", "MISMATCH")


def fallback(reasons: list | None, used: int | None = None, available: int | None = None):
    if reasons is None:
        return "info", "FUSION STATUS UNKNOWN", "Build the output (Fuse) to see whether fusion fell back."
    if reasons:
        return ("warn", "FUSION FELL BACK TO ONE FRAME", "Checks failed: " + ", ".join(reasons) +
                ". The result is a bicubic enlargement of a single damaged frame.")
    return "ok", "FUSION COMBINED FRAMES", f"fusion-v1 used {used} of {available} selected frames."


# ---------------------------------------------------------------- ui-v1 stepper (kept)
STEPS = (("case", "Case"), ("recover", "Recover"), ("analysis", "Analysis"),
         ("evidence", "Evidence output"), ("confidence", "Confidence"), ("demo", "Demo"),
         ("custody", "Custody"), ("report", "Report"))
WORKFLOW = ("case", "recover", "analysis", "evidence", "confidence", "custody", "report")


def step_states(case: dict | None) -> dict[str, str]:
    """A word per ui-v1 step: done, ready, optional, locked."""
    if not case:
        return {k: ("ready" if k in ("case", "demo") else "locked") for k, _ in STEPS}
    work = Path(case["work"])
    return {
        "case": "done",
        "recover": "done" if (work / "recovery").exists() else "optional",
        "analysis": "done" if (work / "analysis").exists() else "ready",
        "evidence": "done" if case.get("outputs") else
        ("ready" if (work / "analysis").exists() else "locked"),
        "confidence": "done" if case.get("confidence_exported") else
        ("ready" if case.get("enhanced") else "locked"),
        "demo": "ready",
        "custody": "ready",
        "report": "done" if case.get("report") else "ready",
    }


def stepper_html(states: dict[str, str], current: str | None = None) -> str:
    rows = []
    for number, key in enumerate(WORKFLOW, 1):
        css = " ff-step-current" if key == current else ""
        rows.append(f'<div class="ff-step{css}"><span>{number}. {html.escape(dict(STEPS)[key])}</span>'
                    f'<span class="ff-step-state">{states[key]}</span></div>')
    return '<nav aria-label="Case workflow">' + "".join(rows) + "</nav>"


# ---------------------------------------------------------------- processing chain (ui-v2)
CHAIN = (("ingest", "Ingest"), ("recover", "Recover"), ("detect", "Detect/Track"),
         ("select", "Select"), ("fuse", "Fuse"), ("confidence", "Confidence"), ("report", "Report"))
CHAIN_WORDS = ("done", "ready", "skipped", "locked")
STATE_COLOUR = {"done": "pass", "ready": "text", "skipped": "muted", "locked": "muted"}
ASSISTANT = {
    "ingest": ("Copies the evidence read-only into the case folder and records its SHA-256; every "
               "later step works from that copy. Do not trust a result if the integrity check "
               "says MISMATCH."),
    "recover": ("For a damaged file, rebuilds the H.264 stream GOP by GOP and drops what cannot be "
                "decoded. Decoded frames can still hide concealed damage, and time gaps from lost GOPs "
                "are not shown."),
    "detect": ("Finds the face in every frame, tracks one identity and rejects detections that do "
               "not fit it. A face missed in heavy blur or at small size is reported as no face, not "
               "as absent from the scene."),
    "select": ("Scores sharpness, size, pose, exposure and damage and keeps the best 16 frames, or "
               "abstains. The scores were tuned on one development clip, so treat the ranking as a "
               "guide, not a measurement."),
    "fuse": ("Aligns the selected frames to the best one and combines them; if any check fails it "
             "falls back to that one frame. Fusion cannot add detail the frames do not hold, and a "
             "fallback result is only an enlargement."),
    "confidence": ("Marks the pixels that disagree most across frames and restorers. It is a weak "
                   "hint: on development data it missed its pre-registered target, and it does not "
                   "certify any pixel."),
    "report": ("Writes an HTML report with every hash, parameter, statement and limitation, and logs "
               "it. The output is not sufficient for identification without expert review."),
}
PARAM_HELP = {
    "k": "Frames kept by the selector (selector-v1 default 16).",
    "min_gap": "Minimum distance between kept frames, in source frames.",
    "track_mode": "How the identity to follow is chosen; 'evidence' = the most reliable track.",
    "method": "Fusion method; fusion-v1 is frozen (tag fusion-v1).",
    "fallback": "Checks that failed; any failure means the single anchor frame is used.",
    "frames_used": "Selected frames that fusion could align and use.",
    "inferred_fraction": "Share of face pixels marked as inferred in the overlay.",
    "sha256": "SHA-256 of the read-only evidence copy.",
}


def chain_states(case: dict | None, found: dict | None = None) -> dict[str, str]:
    """done / ready / skipped / locked for each chain step."""
    if not case:
        return {k: ("ready" if k == "ingest" else "locked") for k, _ in CHAIN}
    work = Path(case["work"])
    analysed = (work / "analysis").exists()
    abstained = bool(found and found.get("abstained"))
    fused = bool(case.get("outputs"))
    return {
        "ingest": "done",
        "recover": "done" if (work / "recovery").exists() else ("skipped" if analysed else "ready"),
        "detect": "done" if analysed else "ready",
        "select": "done" if analysed else "locked",
        "fuse": "done" if fused else ("locked" if not analysed or abstained else "ready"),
        "confidence": "done" if case.get("maps_file") or "maps" in case else ("ready" if fused else "locked"),
        "report": "done" if case.get("report") else "ready",
    }


def chain_params(case: dict | None, selection: dict | None = None, recovery: dict | None = None) -> dict:
    """The parameters each step ran with, as short key/value dicts for monospace display."""
    if not case:
        return {k: {} for k, _ in CHAIN}
    config = (selection or {}).get("config", {})
    if isinstance(config, str):
        config = {}
    fused = {"method": "fusion-v1 (frozen)"}
    if case.get("fallback") is not None:
        fused["fallback"] = ", ".join(case["fallback"]) or "none"
    if case.get("frames_used") is not None:
        fused["frames_used"] = case["frames_used"]
    fused["generative"] = "on" if case.get("generative") else "off"
    return {
        "ingest": {"file": Path(case["video"]).name, "sha256": short_hash(case["sha256"]), "copy": "read-only"},
        "recover": ({"format": recovery["format"], "frames": f"{recovery['frames_recovered']}/"
                     f"{recovery['frames_expected']}", "gops_ok": recovery["gops_ok"]} if recovery
                    else {"run": "no"}),
        "detect": {"detector": "SCRFD buffalo_l", "track_mode": config.get("track_mode", "evidence")},
        "select": {"selector": "selector-v1 defaults", "k": config.get("k", 16),
                   "min_gap": config.get("min_gap", 3),
                   "selected": len((selection or {}).get("selected", []))},
        "fuse": fused,
        "confidence": {"map": "confidence-v0 combined",
                       "inferred_fraction": case.get("confidence_fraction", 0.25)},
        "report": {"file": Path(case["report"]).name if case.get("report") else "-"},
    }


def rail_state_css(states: dict[str, str]) -> str:
    """Per-option colour for the chain radio's state captions. The word is the caption itself, so
    the state is never colour alone; ``done`` is blue, ``ready`` full text, the others muted."""
    rules = "".join(
        f'.st-key-rail [role="radiogroup"] > div:nth-child({n}) [data-testid="stCaptionContainer"] p '
        f'{{color: {PALETTE[STATE_COLOUR[states[key]]]};}}\n' for n, (key, _) in enumerate(CHAIN, 1))
    return f"<style>\n{rules}</style>"


def params_text(params: dict) -> str:
    width = max((len(k) for k in params), default=0)
    return "\n".join(f"{k.ljust(width)} = {v}" for k, v in params.items())


def kv_table(rows: list[tuple[str, object]], helps: dict | None = None) -> str:
    """A two-column definition table; ``helps`` adds a hover title per key."""
    helps = helps or {}
    cells = "".join(
        f'<tr><td{" title=" + chr(34) + html.escape(helps[k]) + chr(34) if k in helps else ""}>'
        f'{html.escape(str(k))}</td><td>{html.escape(str(v))}</td></tr>' for k, v in rows)
    return f'<table class="ff-kv">{cells}</table>'


WRAP_COLUMNS = ("sha256", "parameters", "problem", "path")


def ledger_html(rows: list[dict], columns: tuple) -> str:
    head = "".join(f"<th>{html.escape(c)}</th>" for c in columns)
    body = "".join("<tr>" + "".join(
        f'<td{" class=" + chr(34) + "ff-wrap" + chr(34) if c in WRAP_COLUMNS else ""}>'
        f'{html.escape(str(r.get(c, "")))}</td>' for c in columns) + "</tr>" for r in rows)
    return f'<table class="ff-ledger"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def sort_rows(rows: list[dict], column: str, descending: bool = False) -> list[dict]:
    return sorted(rows, key=lambda r: (r.get(column) is None, r.get(column)), reverse=descending)


# ---------------------------------------------------------------- timeline
TIMELINE_ORDER = ("no face", "face", "rejected false face", "abstained")  # later outranks earlier
TIMELINE_STYLE = {  # (palette colour, bar height as a share of the track, pattern)
    "face": ("pass", 1.0, "solid"),
    "no face": ("muted", 0.25, "solid"),
    "rejected false face": ("stop", 0.6, "hatch"),
    "abstained": ("stop", 1.0, "cross"),
}
TIMELINE_LEGEND = ("face: full-height blue bar; no face: short grey bar; rejected false face: "
                   "half-height orange hatched bar; abstained: full-height orange cross-hatched bar; "
                   "white marks above: selected frames; wide white line with a triangle head: "
                   "current frame.")


def bin_labels(labels: list[str], bins: int) -> list[str]:
    """One label per bin; within a bin the most serious label wins (see TIMELINE_ORDER)."""
    if not labels:
        return []
    bins = max(1, min(bins, len(labels)))
    rank = {k: i for i, k in enumerate(TIMELINE_ORDER)}
    out = []
    for b in range(bins):
        part = labels[b * len(labels) // bins:max(b * len(labels) // bins + 1, (b + 1) * len(labels) // bins)]
        out.append(max(part, key=rank.get))
    return out


def axis_ticks(frames: int, fps: float, width: int, every_px: int = 120) -> list[tuple[int, str]]:
    """(x position, 'frame / seconds' label) at round frame numbers about ``every_px`` apart."""
    if frames <= 0:
        return []
    raw = frames * every_px / width
    step = next(s for s in (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 5000, 10000, 10**9)
                if s >= raw)
    return [(int(f * (width - 1) / max(frames - 1, 1)),
             f"{f}" + (f" / {f / fps:.1f}s" if fps else "")) for f in range(0, frames, step)]


def timeline_image(labels: list[str], selected: list[int], fps: float, width: int = 1200,
                   current: int | None = None) -> np.ndarray:
    """RGB strip: label by colour AND bar height AND pattern, selected-frame marks, frame/second axis."""
    track_top, track_h, marks_h, axis_h = 12, 44, 10, 26
    height = marks_h + track_top + track_h + axis_h
    image = np.zeros((height, width, 3), np.uint8)
    image[:] = _bgr("bg")
    base = marks_h + track_top + track_h
    cv2.line(image, (0, base), (width - 1, base), _bgr("rule"), 1)
    binned = bin_labels(labels, width)
    scale = width / max(len(binned), 1)
    for b, label in enumerate(binned):
        colour, share, pattern = TIMELINE_STYLE[label]
        x0, x1 = int(b * scale), max(int((b + 1) * scale) - 1, int(b * scale))
        top = base - int(track_h * share)
        cv2.rectangle(image, (x0, top), (x1, base - 1), _bgr(colour), -1)
        if pattern != "solid":
            for x in range(x0, x1 + 1):
                for y in range(top, base):
                    if (x + y) % 6 == 0 or (pattern == "cross" and (x - y) % 6 == 0):
                        image[y, x] = _bgr("bg")
    n = max(len(labels), 1)
    for index in selected:
        x = int(index * (width - 1) / max(n - 1, 1))
        cv2.line(image, (x, 1), (x, marks_h - 1), (255, 255, 255), 1)
    if current is not None and labels:
        # 3 px wide with a triangle head, kept inside the image: at frame 0 a 1 px line on the edge
        # under a selected-frame mark could not be seen (UI_REVIEW round 3).
        x = min(max(int(current * (width - 1) / max(n - 1, 1)), 1), width - 2)
        image[marks_h:base, x - 1:x + 2] = 255
        head = np.array([[x - 5, marks_h], [x + 5, marks_h], [x, marks_h + 7]], np.int32)
        cv2.fillPoly(image, [head], (255, 255, 255))
    for x, text in axis_ticks(len(labels), fps, width):
        cv2.line(image, (x, base), (x, base + 4), _bgr("muted"), 1)
        cv2.putText(image, text, (min(x + 3, width - 8 * len(text)), base + 18), cv2.FONT_HERSHEY_SIMPLEX,
                    0.38, _bgr("muted"), 1, cv2.LINE_AA)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------- viewer helpers
def viridis_map(combined: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """RGB: the confidence-v0 combined map in viridis (0 = observed, 1 = inferred); outside grey."""
    values = np.clip(combined, 0, 1)
    coloured = cv2.applyColorMap((values * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    coloured[~inside] = _bgr("surface")
    return cv2.cvtColor(coloured, cv2.COLOR_BGR2RGB)


def scale_bar(width: int = 360, height: int = 18) -> np.ndarray:
    """RGB viridis scale with end labels 'observed' and 'inferred' below it."""
    ramp = np.tile(np.linspace(0, 255, width).astype(np.uint8), (height, 1))
    bar = cv2.applyColorMap(ramp, cv2.COLORMAP_VIRIDIS)
    canvas = np.zeros((height + 22, width, 3), np.uint8)
    canvas[:] = _bgr("bg")
    canvas[:height] = bar
    for text, x in (("observed (trusted)", 0), ("inferred (least trusted)", width - 190)):
        cv2.putText(canvas, text, (x, height + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, _bgr("text"), 1,
                    cv2.LINE_AA)
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def zoom(image: np.ndarray, factor: float, cx: float = 0.5, cy: float = 0.5) -> np.ndarray:
    """Crop around (cx, cy) by ``factor`` and enlarge back with nearest neighbour (no smoothing)."""
    if factor <= 1:
        return image
    h, w = image.shape[:2]
    ch, cw = max(1, int(h / factor)), max(1, int(w / factor))
    y0 = int(np.clip(cy * h - ch / 2, 0, h - ch))
    x0 = int(np.clip(cx * w - cw / 2, 0, w - cw))
    return cv2.resize(image[y0:y0 + ch, x0:x0 + cw], (w, h), interpolation=cv2.INTER_NEAREST)


def unstamp(image: np.ndarray, ai: bool) -> np.ndarray:
    """The picture part of an exported (stamped) image, so it can be zoomed and stamped again."""
    return image[:image.shape[0] - BANNER_HEIGHT * (2 if ai else 1)]


def annotate(frame: np.ndarray, box: list[float] | None, label: str) -> np.ndarray:
    """A copy of ``frame`` with the detection box and its label word (an annotation, not evidence)."""
    out = frame.copy()
    if box:
        x1, y1, x2, y2 = (int(v) for v in box)
        colour = _bgr({"face": "pass", "rejected false face": "stop"}.get(label, "muted"))
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, 2)
        cv2.putText(out, label.upper(), (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2,
                    cv2.LINE_AA)
    return out


# ---------------------------------------------------------------- custody and cases
def custody_rows(entries: list[dict]) -> list[dict]:
    return [{"seq": e["seq"], "time (UTC)": e["timestamp"][:19].replace("T", " "), "step": e["step"],
             "role": e["role"], "file": Path(e["file"]).name if e["file"] else "",
             "sha256": e["sha256"] or "",
             "parameters": "; ".join(f"{k}={v}" for k, v in e["parameters"].items()),
             "commit": e["software"]["commit"][:10], "path": e["file"] or ""} for e in entries]


def filter_rows(rows: list[dict], steps=None, roles=None, text: str = "") -> list[dict]:
    text = text.strip().lower()
    return [r for r in rows if (not steps or r["step"] in steps) and (not roles or r["role"] in roles)
            and (not text or any(text in str(v).lower() for v in r.values()))]


def notes_for(entries: list[dict], step: str | None = None) -> list[dict]:
    return [e["parameters"] | {"time": e["timestamp"][:19].replace("T", " ")} for e in entries
            if e["step"] == "examiner_note" and (step is None or e["parameters"].get("step") == step)]


def list_cases(root: Path = PROJECT_ROOT) -> list[str]:
    folder = Path(root) / "outputs" / "cases"
    return sorted(p.name for p in folder.glob("*") if (p / "custody_log.jsonl").is_file()) \
        if folder.is_dir() else []


EVIDENCE_TITLES = {"export_anchor_bicubic": "Anchor frame (bicubic)", "export_anchor": "Anchor frame (bicubic)",
                   "export_denoised_anchor": "Denoised anchor", "export_denoised": "Denoised anchor",
                   "export_fusion_v1": "fusion-v1 result", "export_fusion": "fusion-v1 result"}


def reopen(case_id: str, root: Path = PROJECT_ROOT) -> dict:
    """Rebuild a case from its custody log (read only). Raises ValueError for a bad or unknown ID."""
    _, work = case_dirs(case_id, root)  # validates the ID: no path tricks from a URL
    log = CaseLog(work / "custody_log.jsonl")
    entries = log.entries()
    opened = next((e for e in entries if e["step"] == "case_opened"), None)
    ingest = next((e for e in entries if e["step"] == "ingest"), None)
    if not opened or not ingest:
        raise ValueError(f"no case {case_id!r} with a custody log")
    case = {**{k: opened["parameters"].get(k, "") for k in ("case_id", "examiner", "notes")},
            "video": Path(ingest["file"]), "sha256": ingest["sha256"], "work": work,
            "log": log.path, "exports": [], "outputs": {}}
    for e in entries:
        file = Path(e["file"]) if e["file"] else None
        if e["step"] == "confidence_maps" and file and file.is_file():
            case["maps_file"] = file
        if e["role"] != "export" or not file or file.suffix != ".png" or not file.is_file():
            continue
        ai = AI_GENERATED in e["parameters"].get("watermark", [])
        title = EVIDENCE_TITLES.get(e["step"]) or (f"{e['step'][7:]} (generative)" if ai else None)
        case["exports"].append((title or e["step"].removeprefix("export_").replace("_", " "), file))
        if title:
            case["outputs"][title] = file
            if "fallback" in e["parameters"]:
                case["fallback"] = e["parameters"]["fallback"]
            if "frames_used" in e["parameters"]:
                case["frames_used"] = e["parameters"]["frames_used"]
        if e["step"] == "export_confidence":
            case["confidence_exported"] = True
        if e["step"] == "export_contact_sheet":  # reuse it: reopening must not export a new one
            case["contact_sheet"] = file
        if ai:
            case["generative"] = True
    reports = [e for e in entries if e["step"] == "report" and e["file"]]
    if reports:
        case["report"] = Path(reports[-1]["file"])
    recovered = work / "recovery" / "recovered.h264"
    if recovered.is_file():
        case["analysis_source"] = recovered
    return case


def snapshot(case: dict, params: dict, states: dict, log: CaseLog, stamp: str) -> Path:
    """Write the current chain (parameters and states) to snapshots/ (never overwritten) and log it."""
    path = Path(case["work"]) / "snapshots" / f"snapshot_{stamp}.json"
    if path.exists():
        raise FileExistsError(f"{path} exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"case_id": case["case_id"], "evidence_sha256": case["sha256"],
                                "states": states, "parameters": params}, indent=2, default=str),
                    encoding="utf-8")
    log.record("snapshot", path, role="output", parameters={"steps": list(states)})
    return path
