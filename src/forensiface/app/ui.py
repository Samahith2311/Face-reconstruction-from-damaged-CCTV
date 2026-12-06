"""Presentation helpers for the dashboard. Pure functions (no Streamlit), so they can be tested.

Every status is given as an icon, a word and a colour together: never colour alone.
"""

import html
from pathlib import Path

from forensiface.app.custody import CaseLog
from forensiface.app.evidence import case_dirs
from forensiface.app.watermark import AI_GENERATED, ENHANCED
from forensiface.detect.detector import PROJECT_ROOT

STEPS = (("case", "Case"), ("recover", "Recover"), ("analysis", "Analysis"),
         ("evidence", "Evidence output"), ("confidence", "Confidence"), ("demo", "Demo"),
         ("custody", "Custody"), ("report", "Report"))
WORKFLOW = ("case", "recover", "analysis", "evidence", "confidence", "custody", "report")
ORIGINAL = "ORIGINAL - cropped from the evidence, not enhanced"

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

CSS = """<style>
.block-container {padding-top: 1.25rem; max-width: 1440px;}
h1, h2, h3 {letter-spacing: .01em;}
.ff-banner {display: flex; gap: .8rem; align-items: flex-start; border: 1px solid;
  border-left-width: 6px; border-radius: 6px; padding: .8rem 1rem; margin: .4rem 0 1rem;}
.ff-banner svg {width: 28px; height: 28px; flex: none; margin-top: 2px;}
.ff-banner-title {font-weight: 700; font-size: 1.15rem; letter-spacing: .03em;}
.ff-banner-body {margin-top: .2rem; line-height: 1.45;}
.ff-ok {background: #052E1C; border-color: #22C55E; color: #BBF7D0;}
.ff-stop, .ff-ai {background: #3B0A0A; border-color: #EF4444; color: #FECACA;}
.ff-warn {background: #3A2A05; border-color: #F59E0B; color: #FDE68A;}
.ff-info {background: #192134; border-color: #5B5FEF; color: #E2E8F0;}
.ff-tag {display: inline-block; border: 1px solid #94A3B8; color: #E2E8F0; font-size: .8rem;
  font-weight: 700; letter-spacing: .03em; padding: .15rem .5rem; border-radius: 4px;
  margin: .2rem 0 .4rem;}
.ff-tag-original {border-color: #22C55E; color: #BBF7D0;}
.ff-step {display: flex; justify-content: space-between; padding: .3rem .5rem; border-radius: 4px;
  margin: 1px 0; font-size: .92rem;}
.ff-step-current {background: #192134; outline: 1px solid #5B5FEF;}
.ff-step-state {color: #94A3B8; font-size: .8rem;}
.ff-mono {font-family: ui-monospace, Consolas, monospace; font-size: .85rem; word-break: break-all;}
*:focus-visible {outline: 2px solid #A5B4FC !important; outline-offset: 2px;}
@media (prefers-reduced-motion: reduce) {* {transition: none !important; animation: none !important;}}
</style>"""


def short_hash(digest: str | None, head: int = 12, tail: int = 4) -> str:
    """'96d2f834b7a0...4c1e' for display; the full value is always shown next to it for copying."""
    if not digest:
        return "none"
    return digest if len(digest) <= head + tail + 3 else f"{digest[:head]}...{digest[-tail:]}"


def banner(kind: str, title: str, body: str = "") -> str:
    """Escaped HTML for a status panel: icon + PREFIX word + title + body, with an ARIA role."""
    role = "alert" if kind in ("stop", "ai") else "status"
    text = f"{PREFIX[kind]}: {title}" if not title.startswith(PREFIX[kind]) else title
    extra = f'<div class="ff-banner-body">{html.escape(body)}</div>' if body else ""
    return (f'<div class="ff-banner ff-{kind}" role="{role}">{ICONS[kind]}<div>'
            f'<div class="ff-banner-title">{html.escape(text)}</div>{extra}</div></div>')


def tag(text: str, original: bool = False) -> str:
    return f'<div class="ff-tag{" ff-tag-original" if original else ""}" role="note">{html.escape(text)}</div>'


def image_labels(ai: bool) -> list[str]:
    """HTML shown next to an enhanced image: the ENHANCED tag, and for AI output a red panel."""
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


def integrity(result: dict | None) -> tuple[str, str, str]:
    if result is None:
        return "info", "INTEGRITY NOT CHECKED", "Press Verify integrity to re-hash every logged file."
    if result["ok"]:
        return ("ok", "INTEGRITY VERIFIED", f"{result['files_checked']} files re-hashed, all match; "
                f"{result['entries']} log entries, chain intact.")
    return ("stop", "INTEGRITY FAILED", f"{len(result['problems'])} problem(s): a logged file changed "
            "or is missing, or the log itself was edited.")


def fallback(reasons: list | None, used: int | None = None, available: int | None = None):
    if reasons is None:
        return "info", "FUSION STATUS UNKNOWN", "Build the evidence output to see whether fusion fell back."
    if reasons:
        return ("warn", "FUSION FELL BACK TO ONE FRAME", "Checks failed: " + ", ".join(reasons) +
                ". The result is a bicubic enlargement of a single damaged frame.")
    return "ok", "FUSION COMBINED FRAMES", f"fusion-v1 used {used} of {available} selected frames."


def step_states(case: dict | None) -> dict[str, str]:
    """A word per step: done, ready, optional, locked (never shown by colour alone)."""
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
        name = dict(STEPS)[key]
        css = " ff-step-current" if key == current else ""
        rows.append(f'<div class="ff-step{css}"><span>{number}. {html.escape(name)}</span>'
                    f'<span class="ff-step-state">{states[key]}</span></div>')
    return '<nav aria-label="Case workflow">' + "".join(rows) + "</nav>"


def custody_rows(entries: list[dict]) -> list[dict]:
    return [{"seq": e["seq"], "time (UTC)": e["timestamp"][:19].replace("T", " "), "step": e["step"],
             "role": e["role"], "file": Path(e["file"]).name if e["file"] else "",
             "sha256": e["sha256"] or "", "parameters": str(e["parameters"]) if e["parameters"] else "",
             "commit": e["software"]["commit"][:10], "path": e["file"] or ""} for e in entries]


def filter_rows(rows: list[dict], steps=None, roles=None, text: str = "") -> list[dict]:
    text = text.strip().lower()
    return [r for r in rows if (not steps or r["step"] in steps) and (not roles or r["role"] in roles)
            and (not text or any(text in str(v).lower() for v in r.values()))]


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
        if e["role"] != "export" or not file or file.suffix != ".png" or not file.is_file():
            continue
        ai = AI_GENERATED in e["parameters"].get("watermark", [])
        title = EVIDENCE_TITLES.get(e["step"]) or (f"{e['step'][7:]} (generative)" if ai else None)
        case["exports"].append((title or e["step"].removeprefix("export_").replace("_", " "), file))
        if title:
            case["outputs"][title] = file
            if "fallback" in e["parameters"]:
                case["fallback"] = e["parameters"]["fallback"]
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
