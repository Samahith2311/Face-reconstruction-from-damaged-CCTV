"""HTML report of a case. PDF is not produced: no PDF library is installed (print the HTML to PDF)."""

import base64
import html
from datetime import datetime, timezone
from pathlib import Path

from forensiface.app.custody import CaseLog
from forensiface.app.watermark import AI_GENERATED, ENHANCED

SENTENCE = "Not sufficient for identification without expert review."
INSUFFICIENT = "INSUFFICIENT EVIDENCE: no reliable face. No enhanced image was produced."
LIMITATIONS = (
    "Developed and tested on a single clip of one person; there is no evidence yet that it works "
    "on other people or other footage.",
    "Selector thresholds, fusion fallback checks and fusion weights were tuned on that "
    "development data.",
    "Generative restorers (GFPGAN, CodeFormer) can change identity: their output can look "
    "convincing and belong to another person.",
    "Fusion-v1 falls back to a single frame in most development runs, so most outputs are a "
    "bicubic enlargement of one damaged frame.",
    "The confidence map ranks pixels by disagreement between frames and restorers; it is not a "
    "probability that a pixel is correct.",
    "The custody log is tamper-evident, not tamper-proof: cutting lines off its end cannot be "
    "detected without the head hash printed in this report.",
)


def _e(value) -> str:
    return html.escape(str(value))


def _image(path: Path, title: str) -> str:
    data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return (f"<figure><img alt='{_e(title)}' src='data:image/png;base64,{data}' "
            f"style='max-width:100%'><figcaption>{_e(title)}</figcaption></figure>")


def build_report(case: dict, log: CaseLog, results: dict, images: list[tuple[str, Path]],
                 out_dir: Path) -> Path:
    """Write ``report_<UTC time>.html`` (never overwritten) and log it.

    ``case``: case_id, examiner, notes. ``results``: abstained (bool), verdict, stats, fallback
    (list of reasons or None), generative (bool), confidence_fraction (float or None), parameters,
    best_frame (text such as "best frame #219 (score 0.720)", or None).
    ``images`` are files already exported with a watermark.
    """
    entries, check = log.entries(), log.verify()
    version = entries[-1]["software"] if entries else {}
    files = [e for e in entries if e["file"]]
    notes = []
    if results.get("abstained"):
        notes.append(INSUFFICIENT)
    elif results.get("fallback"):
        notes.append("Fusion-v1 fell back to the single anchor frame ("
                     + ", ".join(results["fallback"]) + "); the result is a bicubic enlargement "
                     "of one damaged frame.")
    elif results.get("fallback") == []:
        notes.append("Fusion-v1 combined several frames; no fallback was needed.")
    if results.get("generative"):
        notes.append(f"{AI_GENERATED}. Generative restorers were enabled; their output is "
                     "invented detail and is stamped as such.")
    if results.get("confidence_fraction") is not None:
        notes.append(f"Confidence map: the least trusted {results['confidence_fraction']:.0%} of "
                     "face pixels are marked inferred (desaturated, hatched).")
    rows = "".join(f"<tr><td>{e['seq']}</td><td>{_e(e['timestamp'])}</td><td>{_e(e['step'])}</td>"
                   f"<td>{_e(e['file'])}</td><td><code>{_e(e['sha256'])}</code></td></tr>"
                   for e in files)
    steps = "".join(f"<tr><td>{_e(e['step'])}</td><td><code>{_e(e['parameters'])}</code></td></tr>"
                    for e in entries if e["parameters"])
    page = f"""<!DOCTYPE html><html><head><meta charset='utf-8'><title>Case {_e(case['case_id'])}</title>
<style>body{{font-family:sans-serif;max-width:60em;margin:2em auto}}td,th{{border:1px solid #888;
padding:2px 6px;font-size:90%;word-break:break-all}}table{{border-collapse:collapse}}
.warn{{border:3px solid #b00;padding:.5em;margin:1em 0;font-weight:bold}}</style></head><body>
<h1>Forensic enhancement report: case {_e(case['case_id'])}</h1>
<p class='warn'>{_e(ENHANCED)}. {_e(SENTENCE)}</p>
<h2>Case</h2><p>Examiner: {_e(case['examiner'])}<br>Notes: {_e(case.get('notes', ''))}<br>
Report written: {_e(datetime.now(timezone.utc).isoformat())}</p>
<h2>Statements</h2>{''.join(f"<p class='warn'>{_e(n)}</p>" for n in notes)}
<h2>Results</h2><p>{_e(results.get('verdict', ''))}</p>
{f"<p>Selector ranking: {_e(results['best_frame'])}</p>" if results.get('best_frame') else ''}<pre>{_e(results.get('stats', {}))}</pre>
<h2>Methods and versions</h2><p>Frozen: selector-v1, fusion-v1, confidence-v0. Software commit
<code>{_e(version.get('commit', 'unknown'))}</code>, tags {_e(version.get('tags', []))},
frozen tags {_e(version.get('frozen', {}))}, uncommitted changes:
{_e(version.get('uncommitted_changes', 'unknown'))}.</p>
<h2>Parameters</h2><table>{steps}</table>
<h2>Files and SHA-256</h2><table><tr><th>#</th><th>time (UTC)</th><th>step</th><th>file</th>
<th>sha256</th></tr>{rows}</table>
<p>Integrity check when this report was written: {'OK' if check['ok'] else 'FAILED'};
{check['entries']} log entries; log head hash <code>{_e(check['head'])}</code>.
{_e('; '.join(check['problems']))}</p>
<h2>Images</h2>{''.join(_image(p, t) for t, p in images)}
<h2>Known limitations</h2><ul>{''.join(f'<li>{_e(x)}</li>' for x in LIMITATIONS)}</ul>
<p class='warn'>{_e(SENTENCE)}</p></body></html>"""
    out = Path(out_dir) / f"report_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    log.record("report", out, role="export", parameters={"images": [t for t, _ in images]})
    return out
