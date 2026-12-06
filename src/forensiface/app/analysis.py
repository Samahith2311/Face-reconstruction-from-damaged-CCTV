"""Analysis step: run the frozen selector (selector-v1, default settings) and read its result."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from forensiface.app.custody import CaseLog
from forensiface.detect.detector import PROJECT_ROOT

DEFAULT_K = 16
INSUFFICIENT = "INSUFFICIENT EVIDENCE: no reliable face"
CATEGORIES = ("face", "no face", "rejected false face", "abstained")
COLOURS = {"face": (60, 170, 60), "no face": (130, 130, 130),
           "rejected false face": (30, 140, 230), "abstained": (40, 40, 200)}  # BGR
LOGGED = ("selection.json", "frame_scores.csv", "faces.csv")


class AnalysisError(RuntimeError):
    pass


def run_selection(video: Path, out_dir: Path, log: CaseLog, k: int = DEFAULT_K) -> Path:
    """scripts/select_frames.py with its defaults, as its own process. ``out_dir`` must not exist."""
    command = [sys.executable, str(PROJECT_ROOT / "scripts" / "select_frames.py"),
               "--video", str(video), "--out", str(out_dir), "--k", str(k)]
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode:
        tail = (done.stderr or done.stdout).strip().splitlines()
        raise AnalysisError(f"selection failed: {tail[-1] if tail else 'no message'}")
    for name in LOGGED:
        log.record("selection", out_dir / name, parameters={"k": k, "settings": "selector-v1 defaults"})
    return out_dir


def _read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def categories(rows: list[dict], abstained: bool) -> list[str]:
    """One label per frame: face, no face, rejected false face, or abstained for all of them."""
    if abstained:
        return ["abstained"] * len(rows)
    return ["rejected false face" if r.get("rejected_reason") else
            "face" if r.get("has_face") == "yes" else "no face" for r in rows]


def load_analysis(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    selection = json.loads((run_dir / "selection.json").read_text(encoding="utf-8"))
    rows = _read(run_dir / "frame_scores.csv")
    abstained = bool(selection["abstained"])
    labels = categories(rows, abstained)
    return {
        "abstained": abstained,
        "verdict": INSUFFICIENT if abstained else selection.get("verdict", ""),
        "labels": labels,
        "counts": {c: labels.count(c) for c in CATEGORIES},
        "stats": {"frames_total": selection.get("frames_total"),
                  "frames_with_face": selection.get("frames_with_face"),
                  "reliable_frames": selection.get("reliable_frames"),
                  "selected": len(selection.get("selected", [])),
                  "rejected_false_faces": selection.get("rejected_false_faces", {}),
                  "no_face_reasons": selection.get("no_face_reasons", {}),
                  "detector": str(selection.get("detector", ""))[:120]},
        "contact_sheet": None if abstained else run_dir / "contact_sheet.png",
    }


def timeline_image(labels: list[str], width: int = 900, height: int = 36) -> np.ndarray:
    """A colour strip, one column per slice of the video (a rejected face outranks a face)."""
    strip = np.zeros((height, width, 3), np.uint8)
    if not labels:
        return strip
    order = {c: i for i, c in enumerate(("no face", "face", "rejected false face", "abstained"))}
    for x in range(width):
        part = labels[x * len(labels) // width:max(x * len(labels) // width + 1,
                                                    (x + 1) * len(labels) // width)]
        strip[:, x] = COLOURS[max(part, key=order.get)]
    return cv2.cvtColor(strip, cv2.COLOR_BGR2RGB)
