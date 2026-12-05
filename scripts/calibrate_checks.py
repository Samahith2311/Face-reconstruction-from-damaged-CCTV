"""Calibrate the false-face check thresholds on a CLEAN video, and report on nothing else.

    python scripts/calibrate_checks.py --video data/raw/clip.mp4

Every detection on the clean video is taken to be a real face. Rule, fixed in advance: a threshold
that rejects at most --per-threshold of those faces is kept; otherwise it is loosened just far
enough. It is never tightened. Nothing is written; edit the defaults or pass a --config file.

    python scripts/calibrate_checks.py --identity-runs outputs/<medium run>/ outputs/<severe run>/

The identity threshold alone is set from evaluated damaged runs instead: the 1st percentile of the
cosine among REAL faces, those with IoU >= 0.3 against a clean-frame face. This uses ground-truth
labels, so it only calibrates; check it on footage that was not used here.
"""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from forensiface.select.quality import DEFAULT_GATES
from forensiface.select.reject import MAX_HISTORY_GAP, merge_tracks, run_identity_check, \
    run_shape_checks

# no check can fail with these, so every face's raw value is measured with a full history
OPEN = {"max_nose_above_eyes": 1e9, "min_eye_ratio": 0.0, "max_eye_ratio": 1e9,
        "max_centre_jump": 1e9, "max_size_change": 1e9, "min_track_cosine": 0.0,
        "max_noise_sigma": 1e9}
# threshold: True if larger values are worse
THRESHOLDS = {"max_nose_above_eyes": True, "min_eye_ratio": False, "max_eye_ratio": True,
              "max_centre_jump": True, "max_size_change": True, "min_track_cosine": False}


def recheck(faces: list[dict], gates: dict) -> None:
    """Run the three checks again on faces that detect_faces has already processed."""
    for face in faces:
        face["track_id"] = face.get("iou_track_id", face["track_id"])
    run_shape_checks(faces, gates)
    merge_tracks(faces, gates["merge_cosine"])
    run_identity_check(faces, gates)


def check_values(faces: list[dict]) -> dict[str, list[float]]:
    """Per threshold, the value of every face in the units the threshold uses."""
    recheck(faces, {**DEFAULT_GATES, **OPEN})
    values: dict[str, list[float]] = {name: [] for name in THRESHOLDS}
    previous: dict[int, int] = {}
    for face in faces:  # in frame order
        if face["nose_height"] != "":
            values["max_nose_above_eyes"].append(max(0.0, -face["nose_height"]))
        values["min_eye_ratio"].append(face["eye_bbox_ratio"])
        values["max_eye_ratio"].append(face["eye_bbox_ratio"])
        if face["centre_jump"] != "":
            gap = face["index"] - previous[face["iou_track_id"]]
            values["max_centre_jump"].append(face["centre_jump"])
            # the size limit grows with the frame gap: 1 + (limit - 1) * gap
            values["max_size_change"].append(1 + (face["size_change"] - 1) / min(gap, MAX_HISTORY_GAP))
        previous[face["iou_track_id"]] = face["index"]
        if face["track_cosine"] != "":
            values["min_track_cosine"].append(face["track_cosine"])
    return values


def calibrate(faces: list[dict], gates: dict, per_threshold: float) -> dict:
    """New thresholds for ``gates`` so each rejects at most ``per_threshold`` of the clean faces."""
    allowed = int(per_threshold * len(faces))
    chosen = {}
    for name, values in check_values(faces).items():
        sign = 1 if THRESHOLDS[name] else -1
        badness = np.sort(sign * np.asarray(values, dtype=float))[::-1]
        current = gates[name]
        if len(badness) <= allowed or np.sum(badness > sign * current) <= allowed:
            chosen[name] = current
        else:  # round towards the permissive side
            chosen[name] = float(sign * np.ceil(badness[allowed] * 100) / 100)
    return chosen


def run_cosines(run: Path) -> tuple[list[float], list[float]]:
    """(real, false) track cosines of one evaluated run, by its "matches_clean" label."""
    real, false = [], []
    with open(run / "faces.csv", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if not row.get("matches_clean"):
                raise ValueError(f"{run}: faces.csv has no ground-truth labels")
            if row["track_cosine"]:
                (real if int(row["matches_clean"]) else false).append(float(row["track_cosine"]))
    return real, false


def identity_threshold(runs: list[Path], percentile: float = 1.0) -> dict:
    """The threshold, and how many real and false faces it and the current one would reject."""
    cosines = [run_cosines(run) for run in runs]
    real = [v for r, _ in cosines for v in r]
    if not real:
        raise ValueError("no real face with a cosine in these runs")
    false = [v for _, f in cosines for v in f]
    # rounded down, so rounding never rejects one more
    threshold = float(np.floor(np.percentile(real, percentile) * 1000) / 1000)
    return {
        "real": len(real), "false": len(false), "threshold": threshold,
        "rejected": {
            name: (sum(v < limit for v in real), sum(v < limit for v in false))
            for name, limit in (("current", DEFAULT_GATES["min_track_cosine"]),
                                ("calibrated", threshold))
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", help="clean video, never a damaged one")
    source.add_argument("--identity-runs", nargs="+", type=Path,
                        help="evaluated damaged runs, for the identity threshold only")
    parser.add_argument("--per-threshold", type=float, default=0.005)
    args = parser.parse_args()

    if args.identity_runs:
        try:
            result = identity_threshold(args.identity_runs)
        except (ValueError, OSError) as error:
            sys.exit(f"error: {error}")
        print(f"real faces {result['real']}, false faces {result['false']}")
        print(f"min_track_cosine, 1st percentile of real faces: {result['threshold']}"
              f"   (current {DEFAULT_GATES['min_track_cosine']})")
        for name, (real, false) in result["rejected"].items():
            print(f"{name}: rejects {real} real and {false} false faces")
        return

    # imported late so --help stays quick
    from forensiface.detect.detector import FaceDetector
    from forensiface.select.selector import detect_faces
    from forensiface.utils.io import read_frames

    _, faces = detect_faces(read_frames(args.video), FaceDetector())
    if not faces:
        sys.exit("error: no face found in the video")
    chosen = calibrate(faces, DEFAULT_GATES, args.per_threshold)
    print(f"clean faces: {len(faces)}; allowed per threshold: "
          f"{int(args.per_threshold * len(faces))}")
    for label, gates in (("current", DEFAULT_GATES), ("calibrated", {**DEFAULT_GATES, **chosen})):
        recheck(faces, gates)
        reasons = Counter(f["rejected_reason"] for f in faces if f["rejected_reason"])
        total = sum(reasons.values())
        print(f"{label}: false rejections {total}/{len(faces)} = {total / len(faces):.2%} "
              f"{dict(reasons)}")
    for name, value in chosen.items():
        print(f"  {name}: {value}   (current {DEFAULT_GATES[name]})")
    scores = [f["det_score"] for f in faces]
    print(f"detector score, 2nd percentile of clean faces: {np.percentile(scores, 2):.3f}")


if __name__ == "__main__":
    main()
