"""Score every face, follow it across frames and pick the best K frames.

Nothing is skipped silently: every frame gets a row with a decision and, without a face, a reason.
"""

from collections.abc import Iterable

import numpy as np

from forensiface.detect.track import IoUTracker
from forensiface.select.quality import (
    DEFAULT_GATES,
    DEFAULT_WEIGHTS,
    GATE_NAMES,
    RAW_NAMES,
    gate_values,
    quality_metrics,
    weighted_sum,
)
from forensiface.select.reject import (
    CHECK_FIELDS,
    merge_tracks,
    run_identity_check,
    run_shape_checks,
)

TRACK_MODES = ("evidence", "longest", "quality")
ABSTAIN_MESSAGE = "insufficient evidence: no reliable face"
BBOX_FIELDS = ("x1", "y1", "x2", "y2")
FACE_FIELDS = (
    "track_id", "iou_track_id", *BBOX_FIELDS, *DEFAULT_WEIGHTS, *RAW_NAMES, "weighted_sum", *GATE_NAMES, "score",
    *CHECK_FIELDS,
)
ROW_FIELDS = (
    "source_index", "index", "has_face", "n_faces", *FACE_FIELDS, "selected", "decision", "reason",
)


def is_black(frame: np.ndarray) -> bool:
    return bool(frame.mean() < 5 and frame.std() < 5)


def detect_faces(
    frames: Iterable[np.ndarray],
    detector,
    weights: dict = DEFAULT_WEIGHTS,
    tracker: IoUTracker | None = None,
    gates: dict = DEFAULT_GATES,
) -> tuple[list[dict], list[dict]]:
    """Detect, track, score and check. Returns (one record per frame, one record per face)."""
    tracker = tracker or IoUTracker()
    per_frame, faces = [], []
    for index, frame in enumerate(frames):
        detections, reason = [], ""
        if is_black(frame):
            reason = "black_frame"
        else:
            try:
                detections = detector.detect(frame)
            except Exception as error:  # recorded per frame, never swallowed
                reason = f"detector_failed: {type(error).__name__}: {error}"
        if not detections and not reason:
            reason = "no_detection"
        ids = tracker.update(index, [d.bbox for d in detections])
        per_frame.append({"index": index, "n_faces": len(detections), "reason": reason})
        for track_id, found in zip(ids, detections, strict=True):
            metrics = quality_metrics(
                frame, found.bbox, found.score, found.landmarks, found.embedding)
            total, gated = weighted_sum(metrics, weights), gate_values(metrics, gates)
            faces.append({
                "index": index,
                "track_id": track_id,
                **dict(zip(BBOX_FIELDS, (float(v) for v in found.bbox), strict=True)),
                **metrics,
                "weighted_sum": total,
                **gated,
                "score": total * gated["gate"],
                "landmarks": np.asarray(found.landmarks, dtype=float),
                "embedding": found.embedding,
            })
    settings = {**DEFAULT_GATES, **gates}
    run_shape_checks(faces, settings)  # motion is judged within the unmerged tracks
    merge_tracks(faces, settings["merge_cosine"])
    run_identity_check(faces, settings)
    return per_frame, faces


def accepted(faces: list[dict]) -> list[dict]:
    """Faces that were not rejected as false."""
    return [f for f in faces if not f.get("rejected_reason")]


def summarise_tracks(faces: list[dict]) -> dict[int, dict]:
    tracks: dict[int, dict] = {}
    for face in faces:
        track = tracks.setdefault(face["track_id"], {"frames": 0, "total_score": 0.0})
        track["frames"] += 1
        track["total_score"] += face["score"]
    return tracks


def main_track(
    faces: list[dict],
    mode: str = "evidence",
    min_det_score: float = DEFAULT_GATES["min_evidence_det_score"],
) -> int | None:
    """The identity to select from. Ties: the earliest.

    ``evidence``: most total quality from detections at or above ``min_det_score``, so many weak
    detections do not outweigh a few confident ones. ``longest``: most frames. ``quality``: most
    total quality from all detections.
    """
    if mode not in TRACK_MODES:
        raise ValueError(f"track mode must be one of {TRACK_MODES}")
    usable = accepted(faces)
    tracks = summarise_tracks(usable)
    if mode == "evidence":
        strong = summarise_tracks([f for f in usable if f["det_score"] >= min_det_score])
        for track, totals in tracks.items():
            totals["evidence"] = strong.get(track, {}).get("total_score", 0.0)
    order = {"evidence": ("evidence", "total_score"), "longest": ("frames", "total_score"),
             "quality": ("total_score", "frames")}[mode]
    return max(tracks, key=lambda t: (*(tracks[t][name] for name in order), -t), default=None)


def reliable_frames(faces: list[dict], track: int | None, gates: dict) -> int:
    """Frames where the identity's face passes every check and both evidence floors."""
    return len({
        f["index"] for f in accepted(faces)
        if f["track_id"] == track
        and f["det_score"] >= gates["min_evidence_det_score"]
        and f["score"] >= gates["min_evidence_score"]
    })


def pick_best(
    candidates: list[tuple[int, float]], k: int, min_gap: int, gated: dict[int, float] | None = None
) -> dict[int, str]:
    """Greedy best-first pick over (position, score), keeping picks ``min_gap`` frames apart.

    ``gated`` maps gated-out positions to their weighted sum. They are only picked when fewer
    than ``k`` candidates survive the gates, after all survivors, best weighted sum first.
    Returns the decision for every candidate position. Fewer than ``k`` may be selected.
    """
    if k < 1 or min_gap < 1:
        raise ValueError("k and min_gap must be at least 1")
    chosen: list[int] = []
    decisions: dict[int, str] = {}
    gated = gated or {}
    fill_with_gated = len(candidates) - len(gated) < k
    order = sorted(candidates, key=lambda c: (c[0] in gated, -gated.get(c[0], c[1]), c[0]))
    for position, _ in order:
        near = next((c for c in chosen if abs(position - c) < min_gap), None)
        if position in gated and not fill_with_gated:
            decisions[position] = "gated_out"
        elif near is not None:
            decisions[position] = f"too_close_to_selected_source_frame_{near}"
        elif len(chosen) >= k:
            decisions[position] = "ranked_below_top_k"
        else:
            chosen.append(position)
            decisions[position] = "selected_despite_gate" if position in gated else "selected"
    return decisions


def build_rows(
    per_frame: list[dict],
    faces: list[dict],
    track: int | None,
    k: int,
    min_gap: int,
    source_indices: list[int],
    dropped: Iterable[int] = (),
    abstain: bool = False,
) -> list[dict]:
    """One row per source frame. Frame distance is measured in source (real time) indices.

    With ``abstain`` nothing is selected, however good a single frame looks.
    """
    by_frame: dict[int, list[dict]] = {}
    for face in faces:
        by_frame.setdefault(face["index"], []).append(face)
    on_track = [(source_indices[f["index"]], f) for f in accepted(faces)
                if f["track_id"] == track]
    decisions = pick_best(
        [(source, f["score"]) for source, f in on_track], k, min_gap,
        {source: f["weighted_sum"] for source, f in on_track if f["gate"] == 0},
    )
    if abstain:
        decisions = dict.fromkeys(decisions, "insufficient_evidence")

    rows = []
    for record in per_frame:
        source = source_indices[record["index"]]
        row = dict.fromkeys(ROW_FIELDS, "")
        row.update(source_index=source, index=record["index"], n_faces=record["n_faces"],
                   has_face="no", selected="no", decision="no_face", reason=record["reason"])
        found = by_frame.get(record["index"])
        if found:
            # the main-track face if present, otherwise the best other one; rejected faces last
            face = max(found, key=lambda f: (
                not f["rejected_reason"], f["track_id"] == track, f["score"]))
            row.update({name: face[name] for name in FACE_FIELDS}, has_face="yes")
            if face["rejected_reason"]:
                row.update(decision="rejected_false_face", reason=face["rejected_reason"])
            elif face["track_id"] == track:
                row["decision"] = decisions[source]
            else:
                row["decision"] = "not_main_track"
            row["selected"] = "yes" if row["decision"].startswith("selected") else "no"
        rows.append(row)
    for source in dropped:
        row = dict.fromkeys(ROW_FIELDS, "")
        row.update(source_index=source, n_faces=0, has_face="no", selected="no",
                   decision="no_face", reason="frame_dropped")
        rows.append(row)
    return sorted(rows, key=lambda row: row["source_index"])
