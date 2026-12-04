"""Run best-frame selection on a video: outputs, chain of custody, ground-truth evaluation."""

import csv
import json
from collections import Counter
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import spearmanr

from forensiface.detect.track import IoUTracker, iou
from forensiface.select.quality import (
    CONSTANTS,
    CORRUPTION_GATE_START,
    DEFAULT_GATES,
    DEFAULT_WEIGHTS,
    crop_box,
    laplacian_variance,
)
from forensiface.select.selector import (
    FACE_FIELDS,
    ROW_FIELDS,
    TRACK_MODES,
    accepted,
    build_rows,
    detect_faces,
    main_track,
    summarise_tracks,
)
from forensiface.utils.align import align_face
from forensiface.utils.custody import CustodyLog, sha256_file
from forensiface.utils.io import read_frames, save_png

EVAL_IOU_THRESHOLD = 0.3
_PACKAGES = ("torch", "numpy", "opencv-python", "scipy", "insightface", "onnxruntime-gpu")


def read_png(path: Path) -> np.ndarray:
    frame = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"cannot read image: {path}")
    return frame


def load_damage_metadata(video: Path) -> dict | None:
    """The simulator's metadata.json for this video, verified against the video's hash."""
    path = video.parent / "metadata.json"
    if not path.is_file():
        return None
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if metadata.get("output_file") != video.name:
        return None
    if metadata["output_sha256"] != sha256_file(video):
        raise ValueError(f"{video} does not match the SHA-256 recorded in {path}")
    return metadata


def evaluate(
    video: Path,
    clean_files: list[Path],
    damaged_faces: list[dict],
    clean_faces: list[dict],
    selected_track: int | None,
    selected: set[tuple[int, int]] = frozenset(),
    track_mode: str = "longest",
) -> dict:
    """Compare damaged-frame detections and scores with the aligned clean frames.

    The reference is the detector's own output on the clean frames, not hand labels. Every clean
    face counts for recall, whatever its track. Rejected faces never count as found.
    ``selected`` holds (frame index, track id) of the selected faces.
    """

    def box(face: dict) -> list[float]:
        return [face[name] for name in ("x1", "y1", "x2", "y2")]

    def by_index(faces: list[dict]) -> dict[int, list[dict]]:
        frames: dict[int, list[dict]] = {}
        for face in faces:
            frames.setdefault(face["index"], []).append(face)
        return frames

    def best_match(truth: dict, faces: list[dict]) -> tuple[float, dict | None]:
        overlaps = [(iou(box(truth), box(f)), f) for f in faces]
        overlap, face = max(overlaps, key=lambda o: o[0], default=(0.0, None))
        return (overlap, face) if overlap >= EVAL_IOU_THRESHOLD else (0.0, None)

    truth, found, usable = by_index(clean_faces), by_index(damaged_faces), accepted(damaged_faces)
    kept = by_index(usable)
    on_track = by_index([f for f in usable if f["track_id"] == selected_track])
    # the old definition: only the main unmerged track of the clean video
    unmerged = [{"track_id": f["iou_track_id"], "score": f["score"]} for f in clean_faces]
    single = main_track(unmerged, track_mode)

    def recall(frames: dict, references: list[dict]) -> float | None:
        hits = sum(best_match(t, frames.get(t["index"], []))[1] is not None for t in references)
        return hits / len(references) if references else None

    ious, scores, psnrs, ratios = [], [], [], []
    for index, (damaged, clean_file) in enumerate(
        zip(read_frames(video), clean_files, strict=True)
    ):
        for reference in truth.get(index, []):
            overlap, face = best_match(reference, kept.get(index, []))
            if face is None:
                continue
            ious.append(overlap)
            x1, y1, x2, y2 = crop_box(damaged.shape, box(reference))
            crop, original = damaged[y1:y2, x1:x2], read_png(clean_file)[y1:y2, x1:x2]
            scores.append(face["score"])
            psnrs.append(cv2.PSNR(original, crop))
            gray = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in (crop, original)]
            ratios.append(laplacian_variance(gray[0]) / (laplacian_variance(gray[1]) + 1e-9))

    def correlation(values: list[float]) -> float | None:
        if len(values) < 3 or np.ptp(scores) == 0 or np.ptp(values) == 0:
            return None  # undefined
        return float(spearmanr(scores, values).statistic)

    def real(face: dict) -> bool:
        return best_match(face, truth.get(face["index"], []))[1] is not None

    def precision(faces: list[dict]) -> float | None:
        return sum(map(real, faces)) / len(faces) if faces else None

    chosen = [f for f in damaged_faces if (f["index"], f["track_id"]) in selected]
    rejected = [f for f in damaged_faces if f["rejected_reason"]]
    return {
        "iou_threshold": EVAL_IOU_THRESHOLD,
        "frames_compared": len(clean_files),
        "clean_faces_total": len(clean_faces),
        "recall_all_clean_faces": recall(kept, clean_faces),
        "recall_all_clean_faces_raw_detector": recall(found, clean_faces),
        "recall_selected_identity_track": recall(on_track, clean_faces),
        "recall_single_clean_track_secondary": recall(
            kept, [f for f in clean_faces if f["iou_track_id"] == single]),
        "precision_selected": precision(chosen),
        "selected_count": len(chosen),
        "precision_all_detections": precision(damaged_faces),
        "precision_accepted_detections": precision(usable),
        "detections": len(damaged_faces),
        "rejected_false_faces": len(rejected),
        "rejected_but_matching_clean_box": sum(map(real, rejected)),
        "clean_detections_rejected": sum(bool(f["rejected_reason"]) for f in clean_faces),
        "mean_iou": float(np.mean(ious)) if ious else None,
        "mean_face_psnr_db": float(np.mean(psnrs)) if psnrs else None,
        "spearman_score_vs_psnr": correlation(psnrs),
        "spearman_score_vs_sharpness_ratio": correlation(ratios),
        "correlation_n": len(scores),
    }


def _write_csv(path: Path, fields: tuple, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _contact_sheet(tiles: list[tuple[str, np.ndarray]], columns: int = 4) -> np.ndarray:
    size, strip = 256, 26
    rows = (len(tiles) + columns - 1) // columns
    sheet = np.zeros((rows * (size + strip), columns * size, 3), np.uint8)
    for i, (label, crop) in enumerate(tiles):
        y, x = i // columns * (size + strip), i % columns * size
        cv2.putText(sheet, label, (x + 6, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
        sheet[y + strip : y + strip + size, x : x + size] = cv2.resize(
            crop, (size, size), interpolation=cv2.INTER_AREA
        )
    return sheet


def _versions() -> dict:
    versions = {}
    for name in _PACKAGES:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def run_selection(
    video: Path | str,
    out_dir: Path | str,
    detector,
    k: int = 8,
    min_gap: int = 3,
    track_mode: str = "longest",
    clean_dir: Path | str | None = None,
    weights: dict = DEFAULT_WEIGHTS,
    gates: dict = DEFAULT_GATES,
    config_file: Path | str | None = None,
) -> dict:
    """Select the best frames of ``video`` and write everything to a new ``out_dir``.

    Returns the contents of selection.json, plus "eval" when ``clean_dir`` is given.
    """
    video, out_dir = Path(video), Path(out_dir)
    if k < 1 or min_gap < 1:
        raise ValueError("k and min_gap must be at least 1")
    if track_mode not in TRACK_MODES:
        raise ValueError(f"track mode must be one of {TRACK_MODES}")
    if out_dir.exists():
        raise FileExistsError(17, "output folder exists", str(out_dir))
    if not video.is_file():
        raise ValueError(f"video not found: {video}")
    metadata = load_damage_metadata(video)
    clean_files = sorted(Path(clean_dir).glob("*.png")) if clean_dir else []

    tracker = IoUTracker()
    per_frame, faces = detect_faces(read_frames(video), detector, weights, tracker, gates)
    if not per_frame:
        raise ValueError(f"video has no frames: {video}")
    if metadata:
        source_indices = [frame["source_index"] for frame in metadata["frames"]]
        dropped = metadata["dropped_frames"]
        if len(source_indices) != len(per_frame):
            raise ValueError("video frame count differs from metadata.json")
    else:
        source_indices, dropped = list(range(len(per_frame))), []
    if clean_dir and len(clean_files) != len(per_frame):
        raise ValueError(f"{clean_dir} has {len(clean_files)} PNGs for {len(per_frame)} frames")

    track = main_track(faces, track_mode)
    rows = build_rows(per_frame, faces, track, k, min_gap, source_indices, dropped)
    selected = [row for row in rows if row["selected"] == "yes"]

    out_dir.mkdir(parents=True)
    custody = CustodyLog(out_dir / "custody_log.jsonl", "select_frames")
    custody.add(video, "input")
    if metadata:
        custody.add(video.parent / "metadata.json", "input")
    if config_file:
        custody.add(config_file, "input")
    info = detector.info()
    for key in ("model", "recognition_model"):
        if info.get(f"{key}_path"):
            custody.add(info[f"{key}_path"], "model")
            info[f"{key}_sha256"] = sha256_file(info[f"{key}_path"])

    def written(path: Path) -> None:
        custody.add(path, "output")

    _write_csv(out_dir / "frame_scores.csv", ROW_FIELDS, rows)
    written(out_dir / "frame_scores.csv")
    face_rows = [{**face, "source_index": source_indices[face["index"]]} for face in faces]
    _write_csv(out_dir / "faces.csv", ("source_index", "index", *FACE_FIELDS), face_rows)
    written(out_dir / "faces.csv")

    crops_dir = out_dir / "crops"
    crops_dir.mkdir()
    wanted = {row["index"]: row for row in selected}
    landmarks = {(f["index"], f["track_id"]): f["landmarks"] for f in faces}
    tiles = []
    for index, frame in enumerate(read_frames(video)):
        if index not in wanted:
            continue
        row = wanted[index]
        for size in (112, 512):
            crop = align_face(frame, landmarks[index, row["track_id"]], size)
            path = crops_dir / f"frame_{index:06d}_{size}.png"
            save_png(path, crop)
            written(path)
        label = f"frame {index} (src {row['source_index']}) {row['score']:.3f}"
        label += " GATED" if row["gate"] == 0 else ""
        tiles.append((label, crop))
    if tiles:
        save_png(out_dir / "contact_sheet.png", _contact_sheet(tiles))
        written(out_dir / "contact_sheet.png")

    survivors = sum(f["gate"] > 0 for f in accepted(faces) if f["track_id"] == track)
    rejected = [f["rejected_reason"] for f in faces if f["rejected_reason"]]
    result = {
        "video": str(video),
        "video_sha256": sha256_file(video),
        "damage": {key: metadata[key] for key in ("preset", "seed")} if metadata else None,
        "dropped_frames_known": metadata is not None,
        "detector": info,
        "config": {
            "k": k,
            "min_gap": min_gap,
            "track_mode": track_mode,
            "weights": weights,
            "gates": {**gates, "corruption_gate_start": CORRUPTION_GATE_START},
            "config_file": str(config_file) if config_file else None,
            "metric_constants": CONSTANTS,
            "tracker": {"iou_threshold": tracker.iou_threshold, "max_gap": tracker.max_gap},
        },
        "versions": _versions(),
        "main_track": track,
        "merged_tracks": {
            t: sorted({f["iou_track_id"] for f in faces if f["track_id"] == t})
            for t in sorted({f["track_id"] for f in faces})
        },
        "tracks": summarise_tracks(faces),
        "rejected_false_faces": {"total": len(rejected), "by_reason": dict(Counter(rejected))},
        "frames_total": len(rows),
        "frames_with_face": sum(row["has_face"] == "yes" for row in rows),
        "no_face_reasons": dict(Counter(row["reason"] for row in rows if row["has_face"] == "no")),
        "gating": {
            "survivors": survivors,
            "fewer_than_k_survived": survivors < k,
            "gated_frames_selected": [r["source_index"] for r in selected if r["gate"] == 0],
        },
        "selected": [
            {"index": r["index"], "source_index": r["source_index"], "score": r["score"],
             "gated": r["gate"] == 0}
            for r in selected
        ],
    }
    (out_dir / "selection.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    written(out_dir / "selection.json")

    if clean_dir:
        for path in clean_files:
            custody.add(path, "input")
        _, clean_faces = detect_faces(map(read_png, clean_files), detector, weights, gates=gates)
        scores = evaluate(video, clean_files, faces, clean_faces, track,
                          {(r["index"], r["track_id"]) for r in selected}, track_mode)
        scores["dropped_frames_excluded"] = len(dropped)
        (out_dir / "eval.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
        written(out_dir / "eval.json")
        result["eval"] = scores
    return result
