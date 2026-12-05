"""Run best-frame selection on a video: outputs, chain of custody, ground-truth evaluation."""

import csv
import json
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import spearmanr
from skimage.metrics import structural_similarity

from forensiface.detect.track import IoUTracker, iou
from forensiface.select.quality import (
    CONSTANTS,
    CORRUPTION_GATE_START,
    DEFAULT_GATES,
    DEFAULT_WEIGHTS,
    HIGHER_IS_WORSE,
    crop_box,
    laplacian_variance,
)
from forensiface.select.reject import unit
from forensiface.select.selector import (
    ABSTAIN_MESSAGE,
    FACE_FIELDS,
    ROW_FIELDS,
    TRACK_MODES,
    accepted,
    build_rows,
    detect_faces,
    main_track,
    reliable_frames,
    summarise_tracks,
)
from forensiface.utils.align import align_face
from forensiface.utils.custody import CustodyLog, sha256_file
from forensiface.utils.io import read_frames, save_png

EVAL_IOU_THRESHOLD = 0.3
# what a good quality score should predict, measured against the clean frame. The first is the
# primary one: its network (glintr100) took no part in selection. identity_similarity uses the
# selector's own ArcFace, so it is circular for embed_norm and the identity check.
TARGETS = ("identity_similarity_glintr100", "identity_similarity", "ssim", "psnr")
MATCHED_FIELDS = (
    "source_index", "index", "track_id", "rejected_reason", "iou", *DEFAULT_WEIGHTS,
    "weighted_sum", "gate", "score", *TARGETS,
)
ABLATION_FIELDS = (
    "preset", "seed", "metric", "target", "expected_sign", "spearman", "correlation_n",
)
_PACKAGES = ("torch", "numpy", "opencv-python", "scipy", "scikit-image", "insightface",
             "onnxruntime-gpu")


def spearman(x: list, y: list) -> tuple[float | None, int]:
    """(rank correlation or None if undefined, number of pairs). Pairs with a None are left out."""
    pairs = [(a, b) for a, b in zip(x, y, strict=True) if a is not None and b is not None]
    if len(pairs) < 3:
        return None, len(pairs)
    first, second = np.array(pairs, dtype=float).T
    if np.ptp(first) == 0 or np.ptp(second) == 0:
        return None, len(pairs)
    return float(spearmanr(first, second).statistic), len(pairs)


def ablation(matched: list[dict], preset=None, seed=None) -> list[dict]:
    """Spearman of every single metric and of the combined score against every target."""
    table = []
    for metric in (*DEFAULT_WEIGHTS, "score"):
        for target in TARGETS:
            value, n = spearman([m[metric] for m in matched], [m[target] for m in matched])
            table.append({
                "preset": preset, "seed": seed,
                "metric": "combined_score" if metric == "score" else metric, "target": target,
                "expected_sign": -1 if metric in HIGHER_IS_WORSE else 1,
                "spearman": value, "correlation_n": n,
            })
    return table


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


def clean_source_frames(source: Path, metadata: dict) -> Iterator[np.ndarray]:
    """The ground-truth frames of a simulator run, decoded from its input video."""
    wanted = {frame["source_index"] for frame in metadata["frames"]}
    return (frame for i, frame in enumerate(read_frames(source)) if i in wanted)


def evaluate(
    video: Path,
    clean_frames: Iterable[np.ndarray],
    damaged_faces: list[dict],
    clean_faces: list[dict],
    selected_track: int | None,
    selected: set[tuple[int, int]] = frozenset(),
    source_indices: list[int] | None = None,
    embedder: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> tuple[dict, list[dict]]:
    """Compare damaged-frame detections and scores with the aligned clean frames.

    The reference is the detector's own output on the clean frames, not hand labels. Every clean
    face counts for recall, whatever its track. Rejected faces never count as found.
    ``selected`` holds (frame index, track id) of the selected faces.

    Also sets "matches_clean" on every damaged face: 1 if it overlaps a clean face.

    Returns the summary and one record per clean face that any damaged detection matched,
    rejected or not, so that correlations do not depend on the rejection settings.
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
    single = main_track(unmerged, "longest")

    def recall(frames: dict, references: list[dict]) -> float | None:
        hits = sum(best_match(t, frames.get(t["index"], []))[1] is not None for t in references)
        return hits / len(references) if references else None

    ious, matched, ratios = [], [], []
    compared = 0
    for index, (damaged, clean) in enumerate(
        zip(read_frames(video), clean_frames, strict=True)
    ):
        compared += 1
        for reference in truth.get(index, []):
            usable_overlap, usable_face = best_match(reference, kept.get(index, []))
            if usable_face is not None:
                ious.append(usable_overlap)
            overlap, face = best_match(reference, found.get(index, []))
            if face is None:
                continue
            x1, y1, x2, y2 = crop_box(damaged.shape, box(reference))
            crop, original = damaged[y1:y2, x1:x2], clean[y1:y2, x1:x2]
            gray = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in (crop, original)]
            ratios.append(laplacian_variance(gray[0]) / (laplacian_variance(gray[1]) + 1e-9))
            same = face["embedding"] is not None and reference["embedding"] is not None
            second = None
            if embedder is not None:
                second = float(unit(embedder(damaged, face["landmarks"]))
                               @ unit(embedder(clean, reference["landmarks"])))
            matched.append({
                **face,
                "source_index": index if source_indices is None else source_indices[index],
                "iou": overlap,
                # each crop is aligned by its own detection's landmarks, as a user would get it
                "identity_similarity_glintr100": second,
                "identity_similarity":
                    float(unit(face["embedding"]) @ unit(reference["embedding"])) if same else None,
                "ssim": float(structural_similarity(gray[1], gray[0], data_range=255))
                    if min(gray[0].shape) >= 7 else None,
                "psnr": float(cv2.PSNR(original, crop)),
            })

    def mean(name: str) -> float | None:
        values = [m[name] for m in matched if m[name] is not None]
        return float(np.mean(values)) if values else None

    scores = [m["score"] for m in matched]

    def real(face: dict) -> bool:
        return best_match(face, truth.get(face["index"], []))[1] is not None

    def precision(faces: list[dict]) -> float | None:
        return sum(map(real, faces)) / len(faces) if faces else None

    for face in damaged_faces:
        face["matches_clean"] = int(real(face))
    chosen = [f for f in damaged_faces if (f["index"], f["track_id"]) in selected]
    rejected = [f for f in damaged_faces if f["rejected_reason"]]
    summary = {
        "iou_threshold": EVAL_IOU_THRESHOLD,
        "frames_compared": compared,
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
        "mean_identity_similarity_glintr100": mean("identity_similarity_glintr100"),
        "mean_identity_similarity": mean("identity_similarity"),
        "mean_ssim": mean("ssim"),
        "mean_face_psnr_db": mean("psnr"),
        **{f"spearman_score_vs_{t}": spearman(scores, [m[t] for m in matched])[0]
           for t in TARGETS},
        "spearman_score_vs_sharpness_ratio": spearman(scores, ratios)[0],
        "correlation_n": len(matched),
    }
    return summary, matched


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


def _abstention_sheet(detail: str) -> np.ndarray:
    """A contact sheet that shows no face, only why."""
    sheet = np.zeros((160, 1024, 3), np.uint8)
    for text, y, scale in ((ABSTAIN_MESSAGE.upper(), 70, 1.0), (detail, 120, 0.7)):
        cv2.putText(sheet, text, (30, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2,
                    cv2.LINE_AA)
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
    track_mode: str = "evidence",
    clean_dir: Path | str | None = None,
    weights: dict = DEFAULT_WEIGHTS,
    gates: dict = DEFAULT_GATES,
    config_file: Path | str | None = None,
    clean_video: Path | str | None = None,
    eval_embedder=None,
) -> dict:
    """Select the best frames of ``video`` and write everything to a new ``out_dir``.

    Ground truth is the PNGs in ``clean_dir``, or ``clean_video`` (the simulator's input) for
    runs made without PNGs. Returns the contents of selection.json, plus "eval" with either.
    ``eval_embedder`` (see detector.EvalEmbedder) is used by the evaluation only.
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
    clean_stream: Callable[[], Iterator[np.ndarray]] | None = None
    if clean_dir:
        clean_stream = lambda: map(read_png, clean_files)  # noqa: E731
    elif clean_video:
        if not metadata or metadata["input_sha256"] != sha256_file(clean_video):
            raise ValueError(f"{clean_video} is not the input this damaged video was made from")
        clean_stream = lambda: clean_source_frames(Path(clean_video), metadata)  # noqa: E731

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

    settings = {**DEFAULT_GATES, **gates}
    track = main_track(faces, track_mode, settings["min_evidence_det_score"])
    reliable = reliable_frames(faces, track, settings)
    abstained = reliable < settings["min_reliable_frames"]
    rows = build_rows(per_frame, faces, track, k, min_gap, source_indices, dropped, abstained)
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
    if abstained:
        detail = f"{reliable} reliable frames, {settings['min_reliable_frames']} needed"
        save_png(out_dir / "contact_sheet.png", _abstention_sheet(detail))
        written(out_dir / "contact_sheet.png")
    elif tiles:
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
        "abstained": abstained,
        "verdict": ABSTAIN_MESSAGE if abstained else "reliable face found",
        "reliable_frames": reliable,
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

    if clean_stream:
        for path in clean_files if clean_dir else [clean_video]:
            custody.add(path, "input")
        model_path = getattr(eval_embedder, "path", None)
        if model_path:
            custody.add(model_path, "model")
        _, clean_faces = detect_faces(clean_stream(), detector, weights, gates=gates)
        scores, matched = evaluate(
            video, clean_stream(), faces, clean_faces, track,
            {(r["index"], r["track_id"]) for r in selected}, source_indices, eval_embedder)
        scores["eval_model"] = model_path and model_path.name
        scores["eval_model_sha256"] = model_path and sha256_file(model_path)
        scores["dropped_frames_excluded"] = len(dropped)
        scores["abstained"] = int(abstained)
        (out_dir / "eval.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
        written(out_dir / "eval.json")
        _write_csv(out_dir / "matched_faces.csv", MATCHED_FIELDS, matched)
        written(out_dir / "matched_faces.csv")
        damage = result["damage"] or {}
        _write_csv(out_dir / "metric_ablation.csv", ABLATION_FIELDS,
                   ablation(matched, damage.get("preset"), damage.get("seed")))
        written(out_dir / "metric_ablation.csv")
        result["eval"] = scores
    # after the evaluation, which labels each face; "matches_clean" is empty without ground truth
    face_rows = [{**face, "source_index": source_indices[face["index"]]} for face in faces]
    _write_csv(out_dir / "faces.csv", ("source_index", "index", *FACE_FIELDS, "matches_clean"),
               face_rows)
    written(out_dir / "faces.csv")
    return result
