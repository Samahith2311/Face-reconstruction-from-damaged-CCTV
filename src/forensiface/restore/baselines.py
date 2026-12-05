"""Restore the frames a selection run picked and compare them with the clean face.

Order matters: every restorer runs on the damaged crops first, and only then are the clean frames
read. Restorers are given nothing but the damaged crop.

The reference is the clean frame aligned with the same FFHQ template using landmarks detected on
the clean frame. Damaged and reference crops are aligned by their own landmarks, so PSNR, SSIM and
LPIPS also include the error of aligning a damaged face.
"""

import csv
import json
import math
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from forensiface.detect.track import iou
from forensiface.restore import check_crop
from forensiface.select.pipeline import EVAL_IOU_THRESHOLD, read_png
from forensiface.select.quality import laplacian_variance
from forensiface.select.reject import unit
from forensiface.utils.align import align_face
from forensiface.utils.custody import CustodyLog, sha256_file
from forensiface.utils.io import save_png

INPUT_METHOD = "damaged_input"
IDENTITIES = ("identity_glintr100", "identity_w600k")
METRICS = ("psnr", "ssim", "lpips", *IDENTITIES)
FIELDS = (
    "clip", "preset", "seed", "index", "source_index", "method", *METRICS,
    "face_found", "reference_found", "sharpness", "reference_sharpness",
)
# a face filling a 512 crop is found more reliably with a border around it
DETECT_PAD = 128
# a restored face at least as sharp as the reference but this unlike it looks convincing and is
# wrong; the limit is a judgement, not calibrated
WRONG_IDENTITY_BELOW = 0.3
TILE = 256


def selected_faces(run: Path) -> list[dict]:
    """The selected frames of a sweep run: index, damaged 512 crop, clean frame and damaged box."""
    selection = json.loads((run / "selection.json").read_text(encoding="utf-8"))
    if selection["abstained"]:
        return []
    with open(run / "faces.csv", encoding="utf-8") as handle:
        boxes = {int(r["index"]): [float(r[n]) for n in ("x1", "y1", "x2", "y2")]
                 for r in csv.DictReader(handle) if int(r["track_id"]) == selection["main_track"]}
    return [{
        "index": s["index"], "source_index": s["source_index"], "box": boxes[s["index"]],
        "crop": run / "crops" / f"frame_{s['index']:06d}_512.png",
        "clean_frame": run / "selected_frames" / f"{s['index']:06d}_clean.png",
    } for s in selection["selected"]]


def _gpu():
    """torch if it can use a GPU, else None."""
    try:
        import torch
    except ImportError:
        return None
    return torch if torch.cuda.is_available() else None


def restore_all(
    crops: dict[int, np.ndarray], factories: dict[str, Callable]
) -> tuple[dict, dict]:
    """({method: {index: restored}}, {method: timing and peak GPU memory}).

    One model is loaded at a time, so its peak memory is its own. The first crop is run once
    before timing starts.
    """
    outputs, costs = {}, {}
    for name, factory in factories.items():
        torch = _gpu()
        if torch:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        restorer = factory()
        restorer.restore(next(iter(crops.values())).copy())
        results, seconds = {}, []
        for index, crop in crops.items():
            start = time.perf_counter()
            results[index] = check_crop(restorer.restore(crop.copy()))  # ends on the CPU
            seconds.append(time.perf_counter() - start)
        outputs[name] = results
        costs[name] = {
            "seconds_per_image": float(np.mean(seconds)),
            "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20 if torch else None,
        }
        del restorer
    return outputs, costs


def clean_reference(frame: np.ndarray, damaged_box: list[float], detector) -> np.ndarray | None:
    """The clean face where the damaged one was, aligned by the clean frame's own landmarks."""
    found = detector.detect(frame)
    best = max(found, key=lambda d: iou(damaged_box, list(d.bbox)), default=None)
    if best is None or iou(damaged_box, list(best.bbox)) < EVAL_IOU_THRESHOLD:
        return None
    return align_face(frame, best.landmarks, 512)


def identify(crop: np.ndarray, detector, embedder) -> dict | None:
    """Both models' embeddings of the largest face in a 512 crop, None if no face is found."""
    padded = cv2.copyMakeBorder(crop, *[DETECT_PAD] * 4, cv2.BORDER_CONSTANT)
    found = detector.detect(padded)
    if not found:
        return None
    face = max(found, key=lambda d: (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]))
    return {"identity_glintr100": embedder(padded, face.landmarks),
            "identity_w600k": face.embedding}


def compare(image: np.ndarray, reference: np.ndarray | None, detector, embedder,
            lpips_distance: Callable) -> dict:
    """Metrics of one image. Anything that cannot be measured is NaN, and the row is kept."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    found = identify(image, detector, embedder)
    row = dict.fromkeys(METRICS, math.nan)
    row.update(face_found=int(found is not None), reference_found=int(reference is not None),
               sharpness=laplacian_variance(gray), reference_sharpness=math.nan)
    if reference is None:
        return row
    row.update(
        psnr=float(cv2.PSNR(reference, image)),
        ssim=float(structural_similarity(reference, image, channel_axis=2, data_range=255)),
        lpips=float(lpips_distance(reference, image)),
        reference_sharpness=laplacian_variance(cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)))
    truth = identify(reference, detector, embedder)
    if found and truth:
        for name in IDENTITIES:
            row[name] = float(unit(found[name]) @ unit(truth[name]))
    return row


def summarise(rows: list[dict]) -> dict:
    """Per method: means over the frames that could be measured, and the failure counts."""
    summary = {}
    for method in dict.fromkeys(r["method"] for r in rows):
        own = [r for r in rows if r["method"] == method]
        means = {}
        for name in METRICS:
            values = [r[name] for r in own if not math.isnan(r[name])]
            means[name] = float(np.mean(values)) if values else None
            means[f"{name}_n"] = len(values)
        summary[method] = {
            **means,
            "frames": len(own),
            "no_face_failures": sum(not r["face_found"] for r in own),
            "no_reference": sum(not r["reference_found"] for r in own),
            "sharp_but_wrong": sum(
                r["sharpness"] >= r["reference_sharpness"]
                and r["identity_glintr100"] < WRONG_IDENTITY_BELOW for r in own),
        }
    return summary


def grid(frames: list[int], columns: list[str], images: dict, labels: dict) -> np.ndarray:
    """One row of tiles per frame, one column per method, each tile captioned."""
    strip = 24
    sheet = np.zeros((strip + len(frames) * (TILE + strip), len(columns) * TILE, 3), np.uint8)

    def text(words, x, y):
        cv2.putText(sheet, words, (x + 5, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
                    cv2.LINE_AA)

    for c, name in enumerate(columns):
        text(name, c * TILE, 16)
        for r, index in enumerate(frames):
            x, y = c * TILE, strip + r * (TILE + strip)
            text(labels.get((name, index), ""), x, y + 16)
            image = images[name].get(index)
            if image is not None:
                sheet[y + strip : y + strip + TILE, x : x + TILE] = cv2.resize(
                    image, (TILE, TILE), interpolation=cv2.INTER_AREA)
    return sheet


def run_baselines(
    run: Path | str, out_dir: Path | str, factories: dict[str, Callable],
    judges: Callable[[], tuple], clip: str, model_files: tuple = (),
) -> dict:
    """Restore and evaluate one sweep run into a new ``out_dir``. Returns the summary.

    ``judges`` returns (detector, embedder, lpips_distance); it is called after restoring.
    """
    run, out_dir = Path(run), Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(17, "output folder exists", str(out_dir))
    faces = selected_faces(run)
    if not faces:
        raise ValueError(f"{run}: abstained or nothing selected, so there is nothing to restore")
    record = json.loads((run / "selection.json").read_text(encoding="utf-8"))["damage"]
    crops = {f["index"]: read_png(f["crop"]) for f in faces}
    outputs, costs = restore_all(crops, factories)

    detector, embedder, lpips_distance = judges()
    references = {f["index"]: clean_reference(read_png(f["clean_frame"]), f["box"], detector)
                  for f in faces}
    out_dir.mkdir(parents=True)
    custody = CustodyLog(out_dir / "custody_log.jsonl", "run_baselines")
    for path in (run / "selection.json", run / "faces.csv", *model_files,
                 *(f[key] for f in faces for key in ("crop", "clean_frame"))):
        custody.add(path, "input")

    rows, labels = [], {}
    images = {INPUT_METHOD: crops, **outputs, "clean_reference": references}
    for method in (INPUT_METHOD, *outputs):
        folder = out_dir / "restored" / method
        if method != INPUT_METHOD:
            folder.mkdir(parents=True)
        for face in faces:
            index = face["index"]
            image = images[method][index]
            if method != INPUT_METHOD:
                path = folder / f"frame_{index:06d}.png"
                save_png(path, image)
                custody.add(path, "output")
            row = {"clip": clip, **record, "index": index, "source_index": face["source_index"],
                   "method": method,
                   **compare(image, references[index], detector, embedder, lpips_distance)}
            rows.append(row)
            value = row["identity_glintr100"]
            labels[method, index] = (
                "no face" if not row["face_found"] else
                "no reference" if math.isnan(value) else f"id {value:.2f}")
    for face in faces:
        labels["clean_reference", face["index"]] = f"src {face['source_index']}"

    path = out_dir / "comparison_grid.png"
    save_png(path, grid(list(crops), list(images), images, labels))
    custody.add(path, "output")
    with open(out_dir / "metrics.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    custody.add(out_dir / "metrics.csv", "output")
    summary = {
        "clip": clip, **record, "run": str(run), "frames": len(faces),
        "methods": {name: {**values, **costs.get(name, {})}
                    for name, values in summarise(rows).items()},
        "wrong_identity_below": WRONG_IDENTITY_BELOW, "detect_pad": DETECT_PAD,
        "model_sha256": {Path(p).name: sha256_file(p) for p in model_files},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    custody.add(out_dir / "summary.json", "output")
    return summary
