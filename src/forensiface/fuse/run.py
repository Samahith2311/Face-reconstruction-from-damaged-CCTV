"""Fuse the selected frames of one K = 16 sweep run and compare with single-frame baselines.

Everything that fuses or restores runs on damaged crops first. Clean frames are read afterwards,
for evaluation only.
"""

import csv
import json
import math
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from forensiface.fuse.fusion import Frame, frame_quality, fuse, template
from forensiface.restore.baselines import (
    IDENTITIES,
    METRICS,
    clean_reference,
    compare,
    grid,
    identify,
    restore_all,
    selected_faces,
)
from forensiface.select.pipeline import read_png
from forensiface.select.reject import unit
from forensiface.utils.align import FFHQ_512
from forensiface.utils.custody import CustodyLog, sha256_file
from forensiface.utils.io import save_png

KS = (1, 2, 4, 8, 16)
CF_FUSED = "fused_then_codeformer_w1.0"
IDENTITY2 = tuple(name.replace("identity_", "identity2_") for name in IDENTITIES)
FIELDS = (
    "clip", "preset", "seed", "k", "method", *METRICS, *IDENTITY2, "face_found",
    "reference_found", "sharpness", "reference_sharpness", "frames_available", "frames_used",
)
BASELINE_K = 0  # single-frame methods have no k


def ranked_frames(run: Path) -> list[dict]:
    """The selected frames of a sweep run in the selector's rank order, best first."""
    faces = selected_faces(run)
    if not faces:
        return []
    track = json.loads((run / "selection.json").read_text(encoding="utf-8"))["main_track"]
    with open(run / "faces.csv", encoding="utf-8") as handle:
        rows = {int(r["index"]): r for r in csv.DictReader(handle) if int(r["track_id"]) == track}
    for face in faces:
        row = rows[face["index"]]
        gated = float(row["gate"]) == 0
        face.update(
            frontalness=float(row["frontalness"]),
            quality=frame_quality(float(row["embed_norm"]), float(row["sharpness"])),
            rank=(gated, -float(row["weighted_sum" if gated else "score"]), face["source_index"]))
    return sorted(faces, key=lambda f: f["rank"])


def heatmap(values: np.ndarray, top: float) -> np.ndarray:
    scaled = np.clip(values.astype(np.float32) / max(top, 1e-9) * 255, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(scaled, cv2.COLORMAP_VIRIDIS)


def run_fusion(
    run: Path | str, out_dir: Path | str, factories: dict[str, Callable],
    judges: Callable[[], tuple], clip: str, model_files: tuple = (), ks: tuple = KS,
) -> dict:
    """Fuse and evaluate one run into a new ``out_dir``. Returns the summary.

    ``factories`` are the single-frame baselines (run on the anchor) plus ``CF_FUSED`` (run on the
    fused images) and ``bicubic_128``. ``judges`` returns (detector, glintr embedder, LPIPS
    distance, w600k embedder) and is called only after all fusion and restoration.
    """
    run, out_dir = Path(run), Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(17, "output folder exists", str(out_dir))
    faces = ranked_frames(run)
    if not faces:
        raise ValueError(f"{run}: abstained or nothing selected, so there is nothing to fuse")
    damage = json.loads((run / "selection.json").read_text(encoding="utf-8"))["damage"]
    crops = [read_png(f["crop"]) for f in faces]
    frames = [Frame(c, f["quality"], f["frontalness"]) for c, f in zip(crops, faces)]

    # 1. fusion and restoration, on damaged crops only
    fused = {k: fuse(frames[:k]) for k in ks}
    medians = {k: result.median for k, result in fused.items()}
    anchor = faces[0]["index"]
    singles = {name: make for name, make in factories.items() if name != CF_FUSED}
    baselines, costs = restore_all({anchor: crops[0]}, singles)
    after, after_costs = restore_all(medians, {
        "fused_bicubic": factories["bicubic_128"], CF_FUSED: factories[CF_FUSED]})

    # 2. evaluation: only now are clean frames read
    detector, embedder, lpips_distance, w600k = judges()
    references = [clean_reference(read_png(f["clean_frame"]), f["box"], detector) for f in faces]
    embedders = dict(zip(IDENTITIES, (embedder, w600k)))
    truths = [None if r is None else identify(r, detector, embedder) for r in references]
    primary = references[0]

    def secondary(k: int) -> dict:
        """Mean unit embedding of the clean crops of the frames fused at k."""
        found = [truths[i] for i in fused[k].used if truths[i]]
        return {name: unit(np.mean([unit(t[name]) for t in found], axis=0))
                for name in IDENTITIES} if found else {}

    def row(method: str, image: np.ndarray, k: int, frame_set: int) -> dict:
        result = compare(image, primary, detector, embedder, lpips_distance)
        found, mean_truth = identify(image, detector, embedder), secondary(frame_set)
        for name, second in zip(IDENTITIES, IDENTITY2):
            result[second] = (float(unit(found[name]) @ mean_truth[name])
                              if found and mean_truth else math.nan)
        return {"clip": clip, **damage, "k": k, "method": method, **result,
                "frames_available": len(faces), "frames_used": len(fused[frame_set].used)}

    largest = max(ks)
    rows = [row("damaged_input", crops[0], BASELINE_K, largest)]
    rows += [row(name, images[anchor], BASELINE_K, largest) for name, images in baselines.items()]
    images = {}
    for k in ks:
        images[k] = {"fused_only": medians[k], "fused_mean": fused[k].mean,
                     "fused_bicubic": after["fused_bicubic"][k], CF_FUSED: after[CF_FUSED][k]}
        rows += [row(name, image, k, k) for name, image in images[k].items()]
        # embedding-level fusion has no image: identity only
        record = {**dict.fromkeys(FIELDS, math.nan), "clip": clip, **damage, "k": k,
                  "method": "template", "face_found": 1,
                  "reference_found": int(primary is not None),
                  "frames_available": len(faces), "frames_used": len(fused[k].used)}
        for name, second in zip(IDENTITIES, IDENTITY2):
            vector = template([embedders[name](crops[i], FFHQ_512) for i in fused[k].used],
                              [faces[i]["quality"] for i in fused[k].used])
            if truths[0]:
                record[name] = float(vector @ unit(truths[0][name]))
            if secondary(k):
                record[second] = float(vector @ secondary(k)[name])
        rows.append(record)
    if 1 in ks:
        one = next(r for r in rows if (r["method"], r["k"]) == ("fused_only", 1))
        rows.append({**one, "method": "anchor_only"})

    # 3. outputs
    out_dir.mkdir(parents=True)
    custody = CustodyLog(out_dir / "custody_log.jsonl", "run_fusion")
    for path in (run / "selection.json", run / "faces.csv", *model_files,
                 *(f[key] for f in faces for key in ("crop", "clean_frame"))):
        custody.add(path, "input")

    def save(relative: str, image: np.ndarray) -> None:
        path = out_dir / relative
        path.parent.mkdir(exist_ok=True)
        save_png(path, image)
        custody.add(path, "output")

    for name, results in baselines.items():
        save(f"baselines/{name}.png", results[anchor])
    for k in ks:
        for name, image in images[k].items():
            save(f"fused/{name}_k{k:02d}.png", image)
        support, std = fused[k].support, fused[k].std
        save(f"maps/support_count_k{k:02d}.png", heatmap(support, len(fused[k].used)))
        save(f"maps/fusion_std_k{k:02d}.png", heatmap(std, 64))
        for name, values in (("support_count", support), ("fusion_std", std)):
            path = out_dir / "maps" / f"{name}_k{k:02d}.npy"
            np.save(path, values)
            custody.add(path, "output")

    columns = {
        "damaged anchor": crops[0], "bicubic anchor": baselines["bicubic_128"][anchor],
        "gfpgan_v1.4": baselines["gfpgan_v1.4"][anchor] if "gfpgan_v1.4" in baselines else None,
        "codeformer_w1.0": baselines["codeformer_w1.0"][anchor]
        if "codeformer_w1.0" in baselines else None,
        "fused_only": images[largest]["fused_only"], "fused_then_CF": images[largest][CF_FUSED],
        "support_count": heatmap(fused[largest].support, len(fused[largest].used)),
        "clean reference": primary,
    }
    methods = {"damaged anchor": ("damaged_input", BASELINE_K),
               "bicubic anchor": ("bicubic_128", BASELINE_K),
               "gfpgan_v1.4": ("gfpgan_v1.4", BASELINE_K),
               "codeformer_w1.0": ("codeformer_w1.0", BASELINE_K),
               "fused_only": ("fused_only", largest), "fused_then_CF": (CF_FUSED, largest)}
    labels = {}
    for column, key in methods.items():
        match = next((r for r in rows if (r["method"], r["k"]) == key), None)
        value = match["identity_glintr100"] if match else math.nan
        labels[column, anchor] = "no id" if math.isnan(value) else f"id {value:.2f}"
    labels["support_count", anchor] = f"of {len(fused[largest].used)} frames"
    labels["clean reference", anchor] = f"{clip} {damage['preset']} {damage['seed']}"
    save("comparison_grid.png",
         grid([anchor], list(columns), {n: {anchor: i} for n, i in columns.items()}, labels))

    with open(out_dir / "metrics.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    custody.add(out_dir / "metrics.csv", "output")
    summary = {
        "clip": clip, **damage, "run": str(run), "frames_available": len(faces),
        "ranked_source_frames": [f["source_index"] for f in faces],
        "frames_used": {k: len(r.used) for k, r in fused.items()},
        "reference_found": primary is not None,
        "costs": {**costs, **after_costs},
        "model_sha256": {Path(p).name: sha256_file(p) for p in model_files},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    custody.add(out_dir / "summary.json", "output")
    return summary
