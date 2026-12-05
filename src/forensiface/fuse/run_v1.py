"""Run fusion-v1 on one K = 16 sweep run and evaluate it next to the stored Step 4 images.

Everything that fuses sees damaged crops only. Clean frames are read afterwards, for evaluation.
The Step 4 run folder is only read.
"""

import csv
import json
import math
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from forensiface.fuse.fusion import Frame
from forensiface.fuse.run import FIELDS as V0_FIELDS
from forensiface.fuse.run import KS, heatmap, ranked_frames
from forensiface.fuse.v1 import denoised_anchor, finalize, fuse_v1, inside_mask
from forensiface.restore.baselines import clean_reference, compare, grid, identify
from forensiface.select.pipeline import read_png
from forensiface.select.reject import unit
from forensiface.utils.align import FFHQ_512
from forensiface.utils.custody import CustodyLog
from forensiface.utils.io import save_png

RESTORERS = ("bicubic_128", "gfpgan_v1.4", "codeformer_w0.0", "codeformer_w0.5",
             "codeformer_w1.0")
VARIANTS = {"v1_median": {"operator": "median"}, "v1_nopyramid": {"operator": "mean"},
            "v1_noidweight": {"id_weight": False}, "v1_nophoto": {"photo": False}}
VALID = ("valid_psnr", "valid_ssim", "valid_identity_glintr100")
FIELDS = (*V0_FIELDS, *VALID, "fallback", "fallback_reasons")


def valid_metrics(image, reference, inside, detector, embedder) -> dict:
    """PSNR, SSIM and identity with output and reference restricted to the anchor's frame."""
    result = dict.fromkeys(VALID, math.nan)
    if reference is None or not inside.any():
        return result
    a, b = (np.where(inside[..., None], x, 0).astype(np.uint8) for x in (reference, image))
    error = np.mean((a[inside].astype(float) - b[inside]) ** 2)
    result["valid_psnr"] = float(10 * np.log10(255**2 / max(error, 1e-9)))
    ssim = structural_similarity(a, b, channel_axis=2, data_range=255, full=True)[1]
    result["valid_ssim"] = float(ssim[inside].mean())
    truth, found = identify(a, detector, embedder), identify(b, detector, embedder)
    if truth and found:
        result["valid_identity_glintr100"] = float(
            unit(found["identity_glintr100"]) @ unit(truth["identity_glintr100"]))
    return result


def run_fusion_v1(
    run: Path | str, v0_dir: Path | str, out_dir: Path | str, embed_factory: Callable,
    judges: Callable[[], tuple], clip: str, ks: tuple = KS,
) -> dict:
    """``embed_factory`` returns crop -> w600k embedding; ``judges`` returns (detector, glintr
    embedder, LPIPS distance, ...) and is called only after all fusion."""
    run, v0_dir, out_dir = Path(run), Path(v0_dir), Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(17, "output folder exists", str(out_dir))
    faces = ranked_frames(run)
    if not faces:
        raise ValueError(f"{run}: abstained or nothing selected, so there is nothing to fuse")
    damage = json.loads((run / "selection.json").read_text(encoding="utf-8"))["damage"]
    crops = [read_png(f["crop"]) for f in faces]
    frames = [Frame(c, f["quality"], f["frontalness"]) for c, f in zip(crops, faces)]
    anchor = crops[0]

    # 1. fusion, on damaged crops only
    embed = embed_factory()
    embeddings = [embed(c) for c in crops]
    results, finals = {}, {}
    for k in ks:
        results[k] = fuse_v1(frames[:k], embeddings[:k])
        finals[k] = finalize(results[k], frames[:k], embeddings[:k], embed)
    largest = max(ks)
    result = results[largest]
    final, candidate, reasons = finals[largest]
    at_largest = {"fused_v1_raw": result.image, "v1_candidate": candidate,
                  "denoised_anchor": denoised_anchor(anchor)}
    for name, options in VARIANTS.items():
        variant = fuse_v1(frames[:largest], embeddings[:largest], **options)
        at_largest[name] = finalize(variant, frames[:largest], embeddings[:largest], embed)[1]

    singles = {"damaged_input": anchor,
               **{n: read_png(v0_dir / "baselines" / f"{n}.png") for n in RESTORERS
                  if (v0_dir / "baselines" / f"{n}.png").is_file()}}
    fused_v0 = v0_dir / "fused" / f"fused_only_k{largest:02d}.png"
    if fused_v0.is_file():
        at_largest["fused_v0"] = read_png(fused_v0)

    # 2. evaluation: only now are clean frames read
    detector, embedder, lpips_distance = judges()[:3]
    reference = clean_reference(read_png(faces[0]["clean_frame"]), faces[0]["box"], detector)
    inside = inside_mask(anchor)

    def row(method, image, k, fell_back=()):
        return {"clip": clip, **damage, "k": k, "method": method,
                **compare(image, reference, detector, embedder, lpips_distance),
                **valid_metrics(image, reference, inside, detector, embedder),
                "frames_available": len(faces),
                "frames_used": len(results[k or largest].used),
                "fallback": int(bool(fell_back)), "fallback_reasons": " ".join(fell_back)}

    rows = [row(name, image, 0) for name, image in singles.items()]
    rows += [row("fused_v1", finals[k][0], k, finals[k][2]) for k in ks]
    rows += [row(name, image, largest) for name, image in at_largest.items()]
    stored = v0_dir / "metrics.csv"
    if stored.is_file():
        with open(stored, encoding="utf-8") as handle:
            rows += [r for r in csv.DictReader(handle)
                     if (r["method"], r["k"]) == ("template", str(largest))]

    # 3. outputs
    out_dir.mkdir(parents=True)
    custody = CustodyLog(out_dir / "custody_log.jsonl", "run_fusion_v1")
    for path in (run / "selection.json", run / "faces.csv",
                 *(f[key] for f in faces for key in ("crop", "clean_frame"))):
        custody.add(path, "input")

    def save(relative, image):
        path = out_dir / relative
        path.parent.mkdir(exist_ok=True)
        save_png(path, image)
        custody.add(path, "output")

    for k in ks:
        save(f"fused/fused_v1_k{k:02d}.png", finals[k][0])
    for name, image in at_largest.items():
        save(f"fused/{name}.png", image)
    save("fused/anchor_inside.png", inside.astype(np.uint8) * 255)
    for name, values, top in (("support_count", result.support, max(len(result.used), 1)),
                              ("fusion_std", result.std, 64)):
        save(f"maps/{name}_k{largest:02d}.png", heatmap(values, top))
        path = out_dir / "maps" / f"{name}_k{largest:02d}.npy"
        np.save(path, values)
        custody.add(path, "output")

    columns = {
        "damaged anchor": anchor, "bicubic anchor": singles.get("bicubic_128"),
        "denoised anchor": at_largest["denoised_anchor"],
        "gfpgan_v1.4": singles.get("gfpgan_v1.4"),
        "codeformer_w1.0": singles.get("codeformer_w1.0"),
        "fused_v0": at_largest.get("fused_v0"), "fused_v1": final,
        "support_count": heatmap(result.support, max(len(result.used), 1)),
        "clean reference": reference,
    }
    ids = {(r["method"], int(r["k"])): float(r["identity_glintr100"]) for r in rows}
    index, labels = faces[0]["index"], {}
    for column, key in (("damaged anchor", ("damaged_input", 0)),
                        ("bicubic anchor", ("bicubic_128", 0)),
                        ("denoised anchor", ("denoised_anchor", largest)),
                        ("gfpgan_v1.4", ("gfpgan_v1.4", 0)),
                        ("codeformer_w1.0", ("codeformer_w1.0", 0)),
                        ("fused_v0", ("fused_v0", largest)), ("fused_v1", ("fused_v1", largest))):
        value = ids.get(key, math.nan)
        labels[column, index] = "no id" if math.isnan(value) else f"id {value:.2f}"
    if reasons:
        labels["fused_v1", index] += " fallback"
    labels["clean reference", index] = f"{clip} {damage['preset']} {damage['seed']}"
    save("comparison_grid.png",
         grid([index], list(columns), {n: {index: i} for n, i in columns.items()}, labels))

    with open(out_dir / "metrics.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, FIELDS, extrasaction="ignore", restval="nan")
        writer.writeheader()
        writer.writerows(rows)
    custody.add(out_dir / "metrics.csv", "output")
    summary = {
        "clip": clip, **damage, "run": str(run), "reference_found": reference is not None,
        "frames_available": len(faces), "frames_used": {k: len(r.used) for k, r in results.items()},
        "fallback": {k: finals[k][2] for k in ks}, "gain_change": result.gain_change,
        "offset": result.offset, "supported_fraction": result.supported_fraction,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    custody.add(out_dir / "summary.json", "output")
    return summary
