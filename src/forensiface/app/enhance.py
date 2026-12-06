"""Evidence output and confidence: bicubic anchor, denoised anchor, fusion-v1 and its map.

No clean video exists for real evidence, so this runs fusion-v1 directly on the damaged crops of a
selection run. Generative restorers are only run on request, or inside the confidence map, which
needs their disagreement; their images are shown and exported only when the user turns them on.
"""

from functools import partial
from pathlib import Path

import numpy as np

from forensiface.confidence.maps import (
    INFERRED_FRACTION,
    overlay,
    restorer_disagreement,
    uncertainty_maps,
)
from forensiface.detect.detector import PROJECT_ROOT
from forensiface.fuse.fusion import Frame
from forensiface.fuse.run import ranked_frames
from forensiface.fuse.v1 import denoised_anchor, finalize, fuse_v1, inside_mask
from forensiface.restore import Bicubic128
from forensiface.select.pipeline import read_png

W600K = PROJECT_ROOT / "models" / "buffalo_l" / "w600k_r50.onnx"
RESTORERS = ("gfpgan_v1.4", "codeformer_w0.0", "codeformer_w0.5", "codeformer_w1.0")


def embedder():
    """crop -> recognition embedding (the w600k model fusion-v1 uses)."""
    from forensiface.detect.detector import EvalEmbedder
    from forensiface.utils.align import FFHQ_512

    model = EvalEmbedder(W600K)
    return lambda crop: model(crop, FFHQ_512)


def selected_crops(run_dir: Path) -> tuple[list, list, list]:
    """Damaged crops of the selected frames, best first, with their quality and frontalness."""
    faces = ranked_frames(Path(run_dir))
    return ([read_png(f["crop"]) for f in faces], [f["quality"] for f in faces],
            [f["frontalness"] for f in faces])


def enhance_crops(crops: list, qualities: list, frontalness: list, embed) -> dict:
    """fusion-v1 on ``crops`` (the first is the anchor) with its fallback decision."""
    if not crops:
        raise ValueError("no selected frames to enhance")
    frames = [Frame(c, q, f) for c, q, f in zip(crops, qualities, frontalness)]
    embeddings = [embed(c) for c in crops]
    result = fuse_v1(frames, embeddings)
    final, candidate, reasons = finalize(result, frames, embeddings, embed)
    return {"anchor_bicubic": Bicubic128().restore(crops[0]),
            "denoised_anchor": denoised_anchor(crops[0]), "fused_v1": final,
            "candidate": candidate, "fallback": reasons, "frames_used": len(result.used),
            "frames_available": len(crops), "support": result.support, "std": result.std,
            "inside": inside_mask(crops[0]), "supported_fraction": result.supported_fraction}


def restorer_outputs(anchor: np.ndarray, names: tuple = RESTORERS) -> dict:
    """GFPGAN / CodeFormer on the anchor crop. Raises if their weights are missing."""
    from forensiface.restore.baselines import restore_all
    from forensiface.restore.official import GFPGAN, CodeFormer, missing

    if missing():
        raise FileNotFoundError(f"missing {missing()}; run python scripts/download_models.py")
    factories = {"gfpgan_v1.4": GFPGAN, **{f"codeformer_w{w}": partial(CodeFormer, w)
                                           for w in (0.0, 0.5, 1.0)}}
    outputs, _ = restore_all({0: anchor}, {n: factories[n] for n in names})
    return {name: images[0] for name, images in outputs.items()}


def confidence_maps(enhanced: dict, restored: dict) -> dict:
    """The four confidence-v0 maps (higher = less trustworthy)."""
    return uncertainty_maps(enhanced["support"], enhanced["std"],
                            restorer_disagreement(list(restored.values())), enhanced["inside"])


def inferred_at(combined: np.ndarray, support: np.ndarray, inside: np.ndarray,
                fraction: float = INFERRED_FRACTION) -> np.ndarray:
    """confidence-v0's inferred mask with the share of least-trusted pixels set by ``fraction``."""
    limit = np.quantile(combined[inside], 1 - fraction) if inside.any() else 0
    return ~inside | (support == 0) | (combined > limit)


def confidence_overlay(output: np.ndarray, enhanced: dict, maps: dict, fraction: float) -> np.ndarray:
    mask = inferred_at(maps["combined"], enhanced["support"], enhanced["inside"], fraction)
    return overlay(output, mask, f"least trusted {fraction:.0%} marked inferred")
