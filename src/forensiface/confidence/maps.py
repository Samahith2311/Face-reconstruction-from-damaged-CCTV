"""Uncertainty maps (higher = less trustworthy), their scores against a reference, and the overlay.

Only ``scores`` takes a clean image, and only as a per-pixel error already computed.
"""

import cv2
import numpy as np
from scipy.stats import rankdata, spearmanr

MAPS = ("support_count", "fusion_std", "restorer_disagreement", "combined")
HIGH_ERROR_FRACTION = 0.2
FRACTIONS = tuple(round(0.1 * i, 1) for i in range(1, 11))
INFERRED_FRACTION = 0.25
SEED = 0


def restorer_disagreement(restored: list[np.ndarray]) -> np.ndarray:
    if len(restored) < 2:
        raise ValueError("disagreement needs at least two restorer outputs")
    return np.stack(restored).astype(np.float32).std(axis=0).mean(axis=2)


def _ranks(values: np.ndarray) -> np.ndarray:
    return (rankdata(values) - 1) / max(len(values) - 1, 1)


def uncertainty_maps(
    support: np.ndarray, std: np.ndarray, disagreement: np.ndarray, inside: np.ndarray
) -> dict[str, np.ndarray]:
    """The four maps. ``combined`` is ranked over ``inside``; outside it is 1."""
    spread = np.where(support >= 2, std, max(float(std.max()), 1.0)).astype(np.float32)
    maps = {"support_count": -support.astype(np.float32), "fusion_std": spread,
            "restorer_disagreement": disagreement.astype(np.float32)}
    combined = np.ones(inside.shape, np.float32)
    combined[inside] = np.mean([_ranks(m[inside]) for m in maps.values()], axis=0)
    return {**maps, "combined": combined}


def auroc(score: np.ndarray, positive: np.ndarray) -> float:
    hits = int(positive.sum())
    misses = positive.size - hits
    if not hits or not misses:
        return float("nan")
    return float((rankdata(score)[positive].sum() - hits * (hits + 1) / 2) / (hits * misses))


def scores(uncertainty: np.ndarray, error: np.ndarray) -> dict:
    """AUROC, Spearman and the sparsification curve for 1-D uncertainty and error."""
    high = np.zeros(error.size, bool)
    high[np.argsort(error, kind="stable")[-int(round(HIGH_ERROR_FRACTION * error.size)):]] = True
    shuffled = np.random.default_rng(SEED).permutation(error.size)
    order = shuffled[np.argsort(uncertainty[shuffled], kind="stable")]  # most confident first
    cumulative = np.cumsum(error[order], dtype=float)
    curve = [float(cumulative[n - 1] / n)
             for n in (max(1, int(round(f * error.size))) for f in FRACTIONS)]
    constant = np.ptp(uncertainty) == 0 or np.ptp(error) == 0
    return {"auroc": auroc(uncertainty, high),
            "spearman": float("nan") if constant
            else float(spearmanr(-uncertainty, error).statistic),
            "curve": curve}


def inferred_mask(combined: np.ndarray, support: np.ndarray, inside: np.ndarray) -> np.ndarray:
    limit = np.quantile(combined[inside], 1 - INFERRED_FRACTION) if inside.any() else 0
    return ~inside | (support == 0) | (combined > limit)


def overlay(image: np.ndarray, inferred: np.ndarray, note: str = "") -> np.ndarray:
    """``image`` with inferred pixels desaturated and hatched, over a legend strip."""
    gray = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    y, x = np.indices(inferred.shape)
    marked = np.where(((x + y) % 10 < 2)[..., None], 255, gray).astype(np.uint8)
    marked = np.where(inferred[..., None], marked, image)
    strip = np.zeros((52, image.shape[1], 3), np.uint8)
    cv2.rectangle(strip, (8, 6), (28, 24), (200, 150, 90), -1)
    cv2.rectangle(strip, (200, 6), (220, 24), (128, 128, 128), -1)
    cv2.line(strip, (200, 24), (220, 6), (255, 255, 255), 2)
    for words, at, row in (("observed", 34, 20), ("inferred", 226, 20), (note, 8, 44)):
        cv2.putText(strip, words, (at, row), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                    cv2.LINE_AA)
    return np.vstack([marked, strip])
