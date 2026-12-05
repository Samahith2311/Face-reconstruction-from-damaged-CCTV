"""fusion-v1 (docs/step4b_prereg.md). Like fusion-v0 it only ever sees damaged crops.

On top of v0: per-frame photometric matching to the anchor, no filling outside the anchor's frame,
identity-agreement frame weights, temporal outlier rejection, a Laplacian pyramid blend, and a
fallback to the anchor when consistency checks fail.
"""

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

from forensiface.fuse.align import MAX_FRONTALNESS_GAP, pose_gate, register
from forensiface.fuse.fusion import (
    LINE_MASK_SIZE,
    SALT_PEPPER_STEP,
    Frame,
    template,
    weighted_median,
)
from forensiface.restore import Bicubic128
from forensiface.select.quality import _block_mask, _line_mask
from forensiface.select.reject import unit

BLOCK_DILATE, LINE_DILATE, INSIDE_ERODE = 9, 11, 5
MIN_CONFIDENCE = 0.5
GAIN_LIMITS, OFFSET_LIMIT, MIN_MATCH_PIXELS = (0.7, 1.4), 40.0, 1000
IDENTITY_MADS, MIN_IDENTITY_WEIGHT = 1.5, 0.05
OUTLIER_FLOOR, OUTLIER_MADS = 25.0, 3.0
PYRAMID_LEVELS = 5
MAD_TO_SIGMA = 1.4826
# fallback checks
MIN_SUPPORTED_FRACTION, MAX_GAIN_CHANGE, MAX_OFFSET = 0.5, 0.25, 30.0


@dataclass
class Result:
    image: np.ndarray  # fused crop, before resampling
    support: np.ndarray  # frames contributing to each pixel, 0 outside the anchor's frame
    std: np.ndarray  # weighted standard deviation of their gray values
    inside: np.ndarray  # the anchor's inside-frame area
    used: list[int]  # positions of the frames that contributed
    gain_change: float  # median over used non-anchor frames of the largest |gain - 1|
    offset: float  # median over used non-anchor frames of the largest |offset|

    @property
    def supported_fraction(self) -> float:
        return float((self.support[self.inside] >= 2).mean()) if self.inside.any() else 0.0


def inside_mask(crop: np.ndarray) -> np.ndarray:
    """False in exactly-black areas that reach the crop border: beyond the source frame."""
    black = (crop.max(axis=2) == 0).astype(np.uint8)
    _, labels = cv2.connectedComponents(black)
    edges = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    return ~((black > 0) & np.isin(labels, np.unique(edges)))


def _dilate(mask: np.ndarray, size: int) -> np.ndarray:
    return cv2.dilate(mask.astype(np.uint8), np.ones((size, size), np.uint8)) > 0


def usable_pixels(crop: np.ndarray) -> np.ndarray:
    """Inside the frame and not on a lost block, crack or salt-and-pepper outlier."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    size = (LINE_MASK_SIZE, LINE_MASK_SIZE)
    small = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
    small_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    lines = _line_mask(small_gray, _block_mask(small, small_gray))
    lines = cv2.resize(lines, gray.shape[::-1], interpolation=cv2.INTER_NEAREST)
    outliers = cv2.absdiff(gray, cv2.medianBlur(gray, 5)) > SALT_PEPPER_STEP
    bad = (_dilate(_block_mask(crop, gray) > 0, BLOCK_DILATE) | _dilate(lines > 0, LINE_DILATE)
           | _dilate(outliers, 3))
    inside = cv2.erode(inside_mask(crop).astype(np.uint8),
                       np.ones((INSIDE_ERODE, INSIDE_ERODE), np.uint8)) > 0
    return inside & ~bad


def photometric(
    anchor: np.ndarray, warped: np.ndarray, mutual: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Per-channel gain and offset bringing ``warped`` to the anchor, from ``mutual`` pixels.

    Robust: interquartile ranges and medians of blurred pixels. None with too few pixels.
    """
    mutual = cv2.erode(mutual.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if mutual.sum() < MIN_MATCH_PIXELS:
        return None
    a, b = (np.percentile(cv2.GaussianBlur(x.astype(np.float32), (0, 0), 2)[mutual],
                          (25, 50, 75), axis=0) for x in (anchor, warped))
    gain = np.clip((a[2] - a[0]) / np.maximum(b[2] - b[0], 1.0), *GAIN_LIMITS)
    offset = np.clip(a[1] - gain * b[1], -OFFSET_LIMIT, OFFSET_LIMIT)
    corrected = np.clip(warped * gain + offset, 0, 255).astype(np.float32)
    return corrected, gain, offset


def identity_weights(embeddings: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """(cosine of each embedding to the mean of the others, keep flags). The first is kept."""
    vectors = np.stack([unit(e) for e in embeddings])
    if len(vectors) < 2:
        return np.ones(len(vectors)), np.ones(len(vectors), bool)
    total = vectors.sum(axis=0)
    sims = np.array([float(v @ unit(total - v)) for v in vectors])
    middle = np.median(sims)
    spread = MAD_TO_SIGMA * np.median(np.abs(sims - middle))
    keep = sims >= middle - IDENTITY_MADS * spread - 1e-9
    keep[0] = True
    return sims, keep


def _masked_median(values: np.ndarray, usable: np.ndarray) -> np.ndarray:
    """Median over axis 0 of the usable values; inf where there are none."""
    ordered = np.sort(np.where(usable, values, np.inf), axis=0)
    count = usable.sum(axis=0)
    low = np.take_along_axis(ordered, (np.maximum(count - 1, 0) // 2)[None], axis=0)[0]
    high = np.take_along_axis(ordered, (count // 2)[None], axis=0)[0]
    return np.where(count > 0, (low + high) / 2, np.inf)


def temporal_outliers(gray: np.ndarray, usable: np.ndarray) -> np.ndarray:
    """Values (N, H, W) far from the per-pixel median of the usable ones, where there are 3+."""
    middle = _masked_median(gray, usable)
    middle = np.where(np.isfinite(middle), middle, 0)
    distance = np.abs(gray - middle)
    mad = _masked_median(distance, usable)
    limit = np.maximum(OUTLIER_FLOOR, OUTLIER_MADS * MAD_TO_SIGMA * np.where(
        np.isfinite(mad), mad, 0))
    return usable & (distance > limit) & (usable.sum(axis=0) >= 3)


def pyramid_blend(images: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Laplacian pyramid of each image, mixed by the Gaussian pyramid of its weight map."""
    total, norm = [0] * PYRAMID_LEVELS, [0] * PYRAMID_LEVELS
    for image, weight in zip(images, weights):
        gauss, mask = [image], [weight]
        for _ in range(PYRAMID_LEVELS - 1):
            gauss.append(cv2.pyrDown(gauss[-1]))
            mask.append(cv2.pyrDown(mask[-1]))
        for level in range(PYRAMID_LEVELS):
            band = gauss[level]
            if level + 1 < PYRAMID_LEVELS:
                band = band - cv2.pyrUp(gauss[level + 1], dstsize=band.shape[1::-1])
            total[level] = total[level] + band * mask[level][..., None]
            norm[level] = norm[level] + mask[level]
    bands = [t / np.maximum(n, 1e-8)[..., None] for t, n in zip(total, norm)]
    result = bands[-1]
    for band in bands[-2::-1]:
        result = cv2.pyrUp(result, dstsize=band.shape[1::-1]) + band
    return result


def fuse_v1(
    frames: list[Frame], embeddings: list[np.ndarray], operator: str = "pyramid",
    id_weight: bool = True, photo: bool = True,
) -> Result:
    """Fuse ``frames``, the first being the anchor. ``operator``: pyramid, mean or median."""
    if not frames or len(frames) != len(embeddings):
        raise ValueError("need one embedding per frame, and at least one frame")
    used = pose_gate([f.frontalness for f in frames], MAX_FRONTALNESS_GAP)
    identity = np.ones(len(used))
    if id_weight:
        sims, keep = identity_weights([embeddings[i] for i in used])
        identity = np.maximum(sims, MIN_IDENTITY_WEIGHT)[keep]
        used = [i for i, k in zip(used, keep) if k]

    anchor = frames[0].crop
    inside, anchor_usable = inside_mask(anchor), usable_pixels(anchor)
    values = [anchor.astype(np.float32)]
    weights = [frames[0].quality * identity[0] * anchor_usable]
    kept, gains, offsets = [0], [], []
    for i, agreement in zip(used[1:], identity[1:]):
        warped, mask, confidence = register(
            anchor, frames[i].crop, anchor_usable, usable_pixels(frames[i].crop))
        trusted = mask & (confidence >= MIN_CONFIDENCE) & inside
        corrected = warped.astype(np.float32)
        if photo:
            matched = photometric(anchor, warped, trusted & anchor_usable)
            if matched is None:
                continue
            corrected, gain, offset = matched
            gains.append(float(np.abs(gain - 1).max()))
            offsets.append(float(np.abs(offset).max()))
        values.append(corrected)
        weights.append(frames[i].quality * agreement * confidence * trusted)
        kept.append(i)

    values = np.stack(values).astype(np.float32)
    weight = np.stack(weights).astype(np.float32)
    gray = np.stack([cv2.cvtColor(v, cv2.COLOR_BGR2GRAY) for v in values])
    weight[temporal_outliers(gray, weight > 0)] = 0
    support = (weight > 0).sum(axis=0)
    empty = support == 0
    weight[0][empty] = 1  # nothing usable: the anchor's pixel
    total = weight.sum(axis=0)
    mean = np.einsum("nhw,nhwc->hwc", weight, values) / total[..., None]
    centre = (weight * gray).sum(axis=0) / total
    std = np.sqrt((weight * (gray - centre) ** 2).sum(axis=0) / total)
    std[(support < 2) | ~inside] = 0
    support[~inside] = 0

    if operator == "median":
        image = weighted_median(values, weight)
    elif operator == "mean":
        image = mean
    elif operator == "pyramid":
        filled = np.where((weight > 0)[..., None], values, mean[None]).astype(np.float32)
        image = pyramid_blend(filled, weight)
    else:
        raise ValueError(f"unknown operator {operator}")
    image = np.clip(np.round(image), 0, 255).astype(np.uint8)
    image[empty | ~inside] = anchor[empty | ~inside]
    return Result(
        image=image, support=support.astype(np.uint8), std=std.astype(np.float32), inside=inside,
        used=kept, gain_change=float(np.median(gains)) if gains else 0.0,
        offset=float(np.median(offsets)) if offsets else 0.0)


def fallback_reasons(result: Result, candidate_sim: float, anchor_sim: float) -> list[str]:
    checks = (
        ("too_few_frames", len(result.used) < 2),
        ("low_support", result.supported_fraction < MIN_SUPPORTED_FRACTION),
        ("large_gain", result.gain_change > MAX_GAIN_CHANGE),
        ("large_offset", result.offset > MAX_OFFSET),
        ("template_disagrees", candidate_sim < anchor_sim),
    )
    return [name for name, failed in checks if failed]


def finalize(
    result: Result, frames: list[Frame], embeddings: list[np.ndarray], embed: Callable
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """(final output, candidate before the fallback, reasons for falling back).

    ``embed`` maps a 512 crop to a recognition embedding. Agreement is measured against the
    template of the used non-anchor damaged frames, so neither side contains itself.
    """
    resample = Bicubic128().restore
    candidate, anchor = resample(result.image), resample(frames[0].crop)
    others = result.used[1:]
    candidate_sim = anchor_sim = 0.0
    if others:
        target = template([embeddings[i] for i in others], [frames[i].quality for i in others])
        candidate_sim = float(unit(embed(candidate)) @ target)
        anchor_sim = float(unit(embed(anchor)) @ target)
    reasons = fallback_reasons(result, candidate_sim, anchor_sim)
    return (anchor if reasons else candidate), candidate, reasons


def denoised_anchor(crop: np.ndarray) -> np.ndarray:
    """Control baseline: non-local means on the single anchor frame, then bicubic."""
    return Bicubic128().restore(cv2.fastNlMeansDenoisingColored(crop, None, 10, 10, 7, 21))
