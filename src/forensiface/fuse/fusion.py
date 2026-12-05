"""Validity masks, weighted mean and median fusion, per-pixel maps and embedding fusion."""

from dataclasses import dataclass

import cv2
import numpy as np

from forensiface.fuse.align import MAX_FRONTALNESS_GAP, pose_gate, register

# the selector's own detectors of lost blocks and cracks, reused rather than copied
from forensiface.select.quality import _block_mask, _line_mask
from forensiface.select.reject import unit

SALT_PEPPER_STEP = 60  # gray levels away from the 5x5 median
LINE_MASK_SIZE = 256  # the crack detector expects lines thinner than 5 pixels
MIN_FRAME_WEIGHT = 0.05


@dataclass
class Frame:
    """One selected frame, from the damaged video only."""

    crop: np.ndarray  # aligned 512 BGR
    quality: float  # frame weight, see frame_quality
    frontalness: float


@dataclass
class Fused:
    median: np.ndarray
    mean: np.ndarray
    support: np.ndarray  # frames contributing to each pixel
    std: np.ndarray  # weighted standard deviation of their gray values
    used: list[int]  # positions of the frames that passed the pose gate


def frame_quality(embed_norm: float, sharpness: float) -> float:
    return max(MIN_FRAME_WEIGHT, 0.5 * embed_norm + 0.5 * sharpness)


def validity(crop: np.ndarray) -> np.ndarray:
    """True where a pixel can be used: not a lost block, crack, outlier or outside the frame."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    size = (LINE_MASK_SIZE, LINE_MASK_SIZE)
    small = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
    small_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    lines = _line_mask(small_gray, _block_mask(small, small_gray))
    lines = cv2.resize(lines, gray.shape[::-1], interpolation=cv2.INTER_NEAREST)
    outliers = cv2.absdiff(gray, cv2.medianBlur(gray, 5)) > SALT_PEPPER_STEP
    bad = (
        (_block_mask(crop, gray) > 0)
        | (cv2.dilate(lines, np.ones((7, 7), np.uint8)) > 0)
        | (cv2.dilate(outliers.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        | (crop.max(axis=2) == 0)  # outside the frame
    )
    return ~bad


def weighted_median(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Per pixel and channel over axis 0. ``values`` (N, H, W, 3), ``weights`` (N, H, W).

    The smallest value at which the cumulative weight reaches half. Needs a positive total.
    """
    result = np.empty(values.shape[1:], values.dtype)
    half = weights.sum(axis=0) / 2
    for channel in range(values.shape[3]):
        order = np.argsort(values[..., channel], axis=0, kind="stable")
        cumulative = np.cumsum(np.take_along_axis(weights, order, axis=0), axis=0)
        at = np.argmax(cumulative >= half - 1e-9, axis=0)[None]
        ranked = np.take_along_axis(values[..., channel], order, axis=0)
        result[..., channel] = np.take_along_axis(ranked, at, axis=0)[0]
    return result


def fuse(frames: list[Frame], max_frontalness_gap: float = MAX_FRONTALNESS_GAP) -> Fused:
    """Fuse ``frames``, the first being the anchor. Where no frame is usable: the anchor's pixel."""
    if not frames:
        raise ValueError("nothing to fuse")
    used = pose_gate([f.frontalness for f in frames], max_frontalness_gap)
    anchor = frames[0].crop
    anchor_valid = validity(anchor)
    crops, weights = [anchor], [frames[0].quality * anchor_valid]
    for i in used[1:]:
        warped, mask, confidence = register(
            anchor, frames[i].crop, anchor_valid, validity(frames[i].crop))
        crops.append(warped)
        weights.append(frames[i].quality * mask * confidence)
    values = np.stack(crops)
    weight = np.stack(weights).astype(np.float32)
    support = (weight > 0).sum(axis=0)
    empty = support == 0
    weight[0][empty] = 1  # fall back to the anchor
    total = weight.sum(axis=0)

    mean = np.einsum("nhw,nhwc->hwc", weight, values.astype(np.float32)) / total[..., None]
    gray = np.stack([cv2.cvtColor(c, cv2.COLOR_BGR2GRAY) for c in crops]).astype(np.float32)
    centre = (weight * gray).sum(axis=0) / total
    std = np.sqrt((weight * (gray - centre) ** 2).sum(axis=0) / total)
    std[support < 2] = 0
    return Fused(
        median=weighted_median(values, weight),
        mean=np.clip(mean.round(), 0, 255).astype(np.uint8),
        support=support.astype(np.uint8), std=std.astype(np.float32), used=used,
    )


def template(embeddings: list[np.ndarray], qualities: list[float]) -> np.ndarray:
    """Embedding-level fusion: the quality-weighted mean of unit embeddings, unit length."""
    return unit(sum(q * unit(e) for e, q in zip(embeddings, qualities, strict=True)))
