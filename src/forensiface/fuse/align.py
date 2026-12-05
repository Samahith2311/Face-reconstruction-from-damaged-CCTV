"""Register aligned 512 crops to an anchor with dense optical flow, and gate out other poses.

The crops arrive already aligned by the 5-point similarity transform. This refines that alignment
pixel by pixel and says how far each pixel's match can be trusted.
"""

import cv2
import numpy as np

# a frame this much more or less frontal than the anchor would ghost
MAX_FRONTALNESS_GAP = 0.25
# forward-backward disagreement in pixels: confidence exp(-(e / scale)^2), zero above the limit
FLOW_ERROR_SCALE = 1.5
FLOW_ERROR_LIMIT = 4.0
# flow over damaged pixels is meaningless: it is filled in from the undamaged ones around it
DAMAGE_MARGIN = 9
FILL_SIGMA = 24


def pose_gate(frontalness: list[float], max_gap: float = MAX_FRONTALNESS_GAP) -> list[int]:
    """Positions of the frames close enough in pose to the first one, the anchor."""
    return [i for i, value in enumerate(frontalness) if abs(value - frontalness[0]) <= max_gap]


def _flow_input(crop: np.ndarray) -> np.ndarray:
    # smoothed so the flow follows the face, not the noise
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(cv2.medianBlur(gray, 5), (0, 0), 2)


def _fill_flow(flow: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Replace the flow on and near damaged pixels by a smooth average of the undamaged flow.

    The crops are already aligned by their landmarks, so what motion is left varies slowly.
    """
    good = cv2.erode(valid.astype(np.uint8), np.ones((DAMAGE_MARGIN, DAMAGE_MARGIN), np.uint8))
    good = good.astype(np.float32)
    weight = cv2.GaussianBlur(good, (0, 0), FILL_SIGMA)[..., None]
    average = cv2.GaussianBlur(flow * good[..., None], (0, 0), FILL_SIGMA) / np.maximum(
        weight, 1e-6)
    return np.where(good[..., None] > 0, flow, average)


def register(
    anchor: np.ndarray, other: np.ndarray, anchor_valid: np.ndarray, valid: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Warp ``other`` onto ``anchor``.

    Returns (warped crop, warped validity mask, confidence in [0, 1] from the forward-backward
    check), all in the anchor's coordinates.
    """
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    first, second = _flow_input(anchor), _flow_input(other)
    # a match needs both ends: damage in either crop spoils the flow in both directions. The two
    # masks are combined without warping, since the crops are only a few pixels apart
    both = anchor_valid & valid
    forward = _fill_flow(dis.calc(first, second, None), both)
    backward = _fill_flow(dis.calc(second, first, None), both)
    height, width = first.shape
    x, y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    at_x, at_y = x + forward[..., 0], y + forward[..., 1]

    def sample(image, interpolation, **border):
        return cv2.remap(image, at_x, at_y, interpolation, **border)

    returned = sample(backward, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    error = np.linalg.norm(forward + returned, axis=2)
    confidence = np.exp(-((error / FLOW_ERROR_SCALE) ** 2)).astype(np.float32)
    inside = (at_x >= 0) & (at_x <= width - 1) & (at_y >= 0) & (at_y <= height - 1)
    confidence[(error > FLOW_ERROR_LIMIT) | ~inside] = 0
    warped = sample(other, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    mask = sample(valid.astype(np.uint8), cv2.INTER_NEAREST, borderValue=0) > 0
    return warped, mask, confidence
