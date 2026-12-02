"""Align a face to a canonical 5-point template with a similarity transform."""

import cv2
import numpy as np

# Standard ArcFace template for 112x112 crops.
ARCFACE_112 = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]]
)
# FFHQ template used by 512x512 restoration models (GFPGAN, CodeFormer via facexlib).
FFHQ_512 = np.array(
    [[192.98138, 239.94708], [318.90277, 240.1936], [256.63416, 314.01935],
     [201.26117, 371.41043], [313.08905, 371.15118]]
)
TEMPLATES = {112: ARCFACE_112, 512: FFHQ_512}


def similarity_transform(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Least-squares 2x3 matrix (rotation, uniform scale, shift; no mirroring)."""
    x, y = source[:, 0], source[:, 1]
    one, zero = np.ones_like(x), np.zeros_like(x)
    # u = a*x - b*y + tx,  v = b*x + a*y + ty
    system = np.vstack([np.column_stack([x, -y, one, zero]), np.column_stack([y, x, zero, one])])
    a, b, tx, ty = np.linalg.lstsq(system, np.concatenate([target[:, 0], target[:, 1]]),
                                   rcond=None)[0]
    return np.array([[a, -b, tx], [b, a, ty]])


def align_face(frame: np.ndarray, landmarks: np.ndarray, size: int) -> np.ndarray:
    """Return the aligned ``size`` x ``size`` crop (112 or 512). Off-frame areas are black."""
    matrix = similarity_transform(np.asarray(landmarks, dtype=float), TEMPLATES[size])
    return cv2.warpAffine(frame, matrix, (size, size), flags=cv2.INTER_LINEAR)
