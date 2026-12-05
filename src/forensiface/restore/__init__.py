"""Single-frame face restoration baselines.

A restorer takes one aligned 512x512 BGR uint8 face crop (FFHQ template) and returns another. It
runs no detector, pastes nothing back and sees nothing but the damaged crop.
"""

from typing import Protocol

import cv2
import numpy as np

CROP_SHAPE = (512, 512, 3)


class Restorer(Protocol):
    name: str

    def restore(self, img_bgr_512: np.ndarray) -> np.ndarray: ...


def check_crop(image: np.ndarray) -> np.ndarray:
    if image.shape != CROP_SHAPE or image.dtype != np.uint8:
        raise ValueError(f"expected a {CROP_SHAPE} uint8 crop, got {image.shape} {image.dtype}")
    return image


class Bicubic128:
    """No learning: shrink to 128x128 (area averaging), then enlarge bicubically."""

    name = "bicubic_128"

    def restore(self, img_bgr_512: np.ndarray) -> np.ndarray:
        small = cv2.resize(check_crop(img_bgr_512), (128, 128), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (512, 512), interpolation=cv2.INTER_CUBIC)
