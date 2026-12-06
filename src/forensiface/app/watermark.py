"""Watermarks. Every image the dashboard shows or exports goes through ``stamp`` / ``export_image``."""

from pathlib import Path

import cv2
import numpy as np

from forensiface.app.custody import CaseLog
from forensiface.utils.io import save_png

ENHANCED = "ENHANCED - NOT ORIGINAL EVIDENCE"
AI_GENERATED = "AI-GENERATED DETAIL - MAY NOT MATCH THE REAL PERSON"
BANNER_HEIGHT = 40


def _fit(text: str, width: int, thickness: int = 2) -> float:
    """Font scale at which ``text`` fills most of ``width``."""
    (w, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, thickness)
    return max(0.3, min(1.2, 0.94 * width / w))


def _banner(width: int, text: str, background: tuple) -> np.ndarray:
    strip = np.empty((BANNER_HEIGHT, width, 3), np.uint8)
    strip[:] = background
    scale = _fit(text, width)
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.putText(strip, text, ((width - w) // 2, (BANNER_HEIGHT + h) // 2),
                cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
    return strip


def _diagonal(image: np.ndarray, text: str) -> np.ndarray:
    """``text`` large across the image, slanted, in red."""
    h, w = image.shape[:2]
    scale = _fit(text, int(0.9 * np.hypot(w, h)), 3)
    layer = np.zeros((h, w), np.uint8)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 3)
    cv2.putText(layer, text, ((w - tw) // 2, (h + th) // 2), cv2.FONT_HERSHEY_SIMPLEX, scale,
                255, 3, cv2.LINE_AA)
    turn = cv2.getRotationMatrix2D((w / 2, h / 2), 30, 1.0)
    mask = cv2.warpAffine(layer, turn, (w, h)).astype(np.float32)[..., None] / 255 * 0.8
    red = np.array((40, 40, 255), np.float32)
    return (image * (1 - mask) + red * mask).astype(np.uint8)


def stamp(image: np.ndarray, ai: bool = False) -> np.ndarray:
    """A copy of ``image`` with the ENHANCED banner below it; with ``ai`` also a second banner and a
    large diagonal AI-GENERATED warning across the picture."""
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    image = np.ascontiguousarray(image[..., :3], dtype=np.uint8)
    width = image.shape[1]
    parts = [_diagonal(image, AI_GENERATED) if ai else image]
    if ai:
        parts.append(_banner(width, AI_GENERATED, (0, 0, 180)))
    parts.append(_banner(width, ENHANCED, (40, 40, 40)))
    return np.vstack(parts)


def export_image(path: Path | str, image: np.ndarray, log: CaseLog, step: str, ai: bool = False,
                 parameters: dict | None = None) -> Path:
    """Write the stamped image to a NEW file and log it. The only way the dashboard writes images."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists; exported evidence is never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    save_png(path, stamp(image, ai))
    marks = [ENHANCED] + ([AI_GENERATED] if ai else [])
    log.record(step, path, role="export", parameters={**(parameters or {}), "watermark": marks})
    return path
