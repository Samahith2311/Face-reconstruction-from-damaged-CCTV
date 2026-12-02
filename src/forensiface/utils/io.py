"""Video read/write helpers built on OpenCV. Frames are uint8 BGR arrays."""

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np


def _open(path: Path | str) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"cannot open video: {path}")
    return capture


def video_info(path: Path | str) -> tuple[float, int]:
    """Return (fps, frame count). Frames are counted by decoding; container headers can lie."""
    capture = _open(path)
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = 0
        while capture.grab():
            count += 1
    finally:
        capture.release()
    # shortcut: assumes 25 fps when the file reports none, add an override if such footage shows up
    return (fps if fps > 0 else 25.0), count


def read_frames(path: Path | str) -> Iterator[np.ndarray]:
    capture = _open(path)
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                return
            yield frame
    finally:
        capture.release()


def open_writer(path: Path | str, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    """Open a video writer for frames of the given (width, height).

    Odd sizes need an .avi path: OpenCV's FFmpeg writers silently crop them to even.
    """
    avi = Path(path).suffix.lower() == ".avi"
    if size[0] % 2 or size[1] % 2:
        if not avi:
            raise ValueError(f"odd frame size {size} needs an .avi output: {path}")
        # OpenCV's built-in MJPEG writer is the one that keeps odd sizes
        writer = cv2.VideoWriter(
            str(path), cv2.CAP_OPENCV_MJPEG, cv2.VideoWriter_fourcc(*"MJPG"), fps, size
        )
    else:
        codec = "XVID" if avi else "mp4v"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
    if not writer.isOpened():
        raise OSError(f"cannot write video: {path}")
    return writer


def save_png(path: Path, frame: np.ndarray) -> None:
    """Save a frame as PNG. Unlike cv2.imwrite, failures raise and non-ASCII paths work."""
    ok, buffer = cv2.imencode(".png", frame)
    if not ok:
        raise OSError(f"cannot encode PNG: {path}")
    path.write_bytes(buffer.tobytes())


def write_synthetic_video(
    path: Path | str, n_frames: int = 90, size: tuple[int, int] = (320, 240), fps: float = 25.0
) -> None:
    """Write a test clip of moving shapes, so no real footage is needed."""
    width, height = size
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    writer = open_writer(path, fps, size)
    background = np.linspace(40, 200, width, dtype=np.uint8)
    background = np.dstack([np.tile(background, (height, 1))] * 3)
    radius = max(4, height // 8)
    try:
        for i in range(n_frames):
            t = i / max(1, n_frames - 1)
            frame = background.copy()
            center = (int(t * (width - 1)), height // 3)
            cv2.circle(frame, center, radius, (0, 0, 255), -1)
            x, y = int((1 - t) * (width - 2 * radius)), int(t * (height - 2 * radius))
            cv2.rectangle(frame, (x, y), (x + 2 * radius, y + 2 * radius), (0, 255, 0), -1)
            cv2.putText(frame, f"{i:04d}", (8, height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 1, cv2.LINE_AA)
            writer.write(frame)
    finally:
        writer.release()
