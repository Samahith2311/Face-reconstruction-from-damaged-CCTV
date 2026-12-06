r"""Make the synthetic sample clip: a CCTV-like scene with NO real person and no face in it.

    python scripts/make_sample_clip.py                      # writes data/sample/sample_no_face.mp4
    python scripts/make_sample_clip.py --out other.mp4 --seed 7

Everything is drawn: a gradient "corridor", moving boxes and bars, light sensor noise and a
burnt-in caption. Nothing is face-shaped, so the face pipeline is expected to abstain
("INSUFFICIENT EVIDENCE"). That is the correct result for this clip, not a failure.
Prints size and SHA-256; refuses to keep a file of 5 MB or more.
"""

import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np

from forensiface.detect.detector import PROJECT_ROOT
from forensiface.utils.io import open_writer

DEFAULT_OUT = PROJECT_ROOT / "data" / "sample" / "sample_no_face.mp4"
MAX_BYTES = 5 * 2**20
CAPTION = "SYNTHETIC SAMPLE - NO REAL PERSON"


def frame_at(i: int, n: int, size: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """One BGR frame: static scene, two moving shapes, sensor noise, caption and counter."""
    width, height = size
    t = i / max(1, n - 1)
    ramp = np.linspace(60, 150, height, dtype=np.float32)[:, None]
    frame = np.dstack([np.repeat(ramp, width, 1)] * 3)
    frame[:, :, 0] += 12  # slight blue cast, like a cheap camera
    cv2.line(frame, (0, height - 70), (width, height - 120), (90, 90, 90), 3)  # "floor" edges
    cv2.line(frame, (0, height - 20), (width, height - 40), (90, 90, 90), 3)
    for x in range(40, width, 120):  # "doors" along the wall
        cv2.rectangle(frame, (x, 60), (x + 50, height - 110), (70, 75, 80), -1)
    box_x = int(-80 + t * (width + 160))  # a cart crossing the scene
    cv2.rectangle(frame, (box_x, height - 150), (box_x + 80, height - 80), (40, 120, 200), -1)
    bar_y = int(80 + 60 * np.sin(2 * np.pi * t))  # a swinging sign
    cv2.rectangle(frame, (width - 140, bar_y), (width - 40, bar_y + 18), (200, 200, 60), -1)
    frame += rng.normal(0, 4, frame.shape).astype(np.float32)
    frame = np.clip(frame, 0, 255).astype(np.uint8)
    cv2.rectangle(frame, (0, 0), (width, 26), (0, 0, 0), -1)
    cv2.putText(frame, f"{CAPTION}   frame {i:04d}", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def make_sample(out: Path, seed: int = 0, frames: int = 180, fps: float = 15.0,
                size: tuple[int, int] = (640, 360)) -> tuple[int, str]:
    """Write the clip and return (size in bytes, SHA-256). Raises if it would be 5 MB or more."""
    out.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    writer = open_writer(out, fps, size)
    try:
        for i in range(frames):
            writer.write(frame_at(i, frames, size, rng))
    finally:
        writer.release()
    data = out.read_bytes()
    if len(data) >= MAX_BYTES:
        out.unlink()
        raise ValueError(f"sample clip is {len(data)} bytes, not under {MAX_BYTES}")
    return len(data), hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    size, digest = make_sample(args.out, args.seed)
    print(f"wrote {args.out}\nsize {size} bytes ({size / 2**20:.2f} MB)\nsha256 {digest}")


if __name__ == "__main__":
    main()
