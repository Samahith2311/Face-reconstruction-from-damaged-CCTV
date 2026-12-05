"""Why does blockiness rise with SSIM in the damaged runs? Evidence for leaving it unscored.

    python scripts/experiment_blockiness.py --video data/raw/<clean clip>.mp4

Takes the face crops of every 8th frame, forces one JPEG quality at a time, and compares
blockiness with SSIM against the clean crop: once with JPEG alone, once after the severe preset's
downscale, blur and noise (no cracks or occlusion). Writes nothing.
"""

import argparse

import cv2
import numpy as np
from scipy.stats import spearmanr
from skimage.metrics import structural_similarity

from forensiface.damage.simulator import CCTVDamageSimulator
from forensiface.detect.detector import FaceDetector
from forensiface.select.quality import crop_box, quality_metrics
from forensiface.utils.io import read_frames

QUALITIES = (5, 10, 20, 35, 50, 75, 95)


def jpeg_only(frame, quality, index, total):
    ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)


def severe_chain(frame, quality, index, total):
    simulator = CCTVDamageSimulator.from_preset(
        "severe", 42, cracks=None, occlusion=None, frame_drop=None,
        jpeg={"quality": [quality, quality]})
    return simulator.apply(frame, index, total)[0]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--video", required=True)
    args = parser.parse_args()

    detector = FaceDetector()
    frames = list(enumerate(read_frames(args.video)))
    faces = [(i, frame, found) for i, frame in frames[::8] for found in detector.detect(frame)[:1]]
    print(f"{len(faces)} face crops")
    for name, damage in (("JPEG only", jpeg_only), ("downscale, blur, noise, then JPEG",
                                                    severe_chain)):
        table = np.zeros((len(faces), len(QUALITIES), 2))
        for row, (index, frame, found) in enumerate(faces):
            x1, y1, x2, y2 = crop_box(frame.shape, found.bbox)
            clean = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
            for column, quality in enumerate(QUALITIES):
                damaged = damage(frame, quality, index, len(frames))
                gray = cv2.cvtColor(damaged[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
                table[row, column] = (
                    quality_metrics(damaged, found.bbox, found.score, found.landmarks)
                    ["blockiness"],
                    structural_similarity(clean, gray, data_range=255))
        print(f"\n{name}:\n  quality  blockiness  SSIM")
        for quality, (blockiness, ssim) in zip(QUALITIES, table.mean(axis=0)):
            print(f"  {quality:7}  {blockiness:10.3f}  {ssim:.3f}")
        within = [spearmanr(r[:, 0], r[:, 1]).statistic for r in table if np.ptp(r[:, 0]) > 0]
        print(f"  within-crop Spearman of blockiness with SSIM, median: {np.median(within):.2f}")


if __name__ == "__main__":
    main()
