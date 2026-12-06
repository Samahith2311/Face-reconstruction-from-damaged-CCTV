"""Evaluate recovery on a development clip: every corruption kind and level, Annex B and MP4.

    venv/Scripts/python scripts/eval_recovery.py --video data/raw/me_walk_half.mp4 \
        --work outputs/recover_eval --report docs/recovery_eval.md

Encodes the clip once with ffmpeg (H.264, GOP 30, parameter sets repeated in the stream), corrupts
it with src/forensiface/recover/corrupt.py (seeds 1-3 for the random kinds), recovers, and reports
per condition: frames recovered, frames bit-identical to the clean decode, and frames in which the
pipeline's face detector (the frozen detector, every 3rd frame) finds a face. Development data only.
--work and --report must not exist. The report has no faces; --work does not leave the machine.
"""

import argparse
import csv
import hashlib
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from forensiface.recover import corrupt
from forensiface.recover.recover import recover

SEEDS = (1, 2, 3)
RANDOM_KINDS = ("flip", "zero", "delete")
STRIDE = 3
MAX_GOP = 30


def encode(video: Path, out: Path, fmt: str) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        sys.exit("error: ffmpeg is needed to encode the clean streams")
    command = [ffmpeg, "-v", "error", "-y", "-i", str(video), "-an", "-c:v", "libx264", "-preset",
               "medium", "-crf", "23", "-threads", "1", "-g", str(MAX_GOP), "-keyint_min",
               str(MAX_GOP), "-sc_threshold", "0", "-bf", "0", "-pix_fmt", "yuv420p",
               "-x264-params", "repeat-headers=1"]
    subprocess.run(command + (["-f", "h264"] if fmt == "annexb" else []) + [str(out)], check=True)
    return out


def decode_md5(path: Path) -> list[str]:
    capture, hashes = cv2.VideoCapture(str(path)), []
    while (ok := capture.read())[0]:
        hashes.append(hashlib.md5(ok[1].tobytes()).hexdigest())
    return hashes


def face_rate(frames: list, detector) -> float:
    sample = frames[::STRIDE]
    return sum(bool(detector.detect(f)) for f in sample) / len(sample) if sample else 0.0


def measure(report: dict, clean_md5: list[str], clean_rate: float, detector) -> dict:
    """Recovered, bit-identical (each clean frame counted once) and face-bearing fractions."""
    pool, exact = Counter(clean_md5), 0
    for md5 in report["frame_md5"]:
        if pool[md5] > 0:
            pool[md5] -= 1
            exact += 1
    n, got = len(clean_md5), report["frames_recovered"]
    rate = face_rate(report.get("frames", []), detector) if got else 0.0
    return {"recovered": got / n, "exact": exact / n,
            "faces": (rate * got) / (clean_rate * n) if clean_rate else 0.0,
            "gops_ok": report["gops_ok"], "gops_partial": report["gops_partial"],
            "gops_undecodable": report["gops_undecodable"], "format_found": report["format"]}


def conditions(fmt: str):
    for kind, levels in corrupt.LEVELS.items():
        if kind == "moov" and fmt != "mp4":
            continue
        for level in (1, 2, 3):
            if kind == "moov" and level > 1:
                continue
            for seed in (SEEDS if kind in RANDOM_KINDS else SEEDS[:1]):
                yield kind, level, seed


def bar_chart(rows: list[dict], path: Path) -> None:
    """Horizontal bars per condition: recovered (blue), bit-identical (green), face frames (orange)."""
    left, row_h, width = 230, 22, 900
    image = np.full((60 + row_h * len(rows), left + width + 20, 3), 255, np.uint8)
    cv2.putText(image, "recovered | bit-identical | frames with a face (share of the clean clip)",
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    for i, r in enumerate(rows):
        y = 40 + i * row_h
        cv2.putText(image, r["condition"], (6, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1,
                    cv2.LINE_AA)
        for j, (key, colour) in enumerate((("recovered", (200, 120, 40)), ("exact", (60, 160, 60)),
                                           ("faces", (40, 140, 230)))):
            cv2.rectangle(image, (left, y + j * 6), (left + int(width * min(r[key], 1)), y + j * 6 + 5),
                          colour, -1)
    cv2.line(image, (left, 30), (left, image.shape[0] - 10), (0, 0, 0), 1)
    cv2.imwrite(str(path), image)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.work.exists() or args.report.exists():
        sys.exit("error: --work and --report must not exist")
    from forensiface.detect.detector import FaceDetector
    detector = FaceDetector()
    args.work.mkdir(parents=True)
    results = []
    for fmt in ("annexb", "mp4"):
        clean = encode(args.video, args.work / f"clean.{'h264' if fmt == 'annexb' else 'mp4'}", fmt)
        clean_md5 = decode_md5(clean)
        capture, frames = cv2.VideoCapture(str(clean)), []
        while (ok := capture.read())[0]:
            frames.append(ok[1])
        clean_rate = face_rate(frames, detector)
        del frames
        data = clean.read_bytes()
        print(f"{fmt}: {len(clean_md5)} frames, {len(data)} bytes, face rate {clean_rate:.2f}",
              flush=True)
        for kind, level, seed in conditions(fmt):
            damaged, detail = corrupt.corrupt(data, kind, level, seed)
            name = f"{fmt}_{kind}{level}_s{seed}"
            source = args.work / f"{name}{clean.suffix}"
            source.write_bytes(damaged)
            report = recover(source, args.work / f"out_{name}", keep_frames=True)
            results.append({"format": fmt, "kind": kind, "level": level, "seed": seed,
                            **measure(report, clean_md5, clean_rate, detector)})
            source.unlink()
            shutil.rmtree(args.work / f"out_{name}")
            print(name, f"{results[-1]['recovered']:.2f}", f"{results[-1]['exact']:.2f}", flush=True)
    rows = []
    for key in dict.fromkeys((r["format"], r["kind"], r["level"]) for r in results):
        own = [r for r in results if (r["format"], r["kind"], r["level"]) == key]
        mean = {m: float(np.mean([r[m] for r in own])) for m in ("recovered", "exact", "faces")}
        rows.append({"condition": f"{key[0]} {key[1]} L{key[2]} (n={len(own)})", "format": key[0],
                     "kind": key[1], "level": key[2], "runs": len(own), **mean,
                     "min_recovered": min(r["recovered"] for r in own)})
    with open(args.work / "recovery_table.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    bar_chart(rows, args.report.with_suffix(".png"))
    lines = ["# Recovery evaluation (development clip only)", "",
             f"Clip `{args.video.name}`, H.264, GOP {MAX_GOP}, parameter sets repeated in the stream. "
             f"Random kinds: mean of seeds {SEEDS}; others one run. Fractions are of the clean "
             "clip's frames. `bit-identical` = frame hash equals a frame of the clean decode; "
             f"`faces` = frames with a detected face among the recovered, relative to the clean clip "
             f"(detector on every {STRIDE}rd frame).", "",
             "| condition | recovered | bit-identical | with a face | worst run recovered |",
             "|---|---|---|---|---|"]
    lines += [f"| {r['condition']} | {r['recovered']:.0%} | {r['exact']:.0%} | {r['faces']:.0%} | "
              f"{r['min_recovered']:.0%} |" for r in rows]
    lines += ["", f"![bars]({args.report.with_suffix('.png').name})", "",
              "Caveats: one clip, one encoder setting; MP4 files without in-band parameter sets "
              "cannot be recovered once the index is gone (see the tests); frames that decode can "
              "still contain concealed damage, which `bit-identical` exposes."]
    args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.report}")


if __name__ == "__main__":
    main()
