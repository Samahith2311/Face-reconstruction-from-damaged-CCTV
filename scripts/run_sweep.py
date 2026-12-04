"""Damage one video with several presets and seeds, select frames, and aggregate the results.

    python scripts/run_sweep.py --video data/raw/clip.mp4 --out outputs/sweep/

Writes <out>/<video>_<preset>_seed<seed>/ (select_frames.py outputs), <out>/sweep_summary.csv
(every quantity per seed with mean and standard deviation), <out>/sweep_summary.png and
<out>/metric_ablation.csv (all runs). Damaged videos go to --damaged-root.

The disk space for full frame PNGs is estimated first. Above 3 GB, --frames auto writes none:
frames are processed in memory and PNGs are saved only for the selected ones.
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

from forensiface.damage.simulator import PRESETS, CCTVDamageSimulator, damage_video
from forensiface.select.pipeline import ABLATION_FIELDS, clean_source_frames, load_damage_metadata
from forensiface.utils.custody import CustodyLog
from forensiface.utils.io import read_frames, save_png, video_info

PNG_LIMIT_BYTES = 3e9
QUANTITIES = (
    "recall_all_clean_faces", "recall_all_clean_faces_raw_detector",
    "recall_selected_identity_track", "recall_single_clean_track_secondary",
    "precision_selected", "selected_count", "precision_all_detections",
    "precision_accepted_detections", "detections", "rejected_false_faces",
    "rejected_but_matching_clean_box", "mean_iou", "mean_identity_similarity", "mean_ssim",
    "mean_face_psnr_db", "correlation_n",
)
# chart panels: title, quantity, lowest value of the axis (the highest is 1)
PANELS = (
    ("recall, all clean faces", "recall_all_clean_faces", 0),
    ("precision of selected frames", "precision_selected", 0),
    ("mean IoU", "mean_iou", 0),
    ("Spearman: combined score vs identity", "spearman:combined_score:identity_similarity", -1),
)


def estimate_png_bytes(video: Path, presets: list[str], seeds: list[int]) -> float:
    """Size of all clean and damaged PNGs, from the middle frame of each preset."""
    _, total = video_info(video)
    for i, frame in enumerate(read_frames(video)):
        if i == total // 2:
            break
    size = len(cv2.imencode(".png", frame)[1])
    per_run = 0.0
    for preset in presets:
        # a frame the preset may drop or black out is no use as a sample
        simulator = CCTVDamageSimulator.from_preset(
            preset, seeds[0], frame_drop=None, destruction=None)
        damaged, _ = simulator.apply(frame, total // 2, total)
        per_run += total * (size + len(cv2.imencode(".png", damaged)[1]))
    return per_run * len(seeds)


def aggregate(runs: list[dict], seeds: list[int]) -> list[dict]:
    """One row per (preset, quantity): the value for each seed, then mean and sample std."""
    table: dict[tuple[str, str], dict[int, float]] = {}
    for run in runs:
        for name, value in run["values"].items():
            cell = table.setdefault((run["preset"], name), {})
            if value is not None:
                cell[run["seed"]] = value
    rows = []
    for (preset, name), by_seed in table.items():
        values = list(by_seed.values())
        rows.append({
            "preset": preset, "quantity": name,
            **{f"seed_{s}": by_seed.get(s) for s in seeds},
            "mean": float(np.mean(values)) if values else None,
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
            "n_seeds": len(values),
        })
    return rows


def draw_chart(rows: list[dict], presets: list[str]) -> np.ndarray:
    """Bars of the mean per preset with a +-1 std whisker, one panel per quantity."""
    width, height, left, top, bottom = 460, 340, 50, 40, 50
    chart = np.full((2 * height, 2 * width, 3), 255, np.uint8)
    found = {(r["preset"], r["quantity"]): r for r in rows}

    def text(image, words, at, scale=0.45):
        cv2.putText(image, words, at, cv2.FONT_HERSHEY_SIMPLEX, scale, (30, 30, 30), 1,
                    cv2.LINE_AA)

    for i, (title, quantity, low) in enumerate(PANELS):
        panel = chart[i // 2 * height:(i // 2 + 1) * height, i % 2 * width:(i % 2 + 1) * width]
        plot = height - top - bottom

        def y_of(value, low=low):
            return int(top + plot * (1 - (np.clip(value, low, 1) - low) / (1 - low)))

        text(panel, title, (left, 24), 0.55)
        for tick in np.linspace(low, 1, 5):
            cv2.line(panel, (left, y_of(tick)), (width - 15, y_of(tick)), (225, 225, 225), 1)
            text(panel, f"{tick:.2f}", (8, y_of(tick) + 4), 0.38)
        slot = (width - left - 15) // len(presets)
        for j, preset in enumerate(presets):
            x = left + j * slot + slot // 2
            row = found.get((preset, quantity))
            text(panel, preset, (x - 28, height - 28))
            if not row or row["mean"] is None:
                text(panel, "n/a", (x - 12, y_of(0) - 6))
                continue
            mean, std = row["mean"], row["std"] or 0.0
            cv2.rectangle(panel, (x - 28, y_of(mean)), (x + 28, y_of(0)), (180, 120, 60), -1)
            cv2.line(panel, (x, y_of(mean - std)), (x, y_of(mean + std)), (20, 20, 20), 2)
            text(panel, f"{mean:.2f}+-{std:.2f} (n={row['n_seeds']})", (x - 55, height - 10), 0.36)
    return chart


def save_selected_frames(run_dir: Path, video: Path, result: dict, out_dir: Path) -> None:
    """Full damaged and clean PNGs of the selected frames, for runs without frame PNGs."""
    wanted = {s["index"] for s in result["selected"]}
    metadata = load_damage_metadata(run_dir / Path(result["video"]).name)
    folder = out_dir / "selected_frames"
    folder.mkdir()
    custody = CustodyLog(out_dir / "custody_log.jsonl", "run_sweep")
    pairs = zip(read_frames(result["video"]), clean_source_frames(video, metadata), strict=True)
    for index, (damaged, clean) in enumerate(pairs):
        if index in wanted:
            for name, frame in (("damaged", damaged), ("clean", clean)):
                path = folder / f"{index:06d}_{name}.png"
                save_png(path, frame)
                custody.add(path, "output")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--video", required=True, help="clean input video")
    parser.add_argument("--out", default="outputs/sweep/", help="must not exist yet")
    parser.add_argument("--damaged-root", default="data/damaged/sweep/")
    parser.add_argument("--presets", nargs="+", choices=PRESETS,
                        default=["medium", "severe", "destroyed"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--frames", choices=("auto", "png", "memory"), default="auto")
    args = parser.parse_args()

    # imported late so --help stays quick
    from forensiface.detect.detector import FaceDetector
    from forensiface.select.pipeline import run_selection

    video, out = Path(args.video), Path(args.out)
    try:
        if out.exists():
            raise FileExistsError(17, "output folder exists", str(out))
        estimate = estimate_png_bytes(video, args.presets, args.seeds)
        save_frames = args.frames == "png" or (
            args.frames == "auto" and estimate <= PNG_LIMIT_BYTES)
        print(f"{len(args.presets) * len(args.seeds)} runs; all frame PNGs would take about "
              f"{estimate / 1e9:.1f} GB -> "
              + ("writing them" if save_frames else "processing frames in memory"), flush=True)
        out.mkdir(parents=True)
        detector = FaceDetector()
        runs, ablation_rows = [], []
        for preset in args.presets:
            for seed in args.seeds:
                simulator = CCTVDamageSimulator.from_preset(preset, seed)
                run_dir = damage_video(video, args.damaged_root, simulator, preset, save_frames)
                metadata = load_damage_metadata(
                    next(p for p in run_dir.glob("damaged.*") if p.is_file()))
                run_out = out / run_dir.name
                truth = ({"clean_dir": run_dir / "clean"} if save_frames
                         else {"clean_video": video})
                result = run_selection(run_dir / metadata["output_file"], run_out, detector,
                                       args.k, **truth)
                if not save_frames:
                    save_selected_frames(run_dir, video, result, run_out)
                with open(run_out / "metric_ablation.csv", encoding="utf-8") as handle:
                    table = list(csv.DictReader(handle))
                ablation_rows += table
                values = {name: result["eval"][name] for name in QUANTITIES}
                for row in table:
                    name = f"spearman:{row['metric']}:{row['target']}"
                    values[name] = float(row["spearman"]) if row["spearman"] else None
                runs.append({"preset": preset, "seed": seed, "values": values})
                print(f"done {run_dir.name}", flush=True)
    except FileExistsError as error:
        sys.exit(f"error: {error.filename} already exists; delete it or pick another folder")
    except (ValueError, OSError) as error:
        sys.exit(f"error: {error}")

    rows = aggregate(runs, args.seeds)
    for name, fields, content in (
        ("sweep_summary.csv", tuple(rows[0]), rows),
        ("metric_ablation.csv", ABLATION_FIELDS, ablation_rows),
    ):
        with open(out / name, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fields)
            writer.writeheader()
            writer.writerows(content)
    save_png(out / "sweep_summary.png", draw_chart(rows, args.presets))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
