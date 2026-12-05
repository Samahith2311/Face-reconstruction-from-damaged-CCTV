"""Merge baseline runs into one table and one bar chart.

    python scripts/summarize_baselines.py --runs outputs/baselines/* --out outputs/baselines_summary/

Reads each run's summary.json and metrics.csv. Writes baselines_summary.csv (methods as rows; for
every clip and preset: PSNR, SSIM, LPIPS, identity with both models, the number of frames behind
the identity mean, and the identity change against the damaged input on the same frames) and
baselines_summary.png.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

from forensiface.restore.baselines import INPUT_METHOD, METRICS
from forensiface.utils.io import save_png

COLUMNS = (*METRICS, "identity_glintr100_n", "identity_change_vs_input", "paired_n",
           "no_face_failures", "sharp_but_wrong")
# panel: title, metric, axis maximum (None: the largest value)
PANELS = (
    ("identity similarity, glintr100 (higher is better)", "identity_glintr100", 1.0),
    ("LPIPS, alex (lower is better)", "lpips", None),
    ("SSIM (higher is better)", "ssim", 1.0),
    ("PSNR, dB (higher is better)", "psnr", None),
)
# categorical slots 1-4 of a colour-blind-checked palette, as BGR
COLOURS = ((224, 125, 37), (48, 114, 244), (148, 184, 0), (0, 166, 242))
INK, MUTED, GRID = (11, 11, 11), (90, 90, 90), (228, 228, 228)


def paired_change(rows: list[dict], method: str) -> tuple[float | None, int]:
    """Mean identity change from the damaged input, over frames where both could be measured."""
    values = {(r["method"], r["index"]): float(r["identity_glintr100"]) for r in rows}
    changes = [values[method, index] - values[INPUT_METHOD, index]
               for name, index in values if name == method
               and not math.isnan(values[method, index] + values[INPUT_METHOD, index])]
    return (float(np.mean(changes)) if changes else None), len(changes)


def load(runs: list[Path]) -> dict[str, dict[str, dict]]:
    """{condition "clip/preset": {method: its columns}}."""
    table: dict[str, dict] = {}
    for run in runs:
        summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        with open(run / "metrics.csv", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        condition = f"{summary['clip']}/{summary['preset']}"
        if condition in table:
            raise ValueError(f"two runs for {condition}: one seed per clip and preset")
        table[condition] = {}
        for method, values in summary["methods"].items():
            change, n = paired_change(rows, method)
            table[condition][method] = {
                **{k: values.get(k) for k in COLUMNS},
                "identity_change_vs_input": change, "paired_n": n,
            }
    return table


def chart(table: dict) -> np.ndarray:
    """One panel per metric: methods along the axis, one coloured bar per clip and preset."""
    conditions = sorted(table)
    if len(conditions) > len(COLOURS):
        raise ValueError(f"the chart has colours for {len(COLOURS)} conditions")
    methods = list(dict.fromkeys(m for c in conditions for m in table[c]))
    width, panel_height, left, bar = 1320, 300, 60, 44
    image = np.full((60 + panel_height * len(PANELS), width, 3), 255, np.uint8)

    def text(words, x, y, scale=0.45, colour=INK):
        cv2.putText(image, words, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1,
                    cv2.LINE_AA)

    for i, condition in enumerate(conditions):
        x = left + i * 210
        cv2.rectangle(image, (x, 18), (x + 14, 32), COLOURS[i], -1)
        text(condition, x + 20, 30, 0.5)
    slot = (width - left - 20) / len(methods)
    for p, (title, metric, top) in enumerate(PANELS):
        base = 60 + p * panel_height + panel_height - 50
        plot = panel_height - 100
        present = [table[c][m][metric] for c in conditions for m in table[c]
                   if table[c][m][metric] is not None]
        top = top or max(present, default=1) * 1.1
        text(title, left, base - plot - 22, 0.55)
        for tick in np.linspace(0, top, 5):
            y = int(base - plot * tick / top)
            cv2.line(image, (left, y), (width - 20, y), GRID, 1)
            text(f"{tick:.2f}" if top <= 2 else f"{tick:.0f}", 10, y + 4, 0.4, MUTED)
        for j, method in enumerate(methods):
            x0 = left + j * slot + (slot - len(conditions) * (bar + 2)) / 2
            text(method, left + j * slot + 20, base + 22, 0.45, MUTED)
            for i, condition in enumerate(conditions):
                x = int(x0 + i * (bar + 2))
                value = table[condition].get(method, {}).get(metric)
                if value is None:
                    text("n/a", x + 8, base - 6, 0.38, MUTED)
                    continue
                y = int(base - plot * min(max(value, 0), top) / top)
                cv2.rectangle(image, (x, y), (x + bar, base), COLOURS[i], -1)
                text(f"{value:.2f}" if top <= 2 else f"{value:.1f}", x + 5, y - 5, 0.38)
    return image


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    table = load(args.runs)
    conditions = sorted(table)
    methods = list(dict.fromkeys(m for c in conditions for m in table[c]))
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "baselines_summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", *(f"{c}/{k}" for c in conditions for k in COLUMNS)])
        for method in methods:
            writer.writerow(
                [method, *(table[c].get(method, {}).get(k) for c in conditions for k in COLUMNS)])
    save_png(args.out / "baselines_summary.png", chart(table))

    def show(value):
        return "n/a" if value is None else f"{value:+.3f}" if value < 0 else f"{value:.3f}"

    for condition in conditions:
        print(condition)
        for method in methods:
            m = table[condition][method]
            print(f"  {method:16} psnr {show(m['psnr'])} ssim {show(m['ssim'])} "
                  f"lpips {show(m['lpips'])} glintr {show(m['identity_glintr100'])} "
                  f"(n={m['identity_glintr100_n']}) w600k {show(m['identity_w600k'])} "
                  f"change {show(m['identity_change_vs_input'])} (n={m['paired_n']}) "
                  f"sharp_wrong {m['sharp_but_wrong']} no_face {m['no_face_failures']}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
