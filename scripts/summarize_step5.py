"""Per-cell table, H5 and H6 verdicts and the sparsification plot (docs/step5_prereg.md).

    python scripts/summarize_step5.py --runs outputs/step5/clip* --out outputs/step5_summary
"""

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

from forensiface.confidence.maps import FRACTIONS, MAPS
from forensiface.utils.io import save_png

CELLS = (("clip1", "medium"), ("clip1", "severe"), ("clip2", "medium"), ("clip2", "severe"))
MIN_AUROC, CELL_SHARE = 0.65, 0.75  # 3 of 4
HALF = FRACTIONS.index(0.5)
COLOURS = ((224, 125, 37), (48, 114, 244), (148, 184, 0), (30, 30, 30))


def cell_table(runs: list[dict]) -> list[dict]:
    rows = []
    for clip, preset in CELLS:
        own = [r for r in runs if (r["clip"], r["preset"]) == (clip, preset) and r["scores"]]
        for name in MAPS:
            if not own:
                continue
            curve = np.mean([r["scores"][name]["curve"] for r in own], axis=0)
            rows.append({
                "clip": clip, "preset": preset, "map": name, "runs": len(own),
                "fallback_runs": sum(r["fallback"] for r in own),
                "auroc": float(np.nanmean([r["scores"][name]["auroc"] for r in own])),
                "spearman": float(np.nanmean([r["scores"][name]["spearman"] for r in own])),
                "error_top50": float(curve[HALF]), "error_all": float(curve[-1]),
                **{f"curve_{f}": float(v) for f, v in zip(FRACTIONS, curve)}})
    return rows


def verdicts(table: list[dict]) -> list[dict]:
    out, needed = [], math.ceil(CELL_SHARE * len(CELLS))
    for criterion, judge, detail in (
        ("H5", lambda r: r["auroc"] >= MIN_AUROC, lambda r: f"AUROC {r['auroc']:.3f}"),
        ("H6", lambda r: r["error_top50"] < r["error_all"],
         lambda r: f"top-50% error {r['error_top50']:.2f} vs all {r['error_all']:.2f}"),
    ):
        passes = 0
        for clip, preset in CELLS:
            row = next((r for r in table
                        if (r["clip"], r["preset"], r["map"]) == (clip, preset, "combined")), None)
            passed = bool(row and judge(row))
            passes += passed
            out.append({"criterion": criterion, "cell": f"{clip}/{preset}",
                        "verdict": "PASS" if passed else "FAIL",
                        "detail": detail(row) if row else "no runs"})
        out.append({"criterion": criterion, "cell": "ALL",
                    "verdict": "PASS" if passes >= needed else "FAIL",
                    "detail": f"{passes} of {len(CELLS)} cells, needs {needed}"})
    return out


def plot(table: list[dict]) -> np.ndarray:
    """Error of the most confident fraction, divided by the error of all pixels."""
    width, height = 480, 320
    image = np.full((40 + (len(CELLS) + 1) // 2 * height, 2 * width, 3), 255, np.uint8)

    def text(words, x, y, colour=(11, 11, 11)):
        cv2.putText(image, words, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1,
                    cv2.LINE_AA)

    for i, (name, colour) in enumerate(zip(MAPS, COLOURS)):
        cv2.line(image, (20 + i * 220, 20), (44 + i * 220, 20), colour, 3)
        text(name, 50 + i * 220, 25)
    for i, (clip, preset) in enumerate(CELLS):
        left, top = (i % 2) * width + 50, 40 + (i // 2) * height + 30
        rows = [r for r in table if (r["clip"], r["preset"]) == (clip, preset)]
        ratios = {r["map"]: [r[f"curve_{f}"] / r["error_all"] for f in FRACTIONS] for r in rows}
        ceiling = max([1.2, *(v for values in ratios.values() for v in values)])
        text(f"{clip} {preset}: relative error vs fraction kept", left, top - 8)

        def point(f, value):
            return int(left + (width - 80) * f), int(top + (height - 80) * (1 - value / ceiling))

        for tick in (0, 0.5, 1.0):
            cv2.line(image, point(0, tick), point(1, tick), (225, 225, 225), 1)
            text(f"{tick:.1f}", left - 35, point(0, tick)[1] + 4, (90, 90, 90))
        for f in (0.1, 0.5, 1.0):
            text(f"{f:.1f}", point(f, 0)[0] - 10, point(f, 0)[1] + 18, (90, 90, 90))
        for name, colour in zip(MAPS, COLOURS):
            if name in ratios:
                points = np.array([point(f, v) for f, v in zip(FRACTIONS, ratios[name])])
                cv2.polylines(image, [points], False, colour, 2, cv2.LINE_AA)
    return image


def _write(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    runs = [json.loads((f / "scores.json").read_text(encoding="utf-8")) for f in args.runs]
    global CELLS
    CELLS = tuple(sorted({(r["clip"], r["preset"]) for r in runs}))
    table = cell_table(runs)
    if not table:
        raise SystemExit("error: no run has a reference, nothing to score")
    args.out.mkdir(parents=True, exist_ok=True)
    result = verdicts(table)
    _write(args.out / "step5_table.csv", table)
    _write(args.out / "step5_hypotheses.csv", result)
    save_png(args.out / "step5_sparsification.png", plot(table))
    for row in table:
        print(f"{row['clip']}/{row['preset']:7} {row['map']:22} auroc {row['auroc']:.3f} "
              f"rho {row['spearman']:+.3f} err50 {row['error_top50']:.2f} all "
              f"{row['error_all']:.2f} n={row['runs']} fb={row['fallback_runs']}")
    for row in result:
        print(f"{row['criterion']} {row['cell']:14} {row['verdict']}  {row['detail']}")


if __name__ == "__main__":
    main()
