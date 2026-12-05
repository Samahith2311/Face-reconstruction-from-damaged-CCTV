"""Apply the pre-registered Step 4 rules (docs/step4_prereg.md) to finished fusion runs.

    python scripts/summarize_step4.py --runs outputs/step4/* --out outputs/step4_summary/

Writes step4_summary.csv (mean and std over runs per clip, preset and method), step4_hypotheses.csv
(PASS or FAIL per criterion and cell), step4_k_sweep.png and severe_<clip>_grids.png. ``destroyed``
runs are tabulated but excluded from every verdict.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import wilcoxon

from forensiface.fuse.run import BASELINE_K, CF_FUSED, KS
from forensiface.restore.baselines import WRONG_IDENTITY_BELOW
from forensiface.select.pipeline import read_png
from forensiface.utils.io import save_png

PRIMARY_K = max(KS)
H1_BASELINES = ("bicubic_128", "gfpgan_v1.4", "codeformer_w0.0", "codeformer_w0.5",
                "codeformer_w1.0")
GENERATIVE = H1_BASELINES[1:]
SINGLES = ("damaged_input", *H1_BASELINES)
METHODS = (*SINGLES, "anchor_only", "fused_only", "fused_mean", "fused_bicubic", CF_FUSED,
           "template")
TABLE_METRICS = ("psnr", "ssim", "lpips", "identity_glintr100", "identity_w600k",
                 "identity2_glintr100", "identity2_w600k")
CELLS = (("clip1", "medium"), ("clip1", "severe"), ("clip2", "medium"), ("clip2", "severe"))


def load(runs: list[Path]) -> list[dict]:
    """One entry per run: clip, preset, seed, folder and rows keyed by (method, k)."""
    loaded = []
    for folder in runs:
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        with open(folder / "metrics.csv", encoding="utf-8") as handle:
            rows = {(r["method"], int(r["k"])): r for r in csv.DictReader(handle)}
        loaded.append({"clip": summary["clip"], "preset": summary["preset"],
                       "seed": summary["seed"], "reference": summary["reference_found"],
                       "folder": folder, "rows": rows})
    return loaded


def key(method: str, k: int = PRIMARY_K) -> tuple[str, int]:
    if method in SINGLES:
        return method, BASELINE_K
    return method, 1 if method == "anchor_only" else k


def number(run: dict, method: str, metric: str, k: int = PRIMARY_K) -> float:
    return float(run["rows"][key(method, k)][metric])


def judged(run: dict, method: str, metric: str, k: int = PRIMARY_K) -> float:
    """Identity as the rules count it: no face is similarity 0."""
    value = number(run, method, metric, k)
    return 0.0 if math.isnan(value) else value


def cell_runs(runs: list[dict], clip: str, preset: str) -> list[dict]:
    return [r for r in runs if (r["clip"], r["preset"]) == (clip, preset) and r["reference"]]


def mean_judged(runs: list[dict], method: str, metric: str, k: int = PRIMARY_K) -> float:
    return float(np.mean([judged(r, method, metric, k) for r in runs]))


def hypotheses(runs: list[dict]) -> list[dict]:
    """One row per criterion and cell, then one ALL row per criterion."""
    table = []
    for name, metric in (("H1", "identity_glintr100"), ("H1 secondary (w600k)", "identity_w600k"),
                         ("H2", "identity_glintr100"), ("H2 secondary (w600k)", "identity_w600k"),
                         ("H3", "lpips")):
        results = []
        for clip, preset in CELLS:
            own = cell_runs(runs, clip, preset)
            if not own:
                passed, detail = False, "no runs"
            elif name.startswith("H1"):
                fused = mean_judged(own, "fused_only", metric)
                best, value = max(((b, mean_judged(own, b, metric)) for b in H1_BASELINES),
                                  key=lambda item: item[1])
                passed, detail = fused > value, f"fused {fused:.3f} vs best {best} {value:.3f}"
            elif name.startswith("H2"):
                means = [mean_judged(own, "fused_only", metric, k) for k in KS]
                passed = all(b > a for a, b in zip(means, means[1:]))
                detail = "k " + " ".join(f"{k}:{v:.3f}" for k, v in zip(KS, means))
            else:
                fused = float(np.mean([number(r, "fused_only", metric) for r in own]))
                others = {g: float(np.mean([number(r, g, metric) for r in own]))
                          for g in GENERATIVE}
                passed = all(fused > v for v in others.values())
                detail = (f"fused {fused:.3f} vs generative {min(others.values()):.3f}"
                          f"..{max(others.values()):.3f}")
            results.append(passed)
            table.append({"criterion": name, "cell": f"{clip}/{preset}", "runs": len(own),
                          "verdict": "PASS" if passed else "FAIL", "detail": detail})
        table.append({"criterion": name, "cell": "ALL", "runs": "",
                      "verdict": "PASS" if all(results) else "FAIL",
                      "detail": f"{sum(results)} of {len(results)} cells"})
    return table


def differences(runs: list[dict]) -> list[float]:
    """fused_only minus the best H1 baseline of the same run, glintr100."""
    return [judged(r, "fused_only", "identity_glintr100")
            - max(judged(r, b, "identity_glintr100") for b in H1_BASELINES) for r in runs]


def paired_test(values: list[float]) -> str:
    if not values:
        return "n/a (no runs)"
    middle = float(np.median(values))
    if len(values) < 2 or not any(values):
        return f"n={len(values)} median difference {middle:+.3f}, p n/a"
    p = float(wilcoxon(values).pvalue)
    return (f"n={len(values)} median difference {middle:+.3f}, "
            f"fused higher in {sum(v > 0 for v in values)}, p={p:.4f}")


def worse_than_single(runs: list[dict]) -> list[str]:
    """Runs where fusion lost to the best single-frame image, the damaged anchor included."""
    lines = []
    for run in runs:
        fused = judged(run, "fused_only", "identity_glintr100")
        best = max(SINGLES, key=lambda m: judged(run, m, "identity_glintr100"))
        value = judged(run, best, "identity_glintr100")
        if fused < value:
            lines.append(f"{run['clip']} {run['preset']} {run['seed']}: fused {fused:.3f} < "
                         f"{best} {value:.3f}")
    return lines


def summary_table(runs: list[dict]) -> list[dict]:
    rows = []
    for clip, preset in sorted({(r["clip"], r["preset"]) for r in runs}):
        own = cell_runs(runs, clip, preset)
        if not own:
            continue
        for method in METHODS:
            cells = [r["rows"][key(method)] for r in own]
            counts = {
                "runs": len(own),
                "no_face": sum(c["face_found"] != "1" for c in cells),
                "no_reference_runs": sum((r["clip"], r["preset"]) == (clip, preset)
                                         and not r["reference"] for r in runs),
                "sharp_but_wrong": sum(
                    float(c["sharpness"]) >= float(c["reference_sharpness"])
                    and float(c["identity_glintr100"]) < WRONG_IDENTITY_BELOW for c in cells),
            }
            for metric in TABLE_METRICS:
                values = [float(c[metric]) for c in cells if not math.isnan(float(c[metric]))]
                rows.append({
                    "clip": clip, "preset": preset, "method": method, "metric": metric,
                    "mean": float(np.mean(values)) if values else None,
                    "std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                    "n": len(values), **counts})
    return rows


# categorical slots 1-3 of a colour-blind-checked palette, as BGR
SERIES = (("fused_only", (224, 125, 37)), ("fused_mean", (48, 114, 244)),
          ("template", (148, 184, 0)))
LINES = (("bicubic_128", (110, 110, 110)), ("codeformer_w1.0", (170, 170, 170)))
INK, MUTED, GRID = (11, 11, 11), (90, 90, 90), (228, 228, 228)


def k_chart(runs: list[dict]) -> np.ndarray:
    """glintr100 similarity against k, one panel per cell, with two baselines as dashed lines."""
    width, height, left, top, bottom = 620, 380, 55, 40, 45
    image = np.full((50 + (len(CELLS) + 1) // 2 * height, 2 * width, 3), 255, np.uint8)

    def text(panel, words, x, y, scale=0.45, colour=INK):
        cv2.putText(panel, words, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1,
                    cv2.LINE_AA)

    for i, (name, colour) in enumerate((*SERIES, *LINES)):
        x = 60 + i * 190
        if i < len(SERIES):
            cv2.line(image, (x, 24), (x + 24, 24), colour, 3, cv2.LINE_AA)
        else:
            for dash in range(0, 24, 8):
                cv2.line(image, (x + dash, 24), (x + dash + 4, 24), colour, 2)
        text(image, name, x + 30, 29, 0.5)
    for i, (clip, preset) in enumerate(CELLS):
        row, column = divmod(i, 2)
        panel = image[50 + row * height : 50 + (row + 1) * height,
                      column * width : (column + 1) * width]
        own = cell_runs(runs, clip, preset)
        text(panel, f"{clip} {preset}: glintr100 similarity vs frames (runs={len(own)})", left,
             24, 0.5)
        plot = height - top - bottom

        def y_of(value, plot=plot):
            return int(top + plot * (1 - min(max(value, 0), 1)))

        xs = [int(left + 30 + j * (width - left - 80) / (len(KS) - 1)) for j in range(len(KS))]
        for tick in np.linspace(0, 1, 6):
            cv2.line(panel, (left, y_of(tick)), (width - 20, y_of(tick)), GRID, 1)
            text(panel, f"{tick:.1f}", 15, y_of(tick) + 4, 0.4, MUTED)
        for k, x in zip(KS, xs):
            text(panel, f"k={k}", x - 12, height - 18, 0.45, MUTED)
        if not own:
            continue
        for name, colour in LINES:
            y = y_of(mean_judged(own, name, "identity_glintr100"))
            for x in range(left, width - 20, 12):
                cv2.line(panel, (x, y), (x + 6, y), colour, 1)
        for offset, (name, colour) in zip((-5, 0, 5), SERIES):
            points = []
            for k, x in zip(KS, xs):
                values = [judged(r, name, "identity_glintr100", k) for r in own]
                mean = float(np.mean(values))
                std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
                points.append((x + offset, y_of(mean)))
                cv2.line(panel, (x + offset, y_of(mean - std)), (x + offset, y_of(mean + std)),
                         colour, 1, cv2.LINE_AA)
                cv2.circle(panel, points[-1], 4, colour, -1, cv2.LINE_AA)
            cv2.polylines(panel, [np.array(points)], False, colour, 2, cv2.LINE_AA)
        text(panel, f"{mean_judged(own, SERIES[0][0], 'identity_glintr100'):.2f}", xs[-1] + 12,
             y_of(mean_judged(own, SERIES[0][0], "identity_glintr100")) + 4, 0.45)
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
    runs = load(args.runs)
    args.out.mkdir(parents=True, exist_ok=True)
    table, verdicts = summary_table(runs), hypotheses(runs)
    _write(args.out / "step4_summary.csv", table)
    _write(args.out / "step4_hypotheses.csv", verdicts)
    save_png(args.out / "step4_k_sweep.png", k_chart(runs))
    for clip in sorted({r["clip"] for r in runs}):
        own = sorted(cell_runs(runs, clip, "severe"), key=lambda r: r["seed"])
        if own:
            grids = [read_png(r["folder"] / "comparison_grid.png") for r in own]
            save_png(args.out / f"severe_{clip}_grids.png", np.vstack(grids))

    lookup = {(r["clip"], r["preset"], r["method"], r["metric"]): r for r in table}
    for clip, preset in sorted({(r["clip"], r["preset"]) for r in table}):
        flag = "  (destroyed: not judged, reference barely meaningful)" if preset == "destroyed" \
            else ""
        print(f"\n{clip} {preset}{flag}")
        print(f"  {'method':27}" + "".join(f"{m.replace('identity', 'id'):>16}"
                                           for m in TABLE_METRICS) + "  noface sharpwrong")
        for method in METHODS:
            cells = []
            for metric in TABLE_METRICS:
                r = lookup[clip, preset, method, metric]
                std = "" if r["std"] is None else f"±{r['std']:.2f}"
                cells.append("n/a" if r["mean"] is None else f"{r['mean']:.3f}{std}")
            print(f"  {method:27}" + "".join(f"{c:>16}" for c in cells)
                  + f"  {r['no_face']} {r['sharp_but_wrong']} (n={r['runs']})")
    print("\npre-registered criteria")
    for row in verdicts:
        print(f"  {row['criterion']:22} {row['cell']:14} {row['verdict']}  {row['detail']}")
    main_runs = [r for r in runs if r["preset"] != "destroyed" and r["reference"]]
    print("\nWilcoxon, fused_only(k=16) minus best H1 baseline of the run, glintr100")
    for clip, preset in CELLS:
        print(f"  {clip}/{preset}: {paired_test(differences(cell_runs(runs, clip, preset)))}")
    print(f"  pooled: {paired_test(differences(main_runs))}")
    worse = worse_than_single(main_runs)
    print(f"\nfusion worse than the best single frame: {len(worse)} of {len(main_runs)} runs")
    for line in worse:
        print("  " + line)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
