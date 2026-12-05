"""Apply docs/step4b_prereg.md to finished fusion-v1 runs.

    python scripts/summarize_step4b.py --runs outputs/step4b/it1/clip* --v0 outputs/step4 \
        --out outputs/step4b/it1_summary

Writes step4b_summary.csv, step4b_hypotheses.csv, step4b_variants.csv (every method per cell),
step4b_runs.txt (fallbacks and runs worse than the anchor), step4b_k_sweep.png,
severe_<clip>_grids.png and severe_<clip>_maps.png.
"""

import argparse
import csv
import math
from pathlib import Path

import numpy as np

# the scripts folder is on sys.path when a script in it runs
import summarize_step4 as step4

from forensiface.fuse.run import KS
from forensiface.select.pipeline import read_png
from forensiface.utils.io import save_png

RESTORERS = step4.H1_BASELINES
METHODS = ("damaged_input", "bicubic_128", "denoised_anchor", "gfpgan_v1.4", "codeformer_w0.0",
           "codeformer_w0.5", "codeformer_w1.0", "template", "fused_v0", "fused_v1")
ABLATIONS = ("fused_v1_raw", "v1_candidate", "v1_median", "v1_nopyramid", "v1_noidweight",
             "v1_nophoto")
METRICS = ("psnr", "ssim", "lpips", "identity_glintr100", "identity_w600k", "valid_psnr",
           "valid_ssim", "valid_identity_glintr100")
TOLERANCE, HARM_MARGIN, MAX_HARM_RATE, CELL_SHARE = 0.02, 0.05, 0.15, 0.75  # 3 of 4


def load(folders: list[Path], v0_root: Path) -> list[dict]:
    """step4.load plus fusion-v0 and template rows at every k from the unchanged Step 4 run."""
    runs = step4.load(folders)
    for run in runs:
        stored = v0_root / run["folder"].name / "metrics.csv"
        if stored.is_file():
            with open(stored, encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    name = {"fused_only": "fused_v0", "template": "template"}.get(row["method"])
                    if name:
                        run["rows"].setdefault((name, int(row["k"])), row)
    return runs


def value(run: dict, method: str, metric: str) -> float:
    row = run["rows"].get(step4.key(method), {})
    return float(row.get(metric) or math.nan)


def mean_of(runs: list[dict], method: str, metric: str) -> float:
    """Identity counts no face as 0; other metrics average what exists."""
    if metric.startswith(("identity", "valid_identity")):
        return float(np.mean([np.nan_to_num(value(r, method, metric)) for r in runs]))
    values = [v for r in runs if not math.isnan(v := value(r, method, metric))]
    return float(np.mean(values)) if values else math.nan


def verdicts(runs: list[dict]) -> list[dict]:
    table = []

    def add(criterion, cell, passed, detail):
        table.append({"criterion": criterion, "cell": cell,
                      "verdict": "PASS" if passed else "FAIL", "detail": detail})

    def per_cell(criterion, judge, share=CELL_SHARE):
        passes, total = 0, len(step4.CELLS)
        needed = math.ceil(share * total)
        for clip, preset in step4.CELLS:
            own = step4.cell_runs(runs, clip, preset)
            passed, detail = judge(own) if own else (False, "no runs")
            passes += passed
            add(criterion, f"{clip}/{preset}", passed, f"n={len(own)} {detail}")
        add(criterion, "ALL", passes >= needed, f"{passes} of {total} cells, needs {needed}")

    for suffix, metric in (("", "identity_glintr100"), (" secondary (w600k)", "identity_w600k")):
        for name, others in (("H1'", (*RESTORERS, "denoised_anchor")),
                             ("H1' incl. damaged input (info)",
                              (*RESTORERS, "denoised_anchor", "damaged_input"))):
            def h1(own, others=others, metric=metric):
                fused = mean_of(own, "fused_v1", metric)
                best = max(others, key=lambda m: mean_of(own, m, metric))
                top = mean_of(own, best, metric)
                return fused >= top, (
                    f"v1 {fused:.3f} best {best} {top:.3f} denoised "
                    f"{mean_of(own, 'denoised_anchor', metric):.3f}")

            per_cell(name + suffix, h1)

        def h2(own, metric=metric):
            means = [step4.mean_judged(own, "fused_v1", metric, k) for k in KS]
            passed = all(b >= a - TOLERANCE for a, b in zip(means, means[1:]))
            return passed, " ".join(f"k{k}:{v:.3f}" for k, v in zip(KS, means))

        per_cell("H2'" + suffix, h2)

    def h3(own):
        fused = mean_of(own, "fused_v1", "lpips")
        others = [mean_of(own, g, "lpips") for g in step4.GENERATIVE]
        return all(fused > v for v in others), (
            f"v1 {fused:.3f} generative {min(others):.3f}..{max(others):.3f}")

    per_cell("H3 (report only)", h3, share=1)

    judged = [r for clip, preset in step4.CELLS for r in step4.cell_runs(runs, clip, preset)]
    for suffix, metric in (("", "identity_glintr100"), (" secondary (w600k)", "identity_w600k")):
        harmed = sum(step4.judged(r, "fused_v1", metric)
                     < step4.judged(r, "bicubic_128", metric) - HARM_MARGIN for r in judged)
        rate = harmed / len(judged) if judged else 1.0
        add("H4" + suffix, "ALL", bool(judged) and rate <= MAX_HARM_RATE,
            f"{harmed} of {len(judged)} runs worse by > {HARM_MARGIN} ({rate:.0%})")
    return table


def fell_back(run: dict) -> bool:
    return run["rows"][step4.key("fused_v1")]["fallback"] == "1"


def run_lines(runs: list[dict]) -> list[str]:
    lines = ["fallback rate per cell (k=16)"]
    for clip, preset in step4.CELLS:
        own = step4.cell_runs(runs, clip, preset)
        excluded = sum((r["clip"], r["preset"]) == (clip, preset) and not r["reference"]
                       for r in runs)
        lines.append(f"  {clip}/{preset}: {sum(map(fell_back, own))} of {len(own)} "
                     f"(no reference, excluded: {excluded})")
    lines.append("runs where fused_v1 is below the anchor (bicubic_128), glintr100")
    for run in sorted(runs, key=lambda r: r["folder"].name):
        if not run["reference"]:
            continue
        fused, anchor = (step4.judged(run, m, "identity_glintr100")
                         for m in ("fused_v1", "bicubic_128"))
        if fused < anchor:
            flag = "  HARM" if fused < anchor - HARM_MARGIN else ""
            lines.append(f"  {run['folder'].name}: {fused:.3f} < {anchor:.3f}{flag}")
    lines.append("fallback reasons")
    for run in sorted(runs, key=lambda r: r["folder"].name):
        if fell_back(run):
            reasons = run["rows"][step4.key("fused_v1")]["fallback_reasons"]
            lines.append(f"  {run['folder'].name}: {reasons}")
    return lines


def tables(runs: list[dict], methods: tuple, metrics: tuple) -> list[dict]:
    rows = []
    for clip, preset in step4.CELLS:
        own = step4.cell_runs(runs, clip, preset)
        for method in methods:
            for metric in metrics:
                values = [v for r in own if not math.isnan(v := value(r, method, metric))]
                rows.append({
                    "clip": clip, "preset": preset, "method": method, "metric": metric,
                    "mean": mean_of(own, method, metric) if own else math.nan,
                    "std": float(np.std(values, ddof=1)) if len(values) > 1 else math.nan,
                    "n": len(values), "runs": len(own)})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--v0", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    runs = load(args.runs, args.v0)
    step4.CELLS = tuple(sorted({(r["clip"], r["preset"]) for r in runs}))
    args.out.mkdir(parents=True, exist_ok=True)
    table = verdicts(runs)
    lines = run_lines(runs)
    step4._write(args.out / "step4b_summary.csv", tables(runs, METHODS, METRICS))
    step4._write(args.out / "step4b_variants.csv",
                 tables(runs, (*METHODS, *ABLATIONS), ("identity_glintr100", "identity_w600k")))
    step4._write(args.out / "step4b_hypotheses.csv", table)
    (args.out / "step4b_runs.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    step4.SERIES = (("fused_v1", (224, 125, 37)), ("fused_v0", (48, 114, 244)),
                    ("template", (148, 184, 0)))
    step4.LINES = (("bicubic_128", (110, 110, 110)), ("denoised_anchor", (170, 170, 170)))
    save_png(args.out / "step4b_k_sweep.png", step4.k_chart(runs))
    for clip in sorted({r["clip"] for r in runs}):
        own = sorted(step4.cell_runs(runs, clip, "severe"), key=lambda r: r["seed"])
        if not own:
            continue
        save_png(args.out / f"severe_{clip}_grids.png",
                 np.vstack([read_png(r["folder"] / "comparison_grid.png") for r in own]))
        save_png(args.out / f"severe_{clip}_maps.png", np.vstack([np.hstack(
            [read_png(r["folder"] / "maps" / f"{n}_k16.png")
             for n in ("support_count", "fusion_std")]) for r in own]))
    for row in table:
        if row["cell"] == "ALL":
            print(f"{row['criterion']:45} {row['verdict']}  {row['detail']}")
    print("\n".join(lines[:5]))


if __name__ == "__main__":
    main()
