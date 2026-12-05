"""Suggest metric weights by fitting them to identity similarity. Changes no default.

    python scripts/fit_weights.py --runs outputs/<run_a>/ outputs/<run_b>/ outputs/<run_c>/

--runs are select_frames.py output folders made with --clean-dir (or run_sweep.py run folders).
Weights are non-negative ridge regression (NNLS) against the identity similarity of each matched
face. They are validated by leaving one damage preset out at a time, then fitted on everything and
written to --out. The quality gates are not part of the fit.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import nnls

from forensiface.select.pipeline import spearman
from forensiface.select.quality import DEFAULT_WEIGHTS, HIGHER_IS_WORSE

# sharpness_raw is the old metric; blockiness is not a usable penalty (see quality.py)
FITTED = tuple(n for n in DEFAULT_WEIGHTS if n not in ("sharpness_raw", "blockiness"))
WARNING = (
    "Fitted on ONE video of one person. It may be badly overfit: leaving out a preset still leaves\n"
    "the same face, poses and lighting in the training data. A suggestion, not a validated result."
)


def load_runs(runs: list[str]) -> list[dict]:
    """Matched faces of every run, each with its preset and metric values (higher is better)."""
    rows = []
    for run in map(Path, runs):
        damage = json.loads((run / "selection.json").read_text(encoding="utf-8"))["damage"]
        if not damage:
            raise ValueError(f"{run}: not a simulator run, so it has no preset")
        with open(run / "matched_faces.csv", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if not row["identity_similarity"]:
                    continue
                values = {n: float(row[n]) for n in DEFAULT_WEIGHTS}
                rows.append({
                    "preset": damage["preset"],
                    "target": float(row["identity_similarity"]),
                    "default": float(row["weighted_sum"]),
                    **{n: 1 - v if n in HIGHER_IS_WORSE else v for n, v in values.items()},
                })
    return rows


def fit(rows: list[dict], names: tuple, ridge: float) -> np.ndarray:
    """Non-negative ridge weights. Centring both sides leaves the intercept free."""
    x = np.array([[r[n] for n in names] for r in rows])
    y = np.array([r["target"] for r in rows])
    system = np.vstack([x - x.mean(axis=0), np.sqrt(ridge) * np.eye(len(names))])
    return nnls(system, np.concatenate([y - y.mean(), np.zeros(len(names))]))[0]


def held_out(rows: list[dict], names: tuple, ridge: float) -> list[dict]:
    """Leave one preset out: fit on the others, rank-correlate on the one left out."""
    results = []
    for preset in sorted({r["preset"] for r in rows}):
        train = [r for r in rows if r["preset"] != preset]
        test = [r for r in rows if r["preset"] == preset]
        if not train:
            raise ValueError("leave-one-preset-out needs runs from at least two presets")
        weights = fit(train, names, ridge)
        predicted = [float(sum(w * r[n] for w, n in zip(weights, names))) for r in test]
        target = [r["target"] for r in test]
        results.append({
            "preset": preset, "n": len(test),
            "fitted": spearman(predicted, target)[0],
            "default": spearman([r["default"] for r in test], target)[0],
            "det_score": spearman([r["det_score"] for r in test], target)[0],
        })
    return results


def show(value: float | None) -> str:
    return "   n/a" if value is None else f"{value:6.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--out", default="configs/suggested_weights.yaml")
    parser.add_argument("--ridge", type=float, default=0.1)
    args = parser.parse_args()

    try:
        rows = load_runs(args.runs)
        report = []
        for label, names in (
            ("all metrics", FITTED),
            ("without embed_norm", tuple(n for n in FITTED if n != "embed_norm")),
        ):
            report.append(f"held-out Spearman vs identity similarity, {label}:")
            report.append("  left-out preset      n  fitted  default weighted_sum  det_score only")
            for r in held_out(rows, names, args.ridge):
                report.append(f"  {r['preset']:15} {r['n']:6d}  {show(r['fitted'])}"
                              f"  {show(r['default'])}                {show(r['det_score'])}")
        weights = fit(rows, FITTED, args.ridge)
    except (ValueError, OSError, KeyError) as error:
        sys.exit(f"error: {error}")
    if not weights.sum() > 0:
        sys.exit("error: every fitted weight is zero, nothing to suggest")

    suggested = dict.fromkeys(DEFAULT_WEIGHTS, 0.0)
    suggested.update(
        {n: round(float(w), 4) for n, w in zip(FITTED, weights / weights.sum(), strict=True)})
    header = [WARNING.replace("\n", " "), f"{len(rows)} matched faces, ridge {args.ridge}.",
              "embed_norm shares its network with the target, so it is flattered.", "", *report]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "".join(f"# {line}".rstrip() + "\n" for line in header)
        + yaml.safe_dump({"weights": suggested}, sort_keys=False),
        encoding="utf-8",
    )
    print("\n".join([*report, "", "suggested weights (sum 1):"]))
    for name, value in suggested.items():
        print(f"  {name:15} {value:.4f}  (default {DEFAULT_WEIGHTS[name]})")
    print(f"\n{WARNING}\nwrote {out}; default weights are unchanged")


if __name__ == "__main__":
    main()
