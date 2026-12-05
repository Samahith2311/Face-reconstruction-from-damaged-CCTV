"""Compare finished sweeps side by side, and the selector's picks with other ways of picking.

    python scripts/report_selection.py --sweep clip1=outputs/sweep1 clip2=outputs/sweep2 --out outputs/report/

Reads run_sweep.py outputs only; runs no model and changes nothing in them.

Selection quality: for every run that did not abstain, the mean identity similarity of the picked
frames. Every method picks from the same pool (accepted faces of the chosen identity) with the same
K and minimum gap, through the selector's own pick_best:
  combined   what the selector actually picked
  det_score  detector score only
  embed_norm ArcFace vector length only
  random     random order, mean of 200 draws
  oracle     the true identity similarity itself (an upper bound no real method can use)
A pick that lies on no clean-frame face counts as similarity 0.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from forensiface.select.selector import pick_best

MODELS = ("identity_similarity_glintr100", "identity_similarity")
METHODS = ("combined", "det_score", "embed_norm", "random", "oracle")
DRAWS = 200
QUANTITIES = (
    "recall_all_clean_faces", "precision_selected", "precision_accepted_detections",
    "precision_all_detections", "selected_count", "abstained", "rejected_false_faces",
    "rejected_but_matching_clean_box", "correlation_n",
    "spearman:combined_score:identity_similarity_glintr100",
    "spearman:combined_score:identity_similarity",
    "spearman:det_score:identity_similarity_glintr100",
    "mean_identity_similarity_glintr100", "mean_identity_similarity", "peak_working_set_gb",
)


def picked_means(pool: list[dict], chosen: list[int], k: int, min_gap: int, model: str,
                 draws: int = DRAWS) -> dict:
    """Mean similarity per method. ``pool``: dicts with source, det_score, embed_norm and ``model``.

    ``chosen`` are the source frames the selector really picked.
    """
    truth = {face["source"]: face[model] for face in pool}

    def mean_of(sources) -> float:
        return float(np.mean([truth[s] for s in sources]))

    def top(scores) -> list[int]:
        decisions = pick_best(
            [(f["source"], float(s)) for f, s in zip(pool, scores, strict=True)], k, min_gap)
        return [source for source, decision in decisions.items() if decision == "selected"]

    rng = np.random.default_rng(0)
    return {
        "combined": mean_of([s for s in chosen if s in truth]),
        "det_score": mean_of(top([f["det_score"] for f in pool])),
        "embed_norm": mean_of(top([f["embed_norm"] for f in pool])),
        "random": float(np.mean([mean_of(top(rng.random(len(pool)))) for _ in range(draws)])),
        "oracle": mean_of(top([f[model] for f in pool])),
    }


def _read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def run_pool(run: Path, track: int, model: str) -> list[dict]:
    """Accepted faces of ``track``. A real face the evaluation did not score is left out."""
    scores = {(r["index"], r["track_id"]): r[model] for r in _read(run / "matched_faces.csv")}
    pool = []
    for row in _read(run / "faces.csv"):
        if row["rejected_reason"] or int(row["track_id"]) != track:
            continue
        value = scores.get((row["index"], row["track_id"]))
        if value is None and row["matches_clean"] == "1":
            continue
        pool.append({
            "source": int(row["source_index"]), "det_score": float(row["det_score"]),
            "embed_norm": float(row["embed_norm"]), "matched": value is not None,
            model: float(value) if value else 0.0,
        })
    return pool


def selection_rows(clip: str, sweep: Path) -> list[dict]:
    """One row per run, model and method. Abstained runs give none."""
    rows = []
    for done in sorted(sweep.glob("*/run_done.json")):
        run = done.parent
        record = json.loads(done.read_text(encoding="utf-8"))
        selection = json.loads((run / "selection.json").read_text(encoding="utf-8"))
        if selection["abstained"] or not selection["selected"]:
            continue
        chosen = [s["source_index"] for s in selection["selected"]]
        config = selection["config"]
        for model in MODELS:
            pool = run_pool(run, selection["main_track"], model)
            means = picked_means(pool, chosen, config["k"], config["min_gap"], model)
            off = sum(not f["matched"] for f in pool if f["source"] in chosen)
            rows += [{"clip": clip, "preset": record["preset"], "seed": record["seed"],
                      "model": model, "method": method, "value": value, "pool": len(pool),
                      "combined_picks_off_face": off} for method, value in means.items()]
    return rows


def spread(values: list[float]) -> str:
    if not values:
        return "n/a"
    std = f"{np.std(values, ddof=1):.3f}" if len(values) > 1 else "-"
    return f"{np.mean(values):.3f} +- {std} ({len(values)})"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--sweep", nargs="+", required=True, metavar="NAME=FOLDER")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sweeps = dict((item.split("=", 1)[0], Path(item.split("=", 1)[1])) for item in args.sweep)

    summaries = {name: {(r["preset"], r["quantity"]): r
                        for r in _read(folder / "sweep_summary.csv")}
                 for name, folder in sweeps.items()}
    presets = list(dict.fromkeys(p for table in summaries.values() for p, _ in table))
    print("sweeps, mean +- std (seeds with a value):")
    for quantity in QUANTITIES:
        print(f"\n{quantity}")
        for preset in presets:
            cells = []
            for name, table in summaries.items():
                row = table.get((preset, quantity))
                seeds = [float(v) for k, v in row.items() if k.startswith("seed_") and v] \
                    if row else []
                cells.append(f"{name} {spread(seeds):24}")
            print(f"  {preset:10} " + " | ".join(cells))

    rows = [row for name, folder in sweeps.items() for row in selection_rows(name, folder)]
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "selection_quality.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for model in MODELS:
        print(f"\nselection quality, {model}, mean +- std over seeds that did not abstain:")
        print(f"  {'clip':6} {'preset':10}" + "".join(f"{m:26}" for m in METHODS))
        for name in sweeps:
            for preset in presets:
                cells = [spread([r["value"] for r in rows
                                 if (r["clip"], r["preset"], r["model"], r["method"])
                                 == (name, preset, model, method)]) for method in METHODS]
                print(f"  {name:6} {preset:10}" + "".join(f"{c:26}" for c in cells))
    print("\nper run (glintr100): combined / det_score / random / oracle, pool, off-face picks")
    for name in sweeps:
        runs: dict = {}
        for r in rows:
            if r["clip"] == name and r["model"] == MODELS[0]:
                runs.setdefault((r["preset"], r["seed"]), {})[r["method"]] = r
        for (preset, seed), m in runs.items():
            print(f"  {name} {preset:10} {seed}: " + " / ".join(
                f"{m[k]['value']:.3f}" for k in ("combined", "det_score", "random", "oracle"))
                + f"  pool {m['combined']['pool']}  off {m['combined']['combined_picks_off_face']}")
    print(f"\nwrote {args.out / 'selection_quality.csv'}")


if __name__ == "__main__":
    main()
