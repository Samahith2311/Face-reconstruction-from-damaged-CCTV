"""Score a final-test output folder against docs/final_test_prereg.md. Nothing here is tuned.

    venv/Scripts/python scripts/score_final.py --test outputs/final_test --out docs/final_test_results.md

Run it from the repository root (the runs record their sweep folders as relative paths). Reads the
per-run v1/*/metrics.csv and confidence/*/scores.json; for R2 it also embeds the saved output PNGs
and the clean crops with the glintr100 model. --out must not exist.
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

PRIMARY, SECONDARY = "identity_glintr100", "identity_w600k"
GAIN, HARM_MARGIN, MAX_HARM, FMR, AUROC_MIN = 0.03, 0.05, 0.15, 0.001, 0.65
RESAMPLES, SEED, FEW_SUBJECTS, K = 10_000, 0, 4, 16
RESTORERS = ("gfpgan_v1.4", "codeformer_w0.0", "codeformer_w0.5", "codeformer_w1.0")
WANTED = {"bicubic_128": 0, "denoised_anchor": K, "fused_v1": K, **dict.fromkeys(RESTORERS, 0)}
PATHS = {"fused_v1": "v1/{name}/fused/fused_v1_k16.png",
         "denoised_anchor": "v1/{name}/fused/denoised_anchor.png",
         **{m: f"v0/{{name}}/baselines/{m}.png" for m in ("bicubic_128", *RESTORERS)}}
NOTE = ("Neighbouring frames and seeds are not independent, so the runs of one subject are far "
        "fewer than they look.")


def identity(row: dict, metric: str) -> float:
    """No face in the image = 0 (as in every earlier pre-registration); no clean reference = NaN."""
    text = row.get(metric)
    value = float(text) if text not in (None, "") else math.nan
    return 0.0 if math.isnan(value) and float(row.get("reference_found") or 0) == 1 else value


def load_runs(test: Path) -> tuple[list[dict], list[str]]:
    """Scored runs and the names of runs that could not be scored (no clean reference)."""
    runs, unscored = [], []
    for folder in sorted(p.parent for p in (test / "v1").glob("*/metrics.csv")):
        with open(folder / "metrics.csv", encoding="utf-8") as handle:
            rows = {(r["method"], int(r["k"])): r for r in csv.DictReader(handle)}
        picked = {m: rows.get((m, k)) for m, k in WANTED.items()}
        if None in picked.values() or math.isnan(identity(picked["bicubic_128"], PRIMARY)):
            unscored.append(folder.name)
            continue
        scores = test / "confidence" / folder.name / "scores.json"
        found = json.loads(scores.read_text(encoding="utf-8")) if scores.is_file() else {}
        auroc = {m: s["auroc"] for m, s in (found.get("scores") or {}).items()}
        head = picked["bicubic_128"]
        runs.append({"name": folder.name, "subject": head["clip"], "preset": head["preset"],
                     "seed": int(head["seed"]), "auroc": auroc,
                     "id": {m: {k: identity(r, k) for k in (PRIMARY, SECONDARY)}
                            for m, r in picked.items()}})
    return runs, unscored


def diffs(runs: list[dict], a: str, b: str, metric: str) -> np.ndarray:
    return np.array([r["id"][a][metric] - r["id"][b][metric] for r in runs])


def bootstrap_ci(runs: list[dict], a: str, b: str, metric: str) -> tuple[float, float]:
    """Paired 95% interval of the pooled mean of a - b: resample subjects, then runs in each."""
    by = {}
    for r in runs:
        by.setdefault(r["subject"], []).append(r["id"][a][metric] - r["id"][b][metric])
    groups, rng = [np.array(v) for v in by.values()], np.random.default_rng(SEED)
    stats = np.empty(RESAMPLES)
    for i in range(RESAMPLES):
        chosen = rng.integers(len(groups), size=len(groups))
        stats[i] = np.concatenate(
            [groups[j][rng.integers(len(groups[j]), size=len(groups[j]))] for j in chosen]).mean()
    low, high = np.percentile(stats, [2.5, 97.5])
    return float(low), float(high)


def mean_id(runs: list[dict], method: str, metric: str) -> float:
    return float(np.mean([r["id"][method][metric] for r in runs]))


def identity_criteria(runs: list[dict], metric: str) -> list[tuple[str, bool, str]]:
    """F1, F2, F3 and R1 for one metric: (name, passed, detail)."""
    gain = float(diffs(runs, "fused_v1", "bicubic_128", metric).mean())
    low, high = bootstrap_ci(runs, "fused_v1", "bicubic_128", metric)
    subjects = len({r["subject"] for r in runs})
    few = (f"; only {subjects} subject(s): the interval is very wide and rests on few "
           "independent units") if subjects < FEW_SUBJECTS else ""
    harmed = float(np.mean(diffs(runs, "fused_v1", "bicubic_128", metric) < -HARM_MARGIN))
    fused, denoised = mean_id(runs, "fused_v1", metric), mean_id(runs, "denoised_anchor", metric)
    anchor = mean_id(runs, "bicubic_128", metric)
    restorers = {m: mean_id(runs, m, metric) for m in RESTORERS}
    return [
        ("F1", gain >= GAIN and (low > 0 or high < 0),
         f"gain {gain:+.3f} (needs >= {GAIN:+.2f}), 95% CI [{low:+.3f}, {high:+.3f}], "
         f"n={len(runs)} runs{few}"),
        ("F2", harmed <= MAX_HARM,
         f"{harmed:.1%} of runs worse than the anchor by > {HARM_MARGIN} (allowed {MAX_HARM:.0%})"),
        ("F3", fused >= denoised,
         f"fused_v1 {fused:.3f} vs denoised anchor {denoised:.3f}"),
        ("R1", all(v < anchor for v in restorers.values()),
         f"anchor {anchor:.3f}; " + ", ".join(f"{m} {v:.3f}" for m, v in restorers.items())),
    ]


def c1(runs: list[dict]) -> tuple[bool, str, dict]:
    """Restorer-disagreement AUROC (per-run AUROCs averaged) per preset; PASS if both reach 0.65."""
    table, parts = {}, []
    for preset in ("medium", "severe"):
        for name in ("restorer_disagreement", "combined", "support_count", "fusion_std"):
            values = [r["auroc"][name] for r in runs
                      if r["preset"] == preset and not math.isnan(r["auroc"].get(name, math.nan))]
            table[preset, name] = (float(np.mean(values)) if values else math.nan, len(values))
        mean, n = table[preset, "restorer_disagreement"]
        parts.append(f"{preset} {mean:.3f} (n={n})")
    passed = all(table[p, "restorer_disagreement"][0] >= AUROC_MIN for p in ("medium", "severe"))
    return passed, "; ".join(parts) + f"; needs >= {AUROC_MIN} for both", table


def r2(subjects: list[str], clean: list, outputs: dict) -> dict | None:
    """Threshold from clean impostor pairs, then per-method false-match and own-match rates.

    ``clean`` are unit embeddings (or None) of each run's clean crop, ``outputs`` maps a method to
    one embedding (or None: no face found, counted as no match) per run. None if < 2 subjects.
    """
    items = [(s, c) for s, c in zip(subjects, clean) if c is not None]
    names = sorted({s for s, _ in items})
    if len(names) < 2:
        return None
    pairs = [float(a @ b) for i, (sa, a) in enumerate(items) for sb, b in items[i + 1:] if sa != sb]
    threshold = float(np.quantile(pairs, 1 - FMR, method="higher"))
    template = {}
    for name in names:
        mean = np.mean([c for s, c in items if s == name], axis=0)
        template[name] = mean / np.linalg.norm(mean)
    rows = {}
    for method, vectors in outputs.items():
        false = own = 0
        for s, v in zip(subjects, vectors):
            if v is None or s not in template:
                continue
            v = v / np.linalg.norm(v)
            false += max(float(v @ template[o]) for o in names if o != s) > threshold
            own += float(v @ template[s]) > threshold
        rows[method] = (false / len(subjects), own / len(subjects),
                        sum(v is not None for v in vectors))
    return {"threshold": threshold, "pairs": len(pairs), "subjects": len(names), "rows": rows}


def embed_runs(runs: list[dict], test: Path) -> tuple[list, dict]:
    """glintr100 embeddings of each run's clean crop and of the saved outputs (None = no face)."""
    from forensiface.detect.detector import EvalEmbedder, FaceDetector
    from forensiface.fuse.run import ranked_frames
    from forensiface.restore.baselines import clean_reference, identify
    from forensiface.select.pipeline import read_png

    detector, embedder = FaceDetector(), EvalEmbedder()

    def vector(image):
        found = None if image is None else identify(image, detector, embedder)
        return None if found is None else found[PRIMARY] / np.linalg.norm(found[PRIMARY])

    clean, outputs = [], {m: [] for m in PATHS}
    for r in runs:
        source = json.loads((test / "v0" / r["name"] / "summary.json")
                            .read_text(encoding="utf-8"))["run"]
        face = ranked_frames(Path(source))[0]
        clean.append(vector(clean_reference(read_png(face["clean_frame"]), face["box"], detector)))
        for method, path in PATHS.items():
            outputs[method].append(vector(read_png(test / path.format(name=r["name"]))))
    return clean, outputs


def spread(values: list[float]) -> str:
    return f"{np.mean(values):.3f} +- {np.std(values, ddof=1):.3f}" if len(values) > 1 \
        else f"{np.mean(values):.3f}"


def table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(map(str, row)) + " |" for row in rows)]


def report(test: Path, runs: list[dict], unscored: list[str], r2_result: dict | None) -> list[str]:
    excluded = (test / "excluded.txt").read_text(encoding="utf-8").splitlines() \
        if (test / "excluded.txt").is_file() else []
    subjects = sorted({r["subject"] for r in runs})
    primary = identity_criteria(runs, PRIMARY)
    passed_c1, detail_c1, c1_table = c1(runs)
    verdicts = [(n, ok, d) for n, ok, d in primary] + [("C1", passed_c1, detail_c1)]
    out = ["# Final test results", "",
           f"Scored by `scripts/score_final.py` from `{test}` against `docs/final_test_prereg.md`. "
           f"Primary metric glintr100. Subjects: {', '.join(subjects)}. Runs scored: {len(runs)}. "
           f"Abstained (excluded, reported separately): {len(excluded)}"
           f"{' - ' + ', '.join(excluded) if excluded else ''}. "
           f"Not scored (no clean reference): {len(unscored)}"
           f"{' - ' + ', '.join(unscored) if unscored else ''}.", "", NOTE, "",
           "## PASS / FAIL", ""]
    out += table(["Criterion", "Verdict", "Detail"],
                 [[n, "PASS" if ok else "FAIL", d] for n, ok, d in verdicts]
                 + [["R2", "REPORT", "see the false-match table (no pass threshold pre-registered)"]])
    out += ["", "## Per subject and preset: identity, mean +- std over seeds", ""]
    methods = ("bicubic_128", "denoised_anchor", "fused_v1", *RESTORERS)
    rows = []
    for s in subjects:
        for preset in ("medium", "severe"):
            own = [r for r in runs if r["subject"] == s and r["preset"] == preset]
            if own:
                rows.append([s, preset, len(own)] + [spread([r["id"][m][PRIMARY] for r in own])
                                                     for m in methods])
    out += table(["subject", "preset", "seeds", *methods], rows)
    out += ["", "## Per subject: fused_v1 gain, both presets", ""]
    rows = []
    for s in subjects:
        own = [r for r in runs if r["subject"] == s]
        rows.append([s, len(own),
                     f"{diffs(own, 'fused_v1', 'bicubic_128', PRIMARY).mean():+.3f}",
                     f"{diffs(own, 'fused_v1', 'denoised_anchor', PRIMARY).mean():+.3f}"])
    out += table(["subject", "runs", "vs bicubic anchor (F1)", "vs denoised anchor (F3)"], rows)
    out += ["", "## C1 detail: AUROC for the 20% highest-error pixels (mean of per-run AUROCs)", ""]
    out += table(["preset", "restorer_disagreement (C1)", "combined (reported only)"],
                 [[p, "%.3f (n=%d)" % c1_table[p, "restorer_disagreement"],
                   "%.3f (n=%d)" % c1_table[p, "combined"]] for p in ("medium", "severe")])
    out += ["", "## R2: false matches", ""]
    if r2_result is None:
        out += ["NOT TESTABLE: fewer than 2 subjects"]
    else:
        out += [f"Threshold {r2_result['threshold']:.3f} from {r2_result['pairs']} clean impostor "
                f"pairs between {r2_result['subjects']} subjects (FMR {FMR:.1%}). "
                + ("Under 1000 pairs: the threshold is about the largest impostor similarity. "
                   if r2_result["pairs"] < 1000 else "")
                + "Pairs share crops of the same people, so they are not independent.", ""]
        out += table(["method", "false match (any other subject)", "matches own subject",
                      "outputs with a face"],
                     [[m, f"{f:.1%}", f"{o:.1%}", f"{n} of {len(runs)}"]
                      for m, (f, o, n) in r2_result["rows"].items()])
    out += ["", "## Secondary metric (w600k), same rules, not part of the verdict", ""]
    out += table(["Criterion", "Verdict", "Detail"],
                 [[n, "PASS" if ok else "FAIL", d] for n, ok, d in identity_criteria(runs, SECONDARY)])
    out += ["", "## EXPLORATORY (not in the pre-registration)", ""]
    out += table(["preset", "support_count AUROC", "fusion_std AUROC"],
                 [[p, "%.3f" % c1_table[p, "support_count"][0], "%.3f" % c1_table[p, "fusion_std"][0]]
                  for p in ("medium", "severe")])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test", type=Path, required=True, help="the final_test.py --out folder")
    parser.add_argument("--out", type=Path, default=Path("docs/final_test_results.md"))
    args = parser.parse_args()
    if args.out.exists():
        sys.exit(f"error: {args.out} exists; it is not overwritten")
    runs, unscored = load_runs(args.test)
    if not runs:
        sys.exit(f"error: no scored runs under {args.test}")
    clean, outputs = embed_runs(runs, args.test)
    lines = report(args.test, runs, unscored, r2([r["subject"] for r in runs], clean, outputs))
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    start = lines.index("## PASS / FAIL")
    print("\n".join(lines[start:start + 12]))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
