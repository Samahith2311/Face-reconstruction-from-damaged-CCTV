"""Split the fusion-v1 development results by fallback. Reads results, writes nothing.

    python scripts/analysis/fallback_breakdown.py

Identity is judged as in docs/step4b_prereg.md: no face counts as 0. "Best restorer" is the one
generative restorer with the highest mean over the runs of the table row, used for all of them.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import summarize_step4 as step4  # noqa: E402
import summarize_step4b as step4b  # noqa: E402

G, W = "identity_glintr100", "identity_w600k"
OTHERS = ("bicubic_128", "denoised_anchor")


def ident(run, method, metric, k=16):
    return step4.judged(run, method, metric, k)


def mean(runs, method, metric):
    return float(np.mean([ident(r, method, metric) for r in runs]))


def best_restorer(runs, metric):
    return max(step4.GENERATIVE, key=lambda m: mean(runs, m, metric))


def table(header, rows):
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in rows:
        print("| " + " | ".join(map(str, row)) + " |")
    print()


def comparison(title, cells, select):
    print(f"## {title}")
    for metric in (G, W):
        rows = []
        groups = [(f"{c}/{p}", [r for r in own if select(r)]) for (c, p), own in cells.items()]
        groups.append(("pooled", [r for _, own in groups for r in own]))
        for name, own in groups:
            if not own:
                rows.append((name, 0, *["-"] * 7))
                continue
            best = best_restorer(own, metric)
            row = [name, len(own), f"{mean(own, 'fused_v1', metric):.3f}"]
            for other in (*OTHERS, best):
                d = [ident(r, "fused_v1", metric) - ident(r, other, metric) for r in own]
                label = f"{mean(own, other, metric):.3f}"
                if other == best:
                    label += f" ({best})"
                row += [label, f"{np.mean(d):+.3f} ({sum(x > 0 for x in d)}/"
                               f"{sum(x == 0 for x in d)}/{sum(x < 0 for x in d)})"]
            rows.append(row)
        print(f"{metric}; differences are v1 minus the column to the left, (higher/equal/lower)")
        table(("cell", "n", "v1", "bicubic", "diff", "denoised", "diff", "best restorer", "diff"),
              rows)


def scenario(cells, metric, kind):
    """H1', H2', H4 with: 'run' as run, 'null' all outputs = anchor, 'excl' fallbacks dropped."""
    def out(run, k=16):
        return ident(run, "bicubic_128", metric) if kind == "null" else ident(
            run, "fused_v1", metric, k)

    h1, h2, judged = [], [], []
    for own in cells.values():
        if kind == "excl":
            own = [r for r in own if not step4b.fell_back(r)]
        judged += own
        if not own:
            h1.append("none")
            h2.append("none")
            continue
        value = float(np.mean([out(r) for r in own]))
        top = max(mean(own, m, metric) for m in (*step4.H1_BASELINES, "denoised_anchor"))
        h1.append("PASS" if value >= top - 1e-12 else "FAIL")
        means = [float(np.mean([out(r, k) for r in own])) for k in (1, 2, 4, 8, 16)]
        h2.append("PASS" if all(b >= a - 0.02 for a, b in zip(means, means[1:])) else "FAIL")
    harmed = sum(out(r) < ident(r, "bicubic_128", metric) - 0.05 for r in judged)
    for name, cell in (("H1'", h1), ("H2'", h2)):
        yield (name, *cell, f"{'PASS' if cell.count('PASS') >= 3 else 'FAIL'} "
                            f"({cell.count('PASS')} of 4)")
    yield ("H4", "", "", "", "", f"{'PASS' if harmed / len(judged) <= 0.15 else 'FAIL'} "
                                 f"({harmed} of {len(judged)})")


def main():
    folders = sorted((ROOT / "outputs" / "step4b" / "it1").glob("clip*"))
    runs = step4b.load(folders, ROOT / "outputs" / "step4")
    cells = {c: sorted(step4.cell_runs(runs, *c), key=lambda r: r["seed"]) for c in step4.CELLS}
    every = [r for own in cells.values() for r in own]
    print(f"runs: {len(runs)} found, {len(every)} with a clean reference\n")

    print("## 1. Fallback rate")
    rows = [(f"{c}/{p}", f"{sum(map(step4b.fell_back, own))} of {len(own)}")
            for (c, p), own in cells.items()]
    rows.append(("all", f"{sum(map(step4b.fell_back, every))} of {len(every)}"))
    table(("cell", "fallback"), rows)

    print("## Per run (glintr100 / w600k)")
    rows = []
    for (clip, preset), own in cells.items():
        best = {m: best_restorer(own, m) for m in (G, W)}
        for r in own:
            row = r["rows"]["fused_v1", 16]
            pair = [f"{ident(r, m, G):.3f} / {ident(r, m, W):.3f}"
                    for m in ("fused_v1", *OTHERS)]
            rows.append((f"{clip}/{preset}", r["seed"], row["fallback_reasons"] or "no", *pair,
                         f"{ident(r, best[G], G):.3f} / {ident(r, best[W], W):.3f}",
                         f"{ident(r, 'fused_v1', G) - ident(r, 'bicubic_128', G):+.3f}"))
    table(("cell", "seed", "fallback", "v1", "bicubic", "denoised", "best restorer of cell",
           "v1-bicubic g"), rows)

    comparison("2. Non-fallback runs only", cells, lambda r: not step4b.fell_back(r))
    comparison("3. All runs (headline)", cells, lambda r: True)

    print("## 4. clip1/severe per run (thresholds: support >= 0.50, gain <= 0.25, offset <= 30)")
    rows = []
    for r in cells["clip1", "severe"]:
        info = json.loads((r["folder"] / "summary.json").read_text(encoding="utf-8"))
        rows.append((
            r["seed"], f"{info['frames_used']['16']} of {info['frames_available']}",
            f"{info['supported_fraction']:.2f}", f"{info['gain_change']:.2f}",
            f"{info['offset']:.1f}", r["rows"]["fused_v1", 16]["fallback_reasons"],
            *[f"{ident(r, m, G):.3f}" for m in
              ("bicubic_128", "denoised_anchor", "v1_candidate", "fused_v1")],
            *[f"{ident(r, m, W):.3f}" for m in
              ("bicubic_128", "denoised_anchor", "v1_candidate")]))
    own = cells["clip1", "severe"]
    rows.append(("mean", "", "", "", "", "",
                 *[f"{mean(own, m, G):.3f}" for m in
                   ("bicubic_128", "denoised_anchor", "v1_candidate", "fused_v1")],
                 *[f"{mean(own, m, W):.3f}" for m in
                   ("bicubic_128", "denoised_anchor", "v1_candidate")]))
    table(("seed", "frames", "support", "gain", "offset", "reasons", "bicubic g", "denoised g",
           "candidate g", "v1 g", "bicubic w", "denoised w", "candidate w"), rows)

    print("## 5. Criteria under three readings")
    for metric in (G, W):
        for kind, title in (("run", "as run (fallback runs = anchor)"),
                            ("null", "fusion contributes nothing: EVERY output = bicubic anchor"),
                            ("excl", "fallback runs excluded ('none' = no run left)")):
            print(f"{metric}: {title}")
            table(("criterion", *[f"{c}/{p}" for c, p in step4.CELLS], "overall"),
                  list(scenario(cells, metric, kind)))


if __name__ == "__main__":
    main()
