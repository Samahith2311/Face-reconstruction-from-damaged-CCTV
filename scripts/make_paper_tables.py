"""CSV and LaTeX tables for the paper, built from result files that already exist.

    python scripts/make_paper_tables.py --out outputs/paper_tables

Reads only; runs no model. A table whose input is missing is skipped and named. --out must not
exist.
"""

import argparse
import csv
import sys
from pathlib import Path

DETECTION = ("recall_all_clean_faces", "recall_all_clean_faces_raw_detector",
             "recall_selected_identity_track", "abstained")
SELECTION = ("selected_count", "precision_selected", "mean_identity_similarity_glintr100",
             "mean_ssim", "mean_face_psnr_db", "abstained")
CELLS = ("clip1/medium", "clip1/severe", "clip2/medium", "clip2/severe")


def read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def number(text: str, digits: int = 3) -> str:
    return f"{float(text):.{digits}f}" if text not in ("", "nan", None) else "--"


def with_std(mean: str, std: str) -> str:
    shown = number(std, 2)
    return number(mean) if shown == "--" else f"{number(mean)} +- {shown}"


def sweep_table(sweeps: list[tuple[str, Path]], quantities: tuple) -> list[dict]:
    rows = []
    for clip, folder in sweeps:
        found = {}
        for row in read(folder / "sweep_summary.csv"):
            found.setdefault(row["preset"], {})[row["quantity"]] = row
        for preset, values in found.items():
            rows.append({"clip": clip, "preset": preset, **{
                q: with_std(values[q]["mean"], values[q]["std"]) if q in values else "--"
                for q in quantities}})
    return rows


def baseline_table(path: Path) -> list[dict]:
    metrics = ("psnr", "ssim", "lpips", "identity_glintr100", "identity_w600k")
    return [{"cell": cell, "method": row["method"],
             **{m: number(row[f"{cell}/{m}"]) for m in metrics}}
            for row in read(path) for cell in CELLS if f"{cell}/psnr" in row]


def fusion_table(path: Path) -> list[dict]:
    table = {}
    for row in read(path):
        entry = table.setdefault((row["clip"], row["preset"], row["method"]), {
            "clip": row["clip"], "preset": row["preset"], "method": row["method"],
            "runs": row["runs"]})
        if row["metric"] in ("psnr", "lpips", "identity_glintr100", "identity_w600k"):
            entry[row["metric"]] = with_std(row["mean"], row["std"])
    return list(table.values())


def confidence_table(path: Path) -> list[dict]:
    return [{"clip": r["clip"], "preset": r["preset"], "map": r["map"], "runs": r["runs"],
             "fallback_runs": r["fallback_runs"], "auroc": number(r["auroc"]),
             "spearman": number(r["spearman"]), "error_top50": number(r["error_top50"], 2),
             "error_all": number(r["error_all"], 2)} for r in read(path)]


def latex(rows: list[dict], caption: str, label: str) -> str:
    def cell(text) -> str:
        text = str(text)
        for raw, safe in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"),
                          ("#", r"\#"), ("+-", r"$\pm$"), (">=", r"$\geq$")):
            text = text.replace(raw, safe)
        return text

    columns = list(rows[0])
    body = [" & ".join(cell(row.get(c, "--")) for c in columns) + r" \\" for row in rows]
    return "\n".join([
        r"\begin{table}", r"\centering", r"\caption{" + cell(caption) + "}",
        r"\label{" + label + "}", r"\begin{tabular}{" + "l" * len(columns) + "}", r"\hline",
        " & ".join(map(cell, columns)) + r" \\", r"\hline", *body, r"\hline",
        r"\end{tabular}", r"\end{table}", ""])


def tables(outputs: Path) -> list[tuple]:
    """(name, caption, function building the rows)."""
    sweeps = [(c, outputs / "step4_k16" / c) for c in ("clip1", "clip2")]
    return [
        ("detection_recall", "Face detection recall by damage preset (selector-v1, K=16)",
         lambda: sweep_table(sweeps, DETECTION)),
        ("selection_quality", "Quality of the selected frames (selector-v1, K=16)",
         lambda: sweep_table(sweeps, SELECTION)),
        ("restoration_baselines", "Single-frame restoration baselines (seed 42, K=8)",
         lambda: baseline_table(outputs / "baselines_summary" / "baselines_summary.csv")),
        ("fusion", "Fusion at k=16, development set",
         lambda: fusion_table(outputs / "step4b" / "it1_summary" / "step4b_summary.csv")),
        ("fusion_criteria", "Pre-registered fusion-v1 criteria",
         lambda: read(outputs / "step4b" / "it1_summary" / "step4b_hypotheses.csv")),
        ("confidence", "Evidence maps against pixel error",
         lambda: confidence_table(outputs / "step5" / "summary" / "step5_table.csv")),
    ]


def build(outputs: Path, out: Path) -> tuple[list[str], list[str]]:
    """(tables written, tables skipped)."""
    out.mkdir(parents=True)
    written, skipped = [], []
    for name, caption, make in tables(outputs):
        try:
            rows = make()
        except FileNotFoundError as error:
            skipped.append(f"{name} (missing {error.filename})")
            continue
        if not rows:
            skipped.append(f"{name} (empty)")
            continue
        with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, list(rows[0]), restval="--")
            writer.writeheader()
            writer.writerows(rows)
        (out / f"{name}.tex").write_text(latex(rows, caption, f"tab:{name}"), encoding="utf-8")
        written.append(name)
    return written, skipped


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        written, skipped = build(args.outputs, args.out)
    except FileExistsError as error:
        sys.exit(f"error: {error.filename} already exists; pick another --out")
    print(f"wrote {len(written)} tables to {args.out}: {', '.join(written)}")
    for line in skipped:
        print(f"skipped {line}")


if __name__ == "__main__":
    main()
