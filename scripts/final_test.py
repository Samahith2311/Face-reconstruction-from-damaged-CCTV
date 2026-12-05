"""The frozen pipeline on videos it has not seen: selection, baselines, fusion-v1, confidence maps.

    python scripts/final_test.py --videos data/raw/a.mp4 data/raw/b.mp4 --labels a b \
        --out outputs/final_test

Presets medium and severe, seeds 42-46, K = 16. One process per run, one at a time. Rerunning the
same command continues: finished steps are skipped and nothing is overwritten. Writes sweep/,
damaged/, v0/ (restorers and fusion-v0), v1/, confidence/, summary_fusion/, summary_confidence/
and excluded.txt. Face images are written: keep --out under outputs/ (git ignores it) and read
docs/DATA_AND_ETHICS.md before using another person's video.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
PRESETS = ("medium", "severe")
SEEDS = (42, 43, 44, 45, 46)


def step(run, marker: Path, script: str, *args) -> None:
    """Run a script unless ``marker`` shows it already finished."""
    if not marker.exists():
        run([sys.executable, str(SCRIPTS / script), *map(str, args)], check=True)


def check_inputs(videos: list[Path], labels: list[str], out: Path) -> None:
    if len(videos) != len(labels):
        raise ValueError("give one label per video")
    for names, what in ((labels, "labels"), ([v.stem for v in videos], "video file names")):
        if len(set(names)) != len(names):
            raise ValueError(f"{what} must be different")
    missing = [str(v) for v in videos if not v.is_file()]
    if missing:
        raise ValueError(f"no such video: {', '.join(missing)}")
    resolved = out.resolve()
    if resolved.is_relative_to(ROOT) and not resolved.is_relative_to(ROOT / "outputs"):
        raise ValueError("inside the repository, --out must be under outputs/ so faces are not "
                         "committed")


def final_test(videos: list[Path], labels: list[str], out: Path, presets=PRESETS, seeds=SEEDS,
               run=subprocess.run) -> list[str]:
    """Returns the runs excluded because selection abstained."""
    check_inputs(videos, labels, out)
    fused, scored, excluded = [], [], []
    for video, label in zip(videos, labels):
        sweep = out / "sweep" / label
        # run_sweep itself skips finished runs, so it is always called
        run([sys.executable, str(SCRIPTS / "run_sweep.py"), "--video", str(video),
             "--out", str(sweep), "--damaged-root", str(out / "damaged" / label),
             "--presets", *presets, "--seeds", *map(str, seeds), "--k", "16",
             "--frames", "memory"], check=True)
        for preset in presets:
            for seed in seeds:
                source = sweep / f"{video.stem}_{preset}_seed{seed}"
                name = f"{label}_{preset}_seed{seed}"
                selection = json.loads((source / "selection.json").read_text(encoding="utf-8"))
                if selection["abstained"] or not selection["selected"]:
                    excluded.append(name)
                    continue
                v0, v1, maps = out / "v0" / name, out / "v1" / name, out / "confidence" / name
                step(run, v0 / "summary.json", "run_fusion.py",
                     "--run", source, "--clip", label, "--out", v0)
                step(run, v1 / "summary.json", "run_fusion_v1.py",
                     "--run", source, "--v0", v0, "--clip", label, "--out", v1)
                step(run, maps / "scores.json", "run_confidence.py", "--run", source,
                     "--fusion", v1, "--baselines", v0 / "baselines", "--out", maps)
                fused.append(v1)
                scored.append(maps)
    out.mkdir(parents=True, exist_ok=True)
    (out / "excluded.txt").write_text("".join(f"{n}: abstained\n" for n in excluded),
                                      encoding="utf-8")
    if fused:
        step(run, out / "summary_fusion", "summarize_step4b.py",
             "--runs", *fused, "--v0", out / "v0", "--out", out / "summary_fusion")
        step(run, out / "summary_confidence", "summarize_step5.py",
             "--runs", *scored, "--out", out / "summary_confidence")
    return excluded


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--videos", nargs="+", type=Path, required=True)
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "final_test")
    parser.add_argument("--presets", nargs="+", choices=PRESETS, default=list(PRESETS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    args = parser.parse_args()
    try:
        excluded = final_test(args.videos, args.labels, args.out, args.presets, args.seeds)
    except subprocess.CalledProcessError as error:
        sys.exit(f"error: a step failed with exit code {error.returncode}: {error.cmd[1]}")
    except (ValueError, OSError) as error:
        sys.exit(f"error: {error}")
    print(f"wrote {args.out}; excluded (abstained): {len(excluded)}")


if __name__ == "__main__":
    main()
