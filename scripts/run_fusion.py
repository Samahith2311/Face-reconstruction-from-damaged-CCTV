"""Fuse the selected frames of one K = 16 sweep run and evaluate against the baselines.

    python scripts/run_sweep.py --video data/raw/<clip>.mp4 --out outputs/<k16>/ --k 16 --frames memory
    python scripts/run_fusion.py --run outputs/<k16>/<clip>_severe_seed42 --clip clip1 \
        --out outputs/step4/clip1_severe_seed42

--out must not exist. It receives fused/, baselines/, maps/ (support_count and fusion_std),
comparison_grid.png, metrics.csv, summary.json, memory.json and custody_log.jsonl. The rules it is
judged by are in docs/step4_prereg.md.
"""

import argparse
import json
import sys
from functools import partial
from pathlib import Path

# the scripts folder is on sys.path when a script in it runs
from run_baselines import FACTORIES, judges
from run_sweep import peak_memory

from forensiface.restore.official import WEIGHTS, CodeFormer, missing


def fusion_judges() -> tuple:
    """The baseline judges plus the selector's own ArcFace, for template fusion."""
    from forensiface.detect.detector import EvalEmbedder

    detector, embedder, lpips_distance = judges()
    return detector, embedder, lpips_distance, EvalEmbedder(detector.recognition_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--clip", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if missing():
        sys.exit(f"error: missing {missing()}; run python scripts/download_models.py")

    from forensiface.detect.detector import EVAL_MODEL_PATH
    from forensiface.fuse.run import CF_FUSED, run_fusion

    try:
        summary = run_fusion(
            args.run, args.out, {**FACTORIES, CF_FUSED: partial(CodeFormer, 1.0)}, fusion_judges,
            args.clip, (*(path for path, _, _ in WEIGHTS.values()), EVAL_MODEL_PATH))
    except FileExistsError as error:
        sys.exit(f"error: {error.filename} already exists; delete it or pick another --out")
    except (ValueError, OSError) as error:
        sys.exit(f"error: {error}")
    memory = peak_memory()
    (args.out / "memory.json").write_text(json.dumps(memory, indent=2), encoding="utf-8")
    print(f"done {args.clip} {summary['preset']} seed {summary['seed']}: "
          f"{summary['frames_available']} frames, used {summary['frames_used'][16]}, "
          f"peak RAM {memory['peak_working_set_gb']:.2f} GB")


if __name__ == "__main__":
    main()
