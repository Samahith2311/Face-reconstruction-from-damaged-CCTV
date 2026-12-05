"""Fuse one K = 16 sweep run with fusion-v1 and evaluate it (docs/step4b_prereg.md).

    python scripts/run_fusion_v1.py --run outputs/step4_k16/clip1/<run> \
        --v0 outputs/step4/clip1_severe_seed42 --clip clip1 \
        --out outputs/step4b/it1/clip1_severe_seed42

--out must not exist. --v0 is the Step 4 folder of the same run; it is only read.
"""

import argparse
import sys
from pathlib import Path

# the scripts folder is on sys.path when a script in it runs
from run_fusion import fusion_judges

from forensiface.detect.detector import PROJECT_ROOT, EvalEmbedder
from forensiface.fuse.run_v1 import run_fusion_v1
from forensiface.utils.align import FFHQ_512

W600K = PROJECT_ROOT / "models" / "buffalo_l" / "w600k_r50.onnx"


def embedder():
    model = EvalEmbedder(W600K)
    return lambda crop: model(crop, FFHQ_512)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("--run", "--v0", "--out"):
        parser.add_argument(name, type=Path, required=True)
    parser.add_argument("--clip", required=True)
    args = parser.parse_args()
    try:
        summary = run_fusion_v1(args.run, args.v0, args.out, embedder, fusion_judges, args.clip)
    except FileExistsError as error:
        sys.exit(f"error: {error.filename} already exists; pick another --out")
    except (ValueError, OSError) as error:
        sys.exit(f"error: {error}")
    print(f"done {args.clip} {summary['preset']} {summary['seed']}: used "
          f"{summary['frames_used'][16]} of {summary['frames_available']}, "
          f"fallback {summary['fallback'][16] or 'no'}")


if __name__ == "__main__":
    main()
