"""Confidence maps and their scores for one fusion-v1 run (docs/step5_prereg.md).

    python scripts/run_confidence.py --run outputs/step4_k16/clip1/<run> \
        --fusion outputs/step4b/it1/clip1_severe_seed42 \
        --baselines outputs/step4/clip1_severe_seed42/baselines \
        --out outputs/step5/clip1_severe_seed42 --label "fusion-v1"

--out must not exist.
"""

import argparse
import sys
from pathlib import Path

from forensiface.confidence.run import run_confidence


def detector():
    from forensiface.detect.detector import FaceDetector

    return FaceDetector()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("--run", "--fusion", "--baselines", "--out"):
        parser.add_argument(name, type=Path, required=True)
    parser.add_argument("--label", default="fusion-v1")
    args = parser.parse_args()
    try:
        result = run_confidence(args.run, args.fusion, args.baselines, args.out, detector,
                                args.label)
    except FileExistsError as error:
        sys.exit(f"error: {error.filename} already exists; pick another --out")
    except (ValueError, OSError) as error:
        sys.exit(f"error: {error}")
    combined = (result["scores"] or {}).get("combined", {}).get("auroc")
    print(f"done {result['clip']} {result['preset']} {result['seed']}: AUROC {combined}")


if __name__ == "__main__":
    main()
