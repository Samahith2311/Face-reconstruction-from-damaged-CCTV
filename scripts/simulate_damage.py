r"""Damage a video with a preset and save aligned clean/damaged frames plus metadata.

    python scripts/simulate_damage.py --input data/raw/clip.mp4 --preset severe --seed 42 \
        --out data/damaged/

Writes <out>/<input>_<preset>_seed<seed>/ with the damaged video (damaged.mp4, or damaged.avi for
odd frame sizes), clean/ and damaged/ PNGs, and metadata.json.
"""

import argparse
import sys

from forensiface.damage.simulator import PRESETS, CCTVDamageSimulator, damage_video


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input", required=True, help="input video file")
    parser.add_argument("--preset", choices=PRESETS, default="medium")
    parser.add_argument("--seed", type=int, default=42, help="same seed, same damage")
    parser.add_argument("--out", default="data/damaged/", help="output root folder")
    args = parser.parse_args()

    try:
        simulator = CCTVDamageSimulator.from_preset(args.preset, args.seed)
        run_dir = damage_video(args.input, args.out, simulator, args.preset)
    except FileExistsError as error:
        sys.exit(f"error: {error.filename} already exists; delete it or pick another --out")
    except (ValueError, OSError) as error:
        sys.exit(f"error: {error}")
    print(f"wrote {run_dir}")


if __name__ == "__main__":
    main()
