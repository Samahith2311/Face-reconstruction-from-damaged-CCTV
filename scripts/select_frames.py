r"""Find the face in every frame, score it and keep the best K frames.

    python scripts/select_frames.py --video data/damaged/<run>/damaged.mp4 \
        --clean-dir data/damaged/<run>/clean --out outputs/<run>/ --k 8

--video is the simulator's damaged.mp4 (damaged.avi for odd frame sizes) or any other video.
--out must not exist yet. It receives frame_scores.csv, faces.csv, selection.json, crops/,
contact_sheet.png, custody_log.jsonl and, with --clean-dir, eval.json.
"""

import argparse
import sys

from forensiface.select.selector import TRACK_MODES


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--video", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--clean-dir", help="aligned clean PNGs, enables eval.json")
    parser.add_argument("--k", type=int, default=8, help="frames to select")
    parser.add_argument("--min-gap", type=int, default=3,
                        help="minimum distance between selected frames, in source frames")
    parser.add_argument("--track", choices=TRACK_MODES, default="longest",
                        help="which face track to select from")
    args = parser.parse_args()

    # imported late so --help stays quick
    from forensiface.detect.detector import FaceDetector
    from forensiface.select.pipeline import run_selection

    try:
        result = run_selection(args.video, args.out, FaceDetector(), args.k, args.min_gap,
                               args.track, args.clean_dir)
    except FileExistsError as error:
        sys.exit(f"error: {error.filename} already exists; delete it or pick another --out")
    except (ValueError, OSError) as error:
        sys.exit(f"error: {error}")

    print(f"frames {result['frames_total']}, with face {result['frames_with_face']}, "
          f"tracks {len(result['tracks'])}")
    print(f"no face: {result['no_face_reasons'] or 'none'}")
    print(f"selected source frames: {[s['source_index'] for s in result['selected']]}")
    if len(result["selected"]) < args.k:
        print(f"note: only {len(result['selected'])} of {args.k} frames could be selected")
    for name, value in result.get("eval", {}).items():
        print(f"  {name:34} {value:.3f}" if isinstance(value, float) else f"  {name:34} {value}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
