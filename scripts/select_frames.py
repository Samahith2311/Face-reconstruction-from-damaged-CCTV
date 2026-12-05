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
    parser.add_argument("--track", choices=TRACK_MODES, default="evidence",
                        help="how to choose the identity to select from")
    parser.add_argument("--min-reliable-frames", type=int,
                        help="abstain below this many reliable frames (default 3)")
    parser.add_argument("--config", help="YAML or JSON file with weights and gate thresholds")
    parser.add_argument("--weights", help="e.g. sharpness=0.3,frontalness=0.2 (others unchanged)")
    parser.add_argument("--min-det-score", type=float, help="gate: detector score (default 0.5)")
    parser.add_argument("--min-face-px", type=float, help="gate: face height (default 24)")
    parser.add_argument("--max-corruption", type=float,
                        help="corrupted face fraction where the gate reaches 0 (default 0.40)")
    for name, text in (
        ("max-noise-sigma", "noise check: noise of the face crop in gray levels (25)"),
        ("min-eye-ratio", "landmark check: eye distance / box width, lower limit (0.2)"),
        ("max-eye-ratio", "landmark check: upper limit (0.7)"),
        ("max-nose-above-eyes", "landmark check: nose above the eye line, in eye-mouth heights (0.14)"),
        ("max-centre-jump", "motion check: face sizes per frame (0.5)"),
        ("max-size-change", "motion check: size ratio per frame (1.5)"),
        ("min-track-cosine", "identity check: cosine to the track's median embedding (0.106)"),
        ("merge-cosine", "merge tracks whose median embeddings are this similar (0.35)"),
        ("min-evidence-det-score", "detector score that counts as identity evidence (0.57)"),
        ("min-evidence-score", "quality score a frame needs to count as reliable (0.3)"),
    ):
        parser.add_argument(f"--{name}", type=float, help=text)
    args = parser.parse_args()

    # imported late so --help stays quick
    from forensiface.detect.detector import EVAL_MODEL_PATH, EvalEmbedder, FaceDetector
    from forensiface.select.pipeline import run_selection
    from forensiface.select.quality import load_settings

    try:
        weights, gates = load_settings(
            args.config, args.weights, min_det_score=args.min_det_score,
            min_face_px=args.min_face_px, max_corruption=args.max_corruption,
            max_noise_sigma=args.max_noise_sigma, min_eye_ratio=args.min_eye_ratio, max_eye_ratio=args.max_eye_ratio,
            max_nose_above_eyes=args.max_nose_above_eyes,
            max_centre_jump=args.max_centre_jump, max_size_change=args.max_size_change,
            min_track_cosine=args.min_track_cosine, merge_cosine=args.merge_cosine,
            min_evidence_det_score=args.min_evidence_det_score,
            min_evidence_score=args.min_evidence_score,
            min_reliable_frames=args.min_reliable_frames,
        )
        embedder = None
        if args.clean_dir and EVAL_MODEL_PATH.is_file():
            embedder = EvalEmbedder()
        elif args.clean_dir:
            print("note: no glintr100, so identity is judged by the selector's own model only; "
                  "see scripts/fetch_eval_model.py", file=sys.stderr)
        result = run_selection(args.video, args.out, FaceDetector(), args.k, args.min_gap,
                               args.track, args.clean_dir, weights=weights, gates=gates,
                               config_file=args.config, eval_embedder=embedder)
    except FileExistsError as error:
        sys.exit(f"error: {error.filename} already exists; delete it or pick another --out")
    except (ValueError, OSError) as error:
        sys.exit(f"error: {error}")

    print(f"frames {result['frames_total']}, with face {result['frames_with_face']}, "
          f"tracks {len(result['tracks'])}")
    print(f"no face: {result['no_face_reasons'] or 'none'}")
    if result["abstained"]:
        print(f"{result['verdict']} ({result['reliable_frames']} reliable frames)")
    print(f"selected source frames: {[s['source_index'] for s in result['selected']]}")
    if result["gating"]["fewer_than_k_survived"]:
        print(f"note: only {result['gating']['survivors']} frames passed the gates; gated frames "
              f"selected: {result['gating']['gated_frames_selected'] or 'none'}")
    if len(result["selected"]) < args.k:
        print(f"note: only {len(result['selected'])} of {args.k} frames could be selected")
    for name, value in result.get("eval", {}).items():
        print(f"  {name:34} {value:.3f}" if isinstance(value, float) else f"  {name:34} {value}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
