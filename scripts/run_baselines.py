"""Restore the selected frames of one sweep run with every baseline and evaluate them.

    python scripts/run_baselines.py --run outputs/<sweep>/<clip>_severe_seed42 \
        --clip clip1 --out outputs/baselines/clip1_severe_seed42

--run is a run folder made by run_sweep.py (it holds crops/ and selected_frames/). --out must not
exist. It receives restored/<method>/frame_<idx>.png, comparison_grid.png, metrics.csv,
summary.json and custody_log.jsonl. Needs scripts/download_models.py and fetch_eval_model.py.
"""

import argparse
import sys
from functools import partial
from pathlib import Path

from forensiface.restore import Bicubic128
from forensiface.restore.official import GFPGAN, WEIGHTS, CodeFormer, missing

FACTORIES = {
    "bicubic_128": Bicubic128,
    "gfpgan_v1.4": GFPGAN,
    **{f"codeformer_w{w}": partial(CodeFormer, w) for w in (0.0, 0.5, 1.0)},
}


def judges() -> tuple:
    """(face detector, second recognition model, LPIPS distance), loaded after restoring."""
    import lpips
    import torch

    from forensiface.detect.detector import EvalEmbedder, FaceDetector

    torch.hub.set_dir(str(WEIGHTS["alexnet"][0].parents[1]))  # so nothing is downloaded now
    device = "cuda" if torch.cuda.is_available() else "cpu"
    network = lpips.LPIPS(net="alex", verbose=False).to(device)

    def distance(a, b) -> float:
        x, y = (torch.from_numpy(image[:, :, ::-1].copy()).permute(2, 0, 1)[None]
                .to(device).float() / 127.5 - 1 for image in (a, b))
        with torch.no_grad():
            return float(network(x, y))

    return FaceDetector(), EvalEmbedder(), distance


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--clip", required=True, help="short name used in the tables")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if missing():
        sys.exit(f"error: missing {missing()}; run python scripts/download_models.py")

    from forensiface.detect.detector import EVAL_MODEL_PATH
    from forensiface.restore.baselines import run_baselines

    try:
        summary = run_baselines(
            args.run, args.out, FACTORIES, judges, args.clip,
            (*(path for path, _, _ in WEIGHTS.values()), EVAL_MODEL_PATH))
    except FileExistsError as error:
        sys.exit(f"error: {error.filename} already exists; delete it or pick another --out")
    except (ValueError, OSError) as error:
        sys.exit(f"error: {error}")

    def show(value, digits=3):
        return "n/a" if value is None else f"{value:.{digits}f}"

    print(f"{args.clip} {summary['preset']} seed {summary['seed']}: {summary['frames']} frames")
    for name, m in summary["methods"].items():
        print(f"  {name:16} psnr {show(m['psnr'], 2)} ssim {show(m['ssim'])} "
              f"lpips {show(m['lpips'])} id_glintr {show(m['identity_glintr100'])} "
              f"id_w600k {show(m['identity_w600k'])} no_face {m['no_face_failures']} "
              f"no_ref {m['no_reference']} sharp_wrong {m['sharp_but_wrong']} "
              f"s/img {show(m.get('seconds_per_image'))} vram_mb {show(m.get('peak_vram_mb'), 0)}")


if __name__ == "__main__":
    main()
