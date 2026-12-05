"""Maps and overlay for one fusion-v1 run, then their scores against the clean anchor crop."""

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from forensiface.confidence.maps import (
    MAPS,
    inferred_mask,
    overlay,
    restorer_disagreement,
    scores,
    uncertainty_maps,
)
from forensiface.fuse.run import heatmap, ranked_frames
from forensiface.restore.baselines import clean_reference
from forensiface.select.pipeline import read_png
from forensiface.utils.custody import CustodyLog
from forensiface.utils.io import save_png

RESTORER_OUTPUTS = ("gfpgan_v1.4", "codeformer_w0.0", "codeformer_w0.5", "codeformer_w1.0")


def run_confidence(
    run: Path | str, fusion_dir: Path | str, baselines_dir: Path | str, out_dir: Path | str,
    detector_factory: Callable, label: str = "",
) -> dict:
    """``fusion_dir`` is a fusion-v1 run, ``baselines_dir`` holds the restorer outputs on the
    anchor. The detector is created only after the maps are written: it finds the clean face."""
    run, fusion_dir, out_dir = Path(run), Path(fusion_dir), Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(17, "output folder exists", str(out_dir))
    fused = json.loads((fusion_dir / "summary.json").read_text(encoding="utf-8"))
    largest = max(int(k) for k in fused["fallback"])
    output = read_png(fusion_dir / "fused" / f"fused_v1_k{largest:02d}.png")
    inside = read_png(fusion_dir / "fused" / "anchor_inside.png")[..., 0] > 0
    support = np.load(fusion_dir / "maps" / f"support_count_k{largest:02d}.npy")
    std = np.load(fusion_dir / "maps" / f"fusion_std_k{largest:02d}.npy")
    restored = [read_png(p) for p in (Path(baselines_dir) / f"{n}.png" for n in RESTORER_OUTPUTS)
                if p.is_file()]
    maps = uncertainty_maps(support, std, restorer_disagreement(restored), inside)

    out_dir.mkdir(parents=True)
    custody = CustodyLog(out_dir / "custody_log.jsonl", "run_confidence")

    def save(name, image):
        save_png(out_dir / name, image)
        custody.add(out_dir / name, "output")

    for name, values in maps.items():
        np.save(out_dir / f"{name}.npy", values.astype(np.float32))
        custody.add(out_dir / f"{name}.npy", "output")
        low, high = float(values[inside].min()), float(values[inside].max())
        save(f"{name}.png", heatmap(values - low, high - low))
    fell_back = bool(fused["fallback"][str(largest)])
    note = label + (" | fallback: single anchor frame" if fell_back else "")
    marked = inferred_mask(maps["combined"], support, inside)
    save("overlay.png", overlay(output, marked, note))

    # evaluation: only now is a clean frame read
    face = ranked_frames(run)[0]
    reference = clean_reference(read_png(face["clean_frame"]), face["box"], detector_factory())
    result = {"clip": fused["clip"], "preset": fused["preset"], "seed": fused["seed"],
              "fallback": fell_back, "inferred_fraction": float(marked.mean()),
              "restorers": len(restored), "scores": None}
    if reference is not None:
        error = np.abs(output.astype(np.float32) - reference).mean(axis=2)[inside]
        result["scores"] = {name: scores(maps[name][inside], error) for name in MAPS}
    (out_dir / "scores.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    custody.add(out_dir / "scores.json", "output")
    return result
