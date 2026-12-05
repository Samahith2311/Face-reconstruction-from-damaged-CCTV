import runpy

import numpy as np
from test_fuse import fake_judges, fusion_run, sharp_image
from test_fuse_v1 import SAME, shifted_copies
from test_restore import FakeDetector, embedding

from forensiface.confidence.maps import (
    MAPS,
    auroc,
    inferred_mask,
    restorer_disagreement,
    scores,
    uncertainty_maps,
)
from forensiface.confidence.run import RESTORER_OUTPUTS, run_confidence
from forensiface.detect.detector import PROJECT_ROOT
from forensiface.fuse.run_v1 import run_fusion_v1
from forensiface.fuse.v1 import fuse_v1
from forensiface.utils.io import save_png


def _embed(crop):
    return embedding(crop, None)


def test_pixels_lost_in_every_frame_get_low_confidence():
    frames = shifted_copies(sharp_image())
    for frame in frames:
        frame.crop[192:256, 192:256] = 0  # the same block lost in all of them
    result = fuse_v1(frames, SAME)
    rng = np.random.default_rng(0)
    restored = [np.full((512, 512, 3), 100, np.uint8) for _ in range(4)]
    for image in restored:  # restorers invent different things where there is nothing to see
        image[192:256, 192:256] = rng.integers(0, 255, (64, 64, 3))

    maps = uncertainty_maps(result.support, result.std, restorer_disagreement(restored),
                            result.inside)
    marked = inferred_mask(maps["combined"], result.support, result.inside)

    lost, seen = (slice(200, 248), slice(200, 248)), (slice(64, 150), slice(64, 150))
    assert maps["combined"][lost].mean() > maps["combined"][seen].mean() + 0.3
    assert marked[lost].all() and marked[seen].mean() < 0.5


def test_scores_reward_a_map_that_knows_where_the_error_is():
    rng = np.random.default_rng(1)
    error = rng.uniform(0, 100, 4000)

    good, bad = scores(error, error), scores(rng.uniform(size=4000), error)

    assert good["auroc"] == 1 and good["spearman"] < -0.99
    assert good["curve"][4] < 0.6 * good["curve"][-1]
    assert abs(bad["auroc"] - 0.5) < 0.05 and abs(bad["curve"][4] - bad["curve"][-1]) < 3
    assert auroc(np.zeros(4), np.array([True, False, True, False])) == 0.5


def test_a_constant_map_has_no_correlation():
    assert np.isnan(scores(np.zeros(100), np.arange(100.0))["spearman"])


def test_a_confidence_run_and_its_verdicts(tmp_path):
    fusion_run(tmp_path)
    run_fusion_v1(tmp_path / "run", tmp_path / "none", tmp_path / "fused", lambda: _embed,
                  fake_judges, "clip1", ks=(1, 4))
    baselines = tmp_path / "baselines"
    baselines.mkdir()
    for i, name in enumerate(RESTORER_OUTPUTS):
        save_png(baselines / f"{name}.png", np.full((512, 512, 3), 40 * i, np.uint8))

    result = run_confidence(tmp_path / "run", tmp_path / "fused", baselines, tmp_path / "out",
                            FakeDetector, "fusion-v1")

    assert result["restorers"] == 4 and set(result["scores"]) == set(MAPS)
    for name in ("overlay.png", "combined.npy", "support_count.png", "scores.json"):
        assert (tmp_path / "out" / name).is_file()
    rules = runpy.run_path(str(PROJECT_ROOT / "scripts" / "summarize_step5.py"))
    good = [{"clip": c, "preset": p, "map": "combined", "auroc": 0.7, "error_top50": 1,
             "error_all": 2} for c, p in rules["CELLS"]]
    assert [r["verdict"] for r in rules["verdicts"](good) if r["cell"] == "ALL"] == ["PASS"] * 2
    good[0]["auroc"] = good[1]["auroc"] = 0.6
    assert [r["verdict"] for r in rules["verdicts"](good) if r["cell"] == "ALL"] == ["FAIL", "PASS"]
