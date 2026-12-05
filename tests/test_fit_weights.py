import csv
import json
import runpy
import sys

import numpy as np

from forensiface.detect.detector import PROJECT_ROOT
from forensiface.select.quality import DEFAULT_WEIGHTS, load_settings


def fake_run(folder, preset, seed):
    """A run folder where only corruption (higher is worse) predicts glintr100 similarity."""
    folder.mkdir()
    (folder / "selection.json").write_text(json.dumps({"damage": {"preset": preset}}))
    rng = np.random.default_rng(seed)
    fields = (*DEFAULT_WEIGHTS, "weighted_sum", "identity_similarity_glintr100")
    with open(folder / "matched_faces.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        for _ in range(60):
            row = dict(zip(DEFAULT_WEIGHTS, rng.uniform(size=len(DEFAULT_WEIGHTS))))
            row["weighted_sum"] = rng.uniform()
            row["identity_similarity_glintr100"] = 1 - row["corruption"] + 0.02 * rng.normal()
            writer.writerow(row)
    return str(folder)


def test_fit_finds_the_predictive_metric_and_writes_a_loadable_suggestion(
    tmp_path, monkeypatch, capsys
):
    runs = [fake_run(tmp_path / p, p, i) for i, p in enumerate(("medium", "severe"))]
    out = tmp_path / "configs" / "suggested.yaml"
    before = dict(DEFAULT_WEIGHTS)
    monkeypatch.setattr(sys, "argv", ["fit_weights.py", "--runs", *runs, "--out", str(out)])
    runpy.run_path(str(PROJECT_ROOT / "scripts" / "fit_weights.py"), run_name="__main__")

    weights, _ = load_settings(out)
    assert weights["corruption"] > 0.8 and weights["blockiness"] == 0 and weights["sharpness_raw"] == 0
    assert all(value >= 0 for value in weights.values())
    assert "overfit" in out.read_text() and "overfit" in capsys.readouterr().out
    assert DEFAULT_WEIGHTS == before


def test_weights_are_adopted_only_if_they_win_on_every_large_enough_preset():
    script = runpy.run_path(str(PROJECT_ROOT / "scripts" / "fit_weights.py"))
    win = {"n": 100, "fitted": 0.5, "default": 0.4, "det_score": 0.3}
    loses_to_detector = {**win, "det_score": 0.6}
    tiny_loss = {**loses_to_detector, "n": 3}

    assert script["adopt"]([win, win, tiny_loss])
    assert not script["adopt"]([win, loses_to_detector])
    assert not script["adopt"]([tiny_loss])
