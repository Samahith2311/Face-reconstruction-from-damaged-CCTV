import csv
import json
import runpy
import sys

import pytest
from test_selector import FakeDetector

from forensiface.damage.simulator import CCTVDamageSimulator, damage_video
from forensiface.detect.detector import PROJECT_ROOT
from forensiface.select.pipeline import run_selection
from forensiface.utils.io import write_synthetic_video


def clip(tmp_path):
    path = tmp_path / "clip.mp4"
    write_synthetic_video(path, n_frames=20, size=(240, 160))
    return path


def test_ground_truth_from_the_source_video_matches_the_png_route(tmp_path):
    source = clip(tmp_path)
    results = []
    for name, save in (("png", True), ("memory", False)):
        run = damage_video(source, tmp_path / name, CCTVDamageSimulator.from_preset("severe", 3),
                           "severe", save)
        truth = {"clean_dir": run / "clean"} if save else {"clean_video": source}
        results.append(run_selection(run / "damaged.mp4", tmp_path / f"out_{name}",
                                     FakeDetector(), **truth)["eval"])
        assert (run / "clean").exists() is save

    assert results[0] == results[1]


def test_sweep_aggregates_seeds_without_writing_all_frames(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("forensiface.detect.detector.FaceDetector", FakeDetector)
    monkeypatch.setattr("forensiface.detect.detector.EvalEmbedder", lambda: None)
    script, out = str(PROJECT_ROOT / "scripts" / "run_sweep.py"), tmp_path / "sweep"
    children = []

    def in_process(command, check):  # the child process, with the fake detector still in place
        children.append(command)
        monkeypatch.setattr(sys, "argv", command[1:])
        runpy.run_path(command[1], run_name="__main__")

    monkeypatch.setattr("subprocess.run", in_process)
    source = str(clip(tmp_path))

    def sweep(*seeds):
        monkeypatch.setattr(sys, "argv", [
            "run_sweep.py", "--video", source, "--out", str(out),
            "--damaged-root", str(tmp_path / "damaged"), "--presets", "medium", "severe",
            "--seeds", *seeds, "--frames", "memory",
        ])
        runpy.run_path(script, run_name="__main__")

    sweep("1")
    sweep("1", "2")  # seed 1 is reused, not redone
    assert len(children) == 4

    assert "GB" in capsys.readouterr().out
    rows = {(r["preset"], r["quantity"]): r
            for r in csv.DictReader((out / "sweep_summary.csv").open())}
    recall = rows["severe", "recall_all_clean_faces"]
    assert recall["n_seeds"] == "2" and float(recall["mean"]) == (
        float(recall["seed_1"]) + float(recall["seed_2"])) / 2
    assert ("medium", "spearman:combined_score:identity_similarity") in rows
    assert (out / "sweep_summary.png").is_file()
    assert len(list(csv.DictReader((out / "metric_ablation.csv").open()))) > 100
    assert not list((tmp_path / "damaged").glob("*/clean"))
    run = out / "clip_medium_seed1"
    picked = json.loads((run / "selection.json").read_text())["selected"]
    saved = list((run / "selected_frames").glob("*_damaged.png"))
    assert len(saved) == len(picked) > 0
    assert str(saved[0].resolve()).replace("\\", "\\\\") in (run / "custody_log.jsonl").read_text()
    assert float(rows["medium", "peak_working_set_gb"]["mean"]) > 0

    (run / "run_done.json").unlink()  # a half-finished run is never overwritten
    with pytest.raises(SystemExit, match="already exists"):
        sweep("1", "2")
    assert len(children) == 4
