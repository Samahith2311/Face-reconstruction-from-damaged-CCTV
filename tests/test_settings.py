import json
import runpy
import sys

import pytest

from forensiface.detect.detector import PROJECT_ROOT
from forensiface.select.quality import DEFAULT_GATES, DEFAULT_WEIGHTS, load_settings


def test_defaults_without_arguments():
    assert load_settings() == (DEFAULT_WEIGHTS, DEFAULT_GATES)


@pytest.mark.parametrize("name", ["settings.yaml", "settings.json"])
def test_config_file_overrides_defaults_and_cli_overrides_file(tmp_path, name):
    content = {"weights": {"sharpness": 0.5, "exposure": 0.0}, "min_face_px": 40,
               "min_det_score": 0.7}
    path = tmp_path / name
    path.write_text(json.dumps(content), encoding="utf-8")  # JSON is valid YAML too

    weights, gates = load_settings(path, "sharpness=0.3, frontalness=0.4", min_face_px=64,
                                   min_det_score=None, max_corruption=None)

    assert weights == {**DEFAULT_WEIGHTS, "sharpness": 0.3, "frontalness": 0.4, "exposure": 0.0}
    assert gates == {**DEFAULT_GATES, "min_det_score": 0.7, "min_face_px": 64}


@pytest.mark.parametrize("weights", ["sharpnes=1", "sharpness", "sharpness=x", "sharpness=-1",
                                     "sharpness=nan"])
def test_bad_weights_are_rejected(weights):
    with pytest.raises(ValueError):
        load_settings(weights_text=weights)


@pytest.mark.parametrize("override", [{"max_corruption": 0.05}, {"max_corruption": 1.5},
                                      {"min_det_score": 2}, {"min_face_px": -1},
                                      {"min_eye_ratio": 0.8}, {"max_size_change": 0.5}])
def test_bad_thresholds_are_rejected(override):
    with pytest.raises(ValueError):
        load_settings(**override)


@pytest.mark.parametrize("text", ["min_face: 3", "- 1", "weights: 3", "weights: {sharpness: yes}",
                                  "min_face_px: [", "min_face_px: big"])
def test_bad_config_files_are_rejected(tmp_path, text):
    path = tmp_path / "bad.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        load_settings(path)


def test_command_line_reaches_run_selection(tmp_path, monkeypatch):
    config = tmp_path / "c.yaml"
    config.write_text("min_face_px: 40\nmax_corruption: 0.3\n", encoding="utf-8")
    seen = {}

    def fake_run(*args, **kwargs):
        seen.update(kwargs)
        return {"frames_total": 0, "frames_with_face": 0, "tracks": {}, "no_face_reasons": {},
                "selected": [], "gating": {"fewer_than_k_survived": False},
                "abstained": False}

    monkeypatch.setattr("forensiface.detect.detector.FaceDetector", lambda: None)
    monkeypatch.setattr("forensiface.select.pipeline.run_selection", fake_run)
    monkeypatch.setattr(sys, "argv", [
        "select_frames.py", "--video", "v.mp4", "--out", "o", "--config", str(config),
        "--weights", "sharpness=0.3,frontalness=0.2", "--max-corruption", "0.25",
        "--min-det-score", "0.6", "--min-track-cosine", "0.4",
    ])
    runpy.run_path(str(PROJECT_ROOT / "scripts" / "select_frames.py"), run_name="__main__")

    assert seen["weights"] == {**DEFAULT_WEIGHTS, "sharpness": 0.3, "frontalness": 0.2}
    assert seen["gates"] == {**DEFAULT_GATES, "min_det_score": 0.6, "min_face_px": 40,
                             "max_corruption": 0.25, "min_track_cosine": 0.4}
    assert seen["config_file"] == str(config)
