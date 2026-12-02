import csv
import json

import numpy as np
import pytest

from forensiface.damage.simulator import CCTVDamageSimulator, damage_video
from forensiface.detect.detector import PROJECT_ROOT, Detection
from forensiface.select.pipeline import run_selection
from forensiface.select.selector import build_rows, detect_faces, main_track, pick_best
from forensiface.utils.align import ARCFACE_112
from forensiface.utils.custody import sha256_file
from forensiface.utils.io import write_synthetic_video


def face(x=40, score=0.9):
    return Detection(np.array([x, 40, x + 80, 120.0]), score, ARCFACE_112 * 0.7 + [x, 40])


class FakeDetector:
    """Returns the scripted result for each call: a list of faces, or an exception to raise."""

    def __init__(self, script=None):
        self.script = list(script or [])

    def detect(self, frame):
        result = self.script.pop(0) if self.script else [face()]
        if isinstance(result, Exception):
            raise result
        return result

    def info(self):
        return {"name": "fake", "provider": "none"}


def image(value=100):
    return np.full((160, 240, 3), value, np.uint8)


def test_diversity_rule():
    scores = [(0, 0.5), (1, 0.9), (2, 0.8), (3, 0.7), (4, 0.6), (10, 0.1)]
    decisions = pick_best(scores, k=3, min_gap=3)

    assert sorted(p for p, d in decisions.items() if d == "selected") == [1, 4, 10]
    assert decisions[2] == "too_close_to_selected_source_frame_1"
    assert decisions[0] == "too_close_to_selected_source_frame_1"


def test_k_larger_than_available_and_top_k_cut():
    assert list(pick_best([(0, 0.2), (9, 0.1)], 8, 3).values()) == ["selected", "selected"]
    assert pick_best([(0, 0.2), (9, 0.1)], 1, 3)[9] == "ranked_below_top_k"
    assert pick_best([], 8, 3) == {}
    with pytest.raises(ValueError):
        pick_best([], 0, 3)


def test_no_face_frames_are_recorded_with_reasons():
    frames = [image(), image(0), image(), image()]
    detector = FakeDetector([[face()], [], RuntimeError("boom")])  # black frame is not passed on
    per_frame, faces = detect_faces(frames, detector)
    rows = build_rows(per_frame, faces, main_track(faces), 8, 1,
                      source_indices=[0, 1, 3, 4], dropped=[2])

    assert [r["source_index"] for r in rows] == [0, 1, 2, 3, 4]
    assert [r["reason"] for r in rows] == [
        "", "black_frame", "frame_dropped", "no_detection",
        "detector_failed: RuntimeError: boom",
    ]
    assert [r["has_face"] for r in rows] == ["yes", "no", "no", "no", "no"]
    assert [r["selected"] for r in rows] == ["yes", "no", "no", "no", "no"]


def test_main_track_longest_or_best_quality():
    faces = [{"track_id": 0, "score": 0.1}] * 3 + [{"track_id": 1, "score": 0.9}] * 2
    assert main_track(faces, "longest") == 0
    assert main_track(faces, "quality") == 1
    assert main_track([], "longest") is None
    with pytest.raises(ValueError):
        main_track(faces, "biggest")


def test_other_faces_are_marked_not_main_track():
    per_frame, faces = detect_faces(
        [image(), image()], FakeDetector([[face(0), face(150)], [face(150)]])
    )
    rows = build_rows(per_frame, faces, 0, 8, 1, [0, 1])

    assert rows[0]["track_id"] == 0 and rows[0]["selected"] == "yes"
    assert rows[1]["decision"] == "not_main_track" and rows[1]["has_face"] == "yes"


@pytest.fixture
def damaged_run(tmp_path):
    clip = tmp_path / "clip.mp4"
    write_synthetic_video(clip, n_frames=40, size=(240, 160))
    return damage_video(clip, tmp_path / "damaged", CCTVDamageSimulator.from_preset("medium", 1),
                        "medium")


def test_run_writes_every_output_with_custody_and_eval(damaged_run, tmp_path):
    out = tmp_path / "out"
    result = run_selection(damaged_run / "damaged.mp4", out, FakeDetector(), k=4,
                           clean_dir=damaged_run / "clean")

    meta = json.loads((damaged_run / "metadata.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader((out / "frame_scores.csv").open(encoding="utf-8")))
    assert len(rows) == 40
    assert [int(r["source_index"]) for r in rows if r["reason"] == "frame_dropped"] == (
        meta["dropped_frames"])
    picked = [s["source_index"] for s in result["selected"]]
    assert len(picked) == 4
    assert min(np.diff(sorted(picked))) >= 3
    assert len(list((out / "crops").glob("*_112.png"))) == 4
    assert len(list((out / "crops").glob("*_512.png"))) == 4
    assert (out / "contact_sheet.png").is_file()

    log = [json.loads(line) for line in (out / "custody_log.jsonl").read_text().splitlines()]
    logged = {entry["path"]: entry["sha256"] for entry in log}
    for path in out.rglob("*"):
        if path.is_file() and path.name != "custody_log.jsonl":
            assert logged[str(path.resolve())] == sha256_file(path)
    assert logged[str((damaged_run / "damaged.mp4").resolve())] == meta["output_sha256"]

    evaluation = json.loads((out / "eval.json").read_text(encoding="utf-8"))
    assert evaluation["detection_recall"] == 1 and evaluation["mean_iou"] == 1
    assert -1 <= evaluation["spearman_score_vs_psnr"] <= 1

    with pytest.raises(FileExistsError):
        run_selection(damaged_run / "damaged.mp4", out, FakeDetector())


def test_tampered_video_is_rejected(damaged_run, tmp_path):
    with open(damaged_run / "damaged.mp4", "ab") as handle:
        handle.write(b"x")
    with pytest.raises(ValueError, match="SHA-256"):
        run_selection(damaged_run / "damaged.mp4", tmp_path / "out", FakeDetector())


def test_no_face_anywhere_still_writes_a_record(damaged_run, tmp_path):
    out = tmp_path / "out"
    result = run_selection(damaged_run / "damaged.mp4", out, FakeDetector([[]] * 100),
                           clean_dir=damaged_run / "clean")

    assert result["main_track"] is None and result["selected"] == []
    assert result["eval"]["detection_recall"] is None
    assert (out / "frame_scores.csv").is_file()
    assert not (out / "contact_sheet.png").exists()


REAL_VIDEO = PROJECT_ROOT / "data" / "raw" / "me_walk.mp4"
REAL_MODEL = PROJECT_ROOT / "models" / "buffalo_l" / "det_10g.onnx"


@pytest.mark.skipif(not (REAL_VIDEO.is_file() and REAL_MODEL.is_file()),
                    reason="needs data/raw/me_walk.mp4 and the buffalo_l model")
def test_real_detector_end_to_end(tmp_path):
    from forensiface.detect.detector import FaceDetector

    result = run_selection(REAL_VIDEO, tmp_path / "out", FaceDetector())

    assert result["frames_with_face"] > 0
    assert result["selected"]
    assert (tmp_path / "out" / "contact_sheet.png").is_file()
