import csv
import json

import cv2
import numpy as np
import pytest
from fakes import fake_embedding

from forensiface.damage.simulator import CCTVDamageSimulator, damage_video
from forensiface.detect.detector import EVAL_MODEL_PATH, PROJECT_ROOT, Detection
from forensiface.select.pipeline import run_selection
from forensiface.select.reject import unit
from forensiface.select.selector import build_rows, detect_faces, main_track, pick_best
from forensiface.utils.align import ARCFACE_112
from forensiface.utils.custody import sha256_file
from forensiface.utils.io import write_synthetic_video


def face(x=40, score=0.9, identity=0):
    return Detection(np.array([x, 40, x + 80, 120.0]), score, ARCFACE_112 * 0.7 + [x, 40],
                     fake_embedding(identity))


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


def test_confident_evidence_beats_a_longer_weak_track():
    weak = [{"track_id": 0, "score": 0.9, "det_score": 0.52}] * 10
    strong = [{"track_id": 1, "score": 0.5, "det_score": 0.8}] * 2

    assert main_track(weak + strong) == 1
    assert main_track(weak + strong, "longest") == 0
    assert main_track(weak + strong, "quality") == 0
    assert main_track(weak, "evidence") == 0  # nothing confident: still a defined answer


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
    assert evaluation["recall_all_clean_faces"] == 1 and evaluation["mean_iou"] == 1
    assert evaluation["recall_selected_identity_track"] == 1
    assert evaluation["precision_selected"] == 1 and evaluation["precision_all_detections"] == 1
    assert evaluation["rejected_false_faces"] == 0
    assert -1 <= evaluation["spearman_score_vs_psnr"] <= 1
    assert evaluation["mean_identity_similarity"] == pytest.approx(1)  # the fake never changes
    assert evaluation["spearman_score_vs_identity_similarity"] is None or abs(
        evaluation["spearman_score_vs_identity_similarity"]) <= 1
    assert 0 < evaluation["mean_ssim"] < 1
    table = list(csv.DictReader((out / "metric_ablation.csv").open(encoding="utf-8")))
    assert {(r["metric"], r["target"]) for r in table} >= {
        ("combined_score", "identity_similarity"), ("sharpness_raw", "ssim"),
        ("embed_norm", "psnr")}
    assert all(r["preset"] == "medium" and r["correlation_n"] for r in table)
    assert len(list(csv.DictReader((out / "matched_faces.csv").open()))) == (
        evaluation["correlation_n"])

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
    assert result["verdict"] == "insufficient evidence: no reliable face"
    assert result["eval"]["recall_all_clean_faces"] is None
    assert (out / "frame_scores.csv").is_file()
    assert (out / "contact_sheet.png").is_file()
    assert not list((out / "crops").iterdir())


@pytest.mark.parametrize("confident, abstains", [(2, True), (3, False)])
def test_abstains_without_enough_reliable_frames(damaged_run, tmp_path, confident, abstains):
    script = [[face()]] * confident + [[face(score=0.52)]] * 100  # weak ones do not count
    out = tmp_path / "out"
    result = run_selection(damaged_run / "damaged.mp4", out, FakeDetector(script),
                           clean_dir=damaged_run / "clean")

    rows = list(csv.DictReader((out / "frame_scores.csv").open(encoding="utf-8")))
    saved = json.loads((out / "selection.json").read_text(encoding="utf-8"))
    assert saved["abstained"] is abstains and result["eval"]["abstained"] == int(abstains)
    assert saved["reliable_frames"] == confident
    assert bool(saved["selected"]) is not abstains
    assert bool(list((out / "crops").iterdir())) is not abstains
    assert any(r["decision"] == "insufficient_evidence" for r in rows) is abstains
    assert (out / "contact_sheet.png").is_file()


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


def test_embeddings_travel_with_each_face():
    _, faces = detect_faces([image()], FakeDetector([[face(identity=3)]]))

    np.testing.assert_array_equal(faces[0]["embedding"], fake_embedding(3))


@pytest.mark.skipif(not (PROJECT_ROOT / "models" / "buffalo_l" / "w600k_r50.onnx").is_file(),
                    reason="needs the buffalo_l model")
def test_real_detector_embeds_every_detection():
    from skimage import data

    from forensiface.detect.detector import FaceDetector

    found = FaceDetector().detect(data.astronaut()[:, :, ::-1].copy())

    assert found
    assert all(f.embedding.shape == (512,) and np.linalg.norm(f.embedding) > 1 for f in found)


def test_spearman_leaves_out_missing_values_and_says_when_undefined():
    from forensiface.select.pipeline import spearman

    assert spearman([1, 2, 3, 4], [10, None, 30, 40]) == (pytest.approx(1), 3)
    assert spearman([1, 2], [1, 2]) == (None, 2)
    assert spearman([1, 1, 1], [1, 2, 3]) == (None, 3)


def test_gates_remove_the_right_frames():
    tiny = Detection(np.array([40, 40, 60, 60.0]), 0.9, ARCFACE_112 * 0.18 + [40, 40])
    blocked = image()
    blocked[40:90, 40:120] = 0
    frames = [image(), image(), image(), blocked, image()]
    detector = FakeDetector([[face()], [face(score=0.3)], [tiny], [face()], [face()]])
    # one track per frame would hide the tiny face, so every row is judged on the same track
    per_frame, faces = detect_faces(frames, detector)
    for found in faces:
        found["track_id"] = 0
    rows = build_rows(per_frame, faces, 0, 2, 1, [0, 1, 2, 3, 4])

    assert [r["det_gate"] for r in rows] == [1, 0, 1, 1, 1]
    assert [r["size_gate"] for r in rows] == [1, 1, 0, 1, 1]
    assert [r["corruption_gate"] for r in rows] == [1, 1, 1, 0, 1]
    assert [r["decision"] for r in rows] == [
        "selected", "gated_out", "gated_out", "gated_out", "selected",
    ]
    assert all(r["weighted_sum"] > 0 for r in rows)


def test_gated_frames_fill_in_only_when_fewer_than_k_survive():
    candidates = [(0, 0.8), (5, 0.0), (10, 0.0)]
    gated = {5: 0.4, 10: 0.7}  # position: weighted sum, used to rank gated frames

    assert pick_best(candidates, 1, 3, gated) == {0: "selected", 5: "gated_out", 10: "gated_out"}
    assert pick_best(candidates, 2, 3, gated) == {
        0: "selected", 10: "selected_despite_gate", 5: "ranked_below_top_k",
    }
    # two survive and k is 2: no gated fill, even though min_gap leaves only one pick
    assert pick_best([(0, 0.8), (1, 0.7), (9, 0.0)], 2, 3, {9: 0.9})[9] == "gated_out"


def test_selection_json_records_gating_and_settings(damaged_run, tmp_path):
    out = tmp_path / "out"
    # every face is gated, so abstention must be off to see the filler picks
    gates = {"min_det_score": 0.95, "min_face_px": 24, "max_corruption": 0.4,
             "min_reliable_frames": 0}
    config_file = tmp_path / "gates.yaml"
    config_file.write_text("min_det_score: 0.95\n", encoding="utf-8")
    result = run_selection(damaged_run / "damaged.mp4", out, FakeDetector(), k=3,
                           gates=gates, config_file=config_file)

    saved = json.loads((out / "selection.json").read_text(encoding="utf-8"))
    assert saved["config"]["gates"] == {**gates, "corruption_gate_start": 0.05}
    assert saved["config"]["config_file"] == str(config_file)
    assert saved["gating"]["survivors"] == 0
    assert saved["gating"]["fewer_than_k_survived"] is True
    assert saved["gating"]["gated_frames_selected"] == [s["source_index"] for s in saved["selected"]]
    assert len(result["selected"]) == 3 and all(s["gated"] for s in result["selected"])
    header = (out / "frame_scores.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    assert {"weighted_sum", "corruption_gate", "det_gate", "size_gate", "gate", "score"} <= set(header)
    log = [json.loads(line) for line in (out / "custody_log.jsonl").read_text().splitlines()]
    assert str(config_file.resolve()) in [entry["path"] for entry in log]

def test_the_second_model_is_reported_beside_the_first_and_never_changes_selection(
        damaged_run, tmp_path):
    def brightness_embedder(frame, landmarks):  # differs between the damaged and the clean frame
        return np.array([frame.mean(), frame.std(), 100.0])

    brightness_embedder.path = None
    plain = run_selection(damaged_run / "damaged.mp4", tmp_path / "a", FakeDetector(),
                          clean_dir=damaged_run / "clean")
    judged = run_selection(damaged_run / "damaged.mp4", tmp_path / "b", FakeDetector(),
                           clean_dir=damaged_run / "clean", eval_embedder=brightness_embedder)

    assert judged["selected"] == plain["selected"]
    assert plain["eval"]["mean_identity_similarity_glintr100"] is None
    assert 0 < judged["eval"]["mean_identity_similarity_glintr100"] < 1
    assert judged["eval"]["mean_identity_similarity"] == pytest.approx(1)
    table = list(csv.DictReader((tmp_path / "b" / "metric_ablation.csv").open()))
    assert table[0]["target"] == "identity_similarity_glintr100" and table[0]["spearman"] != ""


@pytest.mark.skipif(not EVAL_MODEL_PATH.is_file(), reason="needs glintr100 (fetch_eval_model.py)")
def test_glintr100_recognises_the_same_face_and_is_not_the_selectors_model():
    from skimage import data

    from forensiface.detect.detector import EvalEmbedder, FaceDetector

    image_bgr = data.astronaut()[:, :, ::-1].copy()
    found = FaceDetector().detect(image_bgr)[0]
    embedder = EvalEmbedder()
    sharp = embedder(image_bgr, found.landmarks)
    softened = embedder(cv2.GaussianBlur(image_bgr, (0, 0), 1), found.landmarks)

    assert sharp.shape == (512,)
    assert unit(sharp) @ unit(softened) > 0.6
    assert abs(unit(sharp) @ unit(found.embedding)) < 0.5  # a different embedding space
