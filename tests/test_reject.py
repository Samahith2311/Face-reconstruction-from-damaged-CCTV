import csv

import numpy as np
import pytest
from fakes import fake_embedding

from forensiface.detect.detector import Detection
from forensiface.select.quality import DEFAULT_GATES
from forensiface.select.reject import check_landmarks
from forensiface.select.selector import build_rows, detect_faces, main_track
from forensiface.utils.align import ARCFACE_112

BOX = [0, 0, 112, 112]


def face(x=40, identity=0, size=80, points=None):
    points = ARCFACE_112 * (size / 112) if points is None else points
    return Detection(np.array([x, 40, x + size, 40 + size], float), 0.9, points + [x, 40],
                     fake_embedding(identity))


class Script:
    def __init__(self, script):
        self.script = list(script)

    def detect(self, frame):
        return self.script.pop(0)


def run(script, **gates):
    frames = [np.full((200, 600, 3), 100, np.uint8)] * len(script)
    return detect_faces(frames, Script(script), gates={**DEFAULT_GATES, **gates})


def test_good_landmarks_pass_even_when_the_head_is_tilted():
    angle = np.deg2rad(40)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    tilted = (ARCFACE_112 - 56) * 0.8 @ rotation.T + 56

    assert check_landmarks(BOX, ARCFACE_112, DEFAULT_GATES)[0]
    assert check_landmarks(BOX, tilted, DEFAULT_GATES)[0]


def test_a_nose_above_the_eye_line_is_allowed_up_to_the_threshold():
    points = ARCFACE_112.copy()
    eyes, mouth = points[:2, 1].mean(), points[3:5, 1].mean()
    points[2, 1] = eyes - 0.1 * (mouth - eyes)  # head tilted back
    allow = {**DEFAULT_GATES, "max_nose_above_eyes": 0.15}
    strict = {**DEFAULT_GATES, "max_nose_above_eyes": 0.05}

    assert check_landmarks(BOX, points, allow)[0]
    assert not check_landmarks(BOX, points, strict)[0]
    assert check_landmarks(BOX, points, allow)[2] == pytest.approx(-0.1, abs=0.01)


@pytest.mark.parametrize("points", [
    ARCFACE_112[[0, 1, 3, 2, 4]],  # nose and a mouth corner swapped
    ARCFACE_112 * [1, -1] + [0, 112],  # upside down
    (ARCFACE_112 - 56) * [0.2, 1] + 56,  # eyes far too close for the box
    ARCFACE_112 + [60, 0],  # outside the box
])
def test_implausible_landmarks_fail(points):
    assert not check_landmarks(BOX, points, DEFAULT_GATES)[0]


@pytest.mark.parametrize("bad, reason", [
    (face(points=ARCFACE_112[::-1] * 0.7), "landmarks"),
    (face(size=140), "temporal"),
    (face(identity=7), "identity"),
])
def test_each_check_rejects_and_a_rejected_face_is_never_selected(bad, reason):
    per_frame, faces = run([[face()], [face()], [face()], [bad], [face()]])
    for found in faces:  # judge them as one track whatever the tracker did
        assert found["track_id"] == 0
    rows = build_rows(per_frame, faces, main_track(faces), 8, 1, list(range(5)))

    assert [f["rejected_reason"] for f in faces] == ["", "", "", reason, ""]
    assert rows[3]["decision"] == "rejected_false_face" and rows[3]["reason"] == reason
    assert [r["selected"] for r in rows] == ["yes", "yes", "yes", "no", "yes"]


def test_rejected_faces_do_not_fill_up_a_short_selection():
    per_frame, faces = run([[face()], [face(identity=7)], [face()], [face()]])
    rows = build_rows(per_frame, faces, 0, 8, 1, list(range(4)))

    assert [r["selected"] for r in rows] == ["yes", "no", "yes", "yes"]


def test_a_centre_jump_is_rejected_and_steady_motion_is_not():
    _, steady = run([[face(40 + 20 * i)] for i in range(5)])
    # 55 px is far for a face that was not moving, but still overlaps enough to stay on the track
    _, jumped = run([[face(40)], [face(40)], [face(40)], [face(80)]], max_centre_jump=0.4)

    assert not any(f["rejected_reason"] for f in steady)
    assert [f["rejected_reason"] for f in jumped] == ["", "", "", "temporal"]


def test_identity_threshold_is_configurable():
    _, faces = run([[face()], [face(identity=7)], [face()]], min_track_cosine=0.0)
    cosines = [f["track_cosine"] for f in faces]

    assert cosines[1] < 0.25 < cosines[0]
    assert faces[1]["identity_ok"] == int(cosines[1] >= 0)


def test_the_same_person_is_merged_across_a_long_gap_and_others_are_not():
    gap = [[]] * 30
    per_frame, faces = run([[face()], [face()], *gap, [face(300)], *gap, [face(300, identity=7)]])

    assert [f["iou_track_id"] for f in faces] == [0, 0, 1, 2]
    assert [f["track_id"] for f in faces] == [0, 0, 0, 2]
    rows = build_rows(per_frame, faces, main_track(faces), 8, 1, list(range(len(per_frame))))
    assert sum(r["selected"] == "yes" for r in rows) == 3


def test_two_faces_in_one_frame_are_never_merged():
    _, faces = run([[face(0), face(300)]])

    assert faces[0]["track_id"] != faces[1]["track_id"]


def test_merge_threshold_is_configurable():
    _, faces = run([[face()], *[[]] * 30, [face(300, identity=7)]], merge_cosine=0.0)
    first, second = (f["embedding"] for f in faces)

    merged = faces[0]["track_id"] == faces[1]["track_id"]
    assert merged == bool(first @ second >= 0)


def test_rejection_columns_reach_the_csv(tmp_path):
    from forensiface.select.selector import ROW_FIELDS

    per_frame, faces = run([[face()]])
    rows = build_rows(per_frame, faces, 0, 8, 1, [0])
    path = tmp_path / "rows.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, ROW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    header = path.read_text().splitlines()[0].split(",")
    assert {"landmarks_ok", "temporal_ok", "identity_ok", "rejected_reason"} <= set(header)


def test_a_face_found_in_heavy_noise_is_rejected_and_ordinary_noise_is_not():
    def noisy(sigma):
        values = 128 + np.random.default_rng(0).normal(0, sigma, (200, 600, 3))
        return np.clip(values, 0, 255).astype(np.uint8)

    detector = Script([[face()], [face()], [face()]])
    frames = [noisy(0), noisy(8), noisy(50)]
    _, faces = detect_faces(frames, detector, gates=DEFAULT_GATES)

    assert [f["rejected_reason"] for f in faces] == ["", "", "noise"]
    assert faces[2]["noise_sigma_full"] > DEFAULT_GATES["max_noise_sigma"] > faces[1][
        "noise_sigma_full"]
