import runpy

import cv2

from forensiface.detect.detector import PROJECT_ROOT

SCRIPT = runpy.run_path(str(PROJECT_ROOT / "scripts" / "make_sample_clip.py"))
COMMITTED = PROJECT_ROOT / "data" / "sample" / "sample_no_face.mp4"


def test_script_writes_a_small_readable_clip(tmp_path):
    out = tmp_path / "s.mp4"
    size, digest = SCRIPT["make_sample"](out, seed=1, frames=12)
    assert out.is_file() and size == out.stat().st_size < SCRIPT["MAX_BYTES"] and len(digest) == 64
    capture = cv2.VideoCapture(str(out))
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 12
    ok, frame = capture.read()
    capture.release()
    assert ok and frame.shape == (360, 640, 3)


def test_committed_sample_is_under_5_mb_and_plays():
    assert COMMITTED.is_file() and COMMITTED.stat().st_size < 5 * 2**20
    capture = cv2.VideoCapture(str(COMMITTED))
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 180 and capture.get(cv2.CAP_PROP_FPS) == 15
    capture.release()
