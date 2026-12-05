import csv
import json
import math
import runpy
import sys

import cv2
import numpy as np
import pytest
from skimage import data

from forensiface.detect.detector import PROJECT_ROOT, Detection
from forensiface.restore import Bicubic128, check_crop
from forensiface.restore.baselines import INPUT_METHOD, compare, run_baselines, summarise
from forensiface.restore.official import missing
from forensiface.utils.align import ARCFACE_112
from forensiface.utils.io import save_png

PHOTO = cv2.resize(data.astronaut()[60:220, 150:310, ::-1], (512, 512),
                   interpolation=cv2.INTER_CUBIC)


def embedding(frame, landmarks):
    return np.array([frame[..., 0].mean(), frame[..., 1].mean(), frame[..., 2].mean(), 50.0])


class FakeDetector:
    """A face in every image that is not black."""

    def detect(self, frame):
        if frame.mean() < 1:
            return []
        height, width = frame.shape[:2]
        box = np.array([width * 0.2, height * 0.2, width * 0.8, height * 0.8])
        return [Detection(box, 0.9, ARCFACE_112 * (width * 0.6 / 112) + box[:2],
                          embedding(frame, None))]


def difference(a, b):
    return np.abs(a.astype(float) - b).mean() / 255


def judges():
    return FakeDetector(), embedding, difference


class Recorder:
    """A fake restorer that keeps what it was given."""

    name = "recorder"

    def __init__(self, seen):
        self.seen = seen

    def restore(self, image):
        self.seen.append(image.copy())
        return 255 - image


def sweep_run(folder, indices=(3, 9)):
    """A minimal run folder: damaged crops are dim noise, clean frames are bright and distinct."""
    (folder / "crops").mkdir(parents=True)
    (folder / "selected_frames").mkdir()
    damaged = {}
    for index in indices:
        damaged[index] = np.random.default_rng(index).integers(
            0, 60, (512, 512, 3)).astype(np.uint8)
        clean = np.full((600, 600, 3), (150 + index, 180, 210), np.uint8)
        save_png(folder / "crops" / f"frame_{index:06d}_512.png", damaged[index])
        save_png(folder / "selected_frames" / f"{index:06d}_clean.png", clean)
    (folder / "selection.json").write_text(json.dumps({
        "abstained": False, "main_track": 0, "damage": {"preset": "severe", "seed": 42},
        "selected": [{"index": i, "source_index": i + 1} for i in indices]}))
    rows = ["index,track_id,x1,y1,x2,y2", *(f"{i},0,120,120,480,480" for i in indices)]
    (folder / "faces.csv").write_text("\n".join(rows))
    return damaged


def test_restorers_only_ever_receive_the_damaged_crops(tmp_path):
    damaged = sweep_run(tmp_path / "run")
    seen = []

    run_baselines(tmp_path / "run", tmp_path / "out", {"recorder": lambda: Recorder(seen)},
                  judges, "synthetic")

    assert len(seen) == 3  # one warm-up, two frames
    for image in seen:  # exactly a damaged crop: clean frames are bright, these are dim noise
        assert any(np.array_equal(image, crop) for crop in damaged.values())


def test_a_run_writes_every_output_and_one_row_per_frame_and_method(tmp_path):
    sweep_run(tmp_path / "run")
    out = tmp_path / "out"

    summary = run_baselines(tmp_path / "run", out, {"bicubic_128": Bicubic128}, judges, "clip1")

    rows = list(csv.DictReader((out / "metrics.csv").open()))
    assert [(r["method"], r["index"]) for r in rows] == [
        (INPUT_METHOD, "3"), (INPUT_METHOD, "9"), ("bicubic_128", "3"), ("bicubic_128", "9")]
    assert len(list((out / "restored" / "bicubic_128").glob("frame_*.png"))) == 2
    assert (out / "comparison_grid.png").is_file()
    assert summary["methods"]["bicubic_128"]["frames"] == 2
    assert summary["methods"]["bicubic_128"]["seconds_per_image"] >= 0
    log = (out / "custody_log.jsonl").read_text()
    assert "metrics.csv" in log and "_clean.png" in log
    with pytest.raises(FileExistsError):
        run_baselines(tmp_path / "run", out, {"bicubic_128": Bicubic128}, judges, "clip1")


def test_an_abstained_run_has_nothing_to_restore(tmp_path):
    sweep_run(tmp_path / "run")
    selection = json.loads((tmp_path / "run" / "selection.json").read_text())
    (tmp_path / "run" / "selection.json").write_text(
        json.dumps({**selection, "abstained": True}))

    with pytest.raises(ValueError, match="abstained"):
        run_baselines(tmp_path / "run", tmp_path / "out", {}, judges, "clip1")


def test_metrics_on_synthetic_images():
    blurred = cv2.GaussianBlur(PHOTO, (0, 0), 6)

    same = compare(PHOTO, PHOTO, FakeDetector(), embedding, difference)
    worse = compare(blurred, PHOTO, FakeDetector(), embedding, difference)

    assert same["ssim"] == pytest.approx(1) and same["lpips"] == 0
    assert same["identity_glintr100"] == pytest.approx(1)
    assert worse["psnr"] < same["psnr"] and worse["ssim"] < 0.99 and worse["lpips"] > 0
    assert worse["sharpness"] < worse["reference_sharpness"]


def test_no_face_and_no_reference_are_nan_rows_not_dropped_ones():
    black = np.zeros_like(PHOTO)
    no_face = compare(black, PHOTO, FakeDetector(), embedding, difference)
    no_reference = compare(PHOTO, None, FakeDetector(), embedding, difference)

    assert no_face["face_found"] == 0 and math.isnan(no_face["identity_glintr100"])
    assert not math.isnan(no_face["psnr"])
    assert no_reference["reference_found"] == 0 and math.isnan(no_reference["psnr"])
    summary = summarise([{"method": "m", **no_face}, {"method": "m", **no_reference}])["m"]
    assert (summary["frames"], summary["no_face_failures"], summary["no_reference"]) == (2, 1, 1)
    assert summary["identity_glintr100"] is None and summary["psnr_n"] == 1


def test_bicubic_keeps_the_shape_loses_detail_and_checks_its_input():
    noise = np.random.default_rng(0).integers(0, 256, (512, 512, 3)).astype(np.uint8)

    check_crop(Bicubic128().restore(PHOTO))
    assert Bicubic128().restore(noise).std() < noise.std() / 2
    with pytest.raises(ValueError):
        Bicubic128().restore(PHOTO[:256])


@pytest.mark.skipif(bool(missing()), reason="needs scripts/download_models.py")
@pytest.mark.parametrize("which", ["gfpgan", "codeformer"])
def test_official_models_load_run_and_repeat_exactly(which):
    from forensiface.restore.official import GFPGAN, CodeFormer

    restorer = GFPGAN() if which == "gfpgan" else CodeFormer(0.5)
    damaged = cv2.resize(cv2.resize(PHOTO, (128, 128), interpolation=cv2.INTER_AREA), (512, 512))

    first, second = restorer.restore(damaged), restorer.restore(damaged)

    check_crop(first)
    np.testing.assert_array_equal(first, second)
    # trained weights sharpen and stay close to the input; random weights would do neither
    assert cv2.PSNR(first, PHOTO) > 18
    assert cv2.Laplacian(first, cv2.CV_64F).var() > cv2.Laplacian(damaged, cv2.CV_64F).var()


def test_summary_pairs_identity_with_the_input_on_the_same_frames_only():
    script = runpy.run_path(str(PROJECT_ROOT / "scripts" / "summarize_baselines.py"))
    rows = [{"method": m, "index": i, "identity_glintr100": v} for m, i, v in (
        (INPUT_METHOD, "1", "0.5"), (INPUT_METHOD, "2", "nan"),
        ("x", "1", "0.2"), ("x", "2", "0.9"))]

    assert script["paired_change"](rows, "x") == (pytest.approx(-0.3), 1)


def test_summary_merges_runs_into_a_table_and_a_chart(tmp_path, monkeypatch):
    sweep_run(tmp_path / "run")
    run_baselines(tmp_path / "run", tmp_path / "out", {"bicubic_128": Bicubic128}, judges, "clip1")
    script = str(PROJECT_ROOT / "scripts" / "summarize_baselines.py")
    monkeypatch.setattr(sys, "argv", [
        "summarize_baselines.py", "--runs", str(tmp_path / "out"), "--out", str(tmp_path / "sum")])
    runpy.run_path(script, run_name="__main__")

    rows = list(csv.DictReader((tmp_path / "sum" / "baselines_summary.csv").open()))
    assert [r["method"] for r in rows] == [INPUT_METHOD, "bicubic_128"]
    assert float(rows[1]["clip1/severe/psnr"]) > 0
    assert (tmp_path / "sum" / "baselines_summary.png").is_file()
