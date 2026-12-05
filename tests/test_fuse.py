import csv
import runpy

import cv2
import numpy as np
import pytest
from test_restore import FakeDetector, difference, embedding, sweep_run

import forensiface.fuse.run as pipeline
from forensiface.detect.detector import EVAL_MODEL_PATH, PROJECT_ROOT
from forensiface.fuse.align import pose_gate
from forensiface.fuse.fusion import Frame, fuse, template, validity, weighted_median
from forensiface.restore import Bicubic128
from forensiface.select.reject import unit

SIZE = 512
# offsets in pixels, the first being the anchor
SHIFTS = ((0, 0), (1.4, -0.6), (-2.3, 1.7), (0.5, 2.5), (-1.2, -1.8), (2.6, 0.3), (-0.4, 1.1))


def sharp_image():
    """Coloured detail at a few scales, so optical flow has something to hold on to."""
    rng = np.random.default_rng(0)
    layers = [cv2.resize(rng.uniform(0, 255, (n, n, 3)).astype(np.float32), (SIZE, SIZE),
                         interpolation=cv2.INTER_CUBIC) for n in (16, 48, 128)]
    image = (layers[0] * 0.4 + layers[1] * 0.35 + layers[2] * 0.25)
    return np.clip(40 + 0.8 * image, 20, 235).astype(np.uint8)


def damaged_frames(clean):
    """Sub-pixel shifted copies with noise and random black macroblocks."""
    rng = np.random.default_rng(1)
    frames, blocks = [], []
    for dx, dy in SHIFTS:
        shifted = cv2.warpAffine(clean, np.float32([[1, 0, dx], [0, 1, dy]]), (SIZE, SIZE),
                                 flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        noisy = np.clip(shifted + rng.normal(0, 14, shifted.shape), 1, 255).astype(np.uint8)
        lost = np.zeros((SIZE, SIZE), bool)
        for _ in range(4):
            x, y = (int(v) // 16 * 16 for v in rng.integers(32, SIZE - 96, 2))
            noisy[y : y + 64, x : x + 64] = 0
            lost[y : y + 64, x : x + 64] = True
        frames.append(Frame(noisy, 1.0, 0.9))
        blocks.append(lost)
    return frames, blocks


@pytest.fixture(scope="module")
def synthetic():
    clean = sharp_image()
    frames, blocks = damaged_frames(clean)
    return clean, frames, blocks, fuse(frames)


@pytest.mark.parametrize("kind", ["median", "mean"])
def test_fusion_beats_every_single_frame_on_a_known_image(synthetic, kind):
    clean, frames, _, result = synthetic
    single = [cv2.PSNR(clean, f.crop) for f in frames]

    assert cv2.PSNR(clean, getattr(result, kind)) > max(single) + 3


def test_masks_exclude_the_lost_blocks_and_the_maps_say_so(synthetic):
    _, frames, blocks, result = synthetic

    for frame, lost in zip(frames, blocks):
        assert validity(frame.crop)[lost].mean() < 0.05
        assert validity(frame.crop)[~lost].mean() > 0.95
    assert result.used == list(range(len(frames)))
    assert result.support.max() == len(frames)
    assert result.support[blocks[0]].mean() < result.support[~blocks[0]].mean() - 0.5
    assert result.std.shape == (SIZE, SIZE) and np.all(result.std[result.support < 2] == 0)


def test_where_no_frame_is_usable_the_anchor_pixel_is_kept():
    anchor = sharp_image()
    anchor[100:164, 96:160] = 0

    result = fuse([Frame(anchor, 1.0, 0.9)])

    np.testing.assert_array_equal(result.median, anchor)
    np.testing.assert_array_equal(result.mean, anchor)
    assert result.support[130, 128] == 0 and result.support[300, 300] == 1


def test_weighted_median_follows_the_weight():
    values = np.stack([np.full((2, 2, 3), v, np.uint8) for v in (10, 50, 90)])

    even = weighted_median(values, np.ones((3, 2, 2)))
    heavy = weighted_median(values, np.stack([np.full((2, 2), w) for w in (1.0, 1.0, 5.0)]))
    ignored = weighted_median(values, np.stack([np.full((2, 2), w) for w in (1.0, 0.0, 0.0)]))

    assert (even == 50).all() and (heavy == 90).all() and (ignored == 10).all()


def test_pose_gate_keeps_only_frames_like_the_anchor():
    assert pose_gate([0.8, 0.9, 0.5, 0.6, 0.55], max_gap=0.25) == [0, 1, 3, 4]
    frames = [Frame(sharp_image(), 1.0, value) for value in (0.9, 0.2, 0.8)]
    assert fuse(frames).used == [0, 2]
    assert fuse(frames, max_frontalness_gap=1.0).used == [0, 1, 2]


def test_template_fusion_is_closer_to_the_identity_than_any_noisy_embedding():
    rng = np.random.default_rng(2)
    truth = unit(rng.normal(size=512))
    noisy = [unit(truth + 0.08 * rng.normal(size=512)) for _ in range(8)]
    wrong = unit(rng.normal(size=512))

    fused = template(noisy, [1.0] * 8)

    assert fused @ truth > max(v @ truth for v in noisy)
    assert np.linalg.norm(fused) == pytest.approx(1)
    assert template([noisy[0], wrong], [20.0, 1.0]) @ truth > template(
        [noisy[0], wrong], [1.0, 20.0]) @ truth


def fake_judges():
    return FakeDetector(), embedding, difference, embedding


def fusion_run(tmp_path):
    damaged = sweep_run(tmp_path / "run", indices=(3, 9, 15))
    header = "index,track_id,x1,y1,x2,y2,gate,weighted_sum,score,frontalness,embed_norm,sharpness"
    rows = [header]
    for index, score in ((3, 0.4), (9, 0.9), (15, 0.6)):
        rows.append(f"{index},0,120,120,480,480,1,{score},{score},0.9,0.5,0.2")
    (tmp_path / "run" / "faces.csv").write_text("\n".join(rows))
    factories = {"bicubic_128": Bicubic128, pipeline.CF_FUSED: Bicubic128}
    return damaged, factories


def test_fuse_only_ever_receives_damaged_crops(tmp_path, monkeypatch):
    damaged, factories = fusion_run(tmp_path)
    seen = []
    real = pipeline.fuse

    def recording(frames):
        seen.extend(f.crop.copy() for f in frames)
        return real(frames)

    monkeypatch.setattr(pipeline, "fuse", recording)
    pipeline.run_fusion(tmp_path / "run", tmp_path / "out", factories, fake_judges, "synthetic",
                        ks=(1, 2, 4))

    assert seen
    for image in seen:  # clean frames are bright and 600 wide, damaged crops dim noise
        assert any(np.array_equal(image, crop) for crop in damaged.values())


def test_a_fusion_run_ranks_frames_and_writes_every_output(tmp_path):
    _, factories = fusion_run(tmp_path)
    out = tmp_path / "out"

    summary = pipeline.run_fusion(tmp_path / "run", out, factories, fake_judges, "synthetic",
                                  ks=(1, 2, 4))

    assert summary["ranked_source_frames"] == [10, 16, 4]  # by score, best first
    assert summary["frames_used"] == {1: 1, 2: 2, 4: 3}
    rows = list(csv.DictReader((out / "metrics.csv").open()))
    keys = {(r["method"], r["k"]) for r in rows}
    assert {("damaged_input", "0"), ("bicubic_128", "0"), ("fused_only", "4"),
            ("fused_mean", "2"), ("fused_bicubic", "4"), (pipeline.CF_FUSED, "4"),
            ("template", "4"), ("anchor_only", "1")} <= keys
    template_row = next(r for r in rows if r["method"] == "template" and r["k"] == "4")
    assert template_row["psnr"] == "nan" and template_row["identity_glintr100"] != "nan"
    assert template_row["identity2_w600k"] != "nan"
    for name in ("comparison_grid.png", "fused/fused_only_k04.png", "maps/support_count_k04.png",
                 "maps/fusion_std_k04.npy", "summary.json", "custody_log.jsonl"):
        assert (out / name).is_file()


W600K = PROJECT_ROOT / "models" / "buffalo_l" / "w600k_r50.onnx"


@pytest.mark.skipif(not (W600K.is_file() and EVAL_MODEL_PATH.is_file()),
                    reason="needs the recognition models")
def test_template_embeddings_from_ffhq_points_match_the_detectors():
    from skimage import data

    from forensiface.detect.detector import EvalEmbedder, FaceDetector
    from forensiface.utils.align import FFHQ_512, align_face

    photo = data.astronaut()[:, :, ::-1].copy()
    detector = FaceDetector()
    found = detector.detect(photo)[0]
    crop = align_face(photo, found.landmarks, 512)

    from_crop = EvalEmbedder(W600K)(crop, FFHQ_512)

    assert unit(from_crop) @ unit(found.embedding) > 0.9


SUMMARY = runpy.run_path(str(PROJECT_ROOT / "scripts" / "summarize_step4.py"))


def fake_step4_runs(fused_by_k, baseline=0.5, lpips_fused=0.4):
    runs = []
    for clip, preset in SUMMARY["CELLS"]:
        rows = {}
        for method in SUMMARY["SINGLES"]:
            rows[method, 0] = {"identity_glintr100": str(baseline), "identity_w600k": "0.5",
                               "lpips": "0.3"}
        for k, value in zip((1, 2, 4, 8, 16), fused_by_k):
            rows["fused_only", k] = {"identity_glintr100": str(value), "identity_w600k": "0.6",
                                     "lpips": str(lpips_fused)}
        runs.append({"clip": clip, "preset": preset, "seed": 42, "reference": True, "rows": rows})
    return runs


def verdict(runs, criterion):
    return next(r["verdict"] for r in SUMMARY["hypotheses"](runs)
                if (r["criterion"], r["cell"]) == (criterion, "ALL"))


def test_preregistered_rules():
    good = fake_step4_runs((0.55, 0.6, 0.65, 0.7, 0.75))
    flat = fake_step4_runs((0.55, 0.6, 0.6, 0.7, 0.75))  # one step does not rise
    low = fake_step4_runs((0.1, 0.2, 0.3, 0.4, 0.45), lpips_fused=0.2)

    assert (verdict(good, "H1"), verdict(good, "H2"), verdict(good, "H3")) == (
        "PASS", "PASS", "PASS")
    assert verdict(flat, "H2") == "FAIL"
    assert (verdict(low, "H1"), verdict(low, "H3")) == ("FAIL", "FAIL")
    good[2]["rows"]["fused_only", 16]["identity_glintr100"] = "0.4"  # one cell is enough to fail
    assert verdict(good, "H1") == "FAIL"


def test_no_face_counts_as_zero_in_the_rules():
    runs = fake_step4_runs((0.55, 0.6, 0.65, 0.7, 0.75))
    runs[0]["rows"]["fused_only", 16]["identity_glintr100"] = "nan"

    assert SUMMARY["differences"](runs[:1]) == [pytest.approx(-0.5)]
    assert verdict(runs, "H1") == "FAIL"
    assert len(SUMMARY["worse_than_single"](runs)) == 1
