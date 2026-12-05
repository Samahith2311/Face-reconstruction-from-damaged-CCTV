import csv
import runpy

import cv2
import numpy as np
from test_fuse import SHIFTS, SIZE, fake_judges, fusion_run, sharp_image
from test_restore import embedding

from forensiface.detect.detector import PROJECT_ROOT
from forensiface.fuse.fusion import Frame
from forensiface.fuse.run_v1 import run_fusion_v1
from forensiface.fuse.v1 import finalize, fuse_v1, identity_weights, inside_mask
from forensiface.restore import Bicubic128
from forensiface.select.reject import unit

BRIGHTNESS = ((1, 0), (1.15, 8), (0.85, -6), (1, 25), (1, -25), (1.1, -10), (0.9, 12))
PLAIN = ((1, 0),) * len(SHIFTS)
SAME = [np.ones(8)] * len(SHIFTS)


def shifted_copies(clean, brightness=PLAIN):
    """Shifted, noisy copies, each with its own gain and offset."""
    rng = np.random.default_rng(3)
    frames = []
    for (dx, dy), (gain, offset) in zip(SHIFTS, brightness):
        image = cv2.warpAffine(clean, np.float32([[1, 0, dx], [0, 1, dy]]), (SIZE, SIZE),
                               flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        noisy = image.astype(float) * gain + offset + rng.normal(0, 12, image.shape)
        frames.append(Frame(np.clip(noisy, 1, 255).astype(np.uint8), 1.0, 0.9))
    return frames


def test_brightness_shifted_copies_fuse_better_than_any_frame_without_patchwork():
    clean = sharp_image()
    frames = shifted_copies(clean, BRIGHTNESS)

    result = fuse_v1(frames, SAME)

    fused = cv2.PSNR(clean, result.image)
    assert fused > max(cv2.PSNR(clean, f.crop) for f in frames) + 3
    # patchwork would show as local brightness steps: the smoothed error must stay flat
    error = cv2.GaussianBlur(result.image.astype(np.float32) - clean, (0, 0), 8)[32:-32, 32:-32]
    assert error.std() < 3 and np.abs(error).max() < 12
    assert result.gain_change > 0.05


def test_matching_removes_a_brightness_bias_towards_the_anchor():
    clean = sharp_image()
    frames = shifted_copies(clean, ((1, 0),) + ((1, 18),) * (len(SHIFTS) - 1))

    matched, unmatched = (fuse_v1(frames, SAME, photo=p).image for p in (True, False))

    assert cv2.PSNR(clean, matched) > cv2.PSNR(clean, unmatched) + 3


def test_nothing_is_filled_outside_the_anchor_frame():
    frames = shifted_copies(sharp_image())
    frames[0].crop[:, :80] = 0  # the anchor's source frame ends here
    frames[0].crop[200:264, 200:264] = 0  # a lost block inside it

    result = fuse_v1(frames, SAME)

    assert not inside_mask(frames[0].crop)[:, :80].any() and inside_mask(frames[0].crop)[230, 230]
    assert (result.image[:, :80] == 0).all() and (result.support[:, :80] == 0).all()
    assert result.image[216:248, 216:248].mean() > 40  # damage inside the frame is filled


def test_leave_one_out_weights_drop_the_odd_frame_but_never_the_anchor():
    rng = np.random.default_rng(4)
    truth = unit(rng.normal(size=64))
    vectors = [unit(truth + 0.05 * rng.normal(size=64)) for _ in range(7)]
    odd = unit(rng.normal(size=64))
    vectors[5] = odd

    sims, keep = identity_weights(vectors)
    assert not keep[5] and keep.sum() == 6 and np.argmin(sims) == 5
    assert 5 not in fuse_v1(shifted_copies(sharp_image()), vectors).used
    vectors[0], vectors[5] = vectors[5], vectors[0]
    assert identity_weights(vectors)[1][0]


def test_fallback_returns_the_bicubic_anchor():
    frames = shifted_copies(sharp_image())
    anchor_output = Bicubic128().restore(frames[0].crop)
    result = fuse_v1(frames, SAME)

    good, candidate, reasons = finalize(result, frames, SAME, lambda crop: np.ones(8))
    assert not reasons and np.array_equal(good, candidate)

    # the anchor's embedding agrees with the template, the candidate's does not
    def disagreeing(crop):
        return np.ones(8) if np.array_equal(crop, anchor_output) else np.arange(8.0)

    out, _, reasons = finalize(result, frames, SAME, disagreeing)
    assert reasons == ["template_disagrees"] and np.array_equal(out, anchor_output)

    alone = fuse_v1(frames[:1], SAME[:1])
    out, _, reasons = finalize(alone, frames[:1], SAME[:1], lambda crop: np.ones(8))
    assert "too_few_frames" in reasons and np.array_equal(out, anchor_output)


def test_a_v1_run_sees_no_clean_data_while_fusing(tmp_path):
    fusion_run(tmp_path)
    seen = []

    def factory():
        def embed(crop):
            seen.append(crop.copy())
            return embedding(crop, None)

        return embed

    def judges():
        seen.append("judges")
        return fake_judges()

    run_fusion_v1(tmp_path / "run", tmp_path / "none", tmp_path / "out", factory, judges,
                  "synthetic", ks=(1, 2, 4))

    assert isinstance(seen[-1], str) and sum(isinstance(c, str) for c in seen) == 1
    assert all(c.mean() < 128 for c in seen[:-1])  # clean frames are bright, crops dim noise
    rows = list(csv.DictReader((tmp_path / "out" / "metrics.csv").open()))
    keys = {(r["method"], r["k"]) for r in rows}
    assert {("fused_v1", "1"), ("fused_v1", "4"), ("denoised_anchor", "4"),
            ("v1_median", "4")} <= keys
    assert next(r for r in rows if (r["method"], r["k"]) == ("fused_v1", "1"))["fallback"] == "1"
    assert (tmp_path / "out" / "maps" / "support_count_k04.npy").is_file()


def test_step4b_rules(monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT_ROOT / "scripts"))
    rules = runpy.run_path(str(PROJECT_ROOT / "scripts" / "summarize_step4b.py"))

    def runs(fused):
        out = []
        for clip, preset in (("clip1", "medium"), ("clip1", "severe"), ("clip2", "medium"),
                             ("clip2", "severe")):
            rows = {(m, 0): {"identity_glintr100": "0.5", "identity_w600k": "0.5", "lpips": "0.3"}
                    for m in (*rules["RESTORERS"], "damaged_input")}
            rows["denoised_anchor", 16] = rows["bicubic_128", 0]
            for k in (1, 2, 4, 8, 16):
                rows["fused_v1", k] = {"identity_glintr100": str(fused),
                                       "identity_w600k": str(fused), "lpips": "0.4"}
            out.append({"clip": clip, "preset": preset, "reference": True, "rows": rows})
        return out

    def verdict(data, name):
        return next(r["verdict"] for r in rules["verdicts"](data)
                    if (r["criterion"], r["cell"]) == (name, "ALL"))

    good, bad = runs(0.5), runs(0.4)
    assert [verdict(good, n) for n in ("H1'", "H2'", "H4")] == ["PASS"] * 3
    assert [verdict(bad, n) for n in ("H1'", "H4")] == ["FAIL"] * 2
    good[0]["rows"]["fused_v1", 16]["identity_glintr100"] = "0.1"  # one cell may fail
    assert verdict(good, "H1'") == "PASS" and verdict(good, "H4") == "FAIL"
