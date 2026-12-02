import json

import cv2
import numpy as np
import pytest

from forensiface.damage.simulator import (
    DEFAULTS,
    PRESETS,
    CCTVDamageSimulator,
    damage_video,
    sha256_file,
)
from forensiface.utils.io import read_frames, video_info, write_synthetic_video

N_FRAMES = 40


def make_clip(tmp_path, size=(160, 120)):
    # mp4 codecs silently crop odd sizes, so odd clips must be avi
    path = tmp_path / ("clip.avi" if size[0] % 2 or size[1] % 2 else "clip.mp4")
    write_synthetic_video(path, n_frames=N_FRAMES, size=size)
    return path


def run(clip, out, preset="destroyed", seed=42):
    run_dir = damage_video(clip, out, CCTVDamageSimulator.from_preset(preset, seed), preset)
    return run_dir, json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))


def pngs(folder):
    return [cv2.imread(str(p)) for p in sorted(folder.glob("*.png"))]


def test_same_seed_gives_same_output(tmp_path):
    clip = make_clip(tmp_path)
    first_dir, first = run(clip, tmp_path / "a")
    second_dir, second = run(clip, tmp_path / "b")

    assert first == second
    for a, b in zip(pngs(first_dir / "damaged"), pngs(second_dir / "damaged"), strict=True):
        np.testing.assert_array_equal(a, b)

    _, other = run(clip, tmp_path / "c", seed=43)
    assert other["output_sha256"] != first["output_sha256"]


def test_dropped_frames_are_recorded(tmp_path):
    clip = make_clip(tmp_path)
    sim = CCTVDamageSimulator({"frame_drop": {"probability": 0.4}}, seed=1)
    run_dir = damage_video(clip, tmp_path / "out", sim)
    meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))

    kept = [f["source_index"] for f in meta["frames"]]
    assert meta["dropped_frames"]
    assert sorted(kept + meta["dropped_frames"]) == list(range(N_FRAMES))
    assert [f["index"] for f in meta["frames"]] == list(range(len(kept)))
    assert video_info(run_dir / "damaged.mp4")[1] == len(kept)

    # clean frame k is exactly the source frame it claims to be
    source = list(read_frames(clip))
    clean = pngs(run_dir / "clean")
    assert len(clean) == len(pngs(run_dir / "damaged")) == len(kept)
    for frame, source_index in zip(clean, kept, strict=True):
        np.testing.assert_array_equal(frame, source[source_index])


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("size", [(160, 120), (161, 121)])
def test_output_sizes_match_input(tmp_path, preset, size):
    clip = make_clip(tmp_path, size)
    expected = (size[1], size[0], 3)
    assert next(read_frames(clip)).shape == expected
    run_dir, meta = run(clip, tmp_path / "out", preset=preset)
    video = run_dir / meta["output_file"]

    for folder in ("clean", "damaged"):
        assert {f.shape for f in pngs(run_dir / folder)} == {expected}
    assert {f.shape for f in read_frames(video)} == {expected}
    assert meta["input_sha256"] == sha256_file(clip)
    assert meta["output_sha256"] == sha256_file(video)


@pytest.mark.parametrize("name", [n for n in DEFAULTS if n != "frame_drop"])
def test_each_degradation_toggles_on_its_own(name):
    frame = np.random.default_rng(0).integers(0, 256, (120, 160, 3), dtype=np.uint8)
    params = {"probability": 1.0} if name == "occlusion" else {}
    sim = CCTVDamageSimulator({name: params}, seed=3)

    damaged, _ = sim.apply(frame, index=9, total=10)

    assert damaged.shape == frame.shape and damaged.dtype == np.uint8
    assert not np.array_equal(damaged, frame)
    untouched, _ = CCTVDamageSimulator({name: None}, seed=3).apply(frame, 9, 10)
    np.testing.assert_array_equal(untouched, frame)


def test_destruction_gets_worse_then_cuts_to_black():
    frame = np.full((120, 160, 3), 128, dtype=np.uint8)
    sim = CCTVDamageSimulator({"destruction": {"fraction": 0.5, "black_fraction": 0.2}}, seed=5)
    out = [sim.apply(frame, i, 100)[0] for i in range(100)]
    error = [np.abs(f.astype(int) - 128).mean() for f in out]

    assert max(error[:50]) == 0
    assert error[50] < error[70] < error[89]
    assert all(f.max() == 0 for f in out[90:])
    assert out[89].max() > 0


def test_bad_config_and_reused_output_folder_are_rejected(tmp_path):
    with pytest.raises(ValueError):
        CCTVDamageSimulator({"jpg": {}})
    with pytest.raises(ValueError):
        CCTVDamageSimulator({"jpeg": {"qualty": [10, 20]}})
    with pytest.raises(ValueError):
        CCTVDamageSimulator({}, seed=-1)

    clip = make_clip(tmp_path)
    run(clip, tmp_path / "out")
    with pytest.raises(FileExistsError):
        run(clip, tmp_path / "out")
