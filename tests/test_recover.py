import hashlib
import shutil
import subprocess

import cv2
import numpy as np
import pytest

from forensiface.app.custody import CaseLog
from forensiface.recover import corrupt, recover as rec

FFMPEG = shutil.which("ffmpeg")
pytestmark = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is needed to make test streams")
FRAMES, GOP = 60, 10  # six GOPs of ten frames


def encode(path, fmt, in_band=True):
    args = [FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=128x96:rate=10",
            "-frames:v", str(FRAMES), "-c:v", "libx264", "-preset", "ultrafast", "-threads", "1",
            "-g", str(GOP), "-keyint_min", str(GOP), "-sc_threshold", "0", "-bf", "0",
            "-pix_fmt", "yuv420p"]
    if in_band:
        args += ["-x264-params", "repeat-headers=1"]
    subprocess.run(args + (["-f", "h264"] if fmt == "annexb" else []) + [str(path)], check=True)
    return path.read_bytes()


def video_md5(path):
    capture, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, frame = capture.read()
        if not ok:
            return out
        out.append(hashlib.md5(frame.tobytes()).hexdigest())


@pytest.fixture(scope="module")
def streams(tmp_path_factory):
    root = tmp_path_factory.mktemp("streams")
    made = {"annexb": encode(root / "a.h264", "annexb"), "mp4": encode(root / "a.mp4", "mp4"),
            "mp4_bare": encode(root / "b.mp4", "mp4", in_band=False)}
    return {**made, "clean_annexb": video_md5(root / "a.h264"), "clean_mp4": video_md5(root / "a.mp4")}


def gop_ranges(data):
    """Byte ranges of the GOPs of an Annex B stream (parameter sets belong to the GOP after them)."""
    nals = rec.annexb_nals(data)
    starts = []
    for i, nal in enumerate(nals):
        if nal["type"] == 5 and nal["first_mb"] == 0:
            while i > 0 and nals[i - 1]["type"] not in (1, 5):
                i -= 1
            at = data.rfind(b"\x00\x00\x01", 0, nals[i]["start"])
            starts.append(at - 1 if at > 0 and data[at - 1] == 0 else at)
    return list(zip(starts, starts[1:] + [len(data)]))


def run(tmp_path, data, suffix=".h264", name="out"):
    source = tmp_path / f"in{suffix}"
    source.write_bytes(data)
    return rec.recover(source, tmp_path / name)


def test_the_test_stream_has_six_gops(streams):
    assert len(gop_ranges(streams["annexb"])) == 6 and len(streams["clean_annexb"]) == FRAMES


def test_clean_annexb_stream_is_fully_and_exactly_recovered(tmp_path, streams):
    report = run(tmp_path, streams["annexb"])
    assert (report["format"], report["idr_pictures"], report["frames_expected"]) == ("annexb", 6, 60)
    assert report["frames_recovered"] == 60 and report["gops_ok"] == 6
    assert report["frame_md5"] == streams["clean_annexb"]
    assert len(video_md5(tmp_path / "out" / "recovered.h264")) == 60


def test_lost_tail_keeps_the_gops_before_the_cut(tmp_path, streams):
    data, ranges = streams["annexb"], gop_ranges(streams["annexb"])
    report = run(tmp_path, data[:ranges[3][0]])
    assert report["frames_recovered"] == 30 and report["frame_md5"] == streams["clean_annexb"][:30]
    cut = run(tmp_path, data[:(ranges[3][0] + ranges[3][1]) // 2], name="cut")
    assert len(cut["gops"]) == 4 and 30 <= cut["frames_recovered"] <= 40
    assert cut["frame_md5"][:30] == streams["clean_annexb"][:30]


def test_destroyed_header_loses_only_the_first_gop(tmp_path, streams):
    data, ranges = streams["annexb"], gop_ranges(streams["annexb"])
    idr = next(n for n in rec.annexb_nals(data) if n["type"] == 5)
    damaged, _ = corrupt.zero_header(data, idr["start"] - 3)  # SPS/PPS gone, IDR start code intact
    report = run(tmp_path, damaged)
    assert report["frames_recovered"] == 50 and report["frame_md5"] == streams["clean_annexb"][10:]
    assert report["gops"][0]["status"] == "undecodable" and "SPS/PPS" in report["gops"][0]["reason"]
    whole, _ = corrupt.zero_header(data, ranges[0][1])
    assert run(tmp_path, whole, name="whole")["frames_recovered"] == 50


def test_deleted_gop_is_skipped(tmp_path, streams):
    data, ranges = streams["annexb"], gop_ranges(streams["annexb"])
    report = run(tmp_path, data[:ranges[2][0]] + data[ranges[2][1]:])
    clean = streams["clean_annexb"]
    assert report["frames_recovered"] == 50 and report["frame_md5"] == clean[:20] + clean[30:]


@pytest.mark.parametrize("how", ["zero", "flip"])
def test_damage_inside_one_gop_does_not_touch_the_others(tmp_path, streams, how):
    data, ranges = streams["annexb"], bytearray(streams["annexb"])
    start, end = gop_ranges(streams["annexb"])[3]
    middle = (start + end) // 2
    if how == "zero":
        ranges[middle:middle + 200] = bytes(200)
    else:
        for i in range(middle, middle + 40, 2):
            ranges[i] ^= 0x5A
    report = run(tmp_path, bytes(ranges))
    clean = streams["clean_annexb"]
    assert report["frames_recovered"] >= 50 and len(report["gops"]) == 6
    assert report["frame_md5"][:30] == clean[:30] and report["frame_md5"][-20:] == clean[-20:]
    assert report["frame_md5"] != clean or how == "flip"  # zeroed data cannot be exact


def test_mp4_with_a_destroyed_index_is_read_from_its_media_data(tmp_path, streams):
    damaged, detail = corrupt.destroy_moov(streams["mp4"])
    assert detail["bytes"] > 0 and damaged != streams["mp4"]
    report = run(tmp_path, damaged, ".mp4")
    assert report["format"] == "mp4" and report["frames_recovered"] == 60
    assert report["frame_md5"] == streams["clean_mp4"]


def test_mp4_without_in_band_parameter_sets_and_no_index_gives_an_honest_zero(tmp_path, streams):
    damaged, _ = corrupt.destroy_moov(streams["mp4_bare"])
    report = run(tmp_path, damaged, ".mp4")
    assert report["frames_recovered"] == 0 and not report["sps_found"]
    assert report["gops_undecodable"] == report["idr_pictures"] > 0
    assert "SPS/PPS" in report["gops"][0]["reason"]
    assert not (tmp_path / "out" / "recovered.h264").exists()


def test_mp4_with_its_first_bytes_destroyed(tmp_path, streams):
    # 100 bytes: the file header and the start of the encoder's SEI only, so nothing is lost
    shallow, _ = corrupt.zero_header(streams["mp4"], 100)
    assert run(tmp_path, shallow, ".mp4")["frames_recovered"] == 60
    # through the SPS, PPS and the length prefix of the first IDR: GOP 0 is gone, the rest remains
    first_idr = next(n for n in rec.length_prefixed_nals(streams["mp4"]) if n["type"] == 5)
    deep, _ = corrupt.zero_header(streams["mp4"], first_idr["start"] + 4)
    report = run(tmp_path, deep, ".mp4", name="deep")
    assert report["frames_recovered"] == 50 and report["idr_pictures"] == 5
    assert report["frame_md5"] == streams["clean_mp4"][10:]


@pytest.mark.parametrize("data", [b"", b"\x00" * 5000, np.random.default_rng(0).bytes(20000),
                                  b"\x00\x00\x00\x01\x67\x42"])
def test_nothing_recoverable_is_an_honest_empty_result(tmp_path, data):
    report = run(tmp_path, data)
    assert report["frames_recovered"] == 0 and report["frames_expected"] == 0
    assert report["notes"] and not (tmp_path / "out" / "recovered.h264").exists()


def test_original_is_never_modified_and_both_hashes_are_logged(tmp_path, streams):
    source = tmp_path / "evidence.h264"
    source.write_bytes(streams["annexb"])
    source.chmod(0o444)
    before, stamp = hashlib.sha256(streams["annexb"]).hexdigest(), source.stat().st_mtime_ns
    log = CaseLog(tmp_path / "log.jsonl")
    report = rec.recover(source, tmp_path / "out", log)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before
    assert source.stat().st_mtime_ns == stamp and report["sha256_original"] == before
    logged = log.entries()[0]["parameters"]
    assert logged["original_sha256"] == before and logged["copy_sha256"] == report["sha256_copy"]
    assert [e["step"] for e in log.entries()] == ["recover_input", "recover_output",
                                                   "recover_output"] and log.verify()["ok"]


def test_simulator_is_seeded_and_logs_what_it_did(streams):
    data = streams["mp4"]
    for kind in corrupt.LEVELS:
        first, log = corrupt.corrupt(data, kind, 2, seed=7)
        again, same = corrupt.corrupt(data, kind, 2, seed=7)
        assert first == again and log == same and log["kind"] == kind and log["seed"] == 7
    other, _ = corrupt.corrupt(data, "flip", 2, seed=8)
    assert other != corrupt.corrupt(data, "flip", 2, seed=7)[0]
    assert len(corrupt.corrupt(data, "delete", 1, seed=1)[0]) == len(data) - 5 * corrupt.BLOCK
    assert corrupt.corrupt(data, "truncate", 3, seed=1)[1]["lost_bytes"] == len(data) - len(data) // 4
    with pytest.raises(ValueError):
        corrupt.corrupt(data, "bogus", 1, seed=1)
