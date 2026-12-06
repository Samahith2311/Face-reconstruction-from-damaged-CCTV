import csv
import hashlib
import json
import re
import socket
from pathlib import Path

import cv2
import numpy as np
import pytest

from forensiface.app import analysis, enhance, evidence, report, watermark
from forensiface.app.custody import CaseLog
from forensiface.confidence.maps import inferred_mask
from forensiface.detect.detector import PROJECT_ROOT


def picture(seed=0, size=128):
    rng = np.random.default_rng(seed)
    return cv2.GaussianBlur(rng.integers(0, 255, (size, size, 3), dtype=np.uint8), (0, 0), 3)


def test_log_is_append_only_and_detects_tampering(tmp_path):
    target, log = tmp_path / "out.txt", CaseLog(tmp_path / "log.jsonl")
    target.write_text("original")
    log.record("step1", target)
    first = log.path.read_text(encoding="utf-8")
    log.record("step2", parameters={"x": 1})
    assert log.path.read_text(encoding="utf-8").startswith(first)  # earlier lines untouched
    assert log.verify()["ok"] and log.verify()["files_checked"] == 1

    target.write_text("changed")
    result = log.verify()
    assert not result["ok"] and "MODIFIED" in result["problems"][0]
    target.write_text("original")
    assert log.verify()["ok"]

    target.unlink()
    assert "MISSING" in log.verify()["problems"][0]
    target.write_text("original")

    lines = log.path.read_text(encoding="utf-8").splitlines()
    lines[0] = lines[0].replace("step1", "stepX")
    log.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert not log.verify()["ok"] and "chain broken" in " ".join(log.verify()["problems"])


def test_log_records_software_version_and_parameters(tmp_path):
    entry = CaseLog(tmp_path / "log.jsonl").record("x", parameters={"k": 16})
    assert entry["parameters"] == {"k": 16} and "commit" in entry["software"]
    assert set(entry["software"]["frozen"]) == {"selector-v1", "fusion-v1", "confidence-v0"}


def test_ingest_copies_read_only_and_never_touches_the_original(tmp_path):
    source = tmp_path / "cctv.mp4"
    source.write_bytes(b"not really a video" * 100)
    digest, stamp = hashlib.sha256(source.read_bytes()).hexdigest(), source.stat().st_mtime_ns
    result = evidence.ingest_file(source, "CASE-1", "Examiner A", "notes", root=tmp_path)
    assert result["sha256"] == digest and result["path"].parent == tmp_path / "evidence" / "CASE-1"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
    assert source.stat().st_mtime_ns == stamp
    with pytest.raises(PermissionError):
        open(result["path"], "ab")
    with pytest.raises(FileExistsError):
        evidence.ingest_file(source, "CASE-1", "Examiner A", root=tmp_path)
    log = CaseLog(result["log"])
    steps = [e["step"] for e in log.entries()]
    assert steps == ["case_opened", "ingest"]
    assert log.entries()[1]["parameters"]["source_sha256"] == digest and log.verify()["ok"]


def test_ingest_bytes_and_bad_case_id(tmp_path):
    result = evidence.ingest_bytes(b"abc", "up.mp4", "C2", "E", root=tmp_path)
    assert result["sha256"] == hashlib.sha256(b"abc").hexdigest()
    for bad in ("../x", "a b", "", "x" * 65):
        with pytest.raises(ValueError):
            evidence.case_dirs(bad, tmp_path)


def test_every_exported_image_is_watermarked(tmp_path):
    log, original = CaseLog(tmp_path / "log.jsonl"), picture()
    plain = watermark.stamp(original)
    assert plain.shape[0] == original.shape[0] + watermark.BANNER_HEIGHT
    assert np.array_equal(plain[:original.shape[0]], original)
    ai = watermark.stamp(original, ai=True)
    assert ai.shape[0] == original.shape[0] + 2 * watermark.BANNER_HEIGHT
    assert not np.array_equal(ai[:original.shape[0]], original)  # diagonal text over the face
    exported = [watermark.export_image(tmp_path / f"{i}.png", original, log, "export", ai=bool(i))
                for i in range(2)]
    with pytest.raises(FileExistsError):
        watermark.export_image(exported[0], original, log, "export")
    for path, entry in zip(exported, log.entries()):
        image = cv2.imread(str(path))
        banner = image[-watermark.BANNER_HEIGHT:]
        assert (banner == 255).all(axis=2).any()  # the white banner text
        assert watermark.ENHANCED in entry["parameters"]["watermark"]
    assert watermark.AI_GENERATED in log.entries()[1]["parameters"]["watermark"]
    assert log.verify()["ok"]


def make_log(tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"evidence bytes")
    result = evidence.ingest_file(video, "R1", "Examiner", root=tmp_path)
    log = CaseLog(result["log"])
    image = watermark.export_image(tmp_path / "anchor.png", picture(), log, "export")
    return result, log, image


CASE = {"case_id": "R1", "examiner": "Examiner <b>", "notes": "n"}


def test_report_has_hashes_warnings_and_the_required_sentence(tmp_path):
    result, log, image = make_log(tmp_path)
    page = report.build_report(
        CASE, log, {"abstained": False, "verdict": "reliable face found", "fallback": ["large_offset"],
                    "generative": True, "confidence_fraction": 0.25, "stats": {"selected": 4}},
        [("anchor", image)], tmp_path / "reports").read_text(encoding="utf-8")
    assert result["sha256"] in page
    assert hashlib.sha256(image.read_bytes()).hexdigest() in page
    for needed in ("Not sufficient for identification without expert review.",
                   watermark.ENHANCED, watermark.AI_GENERATED, "large_offset", "fell back",
                   "single clip", "can change identity", "selector-v1", "least trusted 25%",
                   "data:image/png;base64"):
        assert needed in page
    assert "Examiner <b>" not in page  # escaped
    assert log.entries()[-1]["step"] == "report" and log.verify()["ok"]


def test_report_states_abstention_and_omits_ai_text_when_off(tmp_path):
    _, log, _ = make_log(tmp_path)
    page = report.build_report(CASE, log, {"abstained": True, "verdict": analysis.INSUFFICIENT,
                                           "generative": False}, [], tmp_path / "r").read_text("utf-8")
    assert "INSUFFICIENT EVIDENCE: no reliable face" in page
    assert "data:image" not in page
    assert watermark.AI_GENERATED not in page.split("<h2>Known limitations")[0]


def test_nothing_in_the_app_package_uses_the_network(tmp_path, monkeypatch):
    for path in (PROJECT_ROOT / "src" / "forensiface" / "app").glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"^\s*(import|from)\s+(socket|urllib|requests|http|httpx|aiohttp|ftplib"
                             r"|smtplib|webbrowser)\b", text, re.M), path.name

    def refuse(*args, **kwargs):
        raise AssertionError("network access")
    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    _, log, image = make_log(tmp_path)
    report.build_report(CASE, log, {"abstained": False}, [("a", image)], tmp_path / "r")
    assert log.verify()["ok"]


def write_run(folder, abstained, rows):
    folder.mkdir(parents=True)
    (folder / "selection.json").write_text(json.dumps(
        {"abstained": abstained, "verdict": "reliable face found", "frames_total": len(rows),
         "frames_with_face": 2, "reliable_frames": 2, "selected": [{"index": 0}],
         "rejected_false_faces": {"total": 1}, "no_face_reasons": {"no_detection": 1}}))
    with open(folder / "frame_scores.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, ("has_face", "rejected_reason"))
        writer.writeheader()
        writer.writerows(rows)


ROWS = [{"has_face": "yes", "rejected_reason": ""}, {"has_face": "no", "rejected_reason": ""},
        {"has_face": "yes", "rejected_reason": "identity"}, {"has_face": "yes", "rejected_reason": ""}]


def test_timeline_labels_and_abstention(tmp_path):
    found = analysis.load_analysis(_run(tmp_path / "a", False))
    assert found["labels"] == ["face", "no face", "rejected false face", "face"]
    assert found["counts"]["face"] == 2 and found["contact_sheet"].name == "contact_sheet.png"
    assert analysis.timeline_image(found["labels"], 40).shape == (36, 40, 3)
    none = analysis.load_analysis(_run(tmp_path / "b", True))
    assert none["abstained"] and none["verdict"] == "INSUFFICIENT EVIDENCE: no reliable face"
    assert set(none["labels"]) == {"abstained"} and none["contact_sheet"] is None


def _run(folder, abstained):
    write_run(folder, abstained, ROWS)
    return folder


def test_enhance_runs_on_cpu_with_a_fake_embedder():
    base = picture(1, 512)
    crops = [np.roll(base, shift, axis=1) for shift in (0, 1, 2)]
    out = enhance.enhance_crops(crops, [1.0, 0.9, 0.8], [0.9, 0.9, 0.9], lambda crop: np.ones(8))
    assert out["fused_v1"].shape == crops[0].shape and out["anchor_bicubic"].shape == crops[0].shape
    assert out["frames_available"] == 3 and isinstance(out["fallback"], list)
    with pytest.raises(ValueError):
        enhance.enhance_crops([], [], [], lambda crop: np.ones(8))


def test_inferred_mask_matches_confidence_v0_at_its_default():
    rng = np.random.default_rng(0)
    combined, support = rng.random((32, 32)).astype(np.float32), rng.integers(0, 4, (32, 32))
    inside = rng.random((32, 32)) > 0.2
    assert np.array_equal(enhance.inferred_at(combined, support, inside),
                          inferred_mask(combined, support, inside))
    assert enhance.inferred_at(combined, support, inside, 0.5).sum() > \
        enhance.inferred_at(combined, support, inside, 0.1).sum()
