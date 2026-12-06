import re

import numpy as np

from forensiface.app import evidence, ui, watermark
from forensiface.app.custody import CaseLog


def visible_text(markup: str) -> str:
    return re.sub(r"<[^>]+>", " ", markup)


def test_short_hash_keeps_both_ends_and_leaves_short_values():
    digest = "96d2f834b7a0" + "0" * 48 + "4c1e"
    assert ui.short_hash(digest) == "96d2f834b7a0...4c1e"
    assert ui.short_hash("abc") == "abc" and ui.short_hash(None) == "none"


def test_every_banner_says_its_status_in_words_and_has_an_icon_and_role():
    for kind in ("ok", "stop", "warn", "info", "ai"):
        markup = ui.banner(kind, "TITLE", "body")
        text = visible_text(markup)
        assert ui.PREFIX[kind] in text and "TITLE" in text  # not colour alone
        assert "<svg" in markup and 'aria-hidden="true"' in markup
        assert ('role="alert"' if kind in ("stop", "ai") else 'role="status"') in markup


def test_banner_escapes_text():
    markup = ui.banner("info", "<script>x</script>", "a & b")
    assert "<script>" not in markup and "&lt;script&gt;" in markup and "a &amp; b" in markup


def test_verdict_banners_cannot_be_misread():
    stop = ui.verdict({"abstained": True, "stats": {}})
    assert stop[0] == "stop" and stop[1] == "INSUFFICIENT EVIDENCE"
    ok = ui.verdict({"abstained": False, "counts": {"face": 365},
                     "stats": {"selected": 16, "frames_with_face": 366, "frames_total": 402}})
    assert ok[0] == "ok" and ok[1] == "RELIABLE FACE FOUND" and "16 frames selected" in ok[2]
    assert "365 of 402" in ok[2]  # the same number as the "With a face" metric
    assert "STOP: INSUFFICIENT EVIDENCE" in visible_text(ui.banner(*stop))
    assert "PASS: RELIABLE FACE FOUND" in visible_text(ui.banner(*ok))


def test_integrity_and_fallback_statuses():
    assert ui.integrity(None)[1] == "INTEGRITY NOT CHECKED"
    assert ui.integrity({"ok": True, "files_checked": 3, "entries": 5, "problems": []})[1] == \
        "INTEGRITY VERIFIED"
    failed = ui.integrity({"ok": False, "files_checked": 3, "entries": 5, "problems": ["a", "b"]})
    assert failed[:2] == ("stop", "INTEGRITY FAILED") and "2 problem" in failed[2]
    assert ui.fallback(["large_offset"])[:2] == ("warn", "FUSION FELL BACK TO ONE FRAME")
    assert ui.fallback([], 12, 16)[0] == "ok" and "12 of 16" in ui.fallback([], 12, 16)[2]
    assert ui.fallback(None)[0] == "info"


def test_enhanced_images_always_carry_the_label_and_ai_adds_a_red_warning():
    plain = ui.image_labels(False)
    assert len(plain) == 1 and watermark.ENHANCED in plain[0]
    ai = ui.image_labels(True)
    assert watermark.ENHANCED in ai[0] and watermark.AI_GENERATED in visible_text(ai[1])
    assert "ff-ai" in ai[1] and 'role="alert"' in ai[1]


def test_step_states_are_words(tmp_path):
    assert ui.step_states(None)["analysis"] == "locked" and ui.step_states(None)["case"] == "ready"
    work = tmp_path / "w"
    (work / "analysis").mkdir(parents=True)
    states = ui.step_states({"work": work, "outputs": {}})
    assert states["analysis"] == "done" and states["evidence"] == "ready" and states["recover"] == "optional"
    assert set(states.values()) <= {"done", "ready", "optional", "locked"}
    markup = ui.stepper_html(states, "analysis")
    assert "3. Analysis" in markup and "ff-step-current" in markup and "done" in markup


def test_custody_filters(tmp_path):
    log, target = CaseLog(tmp_path / "log.jsonl"), tmp_path / "f.txt"
    target.write_text("x")
    log.record("ingest", target, role="evidence_copy")
    log.record("export_anchor", target, role="export")
    log.record("verify_integrity", parameters={"ok": True})
    rows = ui.custody_rows(log.entries())
    assert len(ui.filter_rows(rows)) == 3
    assert [r["step"] for r in ui.filter_rows(rows, roles=["export"])] == ["export_anchor"]
    assert len(ui.filter_rows(rows, steps=["ingest", "verify_integrity"])) == 2
    assert len(ui.filter_rows(rows, text=rows[0]["sha256"][:10])) == 2  # same file hashed twice
    assert ui.filter_rows(rows, text="nothing-like-this") == []


def test_reopen_rebuilds_a_case_and_rejects_bad_ids(tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"evidence")
    made = evidence.ingest_file(video, "C-9", "Examiner", "n", root=tmp_path)
    log = CaseLog(made["log"])
    watermark.export_image(tmp_path / "outputs" / "cases" / "C-9" / "exports" / "f.png",
                           np.zeros((8, 8, 3), np.uint8), log, "export_fusion_v1",
                           parameters={"fallback": ["low_support"]})
    sheet = watermark.export_image(tmp_path / "outputs" / "cases" / "C-9" / "exports" / "s.png",
                                   np.zeros((8, 8, 3), np.uint8), log, "export_contact_sheet")
    case = ui.reopen("C-9", tmp_path)
    assert case["sha256"] == made["sha256"] and case["examiner"] == "Examiner"
    assert list(case["outputs"]) == ["fusion-v1 result"] and case["fallback"] == ["low_support"]
    assert case["contact_sheet"] == sheet
    assert ui.list_cases(tmp_path) == ["C-9"]
    for bad in ("../C-9", "nope"):
        try:
            ui.reopen(bad, tmp_path)
            raise AssertionError("should refuse")
        except ValueError:
            pass
