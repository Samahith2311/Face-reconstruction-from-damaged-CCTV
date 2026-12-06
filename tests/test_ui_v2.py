import json
import re

import numpy as np
import pytest

from forensiface.app import ui
from forensiface.app.custody import CaseLog
from forensiface.detect.detector import PROJECT_ROOT

BANNED = ("gradient", "box-shadow", "backdrop-filter", "#5b5fef", "drop-shadow", "glow", "blur(")


def test_palette_text_pairs_reach_wcag_aa():
    for fg, bg in ui.TEXT_PAIRS:
        ratio = ui.contrast(ui.PALETTE[fg], ui.PALETTE[bg])
        assert ratio >= 4.5, (fg, bg, round(ratio, 2))
    assert ui.contrast("#FFFFFF", "#000000") == pytest.approx(21.0)
    assert ui.contrast(ui.PALETTE["text"], ui.PALETTE["bg"]) == pytest.approx(14.75, abs=0.01)


def test_css_theme_and_page_obey_the_ban_list():
    sources = {"CSS": ui.CSS,
               "config.toml": (PROJECT_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"),
               "page": (PROJECT_ROOT / "app" / "streamlit_app.py").read_text(encoding="utf-8")}
    for name, text in sources.items():
        for word in BANNED:
            assert word not in text.lower(), (name, word)
    assert "!" not in re.sub(r"!important|!=", "", ui.CSS)
    assert not re.search(r"[\U0001F300-\U0001FAFF☀-➿]", sources["page"])  # no emoji


def test_verdict_line_wording():
    assert ui.verdict_line(None)[1].startswith("Not analysed yet")
    stop = ui.verdict_line({"abstained": True})
    assert stop == ("stop", "Insufficient evidence: no reliable face. Nothing is enhanced or shown as a face.")
    ok = ui.verdict_line({"abstained": False, "counts": {"face": 365}, "stats": {"frames_total": 1203}},
                         {"index": 412, "score": 0.6626})
    assert ok == ("ok", "Reliable face found in 365 of 1,203 frames; best frame #412 (score 0.663).")
    markup = ui.verdict_html({"abstained": True})
    assert "STOP" in re.sub(r"<[^>]+>", " ", markup) and 'role="status"' in markup


def test_integrity_word_is_text_not_colour():
    assert ui.integrity_word(None) == ("info", "NOT VERIFIED")
    assert ui.integrity_word({"ok": True}) == ("ok", "VERIFIED")
    assert ui.integrity_word({"ok": False}) == ("stop", "MISMATCH")


def test_timeline_binning_keeps_the_most_serious_label():
    labels = ["face", "no face", "rejected false face", "face", "no face", "no face"]
    assert ui.bin_labels(labels, 6) == labels
    assert ui.bin_labels(labels, 3) == ["face", "rejected false face", "no face"]
    assert ui.bin_labels(labels, 100) == labels  # never more bins than frames
    assert ui.bin_labels(["face"] * 3 + ["abstained"], 1) == ["abstained"]
    assert ui.bin_labels([], 10) == []


def test_timeline_encodes_label_by_height_and_pattern_and_marks_selected_frames():
    labels = ["face"] * 10 + ["no face"] * 10 + ["rejected false face"] * 10
    image = ui.timeline_image(labels, selected=[0, 29], fps=10, width=300, current=15)
    assert image.shape[1] == 300 and image.shape[2] == 3
    track = image[10:66]

    def filled(x):
        column = track[:, x]
        return int((np.abs(column.astype(int) - column[-1].astype(int)).sum(axis=1) < 30).sum())
    face, none, rejected = filled(50), filled(150), filled(250)
    assert face > rejected > none  # heights differ, not only colours
    bar = track[-10:]  # the lowest rows are inside every bar
    assert len({tuple(map(int, p)) for p in bar[:, 240:260].reshape(-1, 3)}) >= 2  # hatched: gaps
    assert len({tuple(map(int, p)) for p in bar[:, 40:60].reshape(-1, 3)}) == 1  # face bar: solid
    assert (image[2:8, 0] == 255).all() and (image[2:8, 299] == 255).all()  # selected marks


@pytest.mark.parametrize("current, columns", [(0, slice(0, 3)), (29, slice(297, 300)), (15, slice(153, 156))])
def test_current_frame_line_is_visible_at_the_edges_under_a_selected_mark(current, columns):
    labels = ["face"] * 10 + ["no face"] * 10 + ["rejected false face"] * 10
    image = ui.timeline_image(labels, selected=[0, 15, 29], fps=10, width=300, current=current)
    assert (image[12:66, columns] == 255).all()  # 3 px wide over the whole track, inside the image
    assert (image[11, columns] == 255).all()  # triangle head just below the selected marks
    assert (image[2:8, 0] == 255).all() and (image[2:8, 299] == 255).all()  # marks still drawn


def test_axis_ticks_label_frames_and_seconds():
    ticks = ui.axis_ticks(402, 15.0, 1200)
    assert ticks[0] == (0, "0 / 0.0s") and all("/" in t for _, t in ticks)
    assert 5 <= len(ticks) <= 12
    assert ui.axis_ticks(0, 15, 100) == []


def test_chain_states_use_the_four_words(tmp_path):
    assert ui.chain_states(None)["ingest"] == "ready" and ui.chain_states(None)["fuse"] == "locked"
    work = tmp_path / "w"
    (work / "analysis").mkdir(parents=True)
    states = ui.chain_states({"work": work, "outputs": {}}, {"abstained": False})
    assert states == {"ingest": "done", "recover": "skipped", "detect": "done", "select": "done",
                      "fuse": "ready", "confidence": "locked", "report": "ready"}
    assert set(ui.chain_states({"work": work, "outputs": {}}, {"abstained": True}).values()) <= set(ui.CHAIN_WORDS)
    assert ui.chain_states({"work": work, "outputs": {}}, {"abstained": True})["fuse"] == "locked"
    assert set(ui.ASSISTANT) == {k for k, _ in ui.CHAIN}
    for text in ui.ASSISTANT.values():
        assert "identify" not in text.lower() or "not sufficient" in text.lower()


def test_rail_state_css_colours_each_option_by_its_state_word():
    states = {"ingest": "done", "recover": "skipped", "detect": "done", "select": "done",
              "fuse": "ready", "confidence": "locked", "report": "ready"}
    css = ui.rail_state_css(states)
    assert css.startswith("<style>") and css.count("nth-child(") == len(ui.CHAIN)
    assert f"nth-child(1) [data-testid=\"stCaptionContainer\"] p {{color: {ui.PALETTE['pass']};}}" in css
    assert f"nth-child(5) [data-testid=\"stCaptionContainer\"] p {{color: {ui.PALETTE['text']};}}" in css
    assert f"nth-child(6) [data-testid=\"stCaptionContainer\"] p {{color: {ui.PALETTE['muted']};}}" in css
    assert set(ui.STATE_COLOUR) == set(ui.CHAIN_WORDS)
    for word in BANNED:
        assert word not in css.lower()


def test_params_kv_and_ledger_escape_and_sort():
    assert ui.params_text({"k": 16, "min_gap": 3}) == "k       = 16\nmin_gap = 3"
    table = ui.kv_table([("k", "<b>")], {"k": 'help "x"'})
    assert "&lt;b&gt;" in table and 'title="help &quot;x&quot;"' in table
    rows = [{"seq": 2, "step": "b"}, {"seq": 1, "step": "<a>"}]
    assert [r["seq"] for r in ui.sort_rows(rows, "seq")] == [1, 2]
    assert [r["seq"] for r in ui.sort_rows(rows, "seq", True)] == [2, 1]
    assert "&lt;a&gt;" in ui.ledger_html(rows, ("seq", "step"))


def test_zoom_and_unstamp_keep_sizes():
    image = np.arange(100 * 80 * 3, dtype=np.uint8).reshape(100, 80, 3)
    assert ui.zoom(image, 1.0) is image and ui.zoom(image, 2.0).shape == image.shape
    assert ui.unstamp(np.zeros((552, 512, 3)), False).shape[0] == 512
    assert ui.unstamp(np.zeros((592, 512, 3)), True).shape[0] == 512
    assert ui.viridis_map(np.zeros((4, 4)), np.ones((4, 4), bool)).shape == (4, 4, 3)
    assert ui.scale_bar(200).shape[1] == 200


def test_snapshot_is_written_once_and_logged(tmp_path):
    log = CaseLog(tmp_path / "log.jsonl")
    case = {"case_id": "C1", "sha256": "ab" * 32, "work": tmp_path}
    path = ui.snapshot(case, {"select": {"k": 16}}, {"select": "done"}, log, "T1")
    assert json.loads(path.read_text())["parameters"]["select"]["k"] == 16
    assert log.entries()[-1]["step"] == "snapshot" and log.verify()["ok"]
    with pytest.raises(FileExistsError):
        ui.snapshot(case, {}, {}, log, "T1")


def test_notes_are_read_back_per_step(tmp_path):
    log = CaseLog(tmp_path / "log.jsonl")
    log.record("examiner_note", parameters={"step": "fuse", "frame": 7, "tag": "needs review", "note": "n"})
    log.record("examiner_note", parameters={"step": "select", "frame": 1, "tag": "other", "note": "m"})
    assert [n["note"] for n in ui.notes_for(log.entries(), "fuse")] == ["n"]
    assert len(ui.notes_for(log.entries())) == 2
