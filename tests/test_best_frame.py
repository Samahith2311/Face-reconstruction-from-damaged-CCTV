import json
from pathlib import Path

from forensiface.app import ui

DEMO1 = Path(__file__).parent / "data" / "demo1_selection.json"  # selected list of case DEMO-1


def frame(index, score):
    return {"index": index, "source_index": index, "score": score}


def test_best_frame_is_max_score_not_first_in_frame_order():
    selected = [frame(0, 0.60), frame(4, 0.71), frame(15, 0.65)]
    assert ui.best_frame(selected)["index"] == 4
    ranked = ui.ranked_selection(selected)
    assert [(s["rank"], s["index"]) for s in ranked] == [(1, 4), (2, 15), (3, 0)]


def test_best_frame_tie_goes_to_lower_frame_index():
    selected = [frame(30, 0.7), frame(12, 0.7), frame(5, 0.6)]
    assert ui.best_frame(selected)["index"] == 12
    assert [s["index"] for s in ui.ranked_selection(selected)] == [12, 30, 5]


def test_best_frame_single_and_empty():
    assert ui.best_frame([frame(7, 0.1)]) == {**frame(7, 0.1), "rank": 1}
    assert ui.best_frame([]) is None
    assert ui.ranked_selection([]) == []


def test_demo1_verdict_names_frame_219():
    selection = json.loads(DEMO1.read_text(encoding="utf-8"))
    assert selection["selected"][0]["index"] == 0  # frame order: the old, wrong "best"
    found = {"abstained": False, "counts": {"face": 366}, "stats": {"frames_total": 402}}
    _, text = ui.verdict_line(found, ui.best_frame(selection["selected"]))
    assert "best frame #219 (score 0.720)" in text
