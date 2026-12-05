import json
import runpy
from pathlib import Path

import pytest

from forensiface.detect.detector import PROJECT_ROOT

FINAL = runpy.run_path(str(PROJECT_ROOT / "scripts" / "final_test.py"))
TABLES = runpy.run_path(str(PROJECT_ROOT / "scripts" / "make_paper_tables.py"))


def test_final_test_runs_each_step_once_and_skips_abstained_runs(tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    out, calls = tmp_path / "out", []

    def fake(command, check):
        script = Path(command[1]).name
        calls.append(script)
        if script == "run_sweep.py":
            sweep = Path(command[command.index("--out") + 1])
            for preset, abstained in (("medium", False), ("severe", True)):
                folder = sweep / f"v_{preset}_seed42"
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "selection.json").write_text(
                    json.dumps({"abstained": abstained, "selected": [1]}))

    excluded = FINAL["final_test"]([video], ["a"], out, seeds=(42,), run=fake)

    assert excluded == ["a_severe_seed42"]
    assert calls == ["run_sweep.py", "run_fusion.py", "run_fusion_v1.py", "run_confidence.py",
                     "summarize_step4b.py", "summarize_step5.py"]
    assert "a_severe_seed42" in (out / "excluded.txt").read_text()
    done = out / "v0" / "a_medium_seed42"
    done.mkdir(parents=True)
    (done / "summary.json").write_text("{}")
    calls.clear()
    FINAL["final_test"]([video], ["a"], out, seeds=(42,), run=fake)
    assert "run_fusion.py" not in calls


def test_final_test_refuses_bad_inputs(tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    check = FINAL["check_inputs"]

    with pytest.raises(ValueError, match="one label"):
        check([video], ["a", "b"], tmp_path)
    with pytest.raises(ValueError, match="no such video"):
        check([tmp_path / "none.mp4"], ["a"], tmp_path)
    with pytest.raises(ValueError, match="outputs"):
        check([video], ["a"], PROJECT_ROOT / "docs" / "faces")
    check([video], ["a"], PROJECT_ROOT / "outputs" / "final_test")


def test_paper_tables_are_written_and_missing_inputs_named(tmp_path):
    summary = tmp_path / "outputs" / "step5" / "summary"
    summary.mkdir(parents=True)
    (summary / "step5_table.csv").write_text(
        "clip,preset,map,runs,fallback_runs,auroc,spearman,error_top50,error_all\n"
        "clip1,medium,fusion_std,5,4,0.5521,-0.1,9.16,10.61\n")

    written, skipped = TABLES["build"](tmp_path / "outputs", tmp_path / "tables")

    assert written == ["confidence"] and len(skipped) == 5
    tex = (tmp_path / "tables" / "confidence.tex").read_text()
    assert r"fusion\_std & 5 & 4 & 0.552" in tex and r"\end{table}" in tex
    assert TABLES["with_std"]("0.5", "0.1") == "0.500 +- 0.10"
    assert TABLES["with_std"]("0.5", "") == "0.500"
