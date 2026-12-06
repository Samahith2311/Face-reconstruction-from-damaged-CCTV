import csv
import json
import runpy

import numpy as np

from forensiface.detect.detector import PROJECT_ROOT

S = runpy.run_path(str(PROJECT_ROOT / "scripts" / "score_final.py"))
P = S["PRIMARY"]


def run(subject, preset="medium", seed=42, fused=0.5, anchor=0.5, denoised=0.5, restorer=0.3,
        auroc=0.7):
    ids = {"bicubic_128": anchor, "fused_v1": fused, "denoised_anchor": denoised,
           **dict.fromkeys(S["RESTORERS"], restorer)}
    return {"name": f"{subject}_{preset}_{seed}", "subject": subject, "preset": preset,
            "seed": seed, "auroc": {"restorer_disagreement": auroc, "combined": 0.6},
            "id": {m: {P: v, S["SECONDARY"]: v} for m, v in ids.items()}}


def criteria(runs):
    return {n: (ok, d) for n, ok, d in S["identity_criteria"](runs, P)}


def test_f1_known_gain_and_few_subject_warning():
    runs = [run(s, seed=i, fused=0.55) for s in "abcd" for i in range(5)]
    ok, detail = criteria(runs)["F1"]
    assert ok and "+0.050" in detail and "very wide" not in detail
    assert not criteria([run(s, seed=i, fused=0.51) for s in "abcd" for i in range(5)])["F1"][0]
    assert "very wide" in criteria(runs[:10])["F1"][1]  # two subjects


def test_f1_interval_must_exclude_zero():
    # one subject gains, one loses: the mean clears 0.03 but the interval reaches below 0
    runs = [run("a", seed=i, fused=0.8) for i in range(5)] + \
        [run("b", seed=i, fused=0.45) for i in range(5)]
    low, high = S["bootstrap_ci"](runs, "fused_v1", "bicubic_128", P)
    assert low < 0 < high
    assert not criteria(runs)["F1"][0]
    assert S["bootstrap_ci"](runs, "fused_v1", "bicubic_128", P) == (low, high)  # fixed seed


def test_f2_harm_rate_limit():
    def many(bad):
        return [run("a", seed=i, fused=0.43 if i < bad else 0.5) for i in range(20)]
    assert not criteria(many(4))["F2"][0]   # 20%
    assert criteria(many(3))["F2"][0]       # 15%, allowed


def test_f3_and_r1():
    assert criteria([run("a", fused=0.6, denoised=0.5)])["F3"][0]
    assert not criteria([run("a", fused=0.5, denoised=0.6)])["F3"][0]
    assert criteria([run("a", anchor=0.5, restorer=0.4)])["R1"][0]
    assert not criteria([run("a", anchor=0.5, restorer=0.5)])["R1"][0]  # not lower


def test_c1_needs_both_presets():
    both = [run("a", preset=p, auroc=0.7) for p in ("medium", "severe")]
    assert S["c1"](both)[0]
    assert not S["c1"]([both[0], run("a", preset="severe", auroc=0.6)])[0]
    assert not S["c1"]([both[0]])[0]  # no severe runs


def unit(v):
    return v / np.linalg.norm(v)


def test_r2_threshold_and_rates_with_known_structure():
    rng, basis = np.random.default_rng(0), np.eye(8)
    subjects = [s for s in "abc" for _ in range(4)]
    centre = {s: basis["abc".index(s)] for s in "abc"}
    clean = [unit(centre[s] + rng.normal(0, 0.05, 8)) for s in subjects]
    swap = {"a": "b", "b": "c", "c": "a"}
    outputs = {"good": [centre[s] for s in subjects],
               "wrong_person": [centre[swap[s]] for s in subjects],
               "no_face": [None] * len(subjects)}
    result = S["r2"](subjects, clean, outputs)
    assert result["subjects"] == 3 and result["pairs"] == 48 and result["threshold"] < 0.5
    assert result["rows"]["good"] == (0.0, 1.0, 12)
    assert result["rows"]["wrong_person"] == (1.0, 0.0, 12)
    assert result["rows"]["no_face"] == (0.0, 0.0, 0)


def test_r2_not_testable_with_one_subject():
    vector = unit(np.ones(8))
    assert S["r2"](["a", "a"], [vector, vector], {"m": [vector, vector]}) is None


def write_run(test, name, rows, scores=None):
    folder = test / "v1" / name
    folder.mkdir(parents=True)
    fields = ("clip", "preset", "seed", "k", "method", P, "identity_w600k", "reference_found")
    with open(folder / "metrics.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)
    if scores:
        (test / "confidence" / name).mkdir(parents=True)
        (test / "confidence" / name / "scores.json").write_text(json.dumps(scores))


def rows(reference, values):
    return [{"clip": "x", "preset": "medium", "seed": 42, "k": k, "method": m,
             P: values.get(m, ""), "identity_w600k": values.get(m, ""),
             "reference_found": reference} for m, k in S["WANTED"].items()]


def test_load_runs_counts_no_face_as_zero_and_no_reference_as_unscored(tmp_path):
    values = {m: 0.5 for m in S["WANTED"]} | {"gfpgan_v1.4": ""}  # restorer found no face
    write_run(tmp_path, "x_medium_seed42", rows(1, values),
              {"scores": {"restorer_disagreement": {"auroc": 0.7}}})
    write_run(tmp_path, "x_medium_seed43", rows(0, {}))
    runs, unscored = S["load_runs"](tmp_path)
    assert unscored == ["x_medium_seed43"] and len(runs) == 1
    assert runs[0]["id"]["gfpgan_v1.4"][P] == 0.0 and runs[0]["id"]["fused_v1"][P] == 0.5
    assert runs[0]["auroc"] == {"restorer_disagreement": 0.7}
