import runpy

import pytest

from forensiface.detect.detector import PROJECT_ROOT

SCRIPT = runpy.run_path(str(PROJECT_ROOT / "scripts" / "report_selection.py"))


def test_methods_pick_from_one_pool_with_the_same_k_and_gap():
    # truth rises with the frame; the detector score falls with it
    pool = [{"source": i * 10, "det_score": 1 - i / 10, "embed_norm": i / 10, "sim": i / 10}
            for i in range(10)]

    means = SCRIPT["picked_means"](pool, [40, 50], k=2, min_gap=3, model="sim")

    assert means["combined"] == pytest.approx(0.45)
    assert means["det_score"] == pytest.approx(0.05)
    assert means["embed_norm"] == means["oracle"] == pytest.approx(0.85)
    assert means["random"] == pytest.approx(0.45, abs=0.05)


def test_the_minimum_gap_holds_for_the_oracle_too():
    pool = [{"source": s, "det_score": 0.5, "embed_norm": 0.5, "sim": v}
            for s, v in ((0, 0.9), (1, 0.8), (20, 0.1))]

    assert SCRIPT["picked_means"](pool, [0], 2, 3, "sim", draws=2)["oracle"] == pytest.approx(0.5)
