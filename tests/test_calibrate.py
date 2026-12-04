import runpy

import numpy as np
from test_reject import face, run

from forensiface.detect.detector import PROJECT_ROOT
from forensiface.select.quality import DEFAULT_GATES
from forensiface.utils.align import ARCFACE_112

SCRIPT = runpy.run_path(str(PROJECT_ROOT / "scripts" / "calibrate_checks.py"))


def test_only_a_threshold_that_rejects_clean_faces_is_loosened():
    tilted = ARCFACE_112 * (80 / 112)
    eyes, mouth = tilted[:2, 1].mean(), tilted[3:5, 1].mean()
    tilted[2, 1] = eyes - 0.1 * (mouth - eyes)
    _, faces = run([[face()], [face(points=tilted)], [face(points=tilted)], [face()]])

    strict = {**DEFAULT_GATES, "max_nose_above_eyes": 0.0}

    chosen = SCRIPT["calibrate"](faces, strict, per_threshold=0.0)
    SCRIPT["recheck"](faces, {**strict, **chosen})

    assert np.isclose(chosen.pop("max_nose_above_eyes"), 0.11, atol=0.011)
    assert chosen == {name: strict[name] for name in chosen}
    assert not any(f["rejected_reason"] for f in faces)
