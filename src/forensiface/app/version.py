"""Software version for the custody log: git commit and tags, read from the local repository."""

import subprocess
from functools import lru_cache

from forensiface.detect.detector import PROJECT_ROOT

FROZEN = ("selector-v1", "fusion-v1", "confidence-v0")


def _git(*args: str) -> str:
    try:
        done = subprocess.run(["git", "-C", str(PROJECT_ROOT), *args], capture_output=True,
                              text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout.strip() if done.returncode == 0 else ""


@lru_cache(maxsize=1)
def software_version() -> dict:
    """Commit, tags on it, whether the tree has uncommitted changes, and the frozen tags' commits."""
    return {
        "commit": _git("rev-parse", "HEAD") or "unknown",
        "tags": _git("tag", "--points-at", "HEAD").split(),
        "uncommitted_changes": bool(_git("status", "--porcelain")),
        "frozen": {tag: _git("rev-parse", f"{tag}^{{commit}}") or "missing" for tag in FROZEN},
    }
