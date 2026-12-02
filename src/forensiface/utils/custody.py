"""Chain-of-custody helpers: file hashes and an append-only JSONL log."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: Path | str) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class CustodyLog:
    """One JSON line per file. Lines are only ever appended.

    This records what was written; it is not tamper-proof (no signing or hash chaining).
    """

    def __init__(self, path: Path | str, step: str):
        self.path = Path(path)
        self.step = step

    def add(self, file: Path | str, role: str = "output") -> None:
        entry = {
            "path": str(Path(file).resolve()),
            "sha256": sha256_file(file),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "step": self.step,
            "role": role,
        }
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")
