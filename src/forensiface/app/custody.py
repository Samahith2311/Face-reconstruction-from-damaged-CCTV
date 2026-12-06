"""Append-only case log (JSONL) with a hash chain, and the integrity check.

Every entry holds the SHA-256 of the previous line, so changing, removing or inserting a line in
the middle breaks the chain. Cutting lines off the END cannot be seen from the log alone: keep the
``head`` hash that ``verify`` returns (the report prints it) somewhere separate.
"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from forensiface.app.version import software_version
from forensiface.utils.custody import sha256_file

GENESIS = "0" * 64


def _line_hash(line: str) -> str:
    return hashlib.sha256(line.encode("utf-8")).hexdigest()


class CaseLog:
    """Entries are only ever appended; nothing in this class rewrites or deletes a line."""

    def __init__(self, path: Path | str):
        self.path = Path(path)

    def _lines(self) -> list[str]:
        if not self.path.is_file():
            return []
        return self.path.read_text(encoding="utf-8").splitlines()

    def record(self, step: str, file: Path | str | None = None, role: str = "output",
               parameters: dict | None = None, note: str = "") -> dict:
        """Append one entry. With ``file`` the file is hashed now."""
        lines = self._lines()
        entry = {
            "seq": len(lines) + 1,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "step": step,
            "file": str(Path(file).resolve()) if file else None,
            "sha256": sha256_file(file) if file else None,
            "role": role,
            "parameters": parameters or {},
            "note": note,
            "software": software_version(),
            "prev": _line_hash(lines[-1]) if lines else GENESIS,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, sort_keys=True) + "\n")
        return entry

    def entries(self) -> list[dict]:
        return [json.loads(line) for line in self._lines()]

    def verify(self) -> dict:
        """Re-hash every logged file and check the chain. ``ok`` is False on any problem."""
        problems, previous, checked = [], GENESIS, 0
        lines = self._lines()
        for number, line in enumerate(lines, 1):
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                problems.append(f"entry {number}: not valid JSON (log was edited)")
                previous = _line_hash(line)
                continue
            if entry.get("prev") != previous or entry.get("seq") != number:
                problems.append(f"entry {number}: log chain broken (an entry was changed, "
                                "removed or inserted)")
            previous = _line_hash(line)
            if entry.get("file"):
                checked += 1
                path = Path(entry["file"])
                if not path.is_file():
                    problems.append(f"entry {number}: MISSING {path}")
                elif sha256_file(path) != entry["sha256"]:
                    problems.append(f"entry {number}: MODIFIED {path} (hash differs from the log)")
        return {"ok": not problems, "entries": len(lines), "files_checked": checked,
                "problems": problems, "head": previous}
