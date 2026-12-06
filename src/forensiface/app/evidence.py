"""Evidence intake: copy the video into evidence/<case>/ read-only and record its hash.

The original is only ever read. The copy is made once; an existing evidence file is never replaced.
"""

import hashlib
import os
import re
import shutil
import stat
from pathlib import Path

from forensiface.app.custody import CaseLog
from forensiface.detect.detector import PROJECT_ROOT
from forensiface.utils.custody import sha256_file

CASE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def case_dirs(case_id: str, root: Path = PROJECT_ROOT) -> tuple[Path, Path]:
    """(evidence folder, work folder with outputs and the custody log) of a case."""
    if not CASE_ID.match(case_id):
        raise ValueError("case ID: use letters, digits, '_', '-' and '.', at most 64 characters")
    return Path(root) / "evidence" / case_id, Path(root) / "outputs" / "cases" / case_id


def _open_case(log: CaseLog, case_id: str, examiner: str, notes: str) -> None:
    if not log.path.is_file():
        log.record("case_opened", parameters={"case_id": case_id, "examiner": examiner,
                                              "notes": notes})


def _destination(case_id: str, name: str, root: Path) -> tuple[Path, CaseLog]:
    evidence, work = case_dirs(case_id, root)
    dest = evidence / Path(name).name
    if dest.exists():
        raise FileExistsError(f"{dest} already exists; evidence is never overwritten")
    evidence.mkdir(parents=True, exist_ok=True)
    return dest, CaseLog(work / "custody_log.jsonl")


def _finish(dest: Path, log: CaseLog, source: str, source_hash: str, case_id: str, examiner: str,
            notes: str) -> dict:
    os.chmod(dest, stat.S_IREAD)  # read-only copy
    copy_hash = sha256_file(dest)
    if copy_hash != source_hash:
        os.chmod(dest, stat.S_IWRITE)
        dest.unlink()
        raise OSError("the evidence copy does not match the source; the copy was removed")
    _open_case(log, case_id, examiner, notes)
    log.record("ingest", dest, role="evidence_copy",
               parameters={"source": source, "source_sha256": source_hash, "read_only": True})
    return {"path": dest, "sha256": copy_hash, "log": log.path}


def ingest_file(source: Path | str, case_id: str, examiner: str, notes: str = "",
                root: Path = PROJECT_ROOT) -> dict:
    """Copy a video on disk. The source is hashed before and after to show it was not touched."""
    source = Path(source)
    dest, log = _destination(case_id, source.name, root)
    before = sha256_file(source)
    shutil.copyfile(source, dest)
    result = _finish(dest, log, str(source.resolve()), before, case_id, examiner, notes)
    if sha256_file(source) != before:
        raise OSError("the source file changed while it was being copied")
    return result


def ingest_bytes(data: bytes, name: str, case_id: str, examiner: str, notes: str = "",
                 root: Path = PROJECT_ROOT) -> dict:
    """Store an upload (the browser keeps no path, so the source hash is that of the bytes)."""
    dest, log = _destination(case_id, name, root)
    dest.write_bytes(data)
    return _finish(dest, log, f"upload:{Path(name).name}", hashlib.sha256(data).hexdigest(),
                   case_id, examiner, notes)
