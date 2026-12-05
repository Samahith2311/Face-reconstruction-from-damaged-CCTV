"""Fetch the restoration code and weights into third_party/ and models/ (both git-ignored).

    python scripts/download_models.py

Prints URL, size and SHA-256 of every weight file and the commit of every repository. A file whose
hash differs from the recorded one is not kept. Never commit any of it.

Licences: CodeFormer S-Lab License 1.0 (NON-COMMERCIAL). GFPGAN Apache-2.0 except the third-party
components its LICENSE lists. AlexNet weights come from torchvision.
The recognition model for evaluation has its own script, fetch_eval_model.py.
"""

import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

from forensiface.restore.official import REPOS, THIRD_PARTY, WEIGHTS
from forensiface.utils.custody import sha256_file


def fetch_repo(name: str, url: str, commit: str) -> None:
    folder = THIRD_PARTY / name
    if not folder.is_dir():
        folder.mkdir(parents=True)
        for command in (["init", "-q"], ["fetch", "-q", "--depth", "1", url, commit],
                        ["checkout", "-q", "FETCH_HEAD"]):
            subprocess.run(["git", "-C", str(folder), *command], check=True)
    head = subprocess.run(["git", "-C", str(folder), "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()
    print(f"{name}\n  url    {url}\n  commit {head}")
    if head != commit:
        sys.exit(f"error: {folder} is not at the expected commit {commit}")


def fetch_weights(path: Path, url: str, expected: str) -> None:
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as folder:
            part = Path(folder) / path.name
            print(f"downloading {url}", flush=True)
            urllib.request.urlretrieve(url, part)
            if sha256_file(part) != expected:
                sys.exit(f"error: {url} does not match the expected SHA-256, nothing saved")
            part.replace(path)
    found = sha256_file(path)
    print(f"{path.name}\n  url    {url}\n  size   {path.stat().st_size} bytes\n  sha256 {found}")
    if found != expected:
        sys.exit(f"error: {path} does not match the expected SHA-256")


def main() -> None:
    for name, (url, commit) in REPOS.items():
        fetch_repo(name, url, commit)
    for path, url, expected in WEIGHTS.values():
        fetch_weights(path, url, expected)


if __name__ == "__main__":
    main()
