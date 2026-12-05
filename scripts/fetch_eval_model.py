"""Download glintr100, the second recognition model, which is used only to evaluate.

    python scripts/fetch_eval_model.py

It is the recognition model of InsightFace's antelopev2 pack (ResNet100 trained on Glint360K).
InsightFace's pretrained models are licensed for NON-COMMERCIAL RESEARCH ONLY. models/ is
git-ignored: never commit the file. Prints the URL, size and SHA-256.
"""

import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from forensiface.detect.detector import EVAL_MODEL_PATH
from forensiface.utils.custody import sha256_file

URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/antelopev2.zip"
MEMBER = "antelopev2/glintr100.onnx"
# of the file this project was evaluated with; the release itself publishes no digest
SHA256 = "4ab1d6435d639628a6f3e5008dd4f929edf4c4124b1a7169e1048f9fef534cdf"


def main() -> None:
    if not EVAL_MODEL_PATH.is_file():
        EVAL_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=EVAL_MODEL_PATH.parent) as folder:
            archive = Path(folder) / "antelopev2.zip"
            print(f"downloading {URL} (about 361 MB)", flush=True)
            urllib.request.urlretrieve(URL, archive)
            part = Path(folder) / "model.part"
            # one named member to a fixed path, so the archive cannot choose where it writes
            with zipfile.ZipFile(archive) as packed:
                part.write_bytes(packed.read(MEMBER))
            if sha256_file(part) != SHA256:
                sys.exit("error: the download does not match the expected SHA-256, nothing saved")
            part.replace(EVAL_MODEL_PATH)
    found = sha256_file(EVAL_MODEL_PATH)
    print(f"url    {URL} ({MEMBER})")
    print(f"file   {EVAL_MODEL_PATH}")
    print(f"size   {EVAL_MODEL_PATH.stat().st_size} bytes")
    print(f"sha256 {found}")
    if found != SHA256:
        sys.exit("error: the file does not match the expected SHA-256")


if __name__ == "__main__":
    main()
