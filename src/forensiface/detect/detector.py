"""Face detection and ArcFace embedding behind a small interface.

A detector is anything with ``detect(frame) -> list[Detection]`` and ``info() -> dict``.
InsightFace's public models are licensed for non-commercial research use only.
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_PACK = "buffalo_l"
_CPU = "CPUExecutionProvider"
# a second recognition network, to judge results with one that took no part in selecting
EVAL_MODEL_PATH = PROJECT_ROOT / "models" / "antelopev2" / "glintr100.onnx"


@dataclass
class Detection:
    bbox: np.ndarray  # x1, y1, x2, y2 in pixels
    score: float
    landmarks: np.ndarray  # (5, 2): image-left eye, image-right eye, nose, mouth left, mouth right
    embedding: np.ndarray | None = None  # raw (unnormalised) ArcFace vector, 512 values


class FaceDetector:
    """InsightFace SCRFD detector plus w600k_r50 ArcFace recognition. CUDA, else CPU."""

    def __init__(self, det_thresh: float = 0.5, use_gpu: bool = True, root: Path = PROJECT_ROOT):
        self.det_thresh = det_thresh
        providers = ["CUDAExecutionProvider", _CPU] if use_gpu else [_CPU]
        try:
            self._load(root, providers)
        except Exception as error:  # ORT raises assorted types when CUDA is unusable
            if not use_gpu:
                raise
            print(f"GPU provider failed, falling back to CPU: {error}", file=sys.stderr)
            self._load(root, [_CPU])
        print(f"detector provider: {self.provider}")

    def _load(self, root: Path, providers: list[str]) -> None:
        # imported here so Detection can be used without loading torch or onnxruntime
        import torch  # noqa: F401  (first: loads the CUDA/cuDNN DLLs onnxruntime-gpu needs)
        from insightface.app import FaceAnalysis

        # models land in <root>/models/buffalo_l, which is git-ignored
        self._app = FaceAnalysis(
            name=MODEL_PACK, root=str(root), allowed_modules=["detection", "recognition"],
            providers=providers,
        )
        self._app.prepare(ctx_id=0, det_thresh=self.det_thresh)
        self._app.get(np.zeros((640, 640, 3), np.uint8))  # fail now, not on the first real frame
        # ORT can drop to CPU silently, so report what the session really uses
        self.provider = self._app.det_model.session.get_providers()[0]
        self.model_path = Path(self._app.det_model.model_file)
        self.recognition_path = Path(self._app.models["recognition"].model_file)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        # FaceAnalysis embeds each face from its landmark-aligned 112x112 crop
        return [
            Detection(
                bbox=np.asarray(face.bbox, dtype=float),
                score=float(face.det_score),
                landmarks=np.asarray(face.kps, dtype=float),
                embedding=np.asarray(face.embedding, dtype=float),
            )
            for face in self._app.get(frame)
        ]

    def info(self) -> dict:
        return {
            "name": f"insightface SCRFD ({MODEL_PACK})",
            "provider": self.provider,
            "det_thresh": self.det_thresh,
            "det_size": [list(size) for size in np.atleast_2d(self._app.det_size).tolist()],
            "model_path": str(self.model_path),
            "recognition_model_path": str(self.recognition_path),
        }


class EvalEmbedder:
    """glintr100 (ResNet100, Glint360K). For evaluation only: nothing is selected with it.

    A different network and training set from the selector's w600k_r50, but not fully independent:
    same publisher, same family of losses, same 5-point alignment, overlapping kinds of data.
    """

    def __init__(self, path: Path = EVAL_MODEL_PATH, use_gpu: bool = True):
        if not Path(path).is_file():
            raise FileNotFoundError(
                2, "evaluation model missing; run python scripts/fetch_eval_model.py", str(path))
        import torch  # noqa: F401  (first: loads the CUDA/cuDNN DLLs onnxruntime-gpu needs)
        from insightface.model_zoo import get_model

        self.path = Path(path)
        self._model = get_model(
            str(path), providers=["CUDAExecutionProvider", _CPU] if use_gpu else [_CPU])
        self._model.prepare(ctx_id=0)

    def __call__(self, frame: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
        """Raw embedding of the face at these landmarks, aligned as the selector's model is."""
        from insightface.utils import face_align

        crop = face_align.norm_crop(frame, landmark=np.asarray(landmarks), image_size=112)
        return np.asarray(self._model.get_feat(crop), dtype=float).ravel()
