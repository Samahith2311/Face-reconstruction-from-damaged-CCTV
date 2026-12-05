"""Per-face quality metrics. Each is stored on its own so it can be ablated.

All metrics are in [0, 1]. For ``corruption`` and ``blockiness`` higher means worse; for the rest
higher means better. These are hand-set heuristics, not calibrated measurements.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from forensiface.utils.align import ARCFACE_112

DEFAULT_WEIGHTS = {
    "sharpness": 0.25,
    "face_size": 0.15,
    "det_score": 0.15,
    "frontalness": 0.20,
    "exposure": 0.10,
    "corruption": 0.10,
    # recorded for comparison; weight 0, so they do not change the default score
    # blockiness: in noisy footage stronger JPEG removes noise, so it rises with SSIM
    # (scripts/experiment_blockiness.py)
    "blockiness": 0.0,
    "sharpness_raw": 0.0,
    "embed_norm": 0.0,
}
HIGHER_IS_WORSE = ("corruption", "blockiness")
# A gate of 0 removes a face from selection. The corruption gate falls from 1 to 0 between
# CORRUPTION_GATE_START and max_corruption.
# The rest configure the false-face checks in select/reject.py. They were set from face geometry
# and usual ArcFace similarities, except where a comment says calibrated (one clean clip).
DEFAULT_GATES = {
    "min_det_score": 0.5,
    "min_face_px": 24,
    "max_corruption": 0.40,
    "min_eye_ratio": 0.2,  # eye distance / box width; frontal is about 0.4
    "max_eye_ratio": 0.7,
    # in eye-to-mouth heights, for heads tilted far back; calibrated on clean footage with
    # scripts/calibrate_checks.py
    "max_nose_above_eyes": 0.14,
    "max_centre_jump": 0.5,  # face sizes per frame, from the predicted position
    "max_size_change": 1.5,  # size ratio per frame against the recent median
    # 1st percentile of REAL faces in the seed 42 medium and severe runs of the one clip, using its
    # ground-truth labels (calibrate_checks.py --identity-runs); needs validating on a second clip
    "min_track_cosine": 0.106,
    "merge_cosine": 0.35,  # tracks this similar are one person
    # noise standard deviation of the face crop, in gray levels, above which no face can be there.
    # On the one clip used, faces reached 6.6 and detector hallucinations in noise began at 48.6
    "max_noise_sigma": 25.0,
    # detections this confident count as evidence for which identity to follow; the 2nd
    # percentile of clean-footage scores (calibrate_checks.py)
    "min_evidence_det_score": 0.57,
    # abstain unless this many frames of the identity pass every check, are that confident and
    # score at least min_evidence_score; set by judgement, not calibrated
    "min_evidence_score": 0.3,
    "min_reliable_frames": 3,
}
CORRUPTION_GATE_START = 0.05
GATE_NAMES = ("corruption_gate", "det_gate", "size_gate", "gate")
# Unmapped values behind the metrics, kept for analysis. Not part of the score.
RAW_NAMES = (
    "sharpness_band_energy", "noise_sigma", "embedding_norm", "sharpness_laplacian_var", "face_height_px", "yaw_deg", "pitch_deg", "roll_deg",
    "brightness", "contrast", "block_fraction", "line_fraction", "block_boundary_ratio",
    "noise_sigma_full",
)
CONSTANTS = {
    "sharpness_half_point": 50.0,  # noise-corrected band energy that maps to about 0.5
    "sharpness_raw_half_point": 100.0,  # Laplacian variance that maps to 0.5
    # the estimator under-counts noise that resizing has correlated, so subtract extra
    "noise_subtraction": 2.0,
    "embed_norm_half_point": 20.0,  # ArcFace vector length that maps to 0.5
    "full_face_height_px": 112,
    "yaw_zero_deg": 60.0,
    "pitch_zero_deg": 40.0,
    "roll_zero_deg": 90.0,
    "brightness_ramp": [20, 70, 180, 235],
    "full_contrast_std": 40.0,
    "block_black_max": 10,
    "block_gray_tolerance": 8,
    # a painted block ends in a hard step, a shadow fades out; calibrated on one backlit clean clip
    "block_edge_step": 12,
    "block_edge_fraction": 0.6,
    "crack_blackhat_min": 30,
    "crack_noise_factor": 3.0,  # black-hat threshold in noise standard deviations, if higher
    "crack_max_candidates": 0.18,  # more dark detail than this is texture or noise, not cracks
    "crack_min_length_px": 20,  # or an eighth of the box width, if longer
    "raw_crack_blackhat_min": 40,  # the earlier detector, for sharpness_raw only
}


def _nose_ratio(points: np.ndarray) -> tuple[float, float, float]:
    """(roll degrees, sideways nose offset, nose height between eye line and mouth line)."""
    left_eye, right_eye = points[0], points[1]
    eye_vector = right_eye - left_eye
    roll = float(np.arctan2(eye_vector[1], eye_vector[0]))
    cos, sin = np.cos(roll), np.sin(roll)
    level = (points - (left_eye + right_eye) / 2) @ np.array([[cos, -sin], [sin, cos]])
    half_eyes = np.linalg.norm(eye_vector) / 2
    mouth = (level[3] + level[4]) / 2
    if half_eyes < 1e-6 or mouth[1] < 1e-6:  # degenerate landmarks
        return float(np.degrees(roll)), np.inf, np.inf
    offset = (level[2, 0] - mouth[0] / 2) / half_eyes
    return float(np.degrees(roll)), float(offset), float(level[2, 1] / mouth[1])


_NEUTRAL_NOSE_HEIGHT = _nose_ratio(ARCFACE_112)[2]


def head_pose(landmarks: np.ndarray) -> tuple[float, float, float]:
    """Rough (yaw, pitch, roll) in degrees from 5 landmarks. Positive pitch is chin down.

    Yaw and pitch are 2D proxies, good for ranking frames, not for reporting angles.
    """
    roll, offset, height = _nose_ratio(np.asarray(landmarks, dtype=float))
    if not np.isfinite(height):
        return 90.0, 90.0, roll
    yaw = float(np.degrees(np.arcsin(np.clip(offset, -1, 1))))
    pitch = float(np.clip((height - _NEUTRAL_NOSE_HEIGHT) * 100, -90, 90))
    return yaw, pitch, roll


def crop_box(shape: tuple, bbox) -> tuple[int, int, int, int]:
    """Clip a float bbox to the frame as integer (x1, y1, x2, y2)."""
    height, width = shape[:2]
    x1, y1 = max(0, int(bbox[0])), max(0, int(bbox[1]))
    x2, y2 = min(width, int(np.ceil(bbox[2]))), min(height, int(np.ceil(bbox[3])))
    return x1, y1, max(x1, x2), max(y1, y2)


def laplacian_variance(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


_NOISE_KERNEL = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32)


def noise_sigma(values: np.ndarray) -> float:
    """Noise standard deviation from the median absolute Laplacian, which ignores sparse edges.

    ``values`` are Laplacian responses (kernel above). For white noise their spread is
    sqrt(20) * sigma.
    """
    return float(np.median(np.abs(values)) / (0.6745 * np.sqrt(20)))


def _band(gray: np.ndarray) -> np.ndarray:
    """Mid frequencies of a lightly denoised image: median, then difference of Gaussians."""
    clean = cv2.medianBlur(gray, 3).astype(np.float32)
    return cv2.GaussianBlur(clean, (0, 0), 0.8) - cv2.GaussianBlur(clean, (0, 0), 2.0)


# band energy that white noise of sigma 1 leaves behind, measured once with a fixed seed
_BAND_NOISE_GAIN = float(_band(
    np.random.default_rng(0).normal(128, 10, (512, 512)).clip(0, 255).round().astype(np.uint8)
).var()) / 100


def _face_112(gray: np.ndarray, damaged: np.ndarray, margin: int) -> tuple[np.ndarray, np.ndarray]:
    """The face at a fixed size, so big and small faces compare, and its undamaged pixels."""
    small = cv2.resize(gray, (112, 112), interpolation=cv2.INTER_AREA)
    # leave out damaged pixels, or the hard edges of blocks and cracks would count as detail
    skip = cv2.resize(damaged.astype(np.uint8), (112, 112), interpolation=cv2.INTER_NEAREST)
    return small, cv2.dilate(skip, np.ones((margin, margin), np.uint8)) == 0


def _sharpness(gray: np.ndarray, damaged: np.ndarray) -> tuple[float, float, float]:
    """(score, band energy, noise sigma). Energy expected from the noise is subtracted."""
    small, keep = _face_112(gray, damaged, 13)  # the band filter reaches 6 pixels
    if keep.sum() < 112:
        return 0.0, 0.0, 0.0
    energy = float(_band(small)[keep].var())
    sigma = noise_sigma(cv2.filter2D(small.astype(np.float32), -1, _NOISE_KERNEL)[keep])
    noise = CONSTANTS["noise_subtraction"] * _BAND_NOISE_GAIN * sigma**2
    signal = max(energy - noise, 0.0)
    return signal / (signal + noise + CONSTANTS["sharpness_half_point"]), energy, sigma


def _sharpness_raw(gray: np.ndarray, damaged: np.ndarray) -> float:
    """The earlier metric: Laplacian variance after a median filter. Noise still raises it."""
    small, keep = _face_112(gray, damaged, 5)
    small = cv2.medianBlur(small, 3)
    return float(cv2.Laplacian(small, cv2.CV_64F)[keep].var()) if keep.sum() >= 112 else 0.0


def _block_mask(crop: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """Flat, colourless, near-black or mid-gray areas with hard borders: lost macroblocks.

    Deep shadow is also flat and near-black, but its border is mostly a soft one.
    """
    spread = crop.max(axis=2).astype(int) - crop.min(axis=2)
    level = gray.astype(int)
    pure = (spread <= 12) & (
        (level <= CONSTANTS["block_black_max"])
        | (np.abs(level - 128) <= CONSTANTS["block_gray_tolerance"])
    )
    values = gray.astype(np.float32)
    mean = cv2.blur(values, (5, 5))
    flat = cv2.blur(values * values, (5, 5)) - mean * mean < 16
    kernel = np.ones((5, 5), np.uint8)
    core = (pure & flat).astype(np.uint8)
    mask = cv2.dilate(core, kernel) & pure.astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    return _hard_edged(gray, mask)


def _hard_edged(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The connected areas of ``mask`` whose surroundings differ sharply along most of the border."""
    count, labels = cv2.connectedComponents(mask)
    values = gray.astype(np.float32)
    kept = np.zeros_like(mask)
    for label in range(1, count):
        area = labels == label
        ring = (cv2.dilate(area.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=3) > 0) & (
            mask == 0)
        if not ring.any():
            continue
        steps = np.abs(values[ring] - np.median(values[area]))
        if (steps >= CONSTANTS["block_edge_step"]).mean() >= CONSTANTS["block_edge_fraction"]:
            kept[area] = 1
    return kept


def _line_mask(gray: np.ndarray, blocks: np.ndarray) -> np.ndarray:
    """Thin, long, connected, roughly straight dark lines (cracks) and the pixels beside them.

    A 5x5 black-hat answers only to dark structures thinner than about 5 pixels, so thick glasses
    frames and eyebrows mostly do not. Noise does too, so the threshold rises with the estimated
    noise, and if the candidates still cover more than ``crack_max_candidates`` of the crop none
    are counted: noise and fine texture are dense, cracks are sparse. Of the rest, only connected
    components as long as the minimum length are searched for straight runs of that length.
    Thin wire glasses can still trigger it, and cracks on a very noisy crop are missed.
    """
    # no smoothing first: it would erase a 1-2 pixel crack
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    sigma = noise_sigma(cv2.filter2D(gray.astype(np.float32), -1, _NOISE_KERNEL))
    threshold = max(CONSTANTS["crack_blackhat_min"], CONSTANTS["crack_noise_factor"] * sigma)
    dark = (cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel) > threshold).astype(np.uint8)
    dark &= 1 - cv2.dilate(blocks, np.ones((7, 7), np.uint8))
    mask = np.zeros_like(dark)
    if dark.mean() > CONSTANTS["crack_max_candidates"]:
        return mask
    length = max(CONSTANTS["crack_min_length_px"], gray.shape[1] // 8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    long_enough = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) >= length
    long_enough[0] = False  # the background
    dark = long_enough[labels].astype(np.uint8)
    lines = cv2.HoughLinesP(
        dark * 255, 1, np.pi / 180, threshold=max(15, length // 2),
        minLineLength=length, maxLineGap=3,
    )
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            cv2.line(mask, (int(x1), int(y1)), (int(x2), int(y2)), 1, 5)
    return mask & cv2.dilate(dark, np.ones((5, 5), np.uint8))


def _raw_line_mask(gray: np.ndarray, blocks: np.ndarray) -> np.ndarray:
    """The earlier crack detector, kept only so that ``sharpness_raw`` stays the old metric."""
    smooth = cv2.medianBlur(gray, 3)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    dark = (cv2.morphologyEx(smooth, cv2.MORPH_BLACKHAT, kernel)
            > CONSTANTS["raw_crack_blackhat_min"])
    dark = dark.astype(np.uint8) & (1 - cv2.dilate(blocks, np.ones((7, 7), np.uint8)))
    mask = np.zeros_like(dark)
    width = gray.shape[1]
    lines = cv2.HoughLinesP(
        dark * 255, 1, np.pi / 180, threshold=max(10, width // 8),
        minLineLength=max(10, width // 4), maxLineGap=2,
    )
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            cv2.line(mask, (int(x1), int(y1)), (int(x2), int(y2)), 1, 3)
    return mask & cv2.dilate(dark, np.ones((3, 3), np.uint8))


def _boundary_ratio(gray: np.ndarray, x0: int, y0: int) -> float:
    """Mean pixel step across the frame's 8x8 JPEG grid divided by the step inside blocks."""
    values = gray.astype(np.float32)
    across, inside = [], []
    for axis, origin in ((1, x0), (0, y0)):
        steps = np.abs(np.diff(values, axis=axis))
        on_grid = (origin + np.arange(steps.shape[axis]) + 1) % 8 == 0
        if on_grid.any() and not on_grid.all():
            across.append(float(np.compress(on_grid, steps, axis=axis).mean()))
            inside.append(float(np.compress(~on_grid, steps, axis=axis).mean()))
    if not across:
        return 1.0
    return (float(np.mean(across)) + 0.5) / (float(np.mean(inside)) + 0.5)


def quality_metrics(frame: np.ndarray, bbox, score: float, landmarks, embedding=None) -> dict:
    """All metrics and raw values for one detected face in a BGR frame."""
    x1, y1, x2, y2 = crop_box(frame.shape, bbox)
    height_px = float(bbox[3] - bbox[1])
    yaw, pitch, roll = head_pose(landmarks)
    result = dict.fromkeys((*DEFAULT_WEIGHTS, *RAW_NAMES), 0.0)
    norm = 0.0 if embedding is None else float(np.linalg.norm(embedding))
    result.update(
        embed_norm=norm / (norm + CONSTANTS["embed_norm_half_point"]),
        embedding_norm=norm,
        face_size=float(np.clip(height_px / CONSTANTS["full_face_height_px"], 0, 1)),
        det_score=float(np.clip(score, 0, 1)),
        frontalness=float(
            np.clip(1 - abs(yaw) / CONSTANTS["yaw_zero_deg"], 0, 1)
            * np.clip(1 - abs(pitch) / CONSTANTS["pitch_zero_deg"], 0, 1)
            * np.clip(1 - abs(roll) / CONSTANTS["roll_zero_deg"], 0, 1)
        ),
        face_height_px=height_px, yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll,
    )
    if x2 - x1 < 8 or y2 - y1 < 8:  # nothing usable inside the frame
        result.update(corruption=1.0, blockiness=1.0)
        return result

    crop = frame[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    brightness, contrast = float(gray.mean()), float(gray.std())
    blocks = _block_mask(crop, gray)
    lines = _line_mask(gray, blocks)
    sharp, energy, sigma = _sharpness(gray, blocks | lines)
    raw = _sharpness_raw(gray, blocks | _raw_line_mask(gray, blocks))
    ratio = _boundary_ratio(gray, x1, y1)
    # at the crop's own size: shrinking to 112 averages the noise away
    full_sigma = noise_sigma(cv2.filter2D(gray.astype(np.float32), -1, _NOISE_KERNEL))
    result.update(
        sharpness=sharp,
        sharpness_raw=raw / (raw + CONSTANTS["sharpness_raw_half_point"]),
        sharpness_band_energy=energy,
        noise_sigma=sigma,
        exposure=float(
            np.interp(brightness, CONSTANTS["brightness_ramp"], [0, 1, 1, 0])
            * min(contrast / CONSTANTS["full_contrast_std"], 1)
        ),
        corruption=float((blocks | lines).mean()),
        blockiness=float(np.clip(ratio - 1, 0, 1)),
        sharpness_laplacian_var=raw, brightness=brightness, contrast=contrast,
        block_fraction=float(blocks.mean()), line_fraction=float(lines.mean()),
        block_boundary_ratio=ratio, noise_sigma_full=full_sigma,
    )
    return result


def weighted_sum(metrics: dict, weights: dict = DEFAULT_WEIGHTS) -> float:
    """Weighted sum of the metrics, with the higher-is-worse ones inverted."""
    unknown = set(weights) - set(DEFAULT_WEIGHTS)
    if unknown:
        raise ValueError(f"unknown metric(s) in weights: {sorted(unknown)}")
    return float(sum(
        weight * (1 - metrics[name] if name in HIGHER_IS_WORSE else metrics[name])
        for name, weight in weights.items()
    ))


def gate_values(metrics: dict, gates: dict = DEFAULT_GATES) -> dict:
    """The three gates and their product, each in [0, 1]."""
    limit = gates["max_corruption"]
    corruption = (limit - metrics["corruption"]) / (limit - CORRUPTION_GATE_START)
    values = {
        "corruption_gate": float(np.clip(corruption, 0, 1)),
        "det_gate": float(metrics["det_score"] >= gates["min_det_score"]),
        "size_gate": float(metrics["face_height_px"] >= gates["min_face_px"]),
    }
    values["gate"] = values["corruption_gate"] * values["det_gate"] * values["size_gate"]
    return values


def combined_score(
    metrics: dict, weights: dict = DEFAULT_WEIGHTS, gates: dict = DEFAULT_GATES
) -> float:
    """Quality: the weighted sum multiplied by the gate."""
    return weighted_sum(metrics, weights) * gate_values(metrics, gates)["gate"]


def load_settings(config=None, weights_text: str | None = None, **thresholds) -> tuple[dict, dict]:
    """(weights, gates): defaults, then the YAML or JSON ``config`` file, then command-line values.

    ``weights_text`` is "name=value,name=value". Thresholds given as None are ignored.
    Raises ValueError for unknown names and out-of-range values.
    """
    from_file = {}
    if config:
        text = Path(config).read_text(encoding="utf-8")
        try:
            is_json = Path(config).suffix.lower() == ".json"
            from_file = (json.loads(text) if is_json else yaml.safe_load(text)) or {}
        except yaml.YAMLError as error:
            raise ValueError(f"{config}: {error}") from error
    if not isinstance(from_file, dict) or not isinstance(from_file.get("weights", {}), dict):
        raise ValueError(f"{config}: expected a mapping, with weights as a nested mapping")

    cli_weights = {}
    for item in weights_text.split(",") if weights_text else []:
        name, separator, value = item.partition("=")
        if not separator:
            raise ValueError(f"weights must look like name=value, got {item!r}")
        cli_weights[name.strip()] = float(value)

    weights = {**DEFAULT_WEIGHTS, **from_file.pop("weights", {}), **cli_weights}
    given = {name: value for name, value in thresholds.items() if value is not None}
    gates = {**DEFAULT_GATES, **from_file, **given}
    for values, allowed in ((weights, DEFAULT_WEIGHTS), (gates, DEFAULT_GATES)):
        unknown = set(values) - set(allowed)
        if unknown:
            raise ValueError(f"unknown setting(s): {sorted(map(str, unknown))}")
        for name, value in values.items():
            number = isinstance(value, (int, float)) and not isinstance(value, bool)
            if not (number and np.isfinite(value) and value >= 0):
                raise ValueError(f"{name} must be a number >= 0, got {value!r}")
    if gates["min_det_score"] > 1:
        raise ValueError("min_det_score must be at most 1")
    if not CORRUPTION_GATE_START < gates["max_corruption"] <= 1:
        raise ValueError(f"max_corruption must be above {CORRUPTION_GATE_START} and at most 1")
    if gates["min_eye_ratio"] >= gates["max_eye_ratio"]:
        raise ValueError("min_eye_ratio must be below max_eye_ratio")
    if gates["max_size_change"] < 1:
        raise ValueError("max_size_change must be at least 1")
    for name in ("min_track_cosine", "merge_cosine", "min_evidence_det_score",
                 "min_evidence_score"):
        if gates[name] > 1:
            raise ValueError(f"{name} must be at most 1")
    return weights, gates
