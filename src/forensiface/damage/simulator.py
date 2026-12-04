"""Seeded, reproducible CCTV damage simulator.

Per-frame order: downscale, blur, noise, JPEG, cracked-lens overlay (drawn on top so it stays
visible), macroblock occlusion, destruction ending. Dropped frames are skipped entirely.
"""

import json
from pathlib import Path

import cv2
import numpy as np

from forensiface.utils.custody import sha256_file
from forensiface.utils.io import open_writer, read_frames, save_png, video_info

# Every degradation and its parameters. The position in this dict seeds that stage's random
# stream, so append new stages at the end to keep old seeds reproducible.
DEFAULTS: dict[str, dict] = {
    "cracks": {"impacts": 1},
    "gaussian_blur": {"sigma": 1.5},
    "motion_blur": {"max_length": 15},
    "downscale": {"factor": 4},
    "gaussian_noise": {"sigma": 15.0},
    "salt_pepper": {"amount": 0.02},
    "jpeg": {"quality": [10, 25]},
    "occlusion": {"probability": 0.3, "max_blocks": 6, "max_size": 0.15},
    "destruction": {"fraction": 0.25, "black_fraction": 0.25},
    "frame_drop": {"probability": 0.1},
}
_STAGE = {name: i for i, name in enumerate(DEFAULTS)}

PRESETS: dict[str, dict] = {
    "light": {
        "downscale": {"factor": 2},
        "gaussian_blur": {"sigma": 0.6},
        "gaussian_noise": {"sigma": 4.0},
        "jpeg": {"quality": [30, 40]},
    },
    "medium": {
        "downscale": {"factor": 4},
        "gaussian_blur": {"sigma": 1.0},
        "motion_blur": {"max_length": 7},
        "gaussian_noise": {"sigma": 8.0},
        "salt_pepper": {"amount": 0.005},
        "jpeg": {"quality": [20, 35]},
        "occlusion": {"probability": 0.1, "max_blocks": 3, "max_size": 0.1},
        "frame_drop": {"probability": 0.05},
    },
    "severe": {name: params for name, params in DEFAULTS.items() if name != "destruction"},
    "destroyed": {
        **DEFAULTS,
        "downscale": {"factor": 8},
        "cracks": {"impacts": 2},
        "destruction": {"fraction": 0.3, "black_fraction": 0.25},
    },
}

_MACROBLOCK = 16


class CCTVDamageSimulator:
    """Apply individually toggleable degradations to video frames.

    ``config`` maps a degradation name to its parameters. A missing name or ``None`` turns that
    degradation off; ``{}`` turns it on with the defaults. Randomness depends only on
    (seed, degradation, frame index), so toggling one stage never changes another.
    """

    def __init__(self, config: dict, seed: int = 0):
        if seed < 0:
            raise ValueError("seed must be >= 0")
        unknown = set(config) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown degradation(s): {sorted(unknown)}")
        self.seed = seed
        self.config: dict[str, dict] = {}
        for name, params in config.items():
            if params is None:
                continue
            bad = set(params) - set(DEFAULTS[name])
            if bad:
                raise ValueError(f"unknown parameter(s) for {name}: {sorted(bad)}")
            self.config[name] = {**DEFAULTS[name], **params}
        self._cracks: dict[tuple[int, int], list] = {}

    @classmethod
    def from_preset(cls, preset: str, seed: int = 0, **overrides) -> "CCTVDamageSimulator":
        """Build from a preset. Keyword overrides replace a stage; ``name=None`` disables it."""
        if preset not in PRESETS:
            raise ValueError(f"unknown preset {preset!r}, choose from {list(PRESETS)}")
        return cls({**PRESETS[preset], **overrides}, seed)

    def _rng(self, stage: str, index: int = 0) -> np.random.Generator:
        return np.random.default_rng([self.seed, _STAGE[stage], index])

    def apply(self, frame: np.ndarray, index: int, total: int) -> tuple[np.ndarray | None, dict]:
        """Damage frame ``index`` of ``total``.

        Returns (damaged frame, random values used). The frame is ``None`` if it was dropped.
        """
        cfg = self.config
        record: dict = {}
        if self._dropped(index, total):
            return None, record

        out = frame.copy()
        height, width = out.shape[:2]

        if "downscale" in cfg:
            factor = cfg["downscale"]["factor"]
            small = cv2.resize(
                out, (max(1, width // factor), max(1, height // factor)),
                interpolation=cv2.INTER_AREA,
            )
            out = cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)

        if "gaussian_blur" in cfg:
            out = cv2.GaussianBlur(out, (0, 0), cfg["gaussian_blur"]["sigma"])

        if "motion_blur" in cfg:
            rng = self._rng("motion_blur", index)
            max_length = cfg["motion_blur"]["max_length"]
            length = int(rng.integers(3, max(3, max_length) + 1))
            angle = float(rng.uniform(0, 180))
            out = cv2.filter2D(out, -1, _motion_kernel(length, angle))
            record["motion_blur"] = {"length": length, "angle": angle}

        if "gaussian_noise" in cfg:
            rng = self._rng("gaussian_noise", index)
            out = _add_noise(out, cfg["gaussian_noise"]["sigma"], rng)

        if "salt_pepper" in cfg:
            rng = self._rng("salt_pepper", index)
            _salt_pepper(out, cfg["salt_pepper"]["amount"], rng)

        if "jpeg" in cfg:
            low, high = cfg["jpeg"]["quality"]
            quality = int(self._rng("jpeg", index).integers(low, high + 1))
            ok, buffer = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, quality])
            if not ok:
                raise OSError("JPEG encoding failed")
            out = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
            record["jpeg"] = {"quality": quality}

        if "cracks" in cfg:
            _draw_cracks(out, self.crack_lines(width, height))

        if "occlusion" in cfg:
            p = cfg["occlusion"]
            rng = self._rng("occlusion", index)
            if rng.random() < p["probability"]:
                count = int(rng.integers(1, p["max_blocks"] + 1))
                record["occlusion"] = {"blocks": _add_blocks(out, count, p["max_size"], rng)}

        if "destruction" in cfg:
            out = self._destroy(out, index, total, record)

        return out, record

    def _dropped(self, index: int, total: int) -> bool:
        if "frame_drop" not in self.config:
            return False
        # Keep the first frame (output is never empty) and the final black frame.
        if index == 0 or ("destruction" in self.config and index == total - 1):
            return False
        probability = self.config["frame_drop"]["probability"]
        return bool(self._rng("frame_drop", index).random() < probability)

    def _destroy(self, frame: np.ndarray, index: int, total: int, record: dict) -> np.ndarray:
        p = self.config["destruction"]
        tail = max(1, round(p["fraction"] * total))
        black = max(1, round(p["black_fraction"] * tail))
        start, black_start = total - tail, total - black
        if index < start:
            return frame
        if index >= black_start:
            record["destruction"] = {"severity": 1.0, "black": True}
            return np.zeros_like(frame)

        severity = (index - start + 1) / (black_start - start)
        rng = self._rng("destruction", index)
        out = _add_noise(frame, 80 * severity, rng)
        _salt_pepper(out, 0.25 * severity, rng)
        blocks = _add_blocks(out, round(25 * severity), 0.25, rng)
        record["destruction"] = {"severity": severity, "black": False, "blocks": blocks}
        return out

    def crack_lines(self, width: int, height: int) -> list:
        """Crack polylines for this frame size: fixed for the whole clip, like a broken lens."""
        if "cracks" not in self.config:
            return []
        if (width, height) not in self._cracks:
            rng = self._rng("cracks")
            step = float(np.hypot(width, height)) * 0.06
            lines: list = []
            for _ in range(self.config["cracks"]["impacts"]):
                origin = rng.uniform(0.2, 0.8, 2) * (width, height)
                rays = int(rng.integers(6, 11))
                for ray in range(rays):
                    angle = 2 * np.pi * (ray + rng.uniform(-0.3, 0.3)) / rays
                    _grow_crack(lines, origin, angle, int(rng.integers(5, 14)), step, rng, depth=2)
            self._cracks[(width, height)] = lines
        return self._cracks[(width, height)]


def _grow_crack(lines, start, angle, segments, step, rng, depth):
    """Append a jagged random-walk polyline, spawning side branches along the way."""
    point = np.asarray(start, dtype=float)
    line = [point.round().astype(int).tolist()]
    for i in range(segments):
        angle += rng.normal(0, 0.25)
        point = point + step * rng.uniform(0.4, 1.0) * np.array([np.cos(angle), np.sin(angle)])
        line.append(point.round().astype(int).tolist())
        if depth > 0 and rng.random() < 0.2:
            turn = rng.choice([-1, 1]) * rng.uniform(0.4, 1.2)
            _grow_crack(lines, point, angle + turn, (segments - i) // 2 + 1, step * 0.7, rng,
                        depth - 1)
    lines.append(line)


def _draw_cracks(frame: np.ndarray, lines: list) -> None:
    thickness = max(1, round(min(frame.shape[:2]) / 360))
    polylines = [np.array(line, dtype=np.int32) for line in lines]
    cv2.polylines(frame, polylines, False, (20, 20, 20), thickness + 1, cv2.LINE_AA)
    # thin offset highlight so the crack reads as broken glass on dark scenes too
    cv2.polylines(frame, [p + 1 for p in polylines], False, (225, 225, 225), thickness,
                  cv2.LINE_AA)


def _motion_kernel(length: int, angle: float) -> np.ndarray:
    size = length | 1  # odd, so the kernel has a centre
    kernel = np.zeros((size, size), np.float32)
    centre = size // 2
    radians = np.deg2rad(angle)
    dx, dy = round(centre * np.cos(radians)), round(centre * np.sin(radians))
    cv2.line(kernel, (centre - dx, centre - dy), (centre + dx, centre + dy), 1.0, 1)
    return kernel / kernel.sum()


def _add_noise(frame: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    noisy = frame + rng.normal(0.0, sigma, frame.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def _salt_pepper(frame: np.ndarray, amount: float, rng: np.random.Generator) -> None:
    draw = rng.random(frame.shape[:2])
    frame[draw < amount / 2] = 0
    frame[draw > 1 - amount / 2] = 255


def _add_blocks(frame, count: int, max_size: float, rng: np.random.Generator) -> list:
    """Paint black or gray blocks aligned to the macroblock grid. Returns [x, y, w, h, gray]."""
    height, width = frame.shape[:2]
    max_units = max(1, int(width * max_size) // _MACROBLOCK)
    blocks = []
    for _ in range(count):
        x = int(rng.integers(0, width)) // _MACROBLOCK * _MACROBLOCK
        y = int(rng.integers(0, height)) // _MACROBLOCK * _MACROBLOCK
        w = int(rng.integers(1, max_units + 1)) * _MACROBLOCK
        h = int(rng.integers(1, max(1, max_units // 2) + 1)) * _MACROBLOCK
        gray = int(rng.choice([0, 128]))
        frame[y : y + h, x : x + w] = gray
        blocks.append([x, y, min(w, width - x), min(h, height - y), gray])
    return blocks


def damage_video(
    input_path: Path | str,
    out_root: Path | str,
    simulator: CCTVDamageSimulator,
    preset: str | None = None,
    save_frames: bool = True,
) -> Path:
    """Damage a video and write the run folder: video, clean/damaged PNGs, metadata.json.

    Frame k in ``clean/`` is the ground truth for frame k in ``damaged/``. With
    ``save_frames=False`` no PNGs are written; the ground truth is then the input video at each
    frame's ``source_index``. Raises
    ``FileExistsError`` instead of mixing a run into an existing folder. metadata.json is written
    last, so a folder without it is an incomplete run.
    """
    input_path = Path(input_path)
    fps, total = video_info(input_path)
    if total == 0:
        raise ValueError(f"video has no frames: {input_path}")
    input_hash = sha256_file(input_path)

    run_dir = Path(out_root) / f"{input_path.stem}_{preset or 'custom'}_seed{simulator.seed}"
    run_dir.mkdir(parents=True)
    clean_dir, damaged_dir = run_dir / "clean", run_dir / "damaged"
    if save_frames:
        clean_dir.mkdir()
        damaged_dir.mkdir()

    writer = None
    frames: list[dict] = []
    dropped: list[int] = []
    width = height = 0
    try:
        for source_index, frame in enumerate(read_frames(input_path)):
            damaged, record = simulator.apply(frame, source_index, total)
            if damaged is None:
                dropped.append(source_index)
                continue
            if writer is None:
                height, width = frame.shape[:2]
                video_path = run_dir / ("damaged.avi" if width % 2 or height % 2 else "damaged.mp4")
                writer =open_writer(video_path, fps, (width, height))
            name = f"{len(frames):06d}.png"
            if save_frames:
                save_png(clean_dir / name, frame)
                save_png(damaged_dir / name, damaged)
            writer.write(damaged)
            frames.append({"index": len(frames), "source_index": source_index, **record})
    finally:
        if writer is not None:
            writer.release()

    metadata = {
        "input_file": str(input_path),
        "input_sha256": input_hash,
        "output_file": video_path.name,
        "output_sha256": sha256_file(video_path),
        "preset": preset,
        "seed": simulator.seed,
        "degradations": simulator.config,
        "crack_lines": simulator.crack_lines(width, height),
        "fps": fps,
        "width": width,
        "height": height,
        "source_frame_count": total,
        "output_frame_count": len(frames),
        "dropped_frames": dropped,
        "frames": frames,
        "versions": {"opencv": cv2.__version__, "numpy": np.__version__},
    }
    (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return run_dir
