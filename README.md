# ForensiFace

A research project on trustworthy forensic face reconstruction from damaged CCTV footage.

- **Step 1:** a seeded CCTV damage simulator that produces damaged footage with aligned clean
  ground truth.
- **Step 2:** face detection, tracking, quality scoring and best-frame selection.

Restoration, fusion, confidence maps and a dashboard are not built yet.

## Setup (Windows, PowerShell)

Needs Python 3.11 and, for GPU use, an NVIDIA driver that supports CUDA 13.0 or newer.

```powershell
cd C:\forensiface
py -3.11 -m venv venv            # or, with uv: uv venv --python 3.11 --seed venv
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt  # includes the CUDA PyTorch wheel (large download)
pip uninstall -y onnxruntime onnxruntime-gpu
pip install --no-deps onnxruntime-gpu==1.32.0
```

The last two lines are required for GPU detection. `insightface` depends on the CPU
`onnxruntime`, which overwrites the GPU build because both install the same module. Repeat them
after any reinstall. `pip check` will then report `onnxruntime` as missing; that is expected.

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process RemoteSigned` first.

## GPU check

```powershell
python scripts/check_gpu.py
```

Prints the torch version, CUDA availability and GPU name. Exit code 1 means no CUDA.

## Damage simulator

Make a synthetic test clip if you have no footage:

```powershell
python -c "from forensiface.utils.io import write_synthetic_video as w; w('data/raw/clip.mp4')"
```

Damage it:

```powershell
python scripts/simulate_damage.py --input data/raw/clip.mp4 --preset severe --seed 42 --out data/damaged/
```

Presets:

| Preset | Degradations |
|---|---|
| `light` | 1/2 downscale, mild blur and noise, JPEG 30-40 |
| `medium` | 1/4 downscale, blur, motion blur, noise, JPEG 20-35, some occlusion and frame drops |
| `severe` | stronger `medium` settings, JPEG 10-25, cracked lens |
| `destroyed` | `severe` at 1/8 downscale, two lens impacts, worsening ending that cuts to black |

Each run writes `data/damaged/<input>_<preset>_seed<seed>/`:

```
damaged.mp4      damaged video; damaged.avi instead if the width or height is odd
                 (metadata.json "output_file" always names the one written)
clean/           ground-truth PNGs
damaged/         damaged PNGs; damaged/000007.png pairs with clean/000007.png
metadata.json    input, preset, seed, parameters, per-frame random values,
                 dropped frames, SHA-256 of input and output video
```

Notes:

- Dropped frames appear in neither folder. `frames[i].source_index` maps back to the input, and
  `dropped_frames` lists the missing source indices.
- Use the PNGs for training and evaluation. The damaged video is re-encoded, so it adds its own loss.
- An existing run folder is never overwritten. Delete it to repeat a run.
- The same input, preset, seed and library versions give the same output.

Degradations can be tuned or switched off from Python:

```python
from forensiface.damage.simulator import CCTVDamageSimulator, damage_video

sim = CCTVDamageSimulator.from_preset("severe", seed=42, cracks=None, jpeg={"quality": [15, 20]})
damage_video("data/raw/clip.mp4", "data/damaged", sim, preset="custom")
```

## Tests

```powershell
pytest
```

## Step 2: face detection and best-frame selection

### Detector

InsightFace SCRFD (`det_10g.onnx` from the `buffalo_l` pack). The first run downloads about
280 MB into `models/`, which git ignores. It uses CUDA and falls back to CPU, and prints the
provider in use. **InsightFace's public models are licensed for non-commercial research only.**

### Usage

```powershell
python scripts/select_frames.py --video data/damaged/<run>/damaged.mp4 `
    --clean-dir data/damaged/<run>/clean --out outputs/<run>/ --k 8
```

| Option | Default | Meaning |
|---|---|---|
| `--k` | 8 | frames to select (fewer if not enough qualify) |
| `--min-gap` | 3 | two selected frames are at least this many source frames apart |
| `--track` | `longest` | follow the `longest` track, or the one with the highest total `quality` |
| `--clean-dir` | none | aligned clean PNGs; also writes `eval.json` |
| `--weights` | see below | `sharpness=0.3,frontalness=0.2,...`; metrics not named keep their value |
| `--min-det-score` | 0.5 | detection gate threshold |
| `--min-face-px` | 24 | size gate threshold, face box height in pixels |
| `--max-corruption` | 0.40 | corrupted face fraction where the corruption gate reaches 0 (above 0.05) |
| `--config` | none | YAML or JSON file with the same settings |

Command-line values override the config file, which overrides the defaults. Weights are not
renormalised, so a changed set need not sum to 1. Config file:

```yaml
weights:
  sharpness: 0.3
  frontalness: 0.2
min_det_score: 0.5
min_face_px: 24
max_corruption: 0.4
```

`--out` must not exist yet. `outputs/` is git-ignored because it holds face crops.

| Output | Content |
|---|---|
| `frame_scores.csv` | one row per source frame: face, track, box, every metric, `weighted_sum`, each gate, score, decision, reason |
| `faces.csv` | one row per detected face, including faces outside the main track |
| `selection.json` | selected frames, config, weights, gate thresholds, gating summary, metric constants, detector, provider, versions |
| `crops/` | aligned 112x112 (ArcFace template) and 512x512 (FFHQ template) crops, selected only |
| `contact_sheet.png` | selected 512 crops labelled with frame index, source index and score |
| `eval.json` | ground-truth comparison, see below |
| `custody_log.jsonl` | SHA-256, UTC time, step and role of every input and output file |

`index` is the frame number in the damaged video and in `clean/`; `source_index` is the frame
number in the original footage. They differ when frames were dropped. Dropped frames are known
only if the simulator's `metadata.json` sits next to the video.

Every row has a `decision`: `selected`, `selected_despite_gate`, `gated_out`,
`too_close_to_selected_source_frame_N`, `ranked_below_top_k`, `not_main_track`, or `no_face`. A `no_face` row has a `reason`:
`frame_dropped`, `black_frame`, `no_detection` or `detector_failed: ...`.

The custody log records what was written. It is not signed or tamper-proof.

### Quality metrics

All are in [0, 1] and stored separately. Raw values (Laplacian variance, angles, brightness and
so on) are stored beside them. These are hand-set heuristics, not validated measurements.

| Metric | Default weight | Meaning |
|---|---|---|
| `sharpness` | 0.25 | Laplacian variance of the grayscale face at 112x112, median-filtered, skipping pixels flagged as corrupted; `v / (v + 100)` |
| `frontalness` | 0.20 | from 5-point landmarks: falls with estimated yaw, pitch and roll (2D proxies) |
| `face_size` | 0.15 | box height / 112, capped at 1 |
| `det_score` | 0.15 | detector confidence |
| `exposure` | 0.10 | 1 when mean brightness is 70-180 and gray standard deviation at least 40 |
| `corruption` | 0.10 | **higher is worse**: fraction of the crop in flat black/gray blocks or long dark lines |
| `blockiness` | 0.05 | **higher is worse**: pixel steps on the 8x8 JPEG grid relative to steps inside blocks |

`weighted_sum` = sum of weight x metric, using `1 - value` for `corruption` and `blockiness`.
`score` = `weighted_sum` x `gate`, where `gate` is the product of:

| Gate column | Value |
|---|---|
| `corruption_gate` | 1 up to 5% corrupted face area, falling linearly to 0 at `max_corruption` (40%) |
| `det_gate` | 0 if `det_score` is below `min_det_score`, else 1 |
| `size_gate` | 0 if the face box height is below `min_face_px`, else 1 |

A face with `gate` 0 is gated out. It is selected only if fewer than K faces of the main track
survive; gated faces then fill the remaining places, ranked by `weighted_sum`, and
`selection.json` records this under `gating`. If at least K survive but `--min-gap` leaves fewer
than K picks, no gated face is added.

The detector itself only returns faces scoring 0.5 or more, so `det_gate` removes nothing unless
`min_det_score` is above 0.5.

Weights and gate defaults are in `src/forensiface/select/quality.py`.

Known weaknesses:

- The crack heuristic can fire on eyebrows or glasses, and the block heuristic on flat black hair.
  Through `corruption_gate`, such false positives can now remove a good frame.
- Gate thresholds are hand-set and have not been tuned on real footage.
- Sensor noise and cracks that go undetected can still affect `sharpness`.

### Tracking

Greedy IoU matching (threshold 0.3), surviving up to 10 missed frames. Overlap is the only cue,
so fast motion or a long gap starts a new track, and only one track is selected from.

### Ground-truth evaluation

The reference is **the same detector run on the clean frames**, not hand labels.

| Field | Meaning |
|---|---|
| `detection_recall` | of frames with a main-track face when clean, the fraction with a box at IoU >= 0.3 when damaged |
| `mean_iou` | over those matched frames only, so it is never below 0.3 |
| `spearman_score_vs_psnr` | rank correlation of quality score with PSNR of the damaged face box against the clean one |
| `spearman_score_vs_sharpness_ratio` | same, against damaged / clean Laplacian variance (noise raises this ratio) |

**PSNR is confounded by scene brightness** and content: the same damage gives a different PSNR on
a dark backlit face than on a well lit one. Prefer `identity_similarity` (cosine between the
ArcFace embeddings of the damaged and the clean face) when judging a quality metric, and note that
`embed_norm` comes from the same network as that target, so its correlation flatters it.
`metric_ablation.csv` lists the Spearman correlation of every metric and of the combined score
against identity similarity, SSIM and PSNR; `matched_faces.csv` holds the underlying values.

Dropped frames have no clean counterpart and are excluded; `dropped_frames_excluded` counts them.
Neighbouring frames are not independent samples, so treat the correlations as descriptive.
