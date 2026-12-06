# ForensiFace

A research project on trustworthy forensic face reconstruction from damaged CCTV footage. Every
step below is built and tested; the main hypothesis (multi-frame fusion improves identity over one
upscaled frame) **failed** on held-out footage. Not sufficient for identification without expert
review.

- **Step 1:** a seeded CCTV damage simulator that produces damaged footage with aligned clean
  ground truth.
- **Step 2:** face detection, tracking, quality scoring and best-frame selection, frozen as
  `selector-v1`. It abstains ("insufficient evidence") when no reliable face is found.
- **Step 3:** the frozen selector on a second clip, and single-frame restoration baselines
  (bicubic, GFPGAN, CodeFormer). The generative restorers lower identity similarity.
- **Step 4:** multi-frame fusion. `fusion-v0` failed its pre-registration; `fusion-v1` passed on
  the development clips, mostly by falling back to the single anchor frame.
- **Step 5:** per-pixel confidence maps, `confidence-v0` (one hypothesis failed, one passed).
- **Final test** (tag `final-v1`): pre-registered, run once on three held-out subjects. F1 (fusion
  gain) **FAIL**; F2, F3, R1, C1 PASS. Report: `docs/final_results.md`.
- **Recovery** of corrupted H.264/MP4 files, GOP by GOP (`recover-v0`).
- **Dashboard** (tag `ui-v2.2`): a local-only Streamlit workstation with chain of custody,
  watermarked outputs and an HTML report.

Damage is simulated throughout; no real DVR footage or formats were tested. Data and consent rules:
`docs/DATA_AND_ETHICS.md`.

## Showcase website

Open `website/index.html` in a browser (double-click it; no server, no build step). The page is
static HTML, CSS and plain JavaScript, makes no network requests, and bundles its fonts (SIL OFL
1.1, licences in `website/fonts/`). It shows the pipeline, a toy damage demo on a drawn test chart,
the final-test results (numbers copied from `docs/final_results.md`), the custody log and the
limitations. No real person's face appears on it.

Each section ends with a SHA-256 stamp chained to the previous section; "Verify this page"
re-checks them in the browser. After editing page text, run
`venv\Scripts\python website	ools\stamp.py`, otherwise `tests/test_website.py` fails. Plan:
`docs/WEBSITE_PLAN.md`; screenshot review: `docs/WEBSITE_REVIEW.md` (checked in Edge only; no
other browser or screen reader was tested). Tag `site-v1`.

## Quick start (5 minutes)

Windows, Python 3.11, from `C:\forensiface`. The 5 minutes do not include downloads: the CUDA
PyTorch wheel is several GB, and the face model is about 280 MB.

```powershell
# 1. install (same as Setup below)
py -3.11 -m venv venv
venv\Scripts\python -m pip install --upgrade pip
venv\Scripts\python -m pip install -r requirements.txt
venv\Scripts\python -m pip uninstall -y onnxruntime onnxruntime-gpu
venv\Scripts\python -m pip install --no-deps onnxruntime-gpu==1.32.0

# 2. run the tests: all pass; 7 skip until the model files and local clips are present
venv\Scripts\python -m pytest -q

# 3. fetch the face model once (InsightFace buffalo_l, non-commercial research licence).
#    After this the dashboard needs no network.
venv\Scripts\python -c "from forensiface.detect.detector import FaceDetector; FaceDetector()"

# 4. start the dashboard, then open http://127.0.0.1:8501 in a browser (it does not open one itself)
run_dashboard.bat
```

The sample clip is already in the repository: `data/sample/sample_no_face.mp4` (0.74 MB, 180 frames,
15 fps, 640x360). `python scripts/make_sample_clip.py` makes it again.

In the dashboard:

1. **Case** tab: enter a case ID (for example `QUICKSTART-1`; IDs are never reused, so pick a new
   one if it exists), your name, and add `data\sample\sample_no_face.mp4` as the evidence video.
   Press **Open case and store evidence**. The file is copied read-only to `evidence\<case>\` and
   hashed. The header then shows `Integrity VERIFIED`.
2. **Workstation** tab, chain step **3. Detect/Track**: press **Run detection and selection**
   (well under a minute on a GPU, longer on CPU).
3. **7. Report**: press **Write HTML report**, then download it.

**The sample has no real face, and no real person.** It is a drawn corridor with moving boxes and
the caption "SYNTHETIC SAMPLE - NO REAL PERSON". The face pipeline is supposed to abstain on it,
and that is the correct result, not a fault. What you should see:

- Verdict line: `STOP Insufficient evidence: no reliable face. Nothing is enhanced or shown as a face.`
- Inspector for Detect/Track: `face 0`, `abstained 180`.
- Face presence timeline: one full-height orange cross-hatched bar ("abstained") over all 180
  frames, with no selected-frame marks.
- Chain: Ingest, Detect/Track and Select `done`, Recover `skipped`, Fuse and Confidence `locked`
  (nothing is fused or enhanced without a reliable face), Report `ready`.
- The report states `INSUFFICIENT EVIDENCE: no reliable face.` and
  `Not sufficient for identification without expert review.`
- **Custody** tab: every step above as a hash-chained log entry.

To see fusion and the confidence map, use a clip of a real face that you have consent to use,
not the sample.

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

## Evaluation model

```powershell
python scripts/fetch_eval_model.py
```

Downloads `glintr100.onnx` (ResNet100 trained on Glint360K, 260,665,334 bytes) from InsightFace's
`antelopev2` release into `models/antelopev2/`, checks its SHA-256
(`4ab1d6435d639628a6f3e5008dd4f929edf4c4124b1a7169e1048f9fef534cdf`) and prints URL, size and
hash. It is used only to evaluate. **InsightFace's code is MIT; its pretrained models are licensed
for non-commercial research only.** Never commit the file. `run_sweep.py` requires it;
`select_frames.py` runs without it and then reports the selector's own model only.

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
venv\Scripts\python -m pytest -q
```

Tests that need model weights (`models/`), the restorer code (`third_party/`) or local clips skip
themselves when those files are missing (7 tests); the recovery tests skip without `ffmpeg` on
PATH. `.github/workflows/tests.yml` runs the same command on GitHub Actions: Ubuntu, Python 3.11,
CPU-only builds of torch and onnxruntime, no secrets.

## Step 2: face detection and best-frame selection

### Detector

InsightFace SCRFD (`det_10g.onnx` from the `buffalo_l` pack), plus ArcFace `w600k_r50.onnx` from
the same pack to embed every detection on its aligned 112x112 crop. The first run downloads about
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
| `--track` | `evidence` | identity to follow: `evidence` (most total quality from confident detections), `longest`, or `quality` (all detections) |
| `--min-evidence-det-score` | 0.57 | detector score from which a face counts as evidence |
| `--min-evidence-score` | 0.3 | quality score a frame also needs to count as reliable |
| `--min-reliable-frames` | 3 | abstain with fewer reliable frames than this |
| `--clean-dir` | none | aligned clean PNGs; also writes `eval.json` |
| `--weights` | see below | `sharpness=0.3,frontalness=0.2,...`; metrics not named keep their value |
| `--min-det-score` | 0.5 | detection gate threshold |
| `--min-face-px` | 24 | size gate threshold, face box height in pixels |
| `--max-corruption` | 0.40 | corrupted face fraction where the corruption gate reaches 0 (above 0.05) |
| `--max-noise-sigma` | 25 | noise check: noise of the face crop at its own size, in gray levels |
| `--min-eye-ratio`, `--max-eye-ratio` | 0.2, 0.7 | landmark check: eye distance / box width |
| `--max-nose-above-eyes` | 0.14 | landmark check: how far the nose may sit above the eye line, in eye-to-mouth heights |
| `--max-centre-jump` | 0.5 | motion check: face sizes per frame from the predicted position |
| `--max-size-change` | 1.5 | motion check: size ratio per frame against the recent median |
| `--min-track-cosine` | 0.106 | identity check: cosine to the identity's median embedding |
| `--merge-cosine` | 0.35 | tracks with median embeddings this similar are one person |
| `--config` | none | YAML or JSON file with the same settings |

In a config file these use underscores, for example `min_track_cosine: 0.3`.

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
| `faces.csv` | one row per detected face, including faces outside the main track; with ground truth, `matches_clean` is 1 for a face with IoU >= 0.3 on a clean-frame face |
| `selection.json` | selected frames, config, weights, gate thresholds, gating summary, metric constants, detector, provider, versions |
| `crops/` | aligned 112x112 (ArcFace template) and 512x512 (FFHQ template) crops, selected only |
| `contact_sheet.png` | selected 512 crops labelled with frame index, source index and score |
| `eval.json` | ground-truth comparison, see below |
| `matched_faces.csv`, `metric_ablation.csv` | per matched face values, and their rank correlations |
| `custody_log.jsonl` | SHA-256, UTC time, step and role of every input and output file |

`index` is the frame number in the damaged video and in `clean/`; `source_index` is the frame
number in the original footage. They differ when frames were dropped. Dropped frames are known
only if the simulator's `metadata.json` sits next to the video.

Every row has a `decision`: `selected`, `selected_despite_gate`, `gated_out`,
`too_close_to_selected_source_frame_N`, `ranked_below_top_k`, `not_main_track`,
`rejected_false_face`, `insufficient_evidence`, or `no_face`. A `rejected_false_face` row's `reason` names the failed
checks. A `no_face` row has a `reason`:
`frame_dropped`, `black_frame`, `no_detection` or `detector_failed: ...`.

The custody log records what was written. It is not signed or tamper-proof.

### Abstention

A frame is reliable when the chosen identity's face passes all four checks, has a detector score
of at least `min_evidence_det_score` and a quality score of at least `min_evidence_score`. With
fewer than `min_reliable_frames` such frames nothing is selected: `selection.json` and the contact
sheet say `insufficient evidence: no reliable face`. The two quality limits are judgement calls.
A false detection that is stable, confident and high-scoring still passes. When there are enough
reliable frames, the other selected places can still be filled by frames below these floors.

### Quality metrics

All are in [0, 1] and stored separately. Raw values (Laplacian variance, angles, brightness and
so on) are stored beside them. These are hand-set heuristics, not validated measurements.

| Metric | Default weight | Meaning |
|---|---|---|
| `sharpness` | 0.25 | mid-frequency (band-pass) energy of the median-filtered face at 112x112, minus twice the energy expected from the estimated noise, skipping damaged pixels |
| `frontalness` | 0.20 | from 5-point landmarks: falls with estimated yaw, pitch and roll (2D proxies) |
| `face_size` | 0.15 | box height / 112, capped at 1 |
| `det_score` | 0.15 | detector confidence |
| `exposure` | 0.10 | 1 when mean brightness is 70-180 and gray standard deviation at least 40 |
| `corruption` | 0.10 | **higher is worse**: fraction of the crop in flat black/gray blocks or on long thin dark lines |
| `blockiness` | 0 | pixel steps on the 8x8 JPEG grid relative to steps inside blocks; recorded, not scored (see below) |
| `sharpness_raw` | 0 | the earlier sharpness (Laplacian variance), kept for comparison |
| `embed_norm` | 0 | length of the raw ArcFace vector, `n / (n + 20)` |

**Why blockiness is not scored.** It measures JPEG blocking correctly: with JPEG alone, more
blockiness goes with lower SSIM (median within-crop Spearman -0.91). After noise, a stronger JPEG
also removes the noise, so the same measurement rises together with SSIM (+0.98). In the seed 42
runs lower JPEG quality gave both more blockiness and higher SSIM. A penalty whose sign depends on
the order of the damage cannot be used. `scripts/experiment_blockiness.py` repeats the experiment.
The other default weights are unchanged, so they now sum to 0.95.

`scripts/fit_weights.py` suggests weights fitted to glintr100 identity similarity and writes them to
`configs/suggested_weights.yaml`. They are not the defaults.

The defaults were kept. Adoption rule, fixed beforehand: the fitted weights must beat both the
default weights and the detector score alone on every left-out preset with at least 30 faces. On
the seed 42 runs they did not. Spearman against glintr100 identity similarity:

| Left-out preset | faces | fitted | default weights | detector score only |
|---|---|---|---|---|
| medium | 233 | 0.43 | 0.31 | **0.55** |
| severe | 90 | **0.61** | 0.35 | 0.14 |
| destroyed | 3 | 0.50 | 1.00 | 0.50 |

Without `embed_norm` the fitted weights also lose to the default weights (0.19 and 0.26 on medium
and severe), so the severe gain comes from `embed_norm`. On medium the default weights are clearly
worse than the detector score alone.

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

- A flat near-black or mid-gray area counts as a lost block only if its surroundings differ by 12
  gray levels or more along 60% of its border. Before that test, deep backlit shadow gated 22 of
  366 clean faces; after it, none. A block lost over near-black content is now missed, and shadow
  with a hard outline can still be counted.
- The crack detector is a heuristic. It counts thin, long, connected, roughly straight dark lines,
  and nothing when dark candidates cover more than 18% of the face box, so noise is not counted but
  cracks on a very noisy face are missed. It misses part of the cracked area and can fire on thin
  wire glasses. A crack typically covers under 12% of a face, so its gate penalty is mild.
- `sharpness` was tuned on synthetic images. Very noisy faces can score 0.
- Gate and check thresholds are hand-set or calibrated on one clip only (see Frozen below).

### False-face rejection

A detection failing any check is `rejected_false_face` and is never selected, not even as a gated
filler. Each has its own column in `frame_scores.csv`.

| Column | Fails when |
|---|---|
| `noise_ok` | the crop's noise standard deviation is above `max_noise_sigma`: the detector can find faces in pure noise |
| `landmarks_ok` | eyes, nose, mouth are not in order along the face, the eye distance / box width is out of range, or a landmark is outside the box |
| `temporal_ok` | the box jumps or changes size too fast against the track's recent motion |
| `identity_ok` | the embedding is unlike the median embedding of its identity |

**Limit:** every check compares a detection with its own track. A false detection that repeats
consistently, or that forms a one-frame track, passes all four.

### Tracking

Greedy IoU matching (threshold 0.3) surviving up to 10 missed frames, then tracks whose median
embeddings are similar (`merge_cosine`) are merged into one identity, however long the gap. Tracks
that share a frame are never merged. `track_id` is the identity, `iou_track_id` the unmerged track.

### Ground-truth evaluation

The reference is **the same detector run on the clean frames**, not hand labels.

| Field | Meaning |
|---|---|
| `recall_all_clean_faces` | of all faces found when clean, the fraction with an accepted box at IoU >= 0.3 when damaged |
| `recall_all_clean_faces_raw_detector` | the same, counting rejected detections too |
| `recall_selected_identity_track` | the same, counting only the identity selected from |
| `recall_single_clean_track_secondary` | the old definition: only the main unmerged track of the clean video |
| `precision_selected` | fraction of selected faces with IoU >= 0.3 with a clean-frame face |
| `precision_all_detections`, `precision_accepted_detections` | the same over all detections, and over those not rejected |
| `rejected_false_faces`, `rejected_but_matching_clean_box` | rejections, and how many of them overlapped a clean face (probably wrong) |
| `clean_detections_rejected` | detections the checks would reject on the clean frames |
| `mean_iou` | over accepted matches only, so it is never below 0.3 |
| `spearman_score_vs_identity_similarity_glintr100`, `_identity_similarity`, `_ssim`, `_psnr` | rank correlation of the combined score with each target, over all matched detections |
| `spearman_score_vs_sharpness_ratio` | same, against damaged / clean Laplacian variance (noise raises this ratio) |

A selected face outside every clean box counts against precision even if the clean-frame detector
simply missed the face there.

### Calibrating the false-face checks

```powershell
python scripts/calibrate_checks.py --video data/raw/<clean clip>.mp4
```

Uses the clean video only and takes every detection on it to be real. A threshold that rejects at
most 0.5% of those faces is kept, otherwise it is loosened just enough; none is tightened. It
prints the false rejection rate before and after and writes nothing.

On the one clip used so far (366 clean faces) only the nose limit moved, from 0 to 0.14, taking
false rejections from 18 (4.9%) to 1 (0.3%). The motion and identity limits already rejected none.

#### Identity threshold: calibrated with ground-truth labels

```powershell
python scripts/calibrate_checks.py --identity-runs outputs/<medium run>/ outputs/<severe run>/
```

`min_track_cosine` = 0.106 is the 1st percentile of the cosine among **real** faces (IoU >= 0.3
with a clean-frame face) in the seed 42 medium and severe runs, 324 real faces. **This uses
ground-truth labels from the clip that is also used to evaluate, so it must be validated on a
second clip.** At the earlier 0.25 the check rejected 9 real faces in those runs (6 medium,
3 severe); at 0.106 it rejects 4. Those runs hold only 1 false face, so they say nothing about how
well either value catches false faces.

### Multi-seed sweep

```powershell
python scripts/run_sweep.py --video data/raw/<clip>.mp4 --out outputs/sweep/
```

Runs `medium`, `severe` and `destroyed` over seeds 42-46 and writes `sweep_summary.csv` (mean and
standard deviation per quantity), `sweep_summary.png` and `metric_ablation.csv`. If all frame PNGs
would exceed about 3 GB it processes frames in memory (`--frames` overrides this).

Every preset and seed runs in its own process, one at a time. Peak RAM, peak committed memory (GPU
memory is not counted) and run time are recorded per run. Pointing `--out` at an existing sweep
extends it: finished runs (`run_done.json`) are reused, half-finished folders are refused.

**Identity similarity is reported by two models.** `identity_similarity_glintr100` is the primary
target: glintr100 takes no part in selection. `identity_similarity` uses the selector's own ArcFace
(w600k_r50), the same network as `embed_norm` and the identity check, so it is circular for them.
The two are not fully independent either: same publisher, same family of losses, same 5-point
alignment from the same detector. **PSNR is confounded by scene brightness** and content, and SSIM
rises when compression removes noise. `metric_ablation.csv` lists the Spearman correlation of every
metric and of the combined score against all four targets; `matched_faces.csv` holds the values.

Dropped frames have no clean counterpart and are excluded; `dropped_frames_excluded` counts them.
Neighbouring frames are not independent samples, so treat the correlations as descriptive.

## Frozen: selector-v1

The git tag `selector-v1` marks the selector used for the results below. Change nothing in it
without a new tag and a new run.

**Frozen**

- Weights: sharpness 0.25, frontalness 0.20, face_size 0.15, det_score 0.15, exposure 0.10,
  corruption 0.10; blockiness, sharpness_raw and embed_norm 0.
- Gates and checks: `DEFAULT_GATES` and `CONSTANTS` in `src/forensiface/select/quality.py`.
- K 8, minimum gap 3, track mode `evidence`. From Step 4 on, and in the dashboard, the same
  frozen selector is run with K = 16.
- Selection models (InsightFace `buffalo_l`), SHA-256:
  `det_10g.onnx` `5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91`,
  `w600k_r50.onnx` `4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43`.
- Evaluation model `glintr100.onnx`, SHA-256 above.
- Clip `me_walk_half.mp4`, SHA-256 `96d2f834b7a00c940ec31361fa5d3cac95bb8518c627d7733b436f1876959937`.

**Results, seeds 42-46** (mean, sample standard deviation; correlations are with glintr100
identity similarity)

| | medium | severe | destroyed |
|---|---|---|---|
| recall, all clean faces | 0.661 (0.004) | 0.149 (0.106) | 0.034 (0.065) |
| precision of selected frames | 1.00, 5 runs | 1.00, 4 runs | 1.00, 1 run |
| abstentions | 0 of 5 | 1 of 5 | 4 of 5 |
| Spearman, combined score | 0.33 (0.02) | 0.43 (0.19), 4 runs | 0.53 (0.04), 2 runs |
| Spearman, detector score alone | 0.53 (0.05) | 0.19 (0.22), 4 runs | 0.48 (0.03), 2 runs |

Peak RAM was 2.08 GB per run (5.22 GB committed); GPU memory is not counted. On the clean clip the
corruption gate penalises 0 of 366 faces.

**Known limitations**

- Tuned and evaluated here on one clip of one person; the source is backlit and
  WhatsApp-compressed. Step 3A adds a second clip of the same person, and the final test two
  other people.
- Thresholds were calibrated on the clip that is also used to evaluate: nose limit, evidence
  detector score, identity cosine, block border test, noise limit, crack detector settings.
  None was re-tuned on another clip; Step 3A shows what they do on a second one.
- On `medium` the combined score ranks identity worse than the detector score alone.
- The crack detector is a heuristic. On seed 42 `severe`, penalising cracks it now finds lowered
  the score's rank correlation with identity (0.37 to 0.26 against glintr100, most of it from the
  corruption value and gate, the rest from dropping blockiness). The selected frames' mean identity
  similarity fell from 0.405 to 0.386. There is no five-seed figure for the earlier selector.
- Precision checks the box position, not recognisability. `destroyed` seed 46 selected 8 frames
  whose mean glintr100 similarity to the clean faces is 0.23: it should arguably have abstained.
- The identity check rejected 13 real faces and 1 false one over the ten medium and severe runs,
  while 14 false faces in those runs passed every check.
- `severe` depends heavily on the seed: recall 0.01 to 0.27.
- The evaluation model is a relative of the selector's model, and the ground truth is the same
  detector run on clean frames, not hand labels. Neighbouring frames are not independent samples.
- Not tested: real CCTV footage, several people in one clip, the `light` preset, CPU-only
  selection runs, faces small enough to make `face_size` vary (it is constant on this clip).

## Step 3A: the frozen selector on a second clip

`selector-v1` was run on `clip2.mp4` with nothing changed: `select/`, `detect/` and `damage/` are
identical to the tag. The source (HEVC, 1280x720, 747 frames, 29.89 fps) was converted by keeping
every second frame, giving 374 frames at 14.94 fps, the rate of clip 1:

```powershell
ffmpeg -i data/raw/clip2_original.mp4 -vf framestep=2 -fps_mode passthrough -c:v libx264 -preset slow -crf 18 -pix_fmt yuv420p -an data/raw/clip2.mp4
```

**Clip 2 is held-out footage, not a held-out person.** The two clips' clean faces have a mean
glintr100 similarity of 0.53; a different person scores about 0.00 against either.

```powershell
python scripts/report_selection.py --sweep clip1=outputs/<sweep1> clip2=outputs/<sweep2> --out outputs/<report>/
```

Seeds 42-46, mean:

| | clip 1 medium / severe / destroyed | clip 2 medium / severe / destroyed |
|---|---|---|
| recall, all clean faces | 0.66 / 0.15 / 0.03 | 0.88 / 0.29 / 0.04 |
| precision of selected frames | 1.00 / 1.00 / 1.00 | 1.00 / 0.84 / 0.78 |
| abstentions of 5 | 0 / 1 / 4 | 0 / 0 / 2 |
| Spearman, score vs glintr100 | 0.33 / 0.43 / 0.53 | 0.50 / 0.38 / 0.39 |

Mean glintr100 similarity of the picked frames (runs that did not abstain):

| clip, preset | combined score | detector score | embed_norm | random | oracle |
|---|---|---|---|---|---|
| 1 medium | 0.781 | 0.780 | 0.842 | 0.677 | 0.867 |
| 1 severe | 0.318 | 0.270 | 0.382 | 0.255 | 0.448 |
| 1 destroyed (1 run) | 0.229 | 0.219 | 0.213 | 0.169 | 0.281 |
| 2 medium | 0.794 | 0.748 | 0.789 | 0.650 | 0.917 |
| 2 severe | 0.378 | 0.369 | 0.426 | 0.315 | 0.504 |
| 2 destroyed (3 runs) | 0.124 | 0.120 | 0.144 | 0.127 | 0.156 |

The combined score beats random picking on medium and severe, is close to the detector score
alone, and is usually beaten by `embed_norm` alone.

Failures seen on clip 2, left as they are:

- The landmark check rejects 23 of 241 clean faces (9.5%), against 1 of 366 on clip 1.
- `destroyed` seed 42 did not abstain and picked a frame of pure noise with a black block. The
  block made the median-based noise estimate 0.0, so the noise check passed it; the corruption
  gate then caught it, but a gated frame can still fill a short selection.
- Several `severe` and `destroyed` runs on both clips did not abstain although the picked faces are
  unrecognisable by eye.

## Step 3B: single-frame restoration baselines

```powershell
pip install -r requirements.txt            # adds torchvision (same CUDA build as torch) and lpips
python scripts/fetch_eval_model.py
python scripts/download_models.py          # code into third_party/, weights into models/
python scripts/run_baselines.py --run outputs/<sweep>/<clip>_severe_seed42 --clip clip1 --out outputs/baselines/clip1_severe_seed42
python scripts/summarize_baselines.py --runs outputs/baselines/clip1_medium_seed42 outputs/baselines/clip1_severe_seed42 --out outputs/baselines_summary/
```

Methods: `bicubic_128` (area downsample to 128, bicubic back to 512), GFPGAN v1.4, CodeFormer at
fidelity 0.0, 0.5 and 1.0, on the aligned 512 crops of the selected frames. Restorers run no
detector and paste nothing back, and see only damaged crops.

**Dependencies.** `basicsr` and `gfpgan` do not import with current torchvision, so neither is
installed and torch was not changed. `download_models.py` clones both official repositories at
pinned commits into the git-ignored `third_party/`; `restore/official.py` registers small stand-ins
for the few `basicsr` helpers and loads only the architecture files. Pre- and post-processing match
the official inference scripts. Outputs are byte-identical across runs (GFPGAN's inference noise is
seeded).

**Licences.** CodeFormer: S-Lab License 1.0, **non-commercial only**. GFPGAN: Apache-2.0, except
for third-party components listed in its LICENSE, and it was trained with other models and data.
InsightFace models (detector, ArcFace, glintr100): **non-commercial research only**. LPIPS: BSD-2.

**Evaluation.** The reference is the clean frame aligned with the FFHQ template by landmarks found
on the clean frame. Crops are aligned by their own landmarks, so PSNR, SSIM and LPIPS include
alignment error. Identity needs a face in the crop; without one the value is NaN and counted as a
failure. "Sharp but wrong" means Laplacian variance at least that of the reference with glintr100
similarity below 0.3; noise also raises that variance, and 0.3 is a judgement.

**Results**, seed 42, 8 frames each. glintr100 identity similarity to the clean reference:

| method | clip 1 medium | clip 1 severe | clip 2 medium | clip 2 severe | sharp but wrong, of 32 |
|---|---|---|---|---|---|
| damaged input | 0.80 | 0.45 (7) | 0.88 (7) | 0.58 | 2 |
| bicubic_128 | 0.82 | 0.48 | 0.87 | 0.68 | 1 |
| GFPGAN v1.4 | 0.56 | 0.39 | 0.63 | 0.48 | 4 |
| CodeFormer w=0.0 | 0.20 | 0.18 (7) | 0.29 | 0.21 | 25 |
| CodeFormer w=0.5 | 0.38 | 0.31 (7) | 0.50 | 0.35 | 9 |
| CodeFormer w=1.0 | 0.53 | 0.43 | 0.68 | 0.52 | 3 |

A number in brackets is how many of the 8 frames had a face, where fewer than 8.

**Restoration made faces sharper and perceptually closer (lower LPIPS), and less like the person.**
In all four conditions GFPGAN and every CodeFormer setting score below plain bicubic resampling on
identity. Some outputs are convincing faces of someone else. Do not use these outputs to identify
anyone. Even a clean reference loses identity through these networks (GFPGAN 0.71, CodeFormer
w=1.0 0.72-0.77, w=0.0 0.25-0.28), so the drift is not only caused by the damage. The lens cracks
mostly remain, and CodeFormer breaks the colours of some dark crops.

## Step 4: multi-frame fusion (`fusion-v0`) - negative result

Hypotheses and rules were committed before any footage was fused: `docs/step4_prereg.md`, with one
amendment, also before any run (optical flow is filled in from undamaged pixels where a crop is
damaged). Selector problems met on the way are in `docs/known_issues.md`; `selector-v1` is
unchanged.

```powershell
python scripts/run_sweep.py --video data/raw/<clip>.mp4 --out outputs/<k16>/ --k 16 --frames memory
python scripts/run_fusion.py --run outputs/<k16>/<clip>_severe_seed42 --clip clip1 --out outputs/step4/clip1_severe_seed42
python scripts/summarize_step4.py --runs <the run folders> --out outputs/step4_summary/
```

Method (`src/forensiface/fuse/`): the best-ranked frame is the anchor; the others are registered to
it with DIS optical flow and a forward-backward check, after a pose gate; lost blocks, crack lines,
outliers and out-of-frame pixels are masked; weighted median (`fused_only`) and mean
(`fused_mean`); `template` averages embeddings instead of pixels. Each run saves `support_count` and
`fusion_std` maps.

| Pre-registered criterion | Verdict |
|---|---|
| H1: `fused_only` beats bicubic anchor and every single-frame restorer | **FAIL**, 0 of 4 cells (w600k also 0 of 4) |
| H2: identity rises at every step k = 1, 2, 4, 8, 16 | **FAIL**, 0 of 4 cells |
| H3: fused LPIPS is worse than every generative restorer | PASS, 4 of 4 cells |

glintr100 identity similarity to the clean anchor crop, mean over 4-5 seeds, no face = 0:

| method | clip1 medium | clip1 severe | clip2 medium | clip2 severe |
|---|---|---|---|---|
| damaged anchor | 0.85 | 0.50 | 0.68 | 0.40 |
| bicubic_128 | 0.84 | 0.49 | 0.83 | 0.53 |
| GFPGAN v1.4 | 0.55 | 0.29 | 0.54 | 0.38 |
| CodeFormer w=1.0 | 0.54 | 0.39 | 0.60 | 0.46 |
| fused_only | 0.64 | 0.26 | 0.79 | 0.47 |
| fused_mean | 0.64 | 0.32 | 0.77 | 0.50 |
| template | 0.78 | 0.38 | 0.73 | 0.45 |

`fused_only` was worse than the best single-frame image in 17 of 19 runs (pooled Wilcoxon median
difference -0.09, p = 0.0003; frames and seeds are not independent).

**Why it fails, as far as measured**

- There is no brightness or colour matching between frames. Where exposure varies, the median
  switches source from pixel to pixel and produces a patchwork. In clip 1 (frame brightness spread
  16-31 gray levels) every run lost identity against its anchor; in clip 2 (7-17) most did not.
  Spearman between spread and identity change -0.68 over 19 runs, confounded with the clip.
- Where the anchor crop runs off the frame, fusion fills the black border from other frames. The
  reference is black there, so PSNR drops by up to 14 dB, and the filled border looks wrong.
- Lens cracks partly survive: the reused line detector misses parts of jagged and pale cracks.

**Limits.** One person, two clips. `template` against the secondary reference (mean of the clean
embeddings of the fused frames) scores 0.90 on both `medium` cells, but that reference averages the
same frames, which favours it; against the anchor reference it loses to bicubic in all four cells.
The clip 2 rise from k = 1 comes largely from runs whose anchor had no detectable face. No
parameter was tuned after seeing results, and no photometric matching was tried.

## Step 4b: `fusion-v1` (development round, frozen as tag `fusion-v1`) - passes, mostly by falling back

Rules were committed before the first run (`docs/step4b_prereg.md`). Full tables, every variant and
the fallback list: `docs/step4b_variants.md`. Clips 1 and 2 are a development set, not a test.

Changes over `fusion-v0`: per-frame gain and offset matching to the anchor, no filling outside the
anchor's frame, leave-one-out identity weights, dilated damage masks and temporal outlier rejection,
a Laplacian pyramid blend instead of the pixel median, bicubic resampling of the result, and a
fallback to the anchor when consistency checks fail.

| glintr100, k = 16 | clip1/medium | clip1/severe | clip2/medium | clip2/severe |
|---|---|---|---|---|
| `bicubic_128` (anchor) | 0.842 | 0.492 | 0.833 | 0.526 |
| `denoised_anchor` | 0.832 | 0.532 | 0.790 | 0.515 |
| `fused_v0` | 0.644 | 0.257 | 0.790 | 0.465 |
| `fused_v1` | 0.853 | 0.492 | 0.839 | 0.557 |
| fallback runs | 4 of 5 | 4 of 4 | 4 of 5 | 3 of 5 |

H1' PASS (3 of 4 cells), H2' PASS, H4 PASS (0 of 19 runs harmed), H3 as expected.

Limitations:

- 15 of 19 outputs are the anchor itself. The gain comes from 4 runs and the cell margins are
  0.006 to 0.031. This is "no harm, small gain sometimes", not evidence that fusion works generally.
- `denoised_anchor` beats `fused_v1` on clip1/severe, and has better PSNR and LPIPS everywhere.
- White cracks are not detected by the crack mask.
- One person, two clips, n = 4 or 5 per cell. No untouched footage was used.

```powershell
python scripts/run_fusion_v1.py --run outputs/step4_k16/clip1/<run> --clip clip1 `
    --v0 outputs/step4/clip1_severe_seed42 --out outputs/step4b/it1/clip1_severe_seed42
python scripts/summarize_step4b.py --runs (gi outputs/step4b/it1/clip*) --v0 outputs/step4 `
    --out outputs/step4b/it1_summary
```

## Step 5: evidence / confidence map (`confidence-v0`) - H5 fails, H6 passes

Per-pixel maps from `src/forensiface/confidence/`: frames supporting the pixel, their spread, the
disagreement between GFPGAN and CodeFormer, and the equal-weight rank average of the three.
Pre-registered in `docs/step5_prereg.md`, results in `docs/step5_results.md`.

- H5 (combined map finds the 20% worst pixels, AUROC >= 0.65): **FAIL**, 1 of 4 cells
  (0.645, 0.639, 0.632, 0.667).
- H6 (the 50% most confident pixels have lower error than all): **PASS**, 4 of 4 cells.

The overlay (observed / inferred) is a weak hint, not a guarantee that a pixel is right.

```powershell
python scripts/run_confidence.py --run outputs/step4_k16/clip1/<run> `
    --fusion outputs/step4b/it1/clip1_severe_seed42 `
    --baselines outputs/step4/clip1_severe_seed42/baselines `
    --out outputs/step5/runs/clip1_severe_seed42
python scripts/summarize_step5.py --runs (gi outputs/step5/runs/clip*) --out outputs/step5/summary
```


## Final test on untouched footage, paper tables, data rules

**Done, once.** The final test was pre-registered in `docs/final_test_prereg.md` (tag
`prereg-final`) before any held-out footage was processed. It was run once and scored (tag
`final-v1`). The held-out clips must not be opened or run again. Any further footage needs consent
recorded in `docs/DATA_AND_ETHICS.md` and a new pre-registration committed before it is processed.
The command, as an example of its form:

```powershell
python scripts/final_test.py --videos data/raw/clip3_original.mp4 data/raw/person2_original.mp4 `
    data/raw/person3_original.mp4 --labels clip3 person2 person3 --out outputs/final_test
```

It runs selection (K=16), the restorers, `fusion-v0`, `fusion-v1` and the confidence maps for
`medium` and `severe`, seeds 42-46, one process at a time, and writes `summary_fusion/` and
`summary_confidence/`. Rerunning the same command continues where it stopped. A criterion that
needs 3 of 4 cells on the development set needs 75% of the cells (rounded up) there.

`python scripts/make_paper_tables.py --out outputs/paper_tables` writes CSV and LaTeX tables from
the development-set results already in `outputs/`. It has not been run for the final test.

Score a finished final test against `docs/final_test_prereg.md` (F1, F2, F3, R1, R2, C1; run from
the repository root, `--out` must not exist):

```powershell
venv\Scripts\python scripts\score_final.py --test outputs/final_test --out docs/final_test_results.md
```

C1 averages the per-run AUROCs in `confidence/*/scores.json` (the pixel errors are not saved, so
pixels cannot be pooled). R2 needs at least 2 subjects, else it prints `NOT TESTABLE`. A run with
no face in an output counts as identity 0; a run with no clean reference is listed as not scored.

**Results (final test, run once on 2026-12-06).** Three subjects: clip3 (the development person),
person2 and person3 (other people, with consent). 30 runs, 0 abstained. Official scorer output:
`docs/final_test_results.md`. Report: `docs/final_results.md`. Deviations: `docs/final_deviations.md`
(a memory interruption; the same command was resumed unchanged). Primary metric glintr100:

| Criterion | Verdict | Result |
|---|---|---|
| F1 fusion-v1 beats bicubic by >= +0.03 | **FAIL** | gain +0.004, 95% CI [-0.002, +0.014] |
| F2 at most 15% of runs harmed by > 0.05 | PASS | 0.0% |
| F3 fusion-v1 >= denoised anchor | PASS | 0.675 vs 0.661 |
| R1 generative restorers below bicubic | PASS | anchor 0.671; GFPGAN 0.544; CodeFormer 0.375 / 0.478 / 0.550 (w 0.0 / 0.5 / 1.0) |
| C1 restorer-disagreement AUROC >= 0.65, both presets | PASS | medium 0.704, severe 0.678 |
| R2 false matches (report only) | REPORT | 6.7% for fused_v1, bicubic and denoised; 0.0-3.3% for the restorers |

The main claim, that multi-frame fusion improves identity over a single upscaled frame, fails on
held-out footage. Only 3 subjects, so all intervals rest on very few independent units.


## Dashboard, chain of custody and recovery (local only)

**Install** (Windows, the repository's venv): `venv\Scripts\python -m pip install -r requirements.txt`.
This adds `streamlit==1.68.0`. The `ffmpeg` binary is only needed to encode test streams
(`tests/test_recover.py`, `scripts/eval_recovery.py`); the tests skip without it.

**Run:** `run_dashboard.bat` (or `venv\Scripts\python -m streamlit run app\streamlit_app.py`), then
open http://127.0.0.1:8501. It binds to 127.0.0.1, telemetry is off (`.streamlit/config.toml`), and
nothing in `src/forensiface/app/` uses the network (a test checks the imports and blocks sockets).
The one exception is outside the dashboard code: InsightFace downloads `buffalo_l` on the first
detection if `models/buffalo_l/` is missing, so fetch it beforehand (Quick start, step 3). Layout
and colours follow `docs/DESIGN.md`; screenshot review rounds are in `docs/UI_REVIEW.md`. Current
version: tag `ui-v2.2`. Four tabs:

- **Workstation.** A header strip shows case, examiner, short SHA-256 with a copy button and the
  integrity word (VERIFIED / NOT VERIFIED / MISMATCH) with a Verify button. Below it, a verdict line
  (PASS with the best frame by score, or STOP "insufficient evidence"). A processing-chain rail
  lists Ingest, Recover, Detect/Track, Select, Fuse, Confidence and Report, each with its state
  (done / ready / skipped / locked), its parameters and a Snapshot button. The viewer changes with
  the chosen step: original frame, recovery report, detection box, selected frames, A/B compare of
  the original anchor against an output with zoom, the viridis confidence map or hatched overlay,
  and the report. An inspector shows measured values, an assistant note and examiner notes/tags
  (logged). A face-presence timeline sits at the bottom: label by colour, bar height and pattern,
  with selected-frame marks and the current frame. Selection uses selector-v1 defaults with
  K = 16. On abstention nothing is fused or shown as a face. Fuse builds the bicubic anchor, the
  denoised anchor and fusion-v1 with its fallback status. The report is HTML only: no PDF library
  is installed, so print the HTML to PDF.
- **Custody.** The append-only, hash-chained JSONL ledger with filter and sort. "Verify integrity"
  re-hashes every logged file and reports changed or missing ones.
- **Case.** Open a case (ID, examiner, notes, evidence upload, copied to `evidence/<case>/`
  read-only with its SHA-256; the original is only read), reopen or close one. With a case open,
  it also shows the chain states, exports and latest custody entries.
- **Demo.** Damages a CLEAN video with the simulator, runs the chain and compares with the clean
  face. Training only, with its own log in `outputs/demo/`.

GFPGAN and CodeFormer are off by default. When on, every output carries "AI-GENERATED DETAIL - MAY
NOT MATCH THE REAL PERSON". Every exported image carries "ENHANCED - NOT ORIGINAL EVIDENCE". The
confidence map needs the restorers' disagreement, so they run internally; their images are not shown
or exported unless enabled. Outputs go to `outputs/cases/<case>/` (git-ignored: they hold faces).

**Recovery** (`src/forensiface/recover/`): `corrupt.py` damages a file with a seed (truncate, zero the
header, destroy the MP4 index, flip bytes, zero blocks, delete chunks); `recover.py` finds the NAL
units, splits at IDR frames, decodes each GOP on its own, skips the ones that fail, and writes
`recovered.h264` plus a report, working on a copy (both hashes go to the custody log). An MP4 without
its index is read by scanning for length-prefixed NAL units. Evaluation on the development clip:
`docs/recovery_eval.md`. Command: `venv\Scripts\python scripts\eval_recovery.py --video
data/raw/me_walk_half.mp4 --work outputs/recover_eval --report docs/recovery_eval.md`.

**Frozen:** `selector-v1`, `fusion-v1`, `confidence-v0` (plus `prereg-final`, `scoring-v1`,
`final-v1`, `dashboard-v0`, `recover-v0`). The UI tags `ui-v1`, `ui-v2`, `ui-v2.1` and `ui-v2.2`
change presentation only. `git diff selector-v1 -- src/forensiface/select
src/forensiface/detect src/forensiface/damage` must print nothing. The dashboard calls the frozen
code; for real evidence (no clean video) it runs fusion-v1's functions on the damaged crops itself.

**Limitations.** Developed on one person's clips; thresholds were tuned on that data; fusion-v1 falls
back to a single frame in most development runs; restorers can change identity; the custody log is
tamper-evident, not tamper-proof (keep its head hash elsewhere); recovery: an MP4 without in-band
SPS/PPS cannot be decoded once its index is gone, decoded frames can hold concealed damage, time gaps
from lost GOPs are not represented, only one encoder setting was tested. Damage is simulated only,
and no real DVR formats were tested (proprietary containers, H.265, MJPEG). The pre-registered final
test was run on 3 subjects and its main criterion F1 fails (`docs/final_results.md`). The dashboard
has only been checked on one Windows laptop. Not sufficient for identification without expert
review.

**Licences** (checked against the files on 2026-12-06, details and unverified items in
`docs/DATA_AND_ETHICS.md`): InsightFace code MIT, its pretrained models (`buffalo_l`, glintr100) and
CodeFormer (S-Lab 1.0) are **non-commercial research only**. GFPGAN is Apache-2.0 but ships
third-party components under other terms, some non-commercial. LPIPS BSD-2. Streamlit Apache-2.0.
OpenCV MIT, with an LGPL 2.1 FFmpeg inside. The model weights are downloaded by the scripts and are
not in this repository. The sample clip `data/sample/sample_no_face.mp4` is generated by
`scripts/make_sample_clip.py` and shows no person.
