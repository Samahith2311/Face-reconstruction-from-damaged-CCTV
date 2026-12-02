# ForensiFace

A research project on trustworthy forensic face reconstruction from damaged CCTV footage.

**Step 1 (current):** project setup and a seeded CCTV damage simulator that produces damaged
footage with aligned clean ground truth. Reconstruction is not built yet.

## Setup (Windows, PowerShell)

Needs Python 3.11 and, for GPU use, an NVIDIA driver that supports CUDA 13.0 or newer.

```powershell
cd C:\forensiface
py -3.11 -m venv venv            # or, with uv: uv venv --python 3.11 --seed venv
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt  # includes the CUDA PyTorch wheel (large download)
```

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
