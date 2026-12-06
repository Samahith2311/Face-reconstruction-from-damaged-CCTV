# Data and ethics

This project processes faces. A face and a face embedding are biometric personal data. These rules
apply to every video other than the developer's own, and are the safe default for those too. This
is a working policy, not legal advice; check the law that applies (for example India's DPDP Act
2023 or the GDPR) and any ethics approval your institution requires.

## Consent before recording or processing

- Get written consent from each person before their video is processed. A verbal yes is not enough.
- The consent states: who processes it, for what purpose (research on restoring damaged CCTV
  footage), what is done (synthetic damage, face detection, recognition embeddings, restoration),
  where it is stored, how long it is kept, and that consent can be withdrawn without a reason.
- Do not use videos of children, or of people who cannot consent for themselves.
- Do not use footage of bystanders or real CCTV of people who have not consented.
- On withdrawal, delete the video, every derived crop, embedding, map and figure, and tell the
  person it is done.

## Storage

- Videos and everything derived from them stay on this laptop only. No cloud storage, email, chat
  apps, shared drives or online tools.
- Never commit them. `data/raw/`, `data/damaged/` and `outputs/` are ignored by git, as are
  `*.mp4` and `*.avi`. Images saved anywhere else are **not** ignored: check `git status` before
  each commit, and `git ls-files` before any push.
- Keep the disk encrypted and the account password protected.
- Keep consent forms apart from the videos. Use labels such as `person1`, never names, in file
  names, tables and commits.
- Delete the data when the project or the agreed period ends.

## Publishing faces

- No face image of anyone appears in a paper, slide, poster, README or repository without that
  person's **explicit written consent to publication of the image**. Consent to take part in the
  experiment does not cover publication.
- This includes crops, restored outputs, overlays, comparison grids and thumbnails.
- Restored or fused faces can show features the person does not have. Label them as synthetic
  reconstructions, never as photographs.

## Use of results

- This is research code. Its outputs are not evidence and must not be used to identify anyone.
  Generative restorers can produce a convincing face of the wrong person.
- The "observed / inferred" overlay is a weak hint (its main criterion failed on the development
  set, see `step5_results.md`). It does not certify any pixel.

## Licences of the models

Checked on 2026-12-06 against the licence files on this machine (not legal advice; terms can
change, and weights downloaded later may carry other terms). Any use beyond non-commercial research
needs a fresh check.

| Component | Licence, and where it was checked | Consequence |
|---|---|---|
| InsightFace code | MIT: `insightface-2.1.dist-info/METADATA` | |
| InsightFace pretrained models (`buffalo_l`, glintr100) | "non-commercial research only", same METADATA. The model files carry no licence text of their own | no commercial use without permission from the authors |
| GFPGAN | `third_party/GFPGAN/LICENSE`: Apache 2.0 for GFPGAN itself, but it lists third-party components under other terms: basicsr (Apache 2.0), StyleGAN2 (NVIDIA licence), DFDNet (CC BY-NC-SA 4.0, non-commercial), and BSD-3, MIT and MPL parts | treat the whole as non-commercial unless each component is cleared |
| CodeFormer | `third_party/CodeFormer/LICENSE`: S-Lab License 1.0, "non-commercial purpose" | non-commercial use only; commercial use needs the authors' permission |
| LPIPS | `lpips-0.1.4.dist-info/LICENSE`, full text read: BSD 2-clause (Zhang, Isola, Efros, Shechtman, Wang, 2018) | keep the copyright notice. The torchvision backbone weights LPIPS loads are not covered by this file: UNVERIFIED |
| FFmpeg binary on PATH (used only to encode test streams) | WinGet `Gyan.FFmpeg` 9.1 full build: `LICENSE` is GPL v3, and `ffmpeg -version` shows `--enable-gpl --enable-version3` | GPL v3; fine for running locally, matters only if redistributed. Not redistributed here |
| FFmpeg inside OpenCV (decoding) | `opencv_python-5.1.0.95.dist-info/LICENSE-3RD-PARTY.txt`: "FFmpeg is redistributed within all opencv-python packages", followed by the LGPL 2.1 text. opencv-python itself: MIT (`LICENSE.txt`) | LGPL 2.1. The exact build flags of the bundled DLL were not checked: UNVERIFIED |
| Streamlit | `streamlit-1.68.0.dist-info/METADATA`: `License-Expression: Apache-2.0`. No licence text file is installed in the dist-info | Apache 2.0 per metadata only; full licence text not on disk: UNVERIFIED |

Re-checked 2026-12-06 against the same files. Not checked anywhere: the licence of each downloaded
weight file (GFPGAN, CodeFormer, glintr100, w600k, buffalo_l); they carry no licence text on disk.
Treat them as UNVERIFIED beyond what their repositories state above.

The model weights are downloaded by the scripts and are not redistributed in this repository.

## Consent record, final test (subject IDs only)

Recorded 2026-12-06 from the developer's statement in the session. A subject without a recorded
"yes" is excluded from the final test. S2 and S3 were first recorded as not given (unfilled
placeholders) and updated the same day when the developer confirmed "yes". Their dates and
sources were filled in later the same day from a further statement by the developer.

| Subject | File | Consent | Date given | Source |
|---|---|---|---|---|
| S1 (developer) | clip3_original.mp4 | yes | 2026-12-06 | direct file |
| S2 | person2_original.mp4 | yes (confirmed by the developer 2026-12-06) | 2026-12-06 | WhatsApp-recompressed |
| S3 | person3_original.mp4 | yes (confirmed by the developer 2026-12-06) | 2026-12-06 | direct file |

S5 (extra_01.mp4): adult family member of the developer; consent yes, given verbally in person on 2026-12-06; source direct file; use: demo in the dashboard only; the file stays on the developer's laptop only, is not published or shared, and will be deleted on request. S5 is NOT part of the final test (final-v1), and no result in docs/final_results.md includes it.
