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

Check each licence text before any use beyond non-commercial research; terms can change. The table
was written from memory and was **not** verified against the licence files.

| Component | Licence as understood here | Consequence |
|---|---|---|
| InsightFace code | MIT | |
| InsightFace pretrained models (`buffalo_l`, glintr100) | non-commercial research only | no commercial use without permission from the authors |
| GFPGAN | Apache 2.0, with third-party components under their own terms (some non-commercial) | treat as non-commercial unless checked |
| CodeFormer | S-Lab License 1.0 | non-commercial use only; commercial use needs the authors' permission |

The model weights are downloaded by the scripts and are not redistributed in this repository.
