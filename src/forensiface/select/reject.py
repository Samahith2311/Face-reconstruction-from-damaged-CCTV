"""Reject detections that do not behave like a real face.

Four independent checks: noise level of the crop, landmark layout, motion against the track's
recent history, and embedding similarity to the rest of the track. A face failing any of them is never selected.
Each check only compares a track with itself, so a consistently wrong track can still pass.
"""

import numpy as np

# landmarks may sit this fraction of the box size outside the box before they count as outside
LANDMARK_MARGIN = 0.05
# the motion check looks at this many accepted boxes, and forgets them after this many frames
HISTORY = 5
MAX_HISTORY_GAP = 11
CHECK_FIELDS = (
    "noise_ok", "landmarks_ok", "temporal_ok", "identity_ok",
    "eye_bbox_ratio", "nose_height", "centre_jump", "size_change", "track_cosine", "rejected_reason",
)


def unit(vector: np.ndarray) -> np.ndarray:
    return vector / (np.linalg.norm(vector) + 1e-12)


def median_embedding(faces: list[dict]) -> np.ndarray | None:
    """Unit-length element-wise median of the faces' unit embeddings, None if there are none."""
    vectors = [unit(f["embedding"]) for f in faces if f["embedding"] is not None]
    return unit(np.median(vectors, axis=0)) if vectors else None


def check_landmarks(bbox, landmarks, gates: dict) -> tuple[bool, float, float | str]:
    """(plausible layout, eye distance / box width, nose height).

    Nose height is 0 at the eye line and 1 at the mouth, measured at right angles to the eye line,
    and "" if the mouth is not below the eyes. A head tilted far back puts it slightly below 0.
    """
    points = np.asarray(landmarks, dtype=float)
    x1, y1, x2, y2 = bbox
    width, height = max(x2 - x1, 1e-6), max(y2 - y1, 1e-6)
    eye_vector = points[1] - points[0]
    ratio = float(np.linalg.norm(eye_vector) / width)
    roll = np.arctan2(eye_vector[1], eye_vector[0])
    down = (points - points[:2].mean(axis=0)) @ np.array([-np.sin(roll), np.cos(roll)])
    mouth = down[3:5].mean()
    nose = float(down[2] / mouth) if mouth > 0 else ""
    margin = LANDMARK_MARGIN * np.array([width, height])
    inside = np.all(points >= np.array([x1, y1]) - margin) and np.all(
        points <= np.array([x2, y2]) + margin
    )
    # eye_vector[0] <= 0 means upside down or left and right eye swapped
    ok = (eye_vector[0] > 0 and nose != "" and -gates["max_nose_above_eyes"] <= nose < 1
          and inside and gates["min_eye_ratio"] <= ratio <= gates["max_eye_ratio"])
    return bool(ok), ratio, nose


def _centre_size(face: dict) -> tuple[np.ndarray, float]:
    centre = np.array([face["x1"] + face["x2"], face["y1"] + face["y2"]]) / 2
    return centre, float(np.sqrt((face["x2"] - face["x1"]) * (face["y2"] - face["y1"])))


def check_motion(track: list[dict], gates: dict) -> None:
    """Set temporal_ok on one track's faces, given in frame order.

    centre_jump is the distance from the position predicted by recent velocity, in face sizes per
    elapsed frame. size_change is the size ratio (>= 1) against the recent median. Only faces that
    pass are remembered, so one bad box does not poison the history.
    """
    history: list[tuple[int, np.ndarray, float]] = []
    for face in track:
        centre, size = _centre_size(face)
        if history and face["index"] - history[-1][0] > MAX_HISTORY_GAP:
            history = []
        if history:
            last_index, last_centre, _ = history[-1]
            gap = face["index"] - last_index
            steps = [(b[1] - a[1]) / (b[0] - a[0]) for a, b in zip(history, history[1:])]
            velocity = np.median(steps, axis=0) if steps else 0.0
            usual = float(np.median([h[2] for h in history]))
            jump = float(np.linalg.norm(centre - last_centre - velocity * gap) / (usual * gap))
            change = max(size / usual, usual / max(size, 1e-6))
            face["centre_jump"], face["size_change"] = jump, change
            face["temporal_ok"] = int(
                jump <= gates["max_centre_jump"]
                and change <= 1 + (gates["max_size_change"] - 1) * gap
            )
        if face["temporal_ok"]:
            history = [*history, (face["index"], centre, size)][-HISTORY:]


def by_track(faces: list[dict]) -> dict[int, list[dict]]:
    tracks: dict[int, list[dict]] = {}
    for face in faces:
        tracks.setdefault(face["track_id"], []).append(face)
    return tracks


def passes_shape_checks(face: dict) -> bool:
    return bool(face["noise_ok"] and face["landmarks_ok"] and face["temporal_ok"])


def run_shape_checks(faces: list[dict], gates: dict) -> None:
    """Noise, landmark and motion checks. Needs only boxes, landmarks and the noise level."""
    for face in faces:
        box = [face[name] for name in ("x1", "y1", "x2", "y2")]
        ok, ratio, nose = check_landmarks(box, face["landmarks"], gates)
        noise_ok = int(face["noise_sigma_full"] <= gates["max_noise_sigma"])
        face.update(noise_ok=noise_ok, landmarks_ok=int(ok), eye_bbox_ratio=ratio, nose_height=nose, temporal_ok=1,
                    centre_jump="", size_change="", identity_ok=1, track_cosine="",
                    rejected_reason="")
    for track in by_track(faces).values():
        check_motion([f for f in track if f["noise_ok"] and f["landmarks_ok"]], gates)


def merge_tracks(faces: list[dict], threshold: float) -> None:
    """Give tracks of the same person one track id, however far apart in time they are.

    Longest first, each track joins the most similar group whose median embedding is at least
    ``threshold`` similar. Two faces in the same frame are never the same person. The original id
    is kept in ``iou_track_id``; a group takes the smallest of its ids.
    """
    for face in faces:
        face["iou_track_id"] = face["track_id"]
    tracks = by_track(faces)
    usable = {t: [f for f in fs if passes_shape_checks(f)]
              for t, fs in tracks.items()}
    groups: list[dict] = []
    for track in sorted(tracks, key=lambda t: (-len(usable[t]), t)):
        median = median_embedding(usable[track])
        frames = {f["index"] for f in tracks[track]}
        best, best_cosine = None, threshold
        for group in groups:
            if median is None or group["median"] is None or frames & group["frames"]:
                continue
            cosine = float(median @ group["median"])
            if cosine >= best_cosine:
                best, best_cosine = group, cosine
        if best is None:
            groups.append({"ids": [track], "frames": frames, "median": median,
                           "faces": usable[track]})
        else:
            best["ids"].append(track)
            best["frames"] |= frames
            best["faces"] = best["faces"] + usable[track]
            best["median"] = median_embedding(best["faces"])
    for group in groups:
        for track in group["ids"]:
            for face in tracks[track]:
                face["track_id"] = min(group["ids"])


def run_identity_check(faces: list[dict], gates: dict) -> None:
    """Compare each face with its track's median embedding, then record why faces were rejected.

    The median uses faces that passed the shape checks. A one-face track matches itself, so this
    check cannot reject it. Faces without an embedding are not judged.
    """
    for track in by_track(faces).values():
        median = median_embedding([f for f in track if passes_shape_checks(f)])
        for face in track:
            if median is not None and face["embedding"] is not None:
                cosine = float(unit(face["embedding"]) @ median)
                face["track_cosine"] = cosine
                face["identity_ok"] = int(cosine >= gates["min_track_cosine"])
    names = (("noise_ok", "noise"), ("landmarks_ok", "landmarks"), ("temporal_ok", "temporal"),
             ("identity_ok", "identity"))
    for face in faces:
        face["rejected_reason"] = "+".join(label for key, label in names if not face[key])
