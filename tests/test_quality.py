import cv2
import numpy as np
import pytest
from skimage import data

from forensiface.damage.simulator import CCTVDamageSimulator
from forensiface.detect.detector import PROJECT_ROOT
from forensiface.select.quality import (
    DEFAULT_WEIGHTS,
    combined_score,
    gate_values,
    head_pose,
    quality_metrics,
)
from forensiface.utils.align import ARCFACE_112, FFHQ_512, align_face, similarity_transform

BOX = [20, 20, 180, 180]
# frontal landmarks placed inside BOX
FRONTAL = ARCFACE_112 * 1.4 + 22


def textured(seed=0):
    """Coloured shapes on a mid-brightness background: sharp, well exposed, undamaged."""
    rng = np.random.default_rng(seed)
    frame = np.full((200, 200, 3), (90, 140, 170), np.uint8)
    for _ in range(120):
        x, y = (int(v) for v in rng.integers(0, 190, 2))
        level = int(rng.integers(30, 230))
        colour = (level - 20, level, level + 20)  # tinted, so never read as a gray block
        cv2.rectangle(frame, (x, y), (x + 9, y + 9), colour, -1)
    return frame


def metrics(frame, landmarks=FRONTAL, box=BOX):
    return quality_metrics(frame, box, 0.9, landmarks)


def test_blur_lowers_sharpness_even_with_salt_and_pepper_noise():
    sharp = textured()
    blurred = cv2.GaussianBlur(sharp, (0, 0), 4)
    noisy = blurred.copy()
    draw = np.random.default_rng(1).random((200, 200))
    noisy[draw < 0.01] = 0
    noisy[draw > 0.99] = 255

    assert metrics(sharp)["sharpness"] > metrics(blurred)["sharpness"] + 0.3
    assert metrics(sharp)["sharpness"] > metrics(noisy)["sharpness"] + 0.3


def noisy(frame, sigma, seed=0):
    noise = np.random.default_rng(seed).normal(0, sigma, frame.shape)
    return np.clip(frame + noise, 0, 255).astype(np.uint8)


# A real face photo with hair, shipped with scikit-image. Its pure black is lifted: the block
# detector reads flat black as lost macroblocks, which would hide what the crack tests measure.
PHOTO = np.maximum(cv2.resize(data.astronaut()[60:220, 150:310, ::-1], (200, 200)), 16)


@pytest.mark.parametrize("crop", [textured(), PHOTO], ids=["textured", "photo"])
@pytest.mark.parametrize("sigma", [8, 15, 30])
def test_sharp_beats_blurred_and_noisy_blurred(crop, sigma):
    blurred = cv2.GaussianBlur(crop, (0, 0), 3)
    sharp = metrics(crop)["sharpness"]

    assert sharp > metrics(blurred)["sharpness"] + 0.1
    assert sharp > metrics(noisy(blurred, sigma))["sharpness"] + 0.1


@pytest.mark.parametrize("sigma", [8, 15, 30, 50])
def test_noise_alone_does_not_raise_sharpness(sigma):
    blurred = cv2.GaussianBlur(PHOTO, (0, 0), 3)
    flat = np.full((200, 200, 3), 128, np.uint8)

    for crop in (blurred, cv2.GaussianBlur(textured(), (0, 0), 3), flat):
        assert metrics(noisy(crop, sigma))["sharpness"] < metrics(crop)["sharpness"] + 0.005


def test_embed_norm_grows_with_the_vector_length_and_is_zero_without_one():
    short, long = (quality_metrics(textured(), BOX, 0.9, FRONTAL, np.full(512, v))
                   for v in (0.2, 1.0))

    assert 0 == metrics(textured())["embed_norm"] < short["embed_norm"] < long["embed_norm"] < 1


@pytest.mark.parametrize("gray", [0, 128])
def test_blocks_raise_corruption_in_proportion(gray):
    clean = textured()
    damaged = clean.copy()
    damaged[20:100, 20:180] = gray  # top half of the face box

    assert metrics(clean)["corruption"] < 0.05
    assert abs(metrics(damaged)["corruption"] - 0.5) < 0.1


def test_crack_lines_raise_corruption():
    clean = np.full((200, 200, 3), (90, 140, 170), np.uint8)
    cracked = clean.copy()
    for start, end in (((20, 40), (180, 90)), ((40, 180), (150, 20))):
        cv2.line(cracked, start, end, (20, 20, 20), 2, cv2.LINE_AA)

    assert metrics(clean)["line_fraction"] == 0
    assert metrics(cracked)["line_fraction"] > 0.01


@pytest.mark.parametrize("seed", range(10))
def test_the_simulators_cracks_raise_corruption_on_a_face_photo(seed):
    cracked = CCTVDamageSimulator({"cracks": {}}, seed).apply(PHOTO, 0, 1)[0]

    assert metrics(PHOTO)["corruption"] < 0.01
    assert metrics(cracked)["corruption"] > metrics(PHOTO)["corruption"] + 0.03


def test_hair_eyebrows_and_thick_glasses_hardly_raise_corruption():
    drawn = PHOTO.copy()
    for centre in (65, 135):
        cv2.ellipse(drawn, (centre, 85), (28, 20), 0, 0, 360, (25, 25, 25), 6, cv2.LINE_AA)
        cv2.ellipse(drawn, (centre, 55), (26, 8), 0, 180, 360, (30, 40, 60), 7, cv2.LINE_AA)
    cv2.line(drawn, (93, 83), (107, 83), (25, 25, 25), 5, cv2.LINE_AA)
    rng = np.random.default_rng(3)
    for _ in range(150):  # hair strands
        x, y = int(rng.integers(20, 180)), int(rng.integers(20, 50))
        end = (x + int(rng.integers(-8, 9)), y + int(rng.integers(4, 14)))
        cv2.line(drawn, (x, y), end, (20, 25, 35), 1, cv2.LINE_AA)

    assert metrics(drawn)["corruption"] < metrics(PHOTO)["corruption"] + 0.02


def test_exposure_penalizes_dark_bright_and_flat():
    normal = textured()
    dark = (normal * 0.1).astype(np.uint8)
    bright = np.clip(normal.astype(int) + 150, 0, 255).astype(np.uint8)
    flat = np.full_like(normal, (90, 140, 170))
    good = metrics(normal)["exposure"]

    assert good > 0.7
    for bad in (dark, bright, flat):
        assert metrics(bad)["exposure"] < good - 0.4


def test_blockiness_detects_an_8x8_grid():
    smooth = cv2.GaussianBlur(textured(), (0, 0), 3)
    ok, buffer = cv2.imencode(".jpg", smooth, [cv2.IMWRITE_JPEG_QUALITY, 8])
    assert ok
    jpeg = cv2.imdecode(buffer, cv2.IMREAD_COLOR)

    assert metrics(smooth)["blockiness"] < 0.1
    assert metrics(jpeg)["blockiness"] > metrics(smooth)["blockiness"] + 0.2


def test_frontalness_drops_when_turned_tilted_or_nodding():
    frame = textured()
    frontal = metrics(frame)["frontalness"]
    turned, nodding = FRONTAL.copy(), FRONTAL.copy()
    turned[2, 0] += 15
    nodding[2, 1] += 12
    angle = np.deg2rad(30)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    tilted = (FRONTAL - FRONTAL.mean(0)) @ rotation.T + FRONTAL.mean(0)

    assert frontal > 0.95
    for points in (turned, nodding, tilted):
        assert metrics(frame, points)["frontalness"] < frontal - 0.2
    assert head_pose(tilted)[2] == pytest.approx(30, abs=1)
    assert metrics(frame, np.zeros((5, 2)))["frontalness"] == 0


def test_face_size_and_box_outside_the_frame():
    frame = textured()
    assert metrics(frame, box=[0, 0, 56, 56])["face_size"] == 0.5
    outside = metrics(frame, box=[300, 300, 400, 400])
    assert outside["sharpness"] == 0 and outside["corruption"] == 1


def test_score_is_weighted_sum_and_keeps_every_metric_separate():
    result = metrics(textured())
    assert set(DEFAULT_WEIGHTS) <= set(result)
    assert all(0 <= result[name] <= 1 for name in DEFAULT_WEIGHTS)
    assert sum(DEFAULT_WEIGHTS.values()) == pytest.approx(0.95)
    # recorded, never scored: its sign depends on whether noise came before compression
    assert combined_score({**result, "blockiness": 0.0}) == combined_score(
        {**result, "blockiness": 1.0})
    assert combined_score(result, {"corruption": 1.0}) == pytest.approx(1 - result["corruption"])
    assert combined_score(result, {"sharpness": 2.0}) == pytest.approx(2 * result["sharpness"])
    with pytest.raises(ValueError):
        combined_score(result, {"sharpnes": 1.0})


def test_alignment_maps_landmarks_onto_the_template():
    angle, scale = 0.4, 2.5
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    moved = scale * ARCFACE_112 @ rotation.T + [300, 120]
    matrix = similarity_transform(moved, ARCFACE_112)

    np.testing.assert_allclose(moved @ matrix[:, :2].T + matrix[:, 2], ARCFACE_112, atol=1e-6)
    frame = np.zeros((600, 800, 3), np.uint8)
    assert align_face(frame, moved, 112).shape == (112, 112, 3)
    assert align_face(frame, FFHQ_512, 512).shape == (512, 512, 3)


def test_damage_edges_do_not_count_as_sharpness():
    blurred = cv2.GaussianBlur(textured(), (0, 0), 3)
    blocked = blurred.copy()
    blocked[40:90, 40:120] = 0
    blocked[120:150, 60:150] = 128

    # a little slack: the pixels left after excluding the blocks can be busier than the whole face
    assert metrics(blocked)["sharpness"] < metrics(blurred)["sharpness"] + 0.05


@pytest.mark.parametrize("bottom", [68, 100])  # 30% and 50% of the face box lost
def test_heavily_blocked_sharp_face_scores_below_mildly_blurred_clean_face(bottom):
    blurred = cv2.GaussianBlur(textured(), (0, 0), 1)
    blocked = textured()
    blocked[20:bottom, 20:180] = 0

    assert metrics(blocked)["sharpness"] > metrics(blurred)["sharpness"]
    assert combined_score(metrics(blocked)) < combined_score(metrics(blurred))


@pytest.mark.parametrize(
    "corruption, expected", [(0.0, 1), (0.05, 1), (0.225, 0.5), (0.40, 0), (0.9, 0)]
)
def test_corruption_gate_is_a_linear_ramp(corruption, expected):
    face = {"corruption": corruption, "det_score": 0.9, "face_height_px": 100}
    assert gate_values(face)["corruption_gate"] == pytest.approx(expected)


def test_detection_and_size_gates_and_their_product():
    good = {"corruption": 0.0, "det_score": 0.5, "face_height_px": 24}
    assert gate_values(good) == {"corruption_gate": 1, "det_gate": 1, "size_gate": 1, "gate": 1}
    assert gate_values({**good, "det_score": 0.49})["det_gate"] == 0
    assert gate_values({**good, "face_height_px": 23.9})["size_gate"] == 0
    assert gate_values({**good, "det_score": 0.1})["gate"] == 0

    result = metrics(textured())
    result["corruption"] = 0.225
    weighted = sum(
        w * (1 - result[n] if n in ("corruption", "blockiness") else result[n])
        for n, w in DEFAULT_WEIGHTS.items()
    )
    assert combined_score(result) == pytest.approx(0.5 * weighted)

def test_deep_shadow_is_not_read_as_lost_blocks():
    # a backlit face: near-black in the middle, fading smoothly into the surroundings
    y, x = np.mgrid[0:200, 0:200]
    level = np.clip((np.hypot(x - 100, y - 100) - 50) * 0.5, 2, 60).astype(np.uint8)
    shadow = cv2.cvtColor(level, cv2.COLOR_GRAY2BGR)
    blocked = textured()
    blocked[48:112, 48:144] = 0

    assert metrics(shadow)["block_fraction"] < 0.05
    assert metrics(blocked)["block_fraction"] > 0.15


CLEAN_CLIP = PROJECT_ROOT / "data" / "raw" / "me_walk_half.mp4"


@pytest.mark.skipif(not CLEAN_CLIP.is_file(), reason="the local clean clip is not in the repository")
def test_corruption_gates_under_one_percent_of_the_clean_clips_faces():
    from forensiface.detect.detector import FaceDetector
    from forensiface.select.selector import detect_faces
    from forensiface.utils.io import read_frames

    _, faces = detect_faces(read_frames(CLEAN_CLIP), FaceDetector())
    gated = [f for f in faces if f["corruption_gate"] == 0]
    penalised = [f for f in faces if f["corruption_gate"] < 1]
    print(f"clean faces {len(faces)}, gated {len(gated)}, penalised {len(penalised)}")

    assert len(faces) > 300
    assert len(gated) < 0.01 * len(faces)
    assert len(penalised) < 0.01 * len(faces)


@pytest.mark.parametrize("sigma, salt_pepper", [(15, 0.02), (30, 0.05), (50, 0.1), (80, 0.25)])
@pytest.mark.parametrize("crop", [np.full((200, 200, 3), 128, np.uint8), PHOTO],
                         ids=["flat", "photo"])
def test_heavy_noise_does_not_count_as_cracks(crop, sigma, salt_pepper):
    damaged = noisy(crop, sigma)
    draw = np.random.default_rng(1).random(damaged.shape[:2])
    damaged[draw < salt_pepper / 2] = 0
    damaged[draw > 1 - salt_pepper / 2] = 255

    assert metrics(damaged)["line_fraction"] < metrics(crop)["line_fraction"] + 0.02


def test_uniform_noise_does_not_count_as_cracks():
    noise = np.random.default_rng(0).integers(0, 256, (200, 200, 3)).astype(np.uint8)

    assert metrics(noise)["line_fraction"] < 0.02
