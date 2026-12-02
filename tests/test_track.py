from forensiface.detect.track import IoUTracker, iou


def box(x, y=0, size=100):
    return [x, y, x + size, y + size]


def test_iou():
    assert iou(box(0), box(0)) == 1.0
    assert iou(box(0), box(200)) == 0.0
    assert abs(iou(box(0), box(50)) - 1 / 3) < 1e-9


def test_moving_faces_keep_their_ids_even_when_order_changes():
    tracker = IoUTracker()
    first = tracker.update(0, [box(0), box(500)])
    second = tracker.update(1, [box(510), box(10)])
    assert first == [0, 1]
    assert second == [1, 0]


def test_gap_within_limit_keeps_id_and_longer_gap_starts_a_new_one():
    tracker = IoUTracker(max_gap=2)
    assert tracker.update(0, [box(0)]) == [0]
    assert tracker.update(1, []) == []
    assert tracker.update(3, [box(0)]) == [0]  # frames 1 and 2 missed
    assert tracker.update(7, [box(0)]) == [1]  # frames 4, 5 and 6 missed


def test_far_jump_is_a_new_track_and_one_track_takes_only_one_box():
    tracker = IoUTracker()
    tracker.update(0, [box(0)])
    assert tracker.update(1, [box(400)]) == [1]
    assert sorted(tracker.update(2, [box(400), box(405)])) == [1, 2]
