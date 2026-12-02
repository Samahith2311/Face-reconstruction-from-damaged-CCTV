"""Greedy IoU tracker: the same face keeps one track id while its boxes keep overlapping."""

from collections.abc import Sequence


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection over union of two (x1, y1, x2, y2) boxes."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    overlap = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return float(overlap / union)


class IoUTracker:
    """Link boxes across frames.

    A track survives ``max_gap`` frames without a match. Overlap is the only cue, so a face that
    jumps far, or returns after a longer gap, gets a new id.
    """

    def __init__(self, iou_threshold: float = 0.3, max_gap: int = 10):
        self.iou_threshold = iou_threshold
        self.max_gap = max_gap
        self._tracks: dict[int, tuple[int, Sequence[float]]] = {}  # id -> (last frame, last box)
        self._next_id = 0

    def update(self, frame_index: int, boxes: Sequence[Sequence[float]]) -> list[int]:
        """Return one track id per box, in the same order."""
        alive = {
            track: box
            for track, (last, box) in self._tracks.items()
            if frame_index - last <= self.max_gap + 1
        }
        pairs = sorted(
            ((iou(old, box), track, i) for track, old in alive.items()
             for i, box in enumerate(boxes)),
            key=lambda pair: -pair[0],
        )
        ids: list[int | None] = [None] * len(boxes)
        used: set[int] = set()
        for overlap, track, i in pairs:
            if overlap >= self.iou_threshold and track not in used and ids[i] is None:
                ids[i] = track
                used.add(track)
        for i, box in enumerate(boxes):
            if ids[i] is None:
                ids[i] = self._next_id
                self._next_id += 1
            self._tracks[ids[i]] = (frame_index, box)
        return ids
