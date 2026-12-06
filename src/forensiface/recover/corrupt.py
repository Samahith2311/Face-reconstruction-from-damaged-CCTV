"""Seeded corruption of video files, to test recovery. Each function returns the new bytes and a
log of exactly what it did. Nothing here reads or writes files: callers pass and receive bytes."""

import numpy as np

BLOCK = 4096
# three levels per kind (1 = mild, 3 = severe)
LEVELS = {
    "truncate": (0.75, 0.5, 0.25),          # fraction of the file kept
    "header": (1024, 16384, 262144),        # bytes zeroed at the start
    "moov": (None, None, None),             # the MP4 index destroyed (one level)
    "flip": (10, 100, 1000),                # bytes flipped in the media data
    "zero": (5, 20, 80),                    # 4 KiB blocks zeroed
    "delete": (5, 20, 80),                  # 4 KiB chunks removed
}


def top_level_boxes(data: bytes) -> list[tuple[str, int, int, int]]:
    """(type, start, header size, total size) of the MP4 boxes at the top level, as far as they parse."""
    boxes, pos = [], 0
    while pos + 8 <= len(data):
        size, kind = int.from_bytes(data[pos:pos + 4], "big"), data[pos + 4:pos + 8]
        header = 8
        if size == 1 and pos + 16 <= len(data):
            size, header = int.from_bytes(data[pos + 8:pos + 16], "big"), 16
        elif size == 0:
            size = len(data) - pos
        if size < header or not all(32 <= b < 127 for b in kind):
            break
        boxes.append((kind.decode("ascii"), pos, header, min(size, len(data) - pos)))
        pos += size
    return boxes


def media_region(data: bytes) -> tuple[int, int]:
    """Where the media data is: the mdat payload of an MP4, else the whole file."""
    for kind, start, header, size in top_level_boxes(data):
        if kind == "mdat":
            return start + header, start + size
    return 0, len(data)


def truncate(data: bytes, keep: float) -> tuple[bytes, dict]:
    kept = int(len(data) * keep)
    return data[:kept], {"op": "truncate", "kept_bytes": kept, "lost_bytes": len(data) - kept}


def zero_header(data: bytes, count: int) -> tuple[bytes, dict]:
    count = min(count, len(data))
    return bytes(count) + data[count:], {"op": "zero_header", "bytes": count}


def destroy_moov(data: bytes) -> tuple[bytes, dict]:
    """Zero the whole moov box (the index). A file without one is returned unchanged."""
    for kind, start, _, size in top_level_boxes(data):
        if kind == "moov":
            return (data[:start] + bytes(size) + data[start + size:],
                    {"op": "destroy_moov", "start": start, "bytes": size})
    return data, {"op": "destroy_moov", "note": "no moov box found, nothing changed"}


def flip_bytes(data: bytes, rng: np.random.Generator, count: int) -> tuple[bytes, dict]:
    """XOR ``count`` random bytes of the media data with a random non-zero value."""
    start, end = media_region(data)
    out, count = bytearray(data), min(count, max(end - start, 0))
    where = np.sort(rng.choice(end - start, count, replace=False) + start) if count else []
    for position in where:
        out[position] ^= int(rng.integers(1, 256))
    return bytes(out), {"op": "flip_bytes", "positions": [int(p) for p in where]}


def _block_starts(rng: np.random.Generator, start: int, end: int, count: int) -> list[int]:
    blocks = (end - start) // BLOCK
    chosen = rng.choice(blocks, min(count, blocks), replace=False) if blocks > 0 else []
    return sorted(start + int(b) * BLOCK for b in chosen)


def zero_blocks(data: bytes, rng: np.random.Generator, count: int) -> tuple[bytes, dict]:
    out, starts = bytearray(data), _block_starts(rng, *media_region(data), count)
    for s in starts:
        out[s:s + BLOCK] = bytes(BLOCK)
    return bytes(out), {"op": "zero_blocks", "block_bytes": BLOCK, "starts": starts}


def delete_chunks(data: bytes, rng: np.random.Generator, count: int) -> tuple[bytes, dict]:
    starts, out, last = _block_starts(rng, *media_region(data), count), [], 0
    for s in starts:
        out.append(data[last:s])
        last = s + BLOCK
    out.append(data[last:])
    return b"".join(out), {"op": "delete_chunks", "chunk_bytes": BLOCK, "starts": starts}


def corrupt(data: bytes, kind: str, level: int, seed: int) -> tuple[bytes, dict]:
    """Apply one corruption ``kind`` at ``level`` (1-3). Same input and seed give the same output."""
    if kind not in LEVELS or level not in (1, 2, 3):
        raise ValueError(f"kind must be one of {sorted(LEVELS)} and level 1, 2 or 3")
    amount, rng = LEVELS[kind][level - 1], np.random.default_rng(seed)
    out, detail = {
        "truncate": lambda: truncate(data, amount),
        "header": lambda: zero_header(data, amount),
        "moov": lambda: destroy_moov(data),
        "flip": lambda: flip_bytes(data, rng, amount),
        "zero": lambda: zero_blocks(data, rng, amount),
        "delete": lambda: delete_chunks(data, rng, amount),
    }[kind]()
    return out, {"kind": kind, "level": level, "seed": seed, "bytes_before": len(data),
                 "bytes_after": len(out), **detail}
