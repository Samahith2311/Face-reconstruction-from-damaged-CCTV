"""Recover frames from a damaged H.264 recording: raw Annex B streams and MP4 files.

Find the NAL units, find the SPS/PPS, cut the stream into GOPs at IDR frames, decode each GOP on
its own and skip the ones that cannot be decoded. An MP4 whose index (moov) is gone is read by
scanning its media data for length-prefixed NAL units. The original file is only read: all work is
done on a copy, and both hashes are logged.

Limits (reported, not hidden): only H.264 with one slice-start per picture is counted exactly; a
GOP that decodes can still contain concealed damage; an MP4 without in-band SPS/PPS that loses its
index cannot be decoded; time gaps between recovered GOPs are not represented in the output.
"""

import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np

from forensiface.app.custody import CaseLog
from forensiface.utils.custody import sha256_file

START = b"\x00\x00\x00\x01"
SPS, PPS, IDR = 7, 8, 5
VCL = (1, 5)
VALID_TYPES = range(1, 13)


def first_mb(payload: bytes) -> int | None:
    """first_mb_in_slice, the first Exp-Golomb code after the NAL header byte."""
    value = int.from_bytes(payload[1:5].ljust(4, b"\x00"), "big")
    zeros = 32 - value.bit_length()
    if zeros > 15:
        return None
    return (value >> (32 - (2 * zeros + 1))) - 1


def _nal(data: bytes, start: int, end: int) -> dict | None:
    """A NAL record for data[start:end], or None if its header byte is not plausible."""
    if end <= start or data[start] & 0x80 or (data[start] & 0x1F) not in VALID_TYPES:
        return None
    kind = data[start] & 0x1F
    return {"start": start, "end": end, "type": kind,
            "first_mb": first_mb(data[start:end]) if kind in VCL else None}


def annexb_nals(data: bytes) -> list[dict]:
    arr = np.frombuffer(data, np.uint8)
    if len(arr) < 4:
        return []
    hits = np.flatnonzero((arr[:-2] == 0) & (arr[1:-1] == 0) & (arr[2:] == 1))
    nals = []
    for i, hit in enumerate(hits):
        start, end = int(hit) + 3, int(hits[i + 1]) if i + 1 < len(hits) else len(data)
        while end > start and data[end - 1] == 0:
            end -= 1
        nal = _nal(data, start, end)
        if nal:
            nals.append(nal)
    return nals


def _chain(data: bytes, pos: int, limit: int, need: int) -> list[dict]:
    """Up to ``need`` consecutive length-prefixed NALs from ``pos`` (fewer if the chain breaks)."""
    found = []
    while len(found) < need and pos + 5 <= limit:
        size = int.from_bytes(data[pos:pos + 4], "big")
        nal = _nal(data, pos + 4, pos + 4 + size) if size and pos + 4 + size <= limit else None
        if not nal:
            break
        found.append(nal)
        pos += 4 + size
    return found


def length_prefixed_nals(data: bytes, region: tuple[int, int] | None = None) -> list[dict]:
    """NALs of an MP4's media data (4-byte length prefixes), resynchronising after damage.

    Without ``region`` the whole file is searched. A resync point is a position where three NALs
    follow one another exactly."""
    start, end = region or (0, len(data))
    arr = np.frombuffer(data, np.uint8)
    header = arr[4:] if len(arr) > 4 else arr[:0]
    plausible = np.zeros(len(arr), bool)
    kinds = header & 0x1F
    plausible[:len(header)] = (arr[:len(header)] == 0) & ((header & 0x80) == 0) & \
        np.isin(kinds, (1, 5, 6, 7, 8, 9))
    nals, pos = [], start
    while pos + 5 <= end:
        if len(chain := _chain(data, pos, end, 1)) == 1:
            nals.append(chain[0])
            pos = chain[0]["end"]
            continue
        candidates = np.flatnonzero(plausible[pos + 1:end - 4]) + pos + 1
        pos = next((int(c) for c in candidates if len(_chain(data, int(c), end, 3)) == 3), end)
    return nals


def _mdat_region(data: bytes) -> tuple[int, int] | None:
    from forensiface.recover.corrupt import media_region, top_level_boxes
    if not any(kind == "mdat" for kind, *_ in top_level_boxes(data)):
        return None
    return media_region(data)


def parse(data: bytes) -> tuple[str, list[dict]]:
    """(format, NAL units). Both readings are tried; the one with more SPS and IDR NALs wins."""
    as_annexb = annexb_nals(data)
    region = _mdat_region(data)
    as_mp4 = length_prefixed_nals(data, region)

    def score(nals):
        return sum(n["type"] in (SPS, IDR) for n in nals)
    if score(as_annexb) == 0 and score(as_mp4) == 0:
        return "unknown", []
    return ("annexb", as_annexb) if score(as_annexb) >= score(as_mp4) else ("mp4", as_mp4)


def split_gops(data: bytes, nals: list[dict]) -> tuple[list[dict], int]:
    """GOPs (each starts at an IDR slice with first_mb 0) and the NAL bytes outside every GOP."""
    gops, current, sps, pps = [], None, None, None
    new_sps = new_pps = None
    outside = 0
    for nal in nals:
        blob = data[nal["start"]:nal["end"]]
        if nal["type"] == SPS:
            new_sps = blob
        elif nal["type"] == PPS:
            new_pps = blob
        elif nal["type"] == IDR and nal["first_mb"] == 0:
            in_band = new_sps is not None and new_pps is not None
            sps, pps = new_sps or sps, new_pps or pps
            new_sps = new_pps = None
            current = {"nals": [nal], "blobs": [blob], "sps": sps, "pps": pps, "in_band": in_band}
            gops.append(current)
        elif nal["type"] in VCL and current is not None:
            current["nals"].append(nal)
            current["blobs"].append(blob)
        else:
            outside += nal["end"] - nal["start"]
    for g in gops:
        g["expected"] = sum(n["type"] in VCL and n["first_mb"] == 0 for n in g["nals"])
        g["offset"] = g["nals"][0]["start"]
        g["bytes"] = b"".join(START + b for b in ([g["sps"], g["pps"]] if g["sps"] and g["pps"]
                                                   else []) + g["blobs"])
    return gops, outside


def decode(stream: bytes, keep: bool = False) -> tuple[int, list[str], list]:
    """(frame count, md5 of each frame, frames if ``keep``) decoding ``stream`` with OpenCV/FFmpeg."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "gop.h264"
        path.write_bytes(stream)
        capture, hashes, frames = cv2.VideoCapture(str(path)), [], []
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                hashes.append(hashlib.md5(frame.tobytes()).hexdigest())
                if keep:
                    frames.append(frame)
        finally:
            capture.release()
    return len(hashes), hashes, frames


def recover(source: Path | str, out_dir: Path | str, log: CaseLog | None = None,
            keep_frames: bool = False) -> dict:
    """Recover what can be decoded from ``source`` into the new folder ``out_dir``.

    Writes recovered.h264 (the decodable GOPs, bit-for-bit) and recovery_report.json. Returns the
    report, which also has ``frames`` (BGR arrays) when ``keep_frames``. An unrecoverable file gives
    a report with zero frames and no recovered.h264, not an error.
    """
    source, out_dir = Path(source), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    original_hash = sha256_file(source)
    work = out_dir / f"work_copy{source.suffix}"
    shutil.copyfile(source, work)
    copy_hash = sha256_file(work)
    if log:
        log.record("recover_input", work, role="work_copy",
                   parameters={"original": str(source.resolve()), "original_sha256": original_hash,
                               "copy_sha256": copy_hash})
    data = work.read_bytes()
    fmt, nals = parse(data)
    gops, outside = split_gops(data, nals)
    report = {"source": str(source), "format": fmt, "bytes": len(data),
              "sha256_original": original_hash, "sha256_copy": copy_hash,
              "nal_units": len(nals), "sps_found": any(n["type"] == SPS for n in nals),
              "pps_found": any(n["type"] == PPS for n in nals),
              "idr_pictures": len(gops), "bytes_outside_gops": outside, "gops": [], "notes": []}
    if fmt == "unknown":
        report["notes"].append("no H.264 NAL units found: the file is not recognisable as H.264 "
                               "video (or its media data is destroyed)")
    elif not gops:
        report["notes"].append("no IDR picture found: nothing can be decoded on its own")
    kept, frames, hashes = [], [], []
    for number, gop in enumerate(gops):
        entry = {"gop": number, "offset": gop["offset"], "bytes": len(gop["bytes"]),
                 "expected_frames": gop["expected"], "sps_pps": "in stream" if gop["in_band"]
                 else ("carried from an earlier GOP" if gop["sps"] else "MISSING")}
        if not (gop["sps"] and gop["pps"]):
            entry.update(decoded_frames=0, status="undecodable",
                         reason="no SPS/PPS (parameter sets) before this GOP: the decoder cannot "
                                "start; they are normally in the MP4 index, which is gone")
        else:
            count, md5s, images = decode(gop["bytes"], keep_frames)
            status = "ok" if count == gop["expected"] else ("partial" if count else "undecodable")
            entry.update(decoded_frames=count, status=status,
                         reason="" if status == "ok" else
                         f"decoder produced {count} of {gop['expected']} pictures (damaged data)")
            if count:
                kept.append(gop["bytes"])
                hashes += md5s
                frames += images
        report["gops"].append(entry)
    report.update(
        frames_expected=sum(g["expected_frames"] for g in report["gops"]),
        frames_recovered=len(hashes), frame_md5=hashes,
        gops_ok=sum(g["status"] == "ok" for g in report["gops"]),
        gops_partial=sum(g["status"] == "partial" for g in report["gops"]),
        gops_undecodable=sum(g["status"] == "undecodable" for g in report["gops"]))
    report["notes"].append("Frames are numbered consecutively; time gaps left by lost GOPs are not "
                           "represented. Decoded frames can still hold concealed damage.")
    if kept:
        stream = out_dir / "recovered.h264"
        stream.write_bytes(b"".join(kept))
        report["recovered_stream"] = str(stream)
    (out_dir / "recovery_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if log:
        for name in ("recovered.h264", "recovery_report.json"):
            if (out_dir / name).is_file():
                log.record("recover_output", out_dir / name, role="export",
                           parameters={"format": fmt, "frames_recovered": len(hashes)})
    if sha256_file(source) != original_hash:
        raise OSError("the original changed during recovery")  # must never happen
    if keep_frames:
        report["frames"] = frames
    return report
