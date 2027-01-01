"""Frame timing and source-ID runs from recordings with a Gray-code or custom edge strips."""

import json
import subprocess
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .timecode import read_codes as gray_codes
from .storage import Stored, captures
from .v4l2rec import FLAG_ERROR


def timeline(codes, bits, frames=None):
    """Report adjacent gaps and the first capture of each ID occurring in one contiguous run.

    Negative IDs indicate unreadable strips. When the source length is unknown, steps use the
    shortest signed distance in the code space so rollover is a single forward step.
    """
    if not 1 <= bits <= 30 or frames is not None and not 0 < frames <= 1 << bits:
        raise ValueError("require 1..30 bits and a positive source length within the code space")
    codes = np.asarray(codes, dtype=np.int32)
    if codes.ndim != 1:
        raise ValueError("expected one ID per capture")
    limit = 1 << bits
    valid = (codes >= 0) & (codes < (frames or limit))
    at = np.flatnonzero(valid)
    adjacent = valid[1:] & valid[:-1]
    delta = np.diff(codes)
    steps = delta[adjacent]
    if frames is None:
        steps = (steps + limit // 2) % limit - limit // 2
    starts = np.flatnonzero(valid & np.r_[True, ~adjacent | (delta != 0)])
    ids, first, counts = np.unique(codes[starts], return_index=True, return_counts=True)
    positions = {int(code): int(i) for code, i in zip(ids[counts == 1], starts[first[counts == 1]])}
    interior = (
        np.count_nonzero(adjacent & (delta == 0) & (codes[1:] > 0) & (codes[1:] < frames - 1))
        if frames
        else None
    )
    report = {
        "interior_repeats": int(interior) if frames else None,
        "decoded": len(codes),
        "unreadable": int(np.count_nonzero(codes < 0)),
        "outside_range": int(np.count_nonzero((codes >= 0) & ~valid)),
        "first_id": int(codes[at[0]]) if at.size else None,
        "last_id": int(codes[at[-1]]) if at.size else None,
        "distinct_ids": len(ids),
        "ambiguous_ids": int(np.count_nonzero(counts > 1)),
        "repeats": int(np.count_nonzero(steps == 0)),
        "backward_steps": int(np.count_nonzero(steps < 0)),
        "gap_events": int(np.count_nonzero(steps > 1)),
        "skipped_ids": int((steps[steps > 1] - 1).sum()),
        "missing_ids": frames - len(ids) if frames is not None else None,
    }
    return report, positions


@dataclass
class Video:
    """Source IDs and zero-based presentation times, with no decoded picture cache."""

    path: Path
    size: tuple[int, int]
    times_ms: np.ndarray
    positions: dict[int, int]
    report: dict


@contextmanager
def pictures(path, size, strip=0, indices=None):
    """Yield an iterator of RGB24 buffers at native cadence, optionally restricted to frame indices.

    Size is (width, height). A positive strip selects that many rows from the bottom.
    Each buffer is valid until the next iteration. Copy it to retain the picture.
    """
    width, height = size
    shape = (strip or height, width, 3)
    frame = np.empty(shape, dtype=np.uint8)

    def read(decoder):
        while count := decoder.stdout.readinto(frame):
            if count != frame.nbytes:
                raise ValueError(f"{path}: truncated frame")
            yield frame
        if decoder.wait():
            raise RuntimeError(f"{path}: video decode failed")

    with ExitStack() as stack:
        source = stack.enter_context(captures(path))
        argv = ["ffmpeg", "-v", "error", "-nostdin", *source, "-map", "0:v:0"]
        if strip:
            argv += ["-vf", f"crop=iw:{strip}:0:ih-{strip}:exact=1"]
        argv += ["-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
        process = stack.enter_context(subprocess.Popen(argv, stdout=subprocess.PIPE))
        yield (rgb for index, rgb in enumerate(read(process)) if indices is None or index in indices)


def _positions(codes, bits, frames):
    """Prefer the bounded clip if its timeline is legible, in range and monotone."""
    report, positions = timeline(codes, bits, frames)
    if frames is None or frames <= 1:
        return report, positions
    first = np.flatnonzero(codes == 0)
    last = np.flatnonzero(codes == frames - 1)
    if not first.size or not last.size or first[-1] >= last[-1]:
        return report, positions
    start = int(first[0])
    stop = int(last[np.searchsorted(last, start)]) + 1
    active, inside = timeline(codes[start:stop], bits, frames)
    if first[-1] < stop and not (active["unreadable"] or active["backward_steps"] or active["outside_range"]):
        report["clip"] = dict(active, start=start, stop=stop)
        positions = {key: value + start for key, value in inside.items()}
    return report, positions


def scan(path, *, read_codes=gray_codes, strip_px=8, bits=16, frames=None):
    """Read full-width bottom strips without converting the frame rate.

    The default decoder reads Gray code. Decoders receive float32 RGB strips in [0, 1] of shape
    (N, rows, width, 3) and keyword bits. Return an integer ID per strip, negative if unreadable.
    """
    path = Path(path)
    fields = "width,height,codec_name,avg_frame_rate,pix_fmt,time_base,color_space,color_range"
    argv = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries"]
    argv += [f"stream={fields}:frame=best_effort_timestamp", "-of", "json", str(path)]
    probe = json.loads(subprocess.check_output(argv))
    if not probe.get("frames"):
        raise ValueError(f"{path}: no video frames")
    stream = probe["streams"][0]
    size = stream["width"], stream["height"]
    if not 0 < strip_px < size[1] or size[0] <= bits:
        raise ValueError(f"{path}: strip does not fit frame")
    stored = Stored.of(path)
    if stored is None:
        if any("best_effort_timestamp" not in f for f in probe["frames"]):
            raise ValueError(f"{path}: missing presentation timestamps")
        pts = np.array([f["best_effort_timestamp"] for f in probe["frames"]], dtype=np.int64)
        base = Fraction(stream["time_base"])
    else:
        pts, base = stored.rows["pts"], stored.layout.tb
    if not pts.size:
        raise ValueError(f"{path}: no timestamps")
    ms = (pts - pts[0]).astype(np.float32) * (
        np.float32(base.numerator * 1000) / np.float32(base.denominator)
    )
    with pictures(path, size, strip_px) as strips:
        progress = tqdm(strips, total=len(pts), desc=path.name, unit="frame")
        codes = np.fromiter(
            (read_codes(row[None] / np.float32(255), bits=bits)[0] for row in progress), np.int32
        )
    if len(codes) != len(pts):
        raise ValueError(f"{path}: {len(codes)} frames for {len(pts)} timestamps")
    report, positions = _positions(codes, bits, frames)
    report.update(path=str(path), stream=stream, span_ms=float(ms[-1]))
    if stored is not None:
        rows = stored.rows
        report["v4l2"] = {
            "max_driver_interval_ns": int(np.diff(rows["t_ns"]).max()) if len(rows) > 1 else None,
            "driver_skips": int(np.maximum(np.diff(rows["sequence"]) - 1, 0).sum()),
            "error_flags": int(np.count_nonzero(rows["flags"] & FLAG_ERROR)),
            "identical_repeats": int(np.count_nonzero(np.diff(stored.index) == 0)),
        }
    if len(ms) > 1:
        gaps = np.diff(ms)
        report.update(min_interval_ms=float(gaps.min()), max_interval_ms=float(gaps.max()))
    return Video(path, size, ms, positions, report)
