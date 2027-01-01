"""Record V4L2 streams to disk with per-buffer timing and sequence metadata."""

from __future__ import annotations

import ctypes
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np

from .v4l2rec import read_log

__all__ = ["FFV1", "MJPEG", "RAW_422", "Recorder", "RecorderError", "die_with_parent", "require_ffmpeg"]

#: Copy card-compressed frames and flush short Matroska clusters for live readers.
MJPEG = ("mjpeg", "-c:v", "copy", "-flush_packets", "1", "-cluster_time_limit", "200")
#: The card's own samples, unencoded, for a scratch pass that is read once.
RAW_422 = ("yuyv422", "-c:v", "rawvideo")
#: Lossless intra-only at session rate.
FFV1 = (
    "yuyv422",
    "-c:v",
    "ffv1",
    "-level",
    "3",
    "-coder",
    "1",
    "-context",
    "1",
    "-slices",
    "4",
    "-slicecrc",
    "1",
    "-pix_fmt",
    "yuv422p",
)
#: Linux prctl option tying a child's lifetime to its parent's.
PR_SET_PDEATHSIG = 1


class RecorderError(RuntimeError):
    """The recording did not start, or did not produce a file."""


def require_ffmpeg(ffmpeg: str = "ffmpeg") -> str:
    """Resolved path to the ffmpeg binary, or a helpful error before any rig time is spent."""
    found = shutil.which(ffmpeg)
    if found is None:
        raise RecorderError(f"{ffmpeg!r} not found on PATH; install ffmpeg before running this command")
    return found


def die_with_parent() -> None:
    """Ask the kernel to signal this child when its parent dies.

    Release the capture card even when the caller exits without running cleanup.
    """
    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(PR_SET_PDEATHSIG, signal.SIGTERM)
    except OSError:
        pass


def _diagnostic(errors: Any, *, limit: int = 400) -> str:
    """The tail of what ffmpeg said, for an error that has to be actionable."""
    try:
        errors.seek(max(0, errors.seek(0, 2) - limit))
        said = errors.read().decode("utf-8", "replace").strip()
    except (OSError, ValueError, AttributeError):
        return "no diagnostic"
    return said[-limit:] if said else "no diagnostic"


class Recorder:
    """Records the capture card to a file for the length of a pass.

    ``mode`` is the card format to ask for followed by the output arguments to
    store it with: :data:`MJPEG` for a take that only has to look right,
    :data:`FFV1` for an archive that must not lose a sample.
    """

    def __init__(
        self,
        device: str = "/dev/video0",
        *,
        width: int = 1920,
        height: int = 1080,
        fps: float = 30.0,
        mode: tuple[str, ...] = MJPEG,
        ffmpeg: str = "ffmpeg",
        python: str = sys.executable,
        popen: Callable[..., Any] = subprocess.Popen,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.device = device
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.mode = tuple(mode)
        self.ffmpeg = ffmpeg
        self.python = python
        self._popen = popen
        self._sleep = sleep

    def command(self, path: str | Path, *, seconds: float | None = None) -> list[str]:
        """Recorder argv: :mod:`~pyvidcapturectl.v4l2rec` reading the card, ffmpeg storing it.

        ``seconds`` becomes a frame count at the card's own rate, so a take holds exactly that
        many frames; every frame's V4L2 sequence and timestamp go to the :func:`~.v4l2rec.sidecar`.
        """
        argv = [
            self.python,
            "-m",
            "pyvidcapturectl.v4l2rec",
            "--device",
            self.device,
            "--width",
            str(self.width),
            "--height",
            str(self.height),
            "--fps",
            f"{self.fps:g}",
            "--input-format",
            self.mode[0],
            "--ffmpeg",
            self.ffmpeg,
        ]
        if seconds is not None:
            argv += ["--seconds", f"{seconds:.3f}"]
        return argv + [str(path), "--", *self.mode[1:]]

    @contextmanager
    def recording(
        self, path: str | Path, *, seconds: float | None = None, settle_s: float = 1.5
    ) -> Iterator[Any]:
        """Record for the duration of the block, yielding once it is running.

        Captures stderr for startup and exit errors. Start the recorder from a
        single-threaded process because it uses ``preexec_fn``.
        """
        with tempfile.TemporaryFile() as errors:
            proc = self._popen(  # pylint: disable=subprocess-popen-preexec-fn
                self.command(path, seconds=seconds),
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=errors,
                preexec_fn=die_with_parent,
            )
            try:
                self._sleep(settle_s)
                if proc.poll() is not None:
                    raise RecorderError(
                        f"the recorder exited {proc.returncode} for {self.device}: {_diagnostic(errors)}"
                    )
                yield proc
            finally:
                status = self.stop(proc)
            if status:
                raise RecorderError(f"recording {path} exited {status}: {_diagnostic(errors)}")
            written = Path(path)
            if not written.exists() or not written.stat().st_size:
                raise RecorderError(f"the recorder wrote nothing to {path}: {_diagnostic(errors)}")

    def roll(self, proc: Any, path: str | Path, opens_ns: int, closes_ns: int) -> None:
        """Send captures from ``opens_ns`` on to ``path``, those before ``closes_ns`` to the file so far too.

        Times are the capture clock's; the card keeps streaming, so both files share the captures between.
        """
        proc.stdin.write(f"roll {int(opens_ns)} {int(closes_ns)} {path}\n".encode())
        proc.stdin.flush()

    def stop(self, proc: Any, *, timeout_s: float = 20.0) -> int:
        """Ask ffmpeg to finish the file, and wait for it to do so."""
        try:
            proc.stdin.write(b"q")
            proc.stdin.flush()
            proc.stdin.close()
        except (BrokenPipeError, OSError, ValueError, AttributeError):
            pass
        try:
            return int(proc.wait(timeout=timeout_s) or 0)
        except subprocess.TimeoutExpired:
            proc.kill()
            return int(proc.wait() or 0)

    def frame_log(self, path: str | Path) -> np.ndarray:
        """Per-buffer sequence, monotonic timestamp in nanoseconds, size and flags."""
        return read_log(path)
