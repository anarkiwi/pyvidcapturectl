"""Record the ATEM Mini Pro ISO program as a local SRT stream copy."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from fractions import Fraction
import math
from pathlib import Path
import socket
import subprocess
from threading import Event

from pyatemctl.ethernet import Ethernet
from pyatemctl.receiver import local_address
from pyatemctl.switcher import Switcher
from tqdm import tqdm


def _clean(state, source):
    if source is None:
        return
    if state.get("program") != source or state.get("video_mode") != "1080p30":
        raise RuntimeError(f"Expected ATEM program input {source} at 1080p30")
    for key in ("upstream_key", "downstream_key", "black", "fading"):
        if state.get(key) is not False:
            raise RuntimeError(f"Expected inactive ATEM {key}")
    if state.get("transitioning"):
        raise RuntimeError("ATEM transition in progress")


def _service(unit, source, stop, process, bounded):
    try:
        while not stop.is_set():
            state = unit.receive()
            if stop.is_set():
                return
            _clean(state, source)
            if not bounded and state.get("streaming", {}).get("flags") != 4:
                raise RuntimeError("ATEM left streaming state")
    except Exception:
        process.kill()
        raise


def _progress(output, ready):
    try:
        with tqdm(desc="ATEM", unit="frame") as progress:
            for line in output:
                if line.startswith(b"frame="):
                    frames = int(line[6:])
                    if frames and not ready.done():
                        ready.set_result(True)
                    progress.update(frames - progress.n)
    finally:
        if not ready.done():
            ready.set_result(False)


@contextmanager
def _listener(address, port, path, seconds):
    url = f"srt://{address}:{port}?mode=listener&listen_timeout=15000000&timeout=5000000"
    command = [
        "ffmpeg",
        "-n",
        "-hide_banner",
        "-loglevel",
        "error",
        "-stdin",
        "-progress",
        "pipe:1",
        "-i",
        url,
        "-map",
        "0:v:0",
        "-c:v",
        "copy",
        "-flush_packets",
        "1",
        "-cluster_time_limit",
        "200",
    ]
    if seconds is not None:
        command.extend(["-t", str(seconds)])
    command.extend(["-f", "matroska", str(path.absolute())])
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        try:
            yield process
        finally:
            if process.poll() is None:
                process.kill()


def _finish(process, seconds):
    if seconds is None:
        if process.poll() is not None:
            raise RuntimeError(f"FFmpeg ended early with status {process.returncode}")
        process.stdin.write(b"q")
        process.stdin.flush()
    try:
        return process.wait(timeout=5 if seconds is None else seconds + 15)
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError("ATEM receiver did not finish") from exc


def _verify_duration(path, seconds):
    # FFmpeg can report success on early SRT EOF. Matroska rounds to milliseconds.
    duration = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "csv=p=0",
            str(path.absolute()),
        ],
        text=True,
        timeout=10,
    )
    if Fraction(duration.strip()) + Fraction(1, 1000) < Fraction(str(seconds)):
        raise RuntimeError("ATEM stream ended before the requested duration")


class Recorder:
    """Receive program, optionally requiring a clean 1080p30 HDMI input on air."""

    def __init__(self, host, *, port=9000, bitrate=9000000, input_source=None):
        if input_source is not None and input_source not in range(1, 5):
            raise ValueError("ATEM HDMI input must be 1–4")
        self.host = host
        self.port = port
        self.bitrate = bitrate
        self.input_source = input_source

    @contextmanager
    def recording(self, path, *, seconds=None):
        """Yield the receiver after its first video frame and restore the switcher on exit."""
        path = Path(path)
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
        if seconds is not None and (not math.isfinite(seconds) or seconds <= 0):
            raise ValueError("Duration must be positive and finite")
        host = socket.gethostbyname(self.host)
        address = local_address(host)
        with Ethernet(host) as link:
            unit = Switcher(link)
            _clean(unit.sync(), self.input_source)
            with (
                _listener(address, self.port, path, seconds) as process,
                unit.local_stream(address, self.port, bitrate=self.bitrate),
                ThreadPoolExecutor(max_workers=2) as workers,
            ):
                stop = Event()
                ready = Future()
                control = workers.submit(
                    _service, unit, self.input_source, stop, process, seconds is not None
                )
                progress = workers.submit(_progress, process.stdout, ready)
                try:
                    if not ready.result(timeout=15):
                        raise RuntimeError("Failed ATEM recording, no video frames received")
                    try:
                        yield process
                    except BaseException:
                        stop.set()
                        if process.poll() is None:
                            _finish(process, None)
                        raise
                    if seconds is None:
                        stop.set()
                    status = _finish(process, seconds)
                finally:
                    stop.set()
                    if process.poll() is None:
                        process.kill()
                    control.result()
                    progress.result()
                if status or not path.is_file() or not path.stat().st_size:
                    raise RuntimeError(f"Failed ATEM recording {path}, FFmpeg status {process.poll()}")
                if seconds is not None:
                    _verify_duration(path, seconds)
