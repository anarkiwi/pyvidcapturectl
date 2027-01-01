"""Offline SRT capture tests with controlled FFmpeg output and switcher state."""

from io import BytesIO
import subprocess
from threading import Event
from unittest.mock import MagicMock

import pytest

from pyvidcapturectl import atem

HOST = "192.168.1.25"
LOCAL = "192.168.1.12"


@pytest.fixture(name="rig")
def mock_rig(monkeypatch, tmp_path):
    """Simulate a streaming switcher whose final status arrives on FFmpeg shutdown."""
    unit = MagicMock()
    unit.sync.return_value = {
        "program": 2,
        "video_mode": "1080p30",
        "upstream_key": False,
        "downstream_key": False,
        "black": False,
        "fading": False,
    }
    unit.started = Event()
    unit.finished = Event()

    def update():
        unit.started.set()
        assert unit.finished.wait(3)
        return {**unit.sync.return_value, "streaming": {"flags": 4}}

    unit.receive.side_effect = update
    unit.output = tmp_path / "a.mkv"
    process = unit.popen.return_value.__enter__.return_value
    process.stdout = BytesIO(b"frame=0\nframe=1\nprogress=continue\nframe=25\n")
    process.returncode = None
    process.poll.side_effect = lambda: process.returncode

    def finish(timeout):
        assert timeout > 0
        unit.output.write_bytes(b"video")
        unit.finished.set()
        process.returncode = 0
        return 0

    def kill():
        unit.finished.set()
        process.returncode = -9

    process.wait.side_effect = finish
    process.kill.side_effect = kill
    unit.receiver = process
    monkeypatch.setattr(atem.socket, "gethostbyname", lambda _: HOST)
    monkeypatch.setattr(atem, "local_address", lambda _: LOCAL)
    monkeypatch.setattr(atem, "Ethernet", MagicMock())
    monkeypatch.setattr(atem, "Switcher", lambda _: unit)
    monkeypatch.setattr(atem.subprocess, "Popen", unit.popen)
    monkeypatch.setattr(atem.subprocess, "check_output", MagicMock(return_value="1.500000\n"))
    return unit


@pytest.mark.parametrize("seconds", [None, 1.5])
def test_capture(rig, seconds):
    """Acknowledge control traffic while the caller owns the active listener."""
    recorder = atem.Recorder(HOST, input_source=2, port=9100, bitrate=8000000)
    with recorder.recording(rig.output, seconds=seconds) as process:
        assert rig.started.wait(1)
        assert process.poll() is None
        rig.local_stream.assert_called_once_with(LOCAL, 9100, bitrate=8000000)
    rig.local_stream.return_value.__exit__.assert_called_once()
    command = rig.popen.call_args.args[0]
    assert "-n" in command and "-y" not in command
    assert command[command.index("-i") + 1].startswith(f"srt://{LOCAL}:9100?mode=listener")
    assert command[command.index("-c:v") + 1] == "copy"
    if seconds is None:
        process.stdin.write.assert_called_once_with(b"q")
        assert "-t" not in command
    else:
        process.stdin.write.assert_not_called()
        assert command[command.index("-t") + 1] == str(seconds)
    rig.receiver.kill.assert_not_called()
    with pytest.raises(FileExistsError), recorder.recording(rig.output):
        pytest.fail("overwritten output")
    assert rig.popen.call_count == 1


@pytest.mark.parametrize(
    "dirty",
    [
        {"program": 3},
        {"video_mode": "1080p29.97"},
        {"upstream_key": True},
        {"downstream_key": True},
        {"black": True},
        {"fading": True},
        {"transitioning": True},
        {"black": None},
    ],
)
def test_guard(rig, dirty):
    """Prevent starting a take with overlays, unknown fade state or a wrong route."""
    rig.sync.return_value.update(dirty)
    with pytest.raises(RuntimeError), atem.Recorder(HOST, input_source=2).recording(rig.output):
        pytest.fail("dirty output")
    rig.popen.assert_not_called()
    rig.local_stream.assert_not_called()


def test_bad_options(rig):
    """Reject invalid inputs and unbounded numeric durations before opening the listener."""
    with pytest.raises(ValueError):
        atem.Recorder(HOST, input_source=5)
    with pytest.raises(ValueError), atem.Recorder(HOST).recording(rig.output, seconds=float("inf")):
        pytest.fail("invalid duration")
    rig.popen.assert_not_called()


def test_no_frame(rig):
    """A receiver with no video cannot pass startup."""
    rig.receiver.stdout = BytesIO(b"frame=0\n")
    with pytest.raises(RuntimeError, match="Failed ATEM"), atem.Recorder(HOST).recording(rig.output):
        pytest.fail("receiver had no video")
    rig.local_stream.return_value.__exit__.assert_called_once()


def test_abort(rig):
    """Caller failure stops the receiver and restores streaming service."""
    with pytest.raises(ValueError, match="abort"), atem.Recorder(HOST).recording(rig.output):
        raise ValueError("abort")
    rig.receiver.stdin.write.assert_called_once_with(b"q")
    rig.local_stream.return_value.__exit__.assert_called_once()


def test_control_failure(rig):
    """A receiver cannot outlive a failed switcher control session."""
    rig.receive.side_effect = None
    rig.receive.return_value = {"streaming": {"flags": 1}}
    with pytest.raises(RuntimeError, match="left streaming"), atem.Recorder(HOST).recording(rig.output):
        assert rig.finished.wait(1)
    rig.local_stream.return_value.__exit__.assert_called_once()


def test_hung_listener(rig):
    """Force a stuck FFmpeg process down and unwind the service."""
    rig.receiver.wait.side_effect = subprocess.TimeoutExpired("ffmpeg", 5)
    with pytest.raises(TimeoutError), atem.Recorder(HOST).recording(rig.output):
        pass
    rig.receiver.kill.assert_called_once()
    rig.local_stream.return_value.__exit__.assert_called_once()


def test_idle_during_shutdown(rig):
    """Switchers can report idle as soon as FFmpeg closes the socket."""

    def idle():
        rig.started.set()
        assert rig.finished.wait(3)
        return {"streaming": {"flags": 1}}

    rig.receive.side_effect = idle
    with atem.Recorder(HOST).recording(rig.output):
        assert rig.started.wait(1)
    rig.receiver.kill.assert_not_called()


def test_bounded_early_eof(rig):
    """A zero process exit alone cannot certify the requested duration."""
    with pytest.raises(RuntimeError, match="before the requested duration"):
        with atem.Recorder(HOST).recording(rig.output, seconds=2):
            pass
