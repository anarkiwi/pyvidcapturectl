"""V4L2 recording command, subprocess lifecycle and metadata tests."""

# pylint: disable=missing-function-docstring

import io
import subprocess
import threading
import types

import numpy as np
import pytest

from pyvidcapturectl import recorder as rec, v4l2rec
from pyvidcapturectl.recorder import FFV1, MJPEG, RAW_422, Recorder, RecorderError, require_ffmpeg


def fake_popen(started, *, returncode=None, says=b""):
    """Popen stand-in recording argv, with a process that stays up unless told otherwise."""

    def make(argv, *, stderr=None, **kwargs):
        del kwargs
        started.append(argv)
        if says and stderr is not None:
            stderr.write(says)
        return types.SimpleNamespace(
            stdin=types.SimpleNamespace(write=lambda b: None, flush=lambda: None, close=lambda: None),
            poll=lambda: returncode,
            returncode=returncode,
            wait=lambda timeout=None: 0,
            kill=lambda: None,
        )

    return make


def test_require_ffmpeg_resolves_a_binary_on_path(monkeypatch):
    monkeypatch.setattr(rec.shutil, "which", lambda name: f"/usr/bin/{name}")
    assert require_ffmpeg("ffmpeg") == "/usr/bin/ffmpeg"


def test_require_ffmpeg_names_the_missing_binary(monkeypatch):
    monkeypatch.setattr(rec.shutil, "which", lambda name: None)
    with pytest.raises(RecorderError, match="not-a-real-binary.*PATH"):
        require_ffmpeg("not-a-real-binary")


def option(argv, flag):
    return argv[argv.index(flag) + 1]


def test_the_recorder_runs_the_v4l2_recorder_asking_the_card_for_its_mode():
    argv = Recorder("/dev/video2", fps=29.97, mode=MJPEG, python="py").command("/tmp/take.mkv", seconds=12.5)
    assert argv[:3] == ["py", "-m", "pyvidcapturectl.v4l2rec"]
    assert [option(argv, f) for f in ("--device", "--width", "--height", "--fps", "--input-format")] == [
        "/dev/video2",
        "1920",
        "1080",
        "29.97",
        "mjpeg",
    ]
    assert option(argv, "--seconds") == "12.500"
    tail = argv[argv.index("--") - 1 :]
    assert tail[:4] == [
        "/tmp/take.mkv",
        "--",
        "-c:v",
        "copy",
    ], "the card compresses; the host does not re-encode"
    assert (
        option(tail, "-flush_packets") == "1" and int(option(tail, "-cluster_time_limit")) > 0
    ), "readable live"


@pytest.mark.parametrize("mode", [RAW_422, FFV1])
def test_every_output_argument_of_a_mode_reaches_the_encoder_in_order(mode):
    argv = Recorder(mode=mode).command("/tmp/archive.mkv")
    assert option(argv, "--input-format") == "yuyv422" and "--seconds" not in argv
    assert argv[argv.index("--") + 1 :] == list(mode[1:])


def test_the_recorder_command_parses_back_to_what_was_asked():
    argv = Recorder("/dev/video1", width=1280, height=720, fps=60.0, mode=FFV1, ffmpeg="/opt/ffmpeg").command(
        "/tmp/a.mkv", seconds=2.0
    )
    args = v4l2rec.parse_args(argv[3:])
    assert (args.device, args.width, args.height, args.fps, args.seconds) == (
        "/dev/video1",
        1280,
        720,
        60.0,
        2.0,
    )
    assert (args.input_format, args.ffmpeg, args.out, args.out_args) == (
        "yuyv422",
        "/opt/ffmpeg",
        "/tmp/a.mkv",
        list(FFV1[1:]),
    )


def test_recording_stops_the_encoder_and_checks_it_wrote(tmp_path):
    started = []
    take = tmp_path / "take.mkv"
    recorder = Recorder(popen=fake_popen(started), sleep=lambda s: take.write_bytes(b"x" * 16))
    with recorder.recording(take, seconds=1.0):
        pass
    assert len(started) == 1


def test_a_recorder_that_dies_at_once_reports_what_ffmpeg_said(tmp_path):
    """A recorder that dies silently cannot be told apart from a rig gone dark."""
    popen = fake_popen([], returncode=1, says=b"/dev/video0: Device or resource busy")
    recorder = Recorder(popen=popen, sleep=lambda s: None)
    with pytest.raises(RecorderError, match="Device or resource busy"):
        with recorder.recording(tmp_path / "take.mkv"):
            pass


def test_a_recorder_that_says_nothing_still_names_the_device(tmp_path):
    recorder = Recorder(popen=fake_popen([], returncode=1), sleep=lambda s: None)
    with pytest.raises(RecorderError, match="no diagnostic"):
        with recorder.recording(tmp_path / "take.mkv"):
            pass


def test_a_recording_that_wrote_nothing_is_an_error(tmp_path):
    recorder = Recorder(popen=fake_popen([]), sleep=lambda s: None)
    with pytest.raises(RecorderError, match="wrote nothing"):
        with recorder.recording(tmp_path / "empty.mkv"):
            pass


def test_stopping_a_stuck_recorder_kills_it():
    killed = []
    proc = types.SimpleNamespace(
        stdin=types.SimpleNamespace(write=lambda b: None, flush=lambda: None, close=lambda: None),
        wait=lambda timeout=None: (
            (_ for _ in ()).throw(subprocess.TimeoutExpired("ffmpeg", 1)) if timeout else 0
        ),
        kill=lambda: killed.append(True),
    )
    assert Recorder().stop(proc, timeout_s=0.01) == 0 and killed == [True]


def test_stopping_a_recorder_whose_pipe_is_already_gone_still_waits_for_it():
    """A dead pipe is not a failed take: the exit status is still what the caller gets."""
    proc = types.SimpleNamespace(stdin=None, wait=lambda timeout=None: 3, kill=lambda: None)
    assert Recorder().stop(proc) == 3


def test_frame_log_comes_from_the_sidecar(tmp_path):
    take = tmp_path / "take.mkv"
    log = np.zeros(3, dtype=v4l2rec.FRAME)
    log["sequence"], log["t_ns"] = [7, 8, 10], [1_000_500_000_000, 1_000_533_000_000, 1_000_600_000_000]
    v4l2rec.sidecar(take).write_bytes(log.tobytes())
    rows = Recorder().frame_log(take)
    assert rows["sequence"].tolist() == [7, 8, 10]
    np.testing.assert_array_equal(rows["t_ns"], log["t_ns"])


def test_the_recorder_is_asked_to_die_with_the_harness(tmp_path):
    """Killing the harness skips every finally, and the card stays held by nobody's child."""
    seen = {}

    def popen(argv, **kwargs):
        del argv
        seen.update(kwargs)
        (tmp_path / "take.mkv").write_bytes(b"x")
        return types.SimpleNamespace(
            stdin=types.SimpleNamespace(write=lambda b: None, flush=lambda: None, close=lambda: None),
            poll=lambda: None,
            returncode=None,
            wait=lambda timeout=None: 0,
            kill=lambda: None,
        )

    with Recorder(popen=popen, sleep=lambda s: None).recording(tmp_path / "take.mkv"):
        pass
    assert seen["preexec_fn"] is rec.die_with_parent


def test_asking_to_die_with_the_parent_is_survivable():
    """A kernel that will not take the request must not stop a recording."""
    rec.die_with_parent()


def test_a_roll_asks_the_recorder_for_the_next_file_with_the_captures_both_share():
    said = []
    stdin = types.SimpleNamespace(write=said.append, flush=lambda: None)
    Recorder().roll(types.SimpleNamespace(stdin=stdin), "/t/take-01.mkv", 100, 250)
    assert said == [b"roll 100 250 /t/take-01.mkv\n"]
    v4l2rec.watch_stdin(io.BytesIO(said[0]), threading.Event(), lambda *a: said.append(a))
    assert said[-1] == (100, 250, "/t/take-01.mkv"), "the recorder reads back what was asked"


def test_nonempty_recording_with_failed_encoder_is_rejected(tmp_path):
    path = tmp_path / "take.mkv"
    recorder = Recorder(popen=fake_popen([], says=b"mux failed"), sleep=lambda _: None)
    with pytest.raises(rec.RecorderError, match="exited 3.*mux failed"):
        with recorder.recording(path) as proc:
            path.write_bytes(b"partial")
            proc.wait = lambda timeout=None: 3


def test_interrupted_startup_releases_the_card(tmp_path):
    stopped = []

    def interrupted(_):
        raise KeyboardInterrupt

    def popen(*_args, **_kwargs):
        return types.SimpleNamespace(
            stdin=types.SimpleNamespace(write=stopped.append, flush=lambda: None, close=lambda: None),
            wait=lambda timeout=None: 0,
        )

    recorder = Recorder(popen=popen, sleep=interrupted)
    with pytest.raises(KeyboardInterrupt):
        with recorder.recording(tmp_path / "take.mkv"):
            pytest.fail("returned before startup completed")
    assert stopped == [b"q"]
