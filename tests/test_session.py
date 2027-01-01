"""Session and replay integration tests."""

# pylint: disable=missing-function-docstring
from contextlib import contextmanager
import subprocess
from unittest.mock import Mock
import pytest
from pyvidcapturectl import Capture, Session


class Source:
    """Controllable native recorder."""

    def __init__(self):
        self.process = Mock()
        self.process.poll.return_value = None
        self.closed = False

    @contextmanager
    def recording(self, path):
        path.write_bytes(b"frame")
        try:
            yield self.process
        finally:
            self.closed = True


def test_capture():
    assert Capture.open("atem://mixer?transport=srt").host == "mixer"
    assert Capture.open("v4l2:///dev/video0", fps=25).fps == 25
    for uri in ["rtsp://unit", "atem://unit?transport=ftp", "file://host/dev", "atem://a:b@host"]:
        with pytest.raises(ValueError):
            Capture.open(uri)


def test_recordings(tmp_path):
    sources = [Source(), Source()]
    with Session(sources, tmp_path / "record") as session:
        with session.take("one"):
            with pytest.raises(RuntimeError):
                with session.take("bad"):
                    pytest.fail()
        with session.take("two"):
            assert session.report()["takes"][1]["state"] == "open"
    report = session.report()
    assert report["state"] == "complete"
    assert all(s.closed for s in sources)
    assert [s["bytes"] for s in report["streams"]] == [5, 5]
    assert report["takes"][0]["stop_ns"] <= report["takes"][1]["start_ns"]
    with pytest.raises(FileExistsError):
        with Session(sources, tmp_path / "record"):
            pytest.fail()


def test_failure(tmp_path):
    for sources in [[], {"../bad": Source()}]:
        with pytest.raises(ValueError):
            Session(sources, tmp_path)
    source = Source()
    with pytest.raises(RuntimeError, match="exited early"):
        with Session({"cam": source}, tmp_path / "failed") as session:
            with session.take("take"):
                source.process.poll.return_value = 1
    assert source.closed and session.report()["state"] == "failed"
    assert session.report()["takes"][0]["state"] == "failed"
    with pytest.raises(RuntimeError, match="exited early"):
        with Session(source, tmp_path / "startup"):
            pytest.fail()


def test_replay(tmp_path):
    movie = tmp_path / "source file.mkv"
    with pytest.raises(FileNotFoundError):
        Capture.open(movie.as_uri())
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=s=64x48:r=10",
            "-frames:v",
            "3",
            "-c:v",
            "ffv1",
            str(movie),
        ],
        check=True,
    )
    out = tmp_path / "copy.mkv"
    with Capture.open(movie.as_uri()).recording(out) as process:
        assert process.wait(timeout=10) == 0
    assert (
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-show_entries",
                "stream=nb_read_frames",
                "-of",
                "csv=p=0",
                str(out),
            ]
        ).strip()
        == b"3"
    )
