"""File and synthetic clip generation, inspection and cache integrity."""

# pylint: disable=missing-function-docstring
import errno
import numpy as np
import pytest
from pyvidcapturectl import clips, inspection
from pyvidcapturectl.timeline import scan
from tests.test_decoded import encode

CFG = clips.ClipConfig(width=96, height=40, fps=30)


def test_file_cache(tmp_path, monkeypatch):
    source = encode(tmp_path / "source.mkv", 7)
    with pytest.raises(clips.LayoutError):
        clips.clip_layout(source)
    path = tmp_path / "clip.mkv"
    opts = {"config": CFG, "lead": 2, "tail": 1, "cache": tmp_path / "cache"}
    assert clips.write_timecoded(source, path, **opts) == 7
    assert clips.clip_layout(path) == clips.ClipLayout(2, 7, 1)
    assert scan(path).positions == {(i - 2) % 65536: i for i in range(10)}
    entry = next(opts["cache"].glob("*.mkv"))
    assert path.samefile(entry)
    report = inspection.inspect_take(path, samples=60)
    assert report.frames == 10 and report.mostly_picture

    def cross_device(*_args):
        raise OSError(errno.EXDEV, "cross-device link")

    monkeypatch.setattr(clips.os, "link", cross_device)
    copy = tmp_path / "copy.mkv"
    assert clips.write_timecoded(source, copy, **opts) == 7
    assert not copy.samefile(entry) and copy.read_bytes() == entry.read_bytes()
    with entry.open("ab") as stream:
        stream.write(b"changed")
    assert clips.write_timecoded(source, path, **opts) == 7
    assert clips.clip_layout(path).frames == 7


def test_generated(tmp_path):
    def frames(count, lead, tail):
        for i in range(lead + count + tail):
            yield np.full((40, 96, 3), i * 10, dtype=np.uint8)

    source = clips.Generated({"seed": 123}, frames, True)
    path = tmp_path / "clip.mkv"
    with pytest.raises(ValueError, match="seconds"):
        clips.write_timecoded(source, path, config=CFG, lead=1, tail=1, cache=tmp_path)
    assert clips.write_timecoded(source, path, config=CFG, seconds=0.2, lead=1, tail=1, cache=tmp_path) == 6
    assert clips.clip_layout(path).frames == 6
    with pytest.raises(ValueError, match="geometry"):
        clips.write_timecoded(source, path, config=CFG, lead=-1, tail=1)


def test_resize(tmp_path):
    path = encode(tmp_path / "clip.mkv", 7)
    _, frames = clips.source_stream(path, clips.ClipConfig(160, 80, 60), start=1 / 30, seconds=0.1)
    stack = np.stack([frame.copy() for frame in frames])
    assert stack.shape == (6, 80, 160, 3)
    assert not stack[:, 0].any()
    np.testing.assert_array_equal(stack[1], stack[2])


def test_structure_and_motion():
    rng = np.random.default_rng(81)
    source = rng.random((60, 12, 16), dtype=np.float32)
    capture = source * 0.8 + 0.1
    capture[2, :4] = capture[3, :4]
    assert inspection.tears(capture, source) == (116, 1)
    assert inspection.tears(source[:2], source[:2]) == (0, 0)
    with pytest.raises(ValueError):
        inspection.tears(source[:2], source)
    assert not inspection.inspect_luma(source[:0]).ever_structured
    still = np.repeat(source[:1], 60, axis=0)
    assert inspection.luma_report(still).frozen
    assert inspection.luma_report(still + source * 0.01).frozen
    assert not inspection.luma_report(source).frozen
    report = inspection.inspect_luma((source * 255).astype(np.uint8), every=2)
    assert report.usable and report.ever_structured and "30 frames" in str(report)
    assert inspection.held(source[:2]) == (None, True)
    assert inspection.held(np.repeat(source, 2, axis=0)) == inspection.held(source)
