# pyvidcapturectl

Linux video recording, continuous multi-source sessions and frame timeline analysis.
Requires Python 3.12+, FFmpeg and ffprobe. Install with
`pip install 'pyvidcapturectl[all]'`, or select the `atem` or `v4l2` extra.

```python
from pyvidcapturectl import Capture, Session

sources = {
    "srt": Capture.open("atem://mixer?transport=srt", input_source=1),
    "usb": Capture.open("v4l2:///dev/video0", width=1920, height=1080, fps=30),
}
with Session(sources, "campaign") as session:
    with session.take("reference"):
        input("Press Enter after playout ")
print(session.report())
```

See [recording and replay](docs/recording.md) for timing semantics, hardware
requirements and recovery. V4L2 capture and replay code derived from
[pyavermedia](https://github.com/anarkiwi/pyavermedia) and
[Syncsummoner](https://github.com/anarkiwi/syncsummoner).

## Frame synchronization

```python
from pyvidcapturectl import Synchronizer

sync = Synchronizer(fps=30)
match = sync.align("stimulus.mkv", "capture.mkv", frames=900)
print(match.dropped_frames, match.repeated_frames, match.drift_ppm, match.confidence)
```

See [synchronization](docs/synchronization.md) for timecode, clocks, recovery and deduplication.

## Offline analysis

```python
from pyvidcapturectl import decoded, inspection

video = decoded.features("capture.mkv", workers=4)
print(inspection.inspect_luma(video.luma))
print(video.times_ns, video.codes)
```

See [offline capture analysis](docs/analysis.md) for calibration, caching and loop alignment.
