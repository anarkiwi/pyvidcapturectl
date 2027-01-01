# Recording and replay

Use a fresh output directory per session. Pass one recorder, a list in stream order,
or a mapping of identifier labels to recorders. One MKV per source spans all takes.
The manifest records host monotonic times in nanoseconds. Requested and entered
times bracket recorder startup. These timestamps do not identify frame presentation
times or establish cross-device synchronization. Use a shared numbered stimulus
and `timeline.scan(path, read_codes=decoder, frames=count)` to match picture IDs.
The decoder accepts normalized float32 RGB strips with a leading batch axis
and a bits keyword, returning one integer per strip, negative for unreadable.

Call `session.check()` during long playouts to detect receiver exits. Start the
session before launching application threads. A take records an interval without
cutting the video. An exception marks the take failed. A failed or interrupted
manifest and any partial media should be inspected before use. The journal is
atomically replaced at state transitions. A hard kill can leave it open.

## Sources

- `v4l2:///dev/video0` uses the Linux driver clock and sequence numbers.
  Preserve the .v4l2 sidecar to replay byte-identical captures. The avermedia
  extra aliases the Linux capture dependencies. For vendor controls install
  pyavermedia separately. Use recorder.FFV1 for lossless YUYV inputs.
- `atem://mixer` requires a private network, idle switcher, empty stream key
  and incoming UDP on the chosen listener port (default 9000). It temporarily
  changes the streaming destination. Back up settings and verify them after
  interruption. Select a different port per concurrent ATEM. With input_source
  specified, select clean 1080p30 program on that input before recording.
  Capture waits for a video frame and copies compressed video without audio.
- `file:///absolute/path.mkv` replays a local video at native speed. Use a
  recording long enough for the session. Reaching EOF before a take ends
  is reported as an early exit. To read the whole file without pacing,
  use `storage.captures(path)` as a context manager supplying FFmpeg input
  arguments. Use `timeline.pictures(path, (width, height))` for RGB frames
  and copy any frames retained beyond the current iteration.
