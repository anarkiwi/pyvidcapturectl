# Frame synchronization

Use `timecode` for Gray-code strips and `patterns` for synthetic sources.
`timeline.scan` reads the bottom strip at native cadence. Set `bits`, `strip_px`
and the known source length `frames` consistently on both sides.

`Synchronizer.align` accepts two video paths. `align_videos` accepts previously
scanned timelines. Both return parallel reference and recording indices, the
common IDs in recording order, and elapsed-time offsets in milliseconds.
Conflicting ID order raises an error. Confidence is reference landmark coverage.
A value of one can coexist with missing frames when the reference itself has gaps.
With a source length, missing IDs and interior repeats refer to the recording.
Without it, drops count observed forward skips and repeats count adjacent equal IDs.
Use the timeline report to distinguish unreadable strips from skips.

The fitted drift is the slope of recording minus reference elapsed time
against reference elapsed time in parts per million. Positive drift means the
recording clock advances faster. Each timeline uses its V4L2 driver log if
available, otherwise presentation timestamps. Independent zero points preclude
a transport latency measurement. Fewer than two distinct reference times give
no drift estimate.

Use `method="content"` for identical decoded RGB frames. Only unique exact
matches count. Compression or processing may leave no matches. Drop and repeat
counts are unavailable in this mode. For strictly increasing integer timestamp
arrays on one clock with latency removed, `align_timestamps` returns the nearest
reference index within half a nominal frame, or -1 for ties and gaps.

## Capture logs

`alignment.segments` splits a recording at driver sequence gaps and outages.
`clock.capture_line` estimates one period and separate run intercepts.
`clock.fit` clips a polygon of feasible frame lines against observed integer
nanosecond brackets and minimizes midpoint error using float32 residuals.
`clock.extend` carries a fit forward. `recovery.candidates` returns the
frame shifts consistent with surrounding runs and the shared period range.

`attribution.attribute` takes strip IDs, V4L2 frame records and a display
log with integer t_ns, frame and flags fields. Bit zero marks segment starts.
Supply the hold in refresh intervals, lead and tail lengths, and clip frame
count. Use the trusted mask to exclude processed strips. Inspect complete,
anchored, ambiguity and faults before using picked indices. Missing picks
are -1. The change and signal-loss model assumes repeated byte-identical
captures of each displayed frame.

Use `dedupe` for offline duplicate packing and replay. The seeded 1/f noise
pattern uses float32 random samples. Regenerate both sides of comparisons
that depend on that pattern.
