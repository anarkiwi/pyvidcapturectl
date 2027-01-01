# Offline capture analysis

## Prepare a reference

```python
from pyvidcapturectl import clips

config = clips.ClipConfig(width=1920, height=1080, fps=30)
count = clips.write_timecoded("in.mkv", "reference.mkv", config=config,
                              lead=30, tail=15, cache=".clips")
print(count, clips.clip_layout("reference.mkv"))
```

The lead wraps through negative IDs and the tail continues after the last clip
frame. File inputs repeat their endpoint pictures. For a generated source,
pass a `clips.Generated` with a JSON-compatible identity and a callable taking
the body, lead and tail frame counts. Yield writable HWC uint8 RGB frames
including both handles. Supply a duration in seconds. Include the generator
version, seed and settings in the identity. File keys use the absolute path,
size and modification time. Keep the source immutable while encoding.

## Decode and inspect

`decoded.features(path, spec, workers=4)` reads strips at native width and
produces luma thumbnails and planar calibration YUV in parallel keyframe
segments. `decoded.Spec` selects the strip rows, bit depth and output sizes.
Pass `store=False` to suppress cache writes. The adjacent `.features.npz`
file records the decoder schema, settings and source digest, including the
V4L2 sidecar if present. A size or modification-time change triggers a digest
check. Delete the cache after changing FFmpeg builds or replacing inputs
while preserving their file attributes.

Use `times_ns` for integer presentation timestamps and `log["t_ns"]` for
driver timestamps when logged. `times` exposes presentation seconds as
float32. Only compare clocks after establishing a shared origin.

* `inspection.inspect_take` samples a recording for spatial structure and
  motion. Use `inspect_luma` on cached luma. A structured still can pass
  `ever_structured` and fail `usable`.
* `inspection.tears` takes matching luma stacks and returns the number of
  distinguishable bands and how many match an adjacent frame.
* `decoded.calibration_colour` reports the range and matrix produced by the
  decoding filters. Use those values with `chroma.to_rgb`. Compare paired
  calibration pictures with `chroma.order_of` to detect channel exchanges.
* `footage.clock_model` fits a clock from readable strips across loop
  boundaries. `footage.motion_model` estimates phase from motion ranks when
  strips are unavailable. Both use timestamp arrays in integer nanoseconds.
* `codeframes.build_loop` encodes position in hue and ramp orientation.
  Use `codeframes.register` for spatial alignment and `codeframes.analyse`
  for loop diagnostics. Apply device-specific classifications separately.
