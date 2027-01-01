"""Keep independent native recordings and a host-monotonic take journal."""

from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import subprocess
from time import monotonic_ns
from urllib.parse import parse_qs, unquote, urlsplit


class Replay:
    """Pace a local recording at its original rate for an offline session."""

    def __init__(self, path):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(path)

    @contextmanager
    def recording(self, path):
        """Remux only video, keeping source timestamps."""
        from .storage import captures

        with captures(self.path) as source:  # pylint: disable=contextmanager-generator-missing-cleanup
            args = ["ffmpeg", "-v", "error", "-n", "-re", *source, "-map", "0:v:0", "-c:v", "copy", str(path)]
            with subprocess.Popen(args, stdin=subprocess.PIPE) as process:
                try:
                    yield process
                finally:
                    if process.poll() is None:
                        try:
                            process.communicate(b"q", timeout=10)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            raise
                if process.returncode:
                    raise RuntimeError(f"Replay exited {process.returncode}")


class Capture:
    """Construct a recorder without connecting to the device."""

    @staticmethod
    def open(uri, **options):
        """Select a local file, V4L2 node, or ATEM SRT sender."""
        url = urlsplit(uri)
        if url.fragment or url.username or url.password:
            raise ValueError("Credentials and fragments are unsupported")
        if url.scheme == "atem" and url.hostname and not url.path and url.port is None:
            if url.query and parse_qs(url.query, strict_parsing=True) != {"transport": ["srt"]}:
                raise ValueError("Expected transport=srt")
            from .atem import Recorder as AtemRecorder

            return AtemRecorder(url.hostname, **options)
        if not url.netloc and not url.query and url.path.startswith("/"):
            path = unquote(url.path)
            if url.scheme == "v4l2":
                from .recorder import Recorder

                return Recorder(path, **options)
            if url.scheme == "file" and not options:
                return Replay(path)
        raise ValueError("Expected atem://host, v4l2:///dev/videoN or file:///absolute/path")


class Session:
    """Own continuous streams and mark take boundaries on the host clock."""

    def __init__(self, sources, directory):
        if isinstance(sources, dict):
            if any(not isinstance(key, str) or not key.isidentifier() for key in sources):
                raise ValueError("Stream labels must be identifiers")
            self.sources = tuple(sources.values())
            self.names = tuple(sources)
        else:
            self.sources = tuple(sources) if isinstance(sources, (tuple, list)) else (sources,)
            self.names = tuple(f"source-{i}" for i in range(len(self.sources)))
        if not self.sources:
            raise ValueError("At least one source is required")
        self.directory = Path(directory)
        self._stack = None
        self._processes = {}
        self._journal = {
            "version": 1,
            "clock": "monotonic_ns",
            "state": "starting",
            "streams": [],
            "takes": [],
        }

    def _save(self):
        pending = self.directory / "manifest.tmp"
        pending.write_text(json.dumps(self._journal, indent=2) + "\n", encoding="utf-8")
        pending.replace(self.directory / "manifest.json")

    def report(self):
        """Read the last atomically committed session status."""
        return json.loads((self.directory / "manifest.json").read_text(encoding="utf-8"))

    def __enter__(self):
        from .recorder import Recorder

        self.directory.mkdir(parents=True)
        streams = self._journal["streams"]
        for i, source in enumerate(self.sources):
            streams.append({"path": f"{self.names[i]}.mkv", "backend": type(source).__module__})
        self._save()
        try:
            with ExitStack() as stack:
                # V4L2 forks with preexec_fn before ATEM starts its control thread.
                for i in sorted(range(len(streams)), key=lambda n: not isinstance(self.sources[n], Recorder)):
                    stream = streams[i]
                    stream["requested_ns"] = monotonic_ns()
                    context = self.sources[i].recording(self.directory / stream["path"])
                    self._processes[i] = stack.enter_context(context)
                    stream["entered_ns"] = monotonic_ns()
                self.check()
                self._journal["state"] = "recording"
                self._save()
                self._stack = stack.pop_all()
        except BaseException:
            self._journal["state"] = "failed"
            self._save()
            raise
        return self

    def check(self):
        """Fail on premature exit, including a clean end of input."""
        for index, process in self._processes.items():
            status = process.poll()
            if status is not None:
                raise RuntimeError(f"Source {index} exited early with status {status}")

    @contextmanager
    def take(self, name):
        """Mark an interval without forcing an encoder or file boundary."""
        takes = self._journal["takes"]
        if not self._stack or (takes and "stop_ns" not in takes[-1]):
            raise RuntimeError("Take requires an active session with no open take")
        self.check()
        item = {"name": name, "start_ns": monotonic_ns(), "state": "open"}
        takes.append(item)
        self._save()
        try:
            yield item
            self.check()
            item["state"] = "complete"
        finally:
            item["stop_ns"] = monotonic_ns()
            if item["state"] == "open":
                item["state"] = "failed"
            self._save()

    def __exit__(self, kind, value, traceback):
        stack, self._stack = self._stack, None
        self._journal["state"] = "failed"
        try:
            if kind is not None:
                stack.__exit__(kind, value, traceback)
                return False
            with stack:
                self.check()
            for stream in self._journal["streams"]:
                stream["bytes"] = (self.directory / stream["path"]).stat().st_size
                if not stream["bytes"]:
                    raise RuntimeError("Empty recording")
            self._journal["state"] = "complete"
            return False
        finally:
            self._journal["closed_ns"] = monotonic_ns()
            self._save()
