"""Incremental reader for an append-only JSONL log.

The API used to re-read the worker's whole log file every 0.5 s and slice off
the lines it had already seen, which is O(n^2) over a run. ``JsonlTail`` keeps
a byte offset and returns only complete lines appended since the last call.
"""

from __future__ import annotations

from pathlib import Path


class JsonlTail:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._offset = 0
        self._partial = b""

    def read_new_lines(self) -> list[str]:
        """Complete (newline-terminated) lines appended since the last call.

        A trailing line without a newline is held back until it is finished.
        If the file shrank (rotated or recreated) reading restarts from zero.
        """
        try:
            size = self._path.stat().st_size
        except OSError:
            return []
        if size < self._offset:
            self._offset = 0
            self._partial = b""
        if size == self._offset:
            return []
        with self._path.open("rb") as handle:
            handle.seek(self._offset)
            chunk = handle.read(size - self._offset)
        self._offset += len(chunk)
        data = self._partial + chunk
        *complete, self._partial = data.split(b"\n")
        # Normalise CRLF (Windows-written logs) to a single trailing newline.
        return [
            line.rstrip(b"\r").decode("utf-8", errors="replace") + "\n"
            for line in complete
            if line.strip(b"\r")
        ]
