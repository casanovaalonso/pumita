"""Bounded terminal feedback for downloads; redirected output stays silent."""

import sys
import time


class DownloadProgress:
    def __init__(self, name, size, offset, *, stream=None, clock=None, interval=5.0):
        self.name, self.size, self.received = name, size, offset
        self.stream = sys.stderr if stream is None else stream
        self.clock = time.monotonic if clock is None else clock
        self.interval = interval
        self.last = self.clock()
        try:
            self.enabled = bool(self.stream and self.stream.isatty())
        except (AttributeError, OSError, ValueError):
            self.enabled = False
        self._show("Resuming" if offset else "Downloading")

    def _show(self, status, *, ending=""):
        if not self.enabled:
            return
        fraction = self.received / self.size
        text = f"{status} {self.name}: {self.received:,} / {self.size:,} bytes ({fraction:.1%})"
        try:
            self.stream.write("\r" + text + ending)
            self.stream.flush()
        except (OSError, ValueError):
            # A closed terminal must not interrupt a verified, resumable transfer.
            self.enabled = False

    def update(self, received):
        self.received = received
        if not self.enabled:
            return
        now = self.clock()
        if now - self.last >= self.interval:
            self.last = now
            self._show("Downloading")

    def verifying(self):
        self.received = self.size
        self._show("Verifying SHA-256 for", ending="\n")

    def finish(self):
        self._show("Verified", ending="\n")

    def interrupted(self):
        self._show("Interrupted", ending="\n")

    def invalid(self):
        self._show("Verification failed", ending="\n")
