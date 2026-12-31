"""Starting other programs, and stopping them together with everything they started."""

from __future__ import annotations

import contextlib
import math
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator

# Seconds in which a second signal is ignored. Longer than launch.stop() takes.
ON_THE_WAY_OUT = 10


def environment() -> dict[str, str]:
    """Our environment without the server's key, which no program we start has a use for."""
    return {name: value for name, value in os.environ.items() if name != "HOW_IT_SOUNDS_KEY"}


def own_group() -> dict:
    """Start a program so that it and all it starts can be stopped together."""
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def signal_group(pid: int, forced: bool) -> None:
    """Ask a program started with own_group() and all it started to end, or force them."""
    if os.name != "nt":
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pid, signal.SIGKILL if forced else signal.SIGTERM)
    elif forced:  # both Windows ways are written from the documentation, not tested
        command = ["taskkill", "/T", "/F", "/PID", str(pid)]
        subprocess.run(command, capture_output=True, stdin=subprocess.DEVNULL)
    else:
        with contextlib.suppress(OSError):
            os.kill(pid, signal.CTRL_BREAK_EVENT)


def group_runs(pid: int) -> bool:
    """Whether anything of the group is left, also when the program itself has ended.

    Windows has no such question, so there only the program itself is watched.
    """
    if os.name == "nt":
        return False
    try:
        os.killpg(pid, 0)
    except (ProcessLookupError, PermissionError):  # macOS says the second of an ended program
        return False
    return True


@contextlib.contextmanager
def leaving_on_signals(code: int | None = None) -> Iterator[None]:
    """Make Ctrl-C, a plain `kill` and a closed terminal leave through the normal way out.

    A model server that we started runs in its own group, so nobody but us stops it. A second
    signal must not cut that short, and is ignored for a moment. Not for good: if the program goes
    on for some reason, it can still be stopped.
    """
    first = -math.inf

    def leave(number, frame) -> None:
        nonlocal first
        if time.monotonic() - first < ON_THE_WAY_OUT:
            return
        first = time.monotonic()
        sys.exit(128 + number if code is None else code)

    before = {}
    for name in ("SIGTERM", "SIGINT", "SIGHUP", "SIGBREAK"):
        number = getattr(signal, name, None)
        if number is None:  # not on this platform
            continue
        if name != "SIGTERM" and signal.getsignal(number) in (None, signal.SIG_IGN):
            continue  # started with nohup or in the background: it is meant to go on
        before[number] = signal.signal(number, leave)
    try:
        yield
    finally:
        for number, handler in before.items():
            signal.signal(number, handler or signal.SIG_DFL)
