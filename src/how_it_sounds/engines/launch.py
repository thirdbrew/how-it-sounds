"""Start the user's own model server for one run, and stop it afterwards.

The tested pair was measured with one model in memory at a time. A server that is always on breaks
that: on a computer with 48 GB the two together left about nothing. So the user may save the command
that starts the server, and it runs only while it is needed.
"""

from __future__ import annotations

import contextlib
import http.client
import json
import os
import shlex
import subprocess
import tempfile
import time
import urllib.error
from collections.abc import Callable, Iterator

from how_it_sounds import HowItSoundsError, programs
from how_it_sounds.engines.server import ServerLost, opener

LOADING = 600  # seconds a server may take to load its model
SLOW = 10  # seconds to wait for one answer: a server with one thread may be busy
STOPPING = 5  # seconds a server gets to end by itself. An assistant that cancels us waits 10.
TELL_EVERY = 30  # seconds between two lines while waiting

READY, BUSY, ABSENT = "ready", "busy", "absent"


def state(url: str) -> str:
    """READY, BUSY (something is there, but it is loading or slow) or ABSENT.

    llama-server lists its model while it is still loading and says 503 on /health, so that is asked
    first. Any other answer there says little: many servers have no /health. Then the list counts.
    """
    client = opener(url)
    root = url.rstrip("/").removesuffix("/v1")
    codes = []
    for path in ("/health", "/v1/models"):
        try:
            with client.open(root + path, timeout=SLOW):
                codes.append(200)
        except urllib.error.HTTPError as error:
            if error.code == 503:
                return BUSY
            codes.append(error.code)
        except TimeoutError:
            return BUSY
        except urllib.error.URLError as error:
            return BUSY if isinstance(error.reason, TimeoutError) else ABSENT
        except (OSError, http.client.HTTPException):  # it hung up, or it does not speak HTTP
            return ABSENT
    # 401 and 403: it is up and wants a key.
    return READY if 200 in codes or codes[1] in (401, 403) else ABSENT


def is_ready(url: str) -> bool:
    """Whether the server answers and has its model loaded."""
    return state(url) == READY


def split_command(command: str, windows: bool = os.name == "nt") -> list[str] | str:
    """What to hand to Popen. Windows programs split their command line themselves, and shlex would
    take the backslashes out of the paths."""
    if not command.strip():
        raise HowItSoundsError("The server command is empty.")
    if windows:
        return command
    try:
        return shlex.split(command)
    except ValueError as error:
        raise HowItSoundsError(f"Cannot read the server command: {error}") from error


def quiet(message: str) -> None:
    pass


@contextlib.contextmanager
def running(
    url: str, command: str | None, wait: float = LOADING, tell: Callable[[str], None] = quiet
) -> Iterator[None]:
    """Have a server at `url` inside the block. `tell` gets a line now and then while it loads.

    Without a command, or when something answers already, nothing is started and nothing stopped.
    No shell is used. The server gets a process group of its own, so that whatever the command
    started is stopped, also behind a script that has ended.
    """
    if not command or already_there(url, wait, tell):
        yield
        return
    tell("starting your model server")
    with tempfile.TemporaryFile() as log:
        try:
            process = subprocess.Popen(
                split_command(command),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                env=programs.environment(),
                **programs.own_group(),
            )
        except OSError as error:
            raise HowItSoundsError(f"Cannot start the model server: {error}") from error
        try:
            wait_until_ready(url, process, log, wait, tell)
            try:
                yield
            except HowItSoundsError as error:
                if isinstance(error, ServerLost):
                    wait_for_end(process, 3)  # the connection breaks a moment before it is gone
                if is_running(process):
                    raise
                raise HowItSoundsError(f"{error} {how_it_ended(process, log)}") from error
        finally:
            stop(process)


def patiently(wait: float, tell: Callable[[str], None], message: str) -> Iterator[None]:
    """Go round until `wait` seconds are over, with a line about every 30 s."""
    began = told = time.monotonic()
    while (now := time.monotonic()) - began < wait:
        if now - told >= TELL_EVERY:
            tell(f"{message}, {now - began:.0f} s so far")
            told = now
        yield
        time.sleep(0.3)


def already_there(url: str, wait: float, tell: Callable[[str], None]) -> bool:
    """Whether a server answers at `url`. One that is slow or still loading is waited for: a second
    copy could not use the address, and would load the model twice."""
    found = state(url)
    if found == BUSY:
        message = f"waiting for the server that is already at {url}"
        tell(message)
        for _ in patiently(wait, tell, message):
            found = state(url)
            if found != BUSY:
                break
        else:
            raise HowItSoundsError(f"The server at {url} did not get ready within {wait:.0f} s.")
    return found == READY


def wait_until_ready(
    url: str, process: subprocess.Popen, log, wait: float, tell: Callable[[str], None] = quiet
) -> None:
    for _ in patiently(wait, tell, "waiting for your model server"):
        if is_ready(url):
            return
        if not is_running(process):
            raise HowItSoundsError(how_it_ended(process, log))
    raise HowItSoundsError(
        f"The model server did not answer at {url} within {wait:.0f} s. {last_words(log)}"
    )


def how_it_ended(process: subprocess.Popen, log) -> str:
    return f"The model server stopped by itself with code {process.returncode}. {last_words(log)}"


def last_words(log, most: int = 600) -> str:
    log.seek(0)
    text = log.read()[-most:].decode(errors="replace").strip()
    return f"Its last output: {json.dumps(text, ensure_ascii=False)}" if text else ""


def is_running(process: subprocess.Popen) -> bool:
    """The command itself, or anything it left behind: a script may start the server and end."""
    return process.poll() is None or programs.group_runs(process.pid)


def wait_for_end(process: subprocess.Popen, wait: float) -> None:
    end = time.monotonic() + wait
    while is_running(process) and time.monotonic() < end:
        time.sleep(0.05)


def stop(process: subprocess.Popen) -> None:
    for forced, wait in ((False, STOPPING), (True, 2)):
        if not is_running(process):
            return
        programs.signal_group(process.pid, forced)
        wait_for_end(process, wait)
