"""The MCP server, so that an assistant can listen. Each call runs the command line program.

No `from __future__ import annotations` here: the tools are defined inside a function, and the MCP
library could not look their types up if they were kept as text.
"""

import asyncio
import contextlib
import os
import sys
import time

from how_it_sounds import HowItSoundsError, programs
from how_it_sounds.report import limits

INSTRUCTIONS = (
    "Tells how a video or recording sounds, with times. Give a link or a file to `listen`. "
    "Pitch, pace, pauses and levels are measured; voice, mood and sounds are described only when "
    "the user has set up an audio model. Takes a few minutes for a long file. Trust the numbers "
    "and the times. The report ends with what it can't judge: pass that on, and never fill the "
    "gap with a guess."
)


STOPPING = 10  # seconds a call gets to end by itself: it may have a model server to stop first
running: set = set()  # the programs of the calls that have not ended


async def stop(process) -> None:
    """End the program and what it started: demucs, Whisper, ffmpeg, yt-dlp.

    A model server is not among these. It has its own group, and the program stops it on its way
    out. Killed at once, the program would leave the server running.
    """
    programs.signal_group(process.pid, forced=False)
    with contextlib.suppress(asyncio.TimeoutError):
        await asyncio.wait_for(process.wait(), STOPPING)
    programs.signal_group(process.pid, forced=True)  # whatever did not listen
    running.discard(process)


def stop_all() -> None:
    """The same for every call that is left when we end. No event loop runs any more by then."""
    left = {process.pid for process in running}
    for pid in left:
        programs.signal_group(pid, forced=False)
    end = time.monotonic() + STOPPING
    while left and time.monotonic() < end:
        left = {pid for pid in left if not has_ended(pid)}
        time.sleep(0.05)
    for process in running:
        programs.signal_group(process.pid, forced=True)


def has_ended(pid: int) -> bool:
    if os.name == "nt":
        return False
    try:
        return os.waitpid(pid, os.WNOHANG)[0] == pid
    except ChildProcessError:  # someone has collected it already
        return True


async def call(context, *arguments: str) -> str:
    """Run how-it-sounds, pass its progress on, and return what it printed."""
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-P",  # never import from the folder the assistant happens to be in
        "-m",
        "how_it_sounds",
        *arguments,
        stdin=asyncio.subprocess.DEVNULL,  # our own stdin carries the MCP messages
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        **programs.own_group(),
    )
    running.add(process)
    errors: list[str] = []

    async def follow() -> None:
        async for line in process.stderr:
            errors.append(line.decode(errors="replace").strip())
            # A client that takes no progress must still get the answer.
            with contextlib.suppress(Exception):
                await context.report_progress(len(errors), message=errors[-1][:200])

    try:
        output, _ = await asyncio.gather(process.stdout.read(), follow())
        await process.wait()
    except BaseException:  # above all a call the user cancelled
        # Shielded, because the cancelled task may be cancelled again while it waits.
        await asyncio.shield(stop(process))
        raise
    running.discard(process)
    if process.returncode:
        own = [line for line in errors if line.startswith("how-it-sounds:")]
        raise RuntimeError(" ".join(own or errors[-3:]))
    return output.decode()


def time_flags(start: str, end: str) -> list[str]:
    return [*(["--start", start] if start else []), *(["--end", end] if end else [])]


def build():
    """The server with its four tools."""
    try:
        from mcp.server.fastmcp import Context, FastMCP
        from mcp.types import ToolAnnotations
    except ImportError:
        raise HowItSoundsError("The MCP server needs the extra how-it-sounds[mcp].") from None

    server = FastMCP("how-it-sounds", instructions=INSTRUCTIONS)
    reads = ToolAnnotations(readOnlyHint=True, openWorldHint=True)

    @server.tool(annotations=reads)
    async def listen(source: str, ctx: Context, start: str = "", end: str = "") -> str:
        """How a video or recording sounds, with times: pitch, pace, pauses, loudness, flat
        stretches, and with a model set up also voice, mood, music and sounds. source is a link
        yt-dlp knows or a path to a file. start and end like 1:20."""
        return await call(ctx, *time_flags(start, end), "--", source)

    @server.tool(annotations=reads)
    async def compare_takes(take_a: str, take_b: str, ctx: Context) -> str:
        """Two recordings of the same words: the numbers for both, and with a model set up, which
        has more energy and which is flatter. Paths to files."""
        return await call(ctx, "compare", "--", take_a, take_b)

    @server.tool(annotations=reads)
    async def ask_ears(
        source: str,
        question: str,
        answers: list[str],
        ctx: Context,
        start: str = "",
        end: str = "",
    ) -> str:
        """One question about the sound of up to 30 seconds, with 2 to 8 fixed answers to pick
        from, such as "Is the speaker nervous or relaxed?". Needs a model set up. A pick with a
        percentage, not a fact: it is wrong fairly often, see listening_limits."""
        return await call(ctx, "ask", *time_flags(start, end), "--", source, question, *answers)

    @server.tool(annotations=reads)
    def listening_limits() -> str:
        """What the listening was tested on, how it scored, and what it can't judge."""
        return limits()

    return server


def serve() -> None:
    """Run until the assistant goes away, and leave no program behind when it does."""

    with programs.leaving_on_signals(code=0):
        try:
            build().run()
        finally:
            stop_all()
