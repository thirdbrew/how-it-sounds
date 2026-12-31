import asyncio
import os
import sys
import time

import pytest

pytest.importorskip("mcp")

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import get_default_environment, stdio_client

from how_it_sounds import mcp_server


def test_the_tools_answer(tmp_path):
    async def go():
        environment = get_default_environment() | {
            "HOW_IT_SOUNDS_CONFIG_DIR": str(tmp_path / "config"),
            "HOW_IT_SOUNDS_CACHE_DIR": str(tmp_path / "cache"),
        }
        program = StdioServerParameters(
            command=sys.executable, args=["-m", "how_it_sounds", "mcp"], env=environment
        )
        async with stdio_client(program) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            tools = [tool.name for tool in (await session.list_tools()).tools]
            limits = await session.call_tool("listening_limits", {})
            missing = await session.call_tool("listen", {"source": "/nope/none.wav"})
            no_model = await session.call_tool(
                "ask_ears", {"source": "/nope/none.wav", "question": "?", "answers": ["a", "b"]}
            )
            return tools, limits, missing, no_model

    tools, limits, missing, no_model = asyncio.run(go())
    assert sorted(tools) == ["ask_ears", "compare_takes", "listen", "listening_limits"]
    assert "judge" in limits.content[0].text
    assert missing.isError and "No such file" in missing.content[0].text
    assert no_model.isError and "needs a model server" in no_model.content[0].text


@pytest.mark.skipif(sys.platform == "win32", reason="not tested on Windows")
def test_a_cancelled_call_stops_the_programs_it_started(tmp_path, monkeypatch):
    """demucs and Whisper run as children of the child, and take gigabytes."""
    package = tmp_path / "stand_in" / "how_it_sounds"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    grandchild = (
        "import os, time; open(os.environ['NOTE'], 'w').write(str(os.getpid())); time.sleep(60)"
    )
    (package / "__main__.py").write_text(
        f"import subprocess, sys\nsubprocess.run([sys.executable, '-c', {grandchild!r}])\n"
    )
    note = tmp_path / "pid"
    monkeypatch.setenv("PYTHONPATH", str(package.parent))
    monkeypatch.setenv("NOTE", str(note))

    async def go():
        task = asyncio.create_task(mcp_server.call(None, "x"))
        for _ in range(200):
            await asyncio.sleep(0.05)
            if note.exists() and note.read_text():
                break
        pid = int(note.read_text())
        os.kill(pid, 0)  # it runs
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return pid

    pid = asyncio.run(go())
    for _ in range(100):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        os.kill(pid, 9)
        pytest.fail("the program went on")
    assert not mcp_server.running
