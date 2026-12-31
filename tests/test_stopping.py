"""Nothing may be left running: the user's model server, however it was started and we end."""

import asyncio
import contextlib
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time

import pytest
import soundfile as sf
from conftest import needs_ffmpeg, tone

from how_it_sounds import HowItSoundsError, config, programs
from how_it_sounds.engines import launch

pytestmark = pytest.mark.skipif(os.name == "nt", reason="not tested on Windows")

# Writes its process id, lists a model, and never gets done with a request.
SERVER = """
import json, os, signal, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
port, note, deaf = int(sys.argv[1]), sys.argv[2], sys.argv[3] == "deaf"
if deaf:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def do_GET(self):
        body = json.dumps({"data": [{"id": "ear"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_POST(self):
        open(note + ".asked", "w").close()
        time.sleep(60)
server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
open(note, "w").write(str(os.getpid()))
server.serve_forever()
"""
PROGRAM = """
import sys, time
from how_it_sounds import cli
from how_it_sounds.engines import launch
def work(argv):
    with launch.running(argv[0], argv[1], wait=20):
        print("up", flush=True)
        time.sleep(60)
cli.COMMANDS["work"] = work
cli.main(["work", *sys.argv[1:]])
"""


class Served:
    """A server that is not running yet, and whether it runs."""

    def __init__(self, folder, how, deaf=False):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        self.note = folder / "pid"
        (folder / "server.py").write_text(SERVER)
        words = [sys.executable, folder / "server.py", port, self.note, "deaf" if deaf else "-"]
        plain = shlex.join(map(str, words))
        script = folder / "start.sh"
        script.write_text({"script": f"{plain}\necho ended\n"}.get(how, f"{plain} &\n"))
        self.command = {
            "itself": plain,
            "sh -c": shlex.join(["sh", "-c", f"{plain}; true"]),
        }.get(how, shlex.join(["sh", str(script)]))

    def runs(self):
        try:
            os.kill(int(self.note.read_text()), 0)
        except ProcessLookupError:
            return False
        return True

    def is_gone(self, wait=2):
        end = time.monotonic() + wait
        while self.runs() and time.monotonic() < end:
            time.sleep(0.02)
        return not self.runs()


@pytest.fixture
def serve(tmp_path):
    made = []

    def make(how, **settings):
        made.append(Served(tmp_path, how, **settings))
        return made[-1]

    yield make
    for served in made:
        if served.note.exists():
            with contextlib.suppress(ProcessLookupError):
                os.kill(int(served.note.read_text()), signal.SIGKILL)


def wait_for(path):
    for _ in range(400):
        if path.exists():
            return
        time.sleep(0.05)
    pytest.fail(f"{path.name} did not come")


WAYS = ["itself", "sh -c", "script", "background"]


@pytest.mark.parametrize("how", WAYS)
def test_after_the_block_and_after_an_error(serve, how):
    served = serve(how)
    with launch.running(served.url, served.command, wait=20):
        assert served.runs()
    assert served.is_gone()
    with (
        pytest.raises(ZeroDivisionError),
        launch.running(served.url, served.command, wait=20),
    ):
        assert served.runs()
        raise ZeroDivisionError
    assert served.is_gone()


@pytest.mark.parametrize("how", WAYS)
@pytest.mark.parametrize("name", ["SIGTERM", "SIGINT", "SIGHUP"])
def test_after_a_signal(serve, how, name):
    served = serve(how)
    program = subprocess.Popen(
        [sys.executable, "-c", PROGRAM, served.url, served.command],
        stdout=subprocess.PIPE,
        text=True,
        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.default_int_handler),
    )
    assert program.stdout.readline() == "up\n"
    number = getattr(signal, name)
    program.send_signal(number)
    assert program.wait(8) == 128 + number
    assert served.is_gone()


def test_a_second_signal_does_not_cut_the_stopping_short(serve):
    served = serve("sh -c", deaf=True)
    program = subprocess.Popen(
        [sys.executable, "-c", PROGRAM, served.url, served.command],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert program.stdout.readline() == "up\n"
    began = time.monotonic()
    for number in (signal.SIGTERM, signal.SIGTERM, signal.SIGHUP):
        program.send_signal(number)
        time.sleep(0.5)
    assert program.wait(10) == 143
    assert served.is_gone()
    assert time.monotonic() - began < 8  # an assistant that cancelled us waits 10 s


@pytest.mark.parametrize("how", ["itself", "background"])
def test_a_cancelled_call_of_an_assistant(serve, how):
    pytest.importorskip("mcp")
    from how_it_sounds import mcp_server

    served = serve(how, deaf=True)

    async def go():
        arguments = ["use", served.url, "--serve", served.command]
        task = asyncio.create_task(mcp_server.call(None, *arguments))
        await asyncio.to_thread(wait_for, served.note.with_name("pid.asked"))
        assert served.runs()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(go())
    assert served.is_gone()
    assert not mcp_server.running


@needs_ffmpeg
def test_the_end_of_the_assistants_server_during_a_call(serve, tmp_path):
    pytest.importorskip("mcp")
    served = serve("itself")
    config.save(url=served.url, name="ear", serve=served.command)
    sf.write(tmp_path / "a.wav", tone(2), 16000)
    program = subprocess.Popen(
        [sys.executable, "-m", "how_it_sounds", "mcp"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )

    def send(method, **more):
        program.stdin.write(json.dumps({"jsonrpc": "2.0", "method": method, **more}) + "\n")
        program.stdin.flush()

    who = {"name": "test", "version": "1"}
    hello = {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": who}
    send("initialize", id=1, params=hello)
    program.stdout.readline()
    send("notifications/initialized")
    question = {"source": str(tmp_path / "a.wav"), "question": "?", "answers": ["a", "b"]}
    send("tools/call", id=2, params={"name": "ask_ears", "arguments": question})
    wait_for(served.note.with_name("pid.asked"))
    program.terminate()
    assert served.is_gone(8)
    program.stdin.close()
    assert program.wait(10) == 0


def test_ctrl_c_does_not_wait_for_a_running_request(serve):
    """Also with a server that is the user's own, which goes on."""
    served = serve("itself")
    with launch.running(served.url, served.command, wait=20):
        program = subprocess.Popen(
            [sys.executable, "-m", "how_it_sounds", "use", served.url],
            stdout=subprocess.DEVNULL,
            preexec_fn=lambda: signal.signal(signal.SIGINT, signal.default_int_handler),
        )
        wait_for(served.note.with_name("pid.asked"))
        program.send_signal(signal.SIGINT)
        assert program.wait(5) == 130
        assert served.runs()


def test_the_started_server_is_stopped_at_once_after_an_error(serve):
    from how_it_sounds.engines.server import ServerEar, side_by_side

    served = serve("itself")

    def work(number):
        if number:
            wait_for(served.note.with_name("pid.asked"))
            raise HowItSoundsError("no")
        ear.ask(["?"], [[tone(1)]])

    began = time.monotonic()
    with (
        pytest.raises(HowItSoundsError, match="no"),
        launch.running(served.url, served.command, wait=20),
        ServerEar(served.url) as ear,
    ):
        side_by_side(work, range(2), 2)
    assert served.is_gone()
    assert time.monotonic() - began < 8


def test_a_program_that_was_told_to_ignore_a_closed_terminal_still_does():
    """nohup how-it-sounds ... &"""
    before = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        with programs.leaving_on_signals():
            assert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN
            assert signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL
    finally:
        signal.signal(signal.SIGHUP, before)
    assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL
