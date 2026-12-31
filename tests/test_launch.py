"""Starting the user's model server for a run."""

import json
import shlex
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

import pytest
from conftest import tone

from how_it_sounds import HowItSoundsError, cli, config, measure, pipeline, source, words
from how_it_sounds.engines import launch, timeline
from how_it_sounds.engines.server import ServerEar

# Lists its model at once, as llama-server does, but is ready only at the third look at /health.
SERVER = """
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
looks = [0]
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def do_GET(self):
        if self.path == "/health":
            looks[0] += 1
        ready = self.path != "/health" or looks[0] >= 3
        body = json.dumps({"data": [{"id": "started-ear"}], "looks": looks[0]}).encode()
        self.send_response(200 if ready else 503)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
HTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
"""


@pytest.fixture
def served(tmp_path):
    """(address, command) of a server that is not running yet."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    script = tmp_path / "a server.py"
    script.write_text(SERVER)
    return f"http://127.0.0.1:{port}", shlex.join([sys.executable, str(script), str(port)])


def answers(url):
    try:
        with urllib.request.urlopen(url + "/v1/models", timeout=2) as reply:
            return json.load(reply)
    except OSError:
        return None


def test_the_server_runs_only_inside_the_block_and_is_waited_for(served):
    url, command = served
    with launch.running(url, command, wait=20):
        assert answers(url)["looks"] >= 3
    assert answers(url) is None


def test_the_server_is_stopped_after_an_error(served):
    url, command = served
    with pytest.raises(ZeroDivisionError), launch.running(url, command, wait=20):
        raise ZeroDivisionError
    assert answers(url) is None


def test_a_server_that_is_already_there_is_left_alone(fake):
    server = fake()
    with launch.running(server.url, "/no/such/program"):
        pass
    assert launch.is_ready(server.url)


@pytest.mark.parametrize(
    ("command", "message"),
    [
        ("/no/such/program", "Cannot start"),
        ("", None),
        ("   ", "empty"),
        ("'unclosed", "Cannot read"),
        (shlex.join([sys.executable, "-c", "print('no model file'); raise SystemExit(3)"]), "file"),
    ],
)
def test_a_server_that_does_not_start_says_why(served, command, message):
    url, _ = served
    if message is None:  # no command: the block runs and the first request says what is missing
        with launch.running(url, command):
            return
    with pytest.raises(HowItSoundsError, match=message), launch.running(url, command, wait=20):
        pytest.fail("went ahead")


def test_the_two_models_are_never_in_memory_together(served, monkeypatch, tmp_path):
    url, command = served
    seen = []

    class First:
        def __init__(self, bits):
            seen.append(("first model", answers(url) is not None))

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            seen.append(("freed", answers(url) is not None))

        def timeline(self, wavs):
            return [[] for _ in wavs]

        def choose2(self, questions, options, wavs):
            return [(o[0], dict.fromkeys(o, 0.5)) for o in options]

    def names(ear, progress, batch, *rest):
        seen.append(("second model", answers(url) is not None))
        for key in batch:
            progress.done[key].update(own="nothing", mood=None)

    monkeypatch.setattr(timeline, "TimelineEar", First)
    monkeypatch.setattr(pipeline, "hear_names", names)
    model = pipeline.Model("pair", url, "started-ear", None, command)
    samples = pipeline.np.zeros(16000 * 5, "float32")
    pipeline.hear(model, samples, [(0, 5)], tmp_path / "part.json", [5.0])
    assert seen == [("first model", False), ("freed", False), ("second model", True)]


def test_the_command_is_saved_with_its_server_only(fake, monkeypatch, capsys):
    server = fake()
    cli.main(["use", server.url, "--serve", "my-server --port 1"])
    assert config.load()["serve"] == "my-server --port 1"
    assert "started when a model is needed" in capsys.readouterr().out
    monkeypatch.setenv("HOW_IT_SOUNDS_URL", "http://127.0.0.1:9")
    assert "serve" not in config.load()
    monkeypatch.delenv("HOW_IT_SOUNDS_URL")
    cli.main(["use", server.url])
    assert "serve" not in config.load()


def test_a_command_for_another_computer_is_refused():
    with pytest.raises(SystemExit, match="on this computer"):
        cli.main(["use", "http://192.168.1.20:8080", "--allow-remote", "--serve", "x"])


@pytest.mark.parametrize(("status", "ready"), [(401, True), (403, True), (500, False)])
def test_a_server_that_wants_a_key_counts_as_ready(monkeypatch, status, ready):
    class Client:
        def open(self, address, timeout):
            raise launch.urllib.error.HTTPError(address, status, "no", {}, None)

    monkeypatch.setattr(launch, "opener", lambda url: Client())
    assert launch.is_ready("http://127.0.0.1:1") is ready


class Answers(BaseHTTPRequestHandler):
    """Answers each path as `says` tells it: a status, or a function that does it."""

    says: ClassVar[dict] = {}

    def log_message(self, *args):
        pass

    def do_GET(self):
        answer = self.says[self.path]
        if callable(answer):
            answer = answer(self)
        self.send_response(answer)
        self.send_header("Location", "/elsewhere")
        self.send_header("Content-Length", "0")
        self.end_headers()


@pytest.fixture
def at_address():
    """at_address(health, models) = the address of something that answers like this."""
    made = []

    def make(health, models):
        handler = type("Handler", (Answers,), {"says": {"/health": health, "/v1/models": models}})
        made.append(ThreadingHTTPServer(("127.0.0.1", 0), handler))
        threading.Thread(target=made[-1].serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{made[-1].server_address[1]}"

    yield make
    for one in made:
        one.shutdown()
        one.server_close()


@pytest.mark.parametrize(
    ("health", "models", "state"),
    [
        (200, 200, "ready"),
        (200, 404, "ready"),  # a server without a list
        (404, 200, "ready"),
        (302, 200, "ready"),
        (405, 200, "ready"),
        (500, 200, "ready"),
        (401, 401, "ready"),
        (503, 200, "busy"),  # llama-server while it loads
        (404, 503, "busy"),
        (404, 404, "absent"),
        (500, 500, "absent"),
    ],
)
def test_what_is_at_an_address(at_address, health, models, state):
    assert launch.state(at_address(health, models)) == state


def test_something_that_does_not_speak_http():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()

        def greet():
            caller, _ = listener.accept()
            with caller:
                caller.recv(999)
                caller.sendall(b"SSH-2.0-OpenSSH\r\n")

        threading.Thread(target=greet, daemon=True).start()
        assert launch.state(f"http://127.0.0.1:{listener.getsockname()[1]}") == "absent"


@pytest.mark.parametrize("busy", ["slow", "loading"])
def test_a_busy_server_is_waited_for_and_not_started_twice(at_address, monkeypatch, busy):
    monkeypatch.setattr(launch, "SLOW", 0.2)
    asked = []

    def health(handler):
        asked.append(1)
        if len(asked) < 3 and busy == "slow":
            time.sleep(0.5)
        return 503 if len(asked) < 3 else 200

    told = []
    with launch.running(at_address(health, 200), "/no/such/program", wait=20, tell=told.append):
        assert len(asked) == 3
    assert len(told) == 1 and "already at" in told[0]
    with (
        pytest.raises(HowItSoundsError, match="did not get ready within 1 s"),
        launch.running(at_address(503, 200), "/no/such/program", wait=1),
    ):
        pytest.fail("went ahead")


def test_the_user_is_told_what_is_waited_for(served, monkeypatch):
    monkeypatch.setattr(launch, "TELL_EVERY", 0.2)
    told = []
    with launch.running(*served, wait=20, tell=told.append):
        pass
    assert told[0] == "starting your model server"
    assert told[1].startswith("waiting for your model server, ")


@pytest.mark.parametrize("behind_a_script", [False, True])
def test_a_server_that_breaks_down_in_use_says_why(tmp_path, served, behind_a_script):
    url, command = served
    broken = tmp_path / "broken.py"
    post = "    def do_POST(self): print('out of memory', flush=True); os._exit(7)\n"
    code = SERVER.replace("import json, sys", "import json, os, sys")
    broken.write_text(code.replace('HTTPServer(("', post + 'HTTPServer(("'))
    words = shlex.split(command)
    words[1] = str(broken)
    command = shlex.join(words)
    if behind_a_script:
        command = shlex.join(["sh", "-c", f"{command}; exit 7"])
    with (
        pytest.raises(HowItSoundsError, match=r"dropped the conn.* code 7\. .*out of memory"),
        launch.running(url, command, wait=20),
        ServerEar(url) as ear,
    ):
        ear.ask(["?"], [[tone(1)]])


def test_an_error_while_the_server_runs_stays_as_it_is(served):
    with pytest.raises(HowItSoundsError) as caught, launch.running(*served, wait=20):
        raise HowItSoundsError("too short")
    assert str(caught.value) == "too short"


def test_windows_gets_the_command_as_it_was_typed():
    command = r'"C:\llama cpp\llama-server.exe" -m C:\models\new.gguf'
    assert launch.split_command(command, windows=True) == command
    with pytest.raises(HowItSoundsError, match="empty"):
        launch.split_command("  ", windows=True)


def test_the_key_is_not_passed_on(served, monkeypatch):
    monkeypatch.setenv("HOW_IT_SOUNDS_KEY", "SECRET")
    monkeypatch.setenv("OTHER", "kept")
    seen = []

    class Program(subprocess.Popen):
        def __init__(self, *args, **kwargs):
            seen.append(kwargs["env"])
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", Program)
    with launch.running(*served, wait=20):
        pass
    source.run([sys.executable, "-c", "pass"], "This")
    measure.loudness("/no/such/file.wav")
    for run in (measure.run_demucs, lambda *paths: words.transcribe(paths[0])):
        monkeypatch.setattr(sys, "executable", "/usr/bin/false")
        with pytest.raises(HowItSoundsError):
            run(Path("/no/such/file.wav"), Path("/no/such/folder"))
    assert len(seen) == 5
    for environment in seen:
        assert "HOW_IT_SOUNDS_KEY" not in environment and environment["OTHER"] == "kept"
