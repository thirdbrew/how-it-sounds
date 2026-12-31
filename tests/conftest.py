"""Shared pieces: separate settings and cache for each test, synthetic sound, and a fake server."""

from __future__ import annotations

import base64
import io
import json
import math
import re
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
import soundfile as sf

from how_it_sounds import measure, words
from how_it_sounds.engines import server

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not installed")


@pytest.fixture(autouse=True)
def own_folders(tmp_path, monkeypatch):
    """No test reads or writes the real settings or cache."""
    monkeypatch.setenv("HOW_IT_SOUNDS_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("HOW_IT_SOUNDS_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("HOW_IT_SOUNDS_URL", "HOW_IT_SOUNDS_MODEL", "HOW_IT_SOUNDS_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(server, "_allowed_remote", set())


def tone(seconds: float, rate: int = 16000, hertz: float = 140) -> np.ndarray:
    """A hum with one overtone, enough like a voice for the pitch tracker."""
    t = np.arange(int(seconds * rate)) / rate
    wave = 0.2 * np.sin(2 * np.pi * hertz * t) + 0.1 * np.sin(4 * np.pi * hertz * t)
    return wave.astype(np.float32)


# ---------- a model server that really listens, a little ----------


def strongest_hertz(samples: np.ndarray) -> float:
    spectrum = np.abs(np.fft.rfft(samples * np.hanning(len(samples))))
    return float(spectrum.argmax() * 16000 / len(samples))


def is_silent(samples: np.ndarray) -> bool:
    return float(np.sqrt((samples**2).mean())) < 1e-3


def beep_count(samples: np.ndarray) -> int:
    frames = samples[: len(samples) // 160 * 160].reshape(-1, 160)
    on = np.sqrt((frames**2).mean(1)) > 0.05
    return int((np.diff(np.r_[0, on.astype(int)]) == 1).sum())


def flatness(samples: np.ndarray) -> float:
    power = np.abs(np.fft.rfft(samples)) ** 2 + 1e-12
    return float(np.exp(np.log(power).mean()) / power.mean())


def hearing_answer(text: str, options: list[str], clips: list[np.ndarray]) -> str:
    """The right option for the questions of the hearing check, worked out from the sound."""
    first = clips[0]
    if "beeps" in text:
        wanted = ["one", "two", "three", "four"][max(0, min(3, beep_count(first) - 1))]
    elif "go up or down" in text:
        quarter = len(first) // 4
        rising = strongest_hertz(first[-quarter:]) > strongest_hertz(first[:quarter])
        wanted = "it goes up" if rising else "it goes down"
    elif "hissing noise" in text:
        wanted = "a hissing noise" if flatness(first) > 0.1 else "a pure tone"
    elif "silent" in text:
        wanted = "it is silent" if is_silent(first) else "there is a sound"
    elif "high-pitched" in text:
        wanted = "high-pitched" if strongest_hertz(first) > 600 else "low-pitched"
    elif "longer" in text:
        wanted = "Clip 1" if len(clips[0]) >= len(clips[-1]) else "Clip 2"
    else:
        wanted = options[0]
    return wanted


class FakeServer:
    """An OpenAI-style server. `behaviour` switches on the ways real servers differ."""

    def __init__(self, **behaviour):
        self.behaviour = {
            "logprobs": True,
            "deaf": False,  # takes audio and ignores it
            "think": False,
            "reject_field": None,  # answers 400 when the request has this field
            "error": None,  # (status, message) for every chat request
            "listing": "1.0s - a door knocks\n4.0s - speech",
            "name": "fake-ear",
            "choose": None,  # (question, options, clips) -> option, in place of the hearing answers
            "letter_share": None,  # the model wants to write "The"; only this much is on a letter
            "headers": [],  # filled with the headers of each request
            **behaviour,
        }
        self.requests: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def send(self, status: int, body: dict):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self.send(200, {"data": [{"id": outer.behaviour["name"]}]})

            def do_POST(self):
                length = int(self.headers["Content-Length"])
                body = json.loads(self.rfile.read(length))
                outer.requests.append(body)
                outer.behaviour["headers"].append(dict(self.headers))
                self.send(*outer.reply(body))

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def reply(self, body: dict) -> tuple[int, dict]:
        behaviour = self.behaviour
        if behaviour["error"]:
            status, message = behaviour["error"]
            return status, {"error": {"message": message}}
        if behaviour["reject_field"] in body:
            return 400, {"error": {"message": "Unrecognized request argument"}}
        content = body["messages"][0]["content"]
        text = content[-1]["text"]
        clips = [
            sf.read(io.BytesIO(base64.b64decode(part["input_audio"]["data"])), dtype="float32")[0]
            for part in content
            if part["type"] == "input_audio"
        ]
        if behaviour["deaf"]:
            clips = [np.zeros(16000, np.float32)] * len(clips)
        lettered = dict(re.findall(r"^([A-H])\. (.+)$", text, re.MULTILINE))
        message: dict = {"role": "assistant"}
        choice = {"message": message, "finish_reason": "stop"}
        if lettered:
            options = list(lettered.values())
            wanted = (behaviour["choose"] or hearing_answer)(text, options, clips)
            letter = next((k for k, v in lettered.items() if v == wanted), "A")
            message["content"] = letter
            if body.get("logprobs") and behaviour["logprobs"]:
                top = [{"token": letter, "logprob": math.log(0.97)}]
                top += [
                    {"token": f" {other}", "logprob": math.log(0.01)}
                    for other in lettered
                    if other != letter
                ]
                if share := behaviour["letter_share"]:
                    # A thinking model: it starts a sentence, and the stray letter is always A.
                    message["content"] = "" if body["max_tokens"] == 1 else letter
                    top = [{"token": "The", "logprob": math.log(1 - share)}]
                    top += [{"token": " A", "logprob": math.log(share)}]
                choice["logprobs"] = {"content": [{"token": letter, "top_logprobs": top}]}
        else:
            message["content"] = behaviour["listing"]
        if behaviour["think"]:
            message["content"] = f"<think>\nB, or maybe C.\n</think>\n\n{message['content']}"
        return 200, {"choices": [choice]}

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def fake():
    """Make fake servers; all are stopped after the test."""
    made: list[FakeServer] = []

    def make(**behaviour) -> FakeServer:
        made.append(FakeServer(**behaviour))
        return made[-1]

    yield make
    for one in made:
        one.close()


@pytest.fixture
def split_as(monkeypatch):
    """Put stand-ins in place of demucs and Whisper: split_as(voice, rest, words).

    `voice` and `rest` turn the mix into the two stems. They get (samples, rate).
    """

    def install(voice, rest, spoken=()):
        def split(wav, out):
            mix, rate = sf.read(wav)
            files = out / "vocals.wav", out / "no_vocals.wav"
            for file, part in zip(files, (voice, rest), strict=True):
                sf.write(file, part(mix, rate), rate, subtype="FLOAT")
            return files

        monkeypatch.setattr(measure, "split_voice", split)
        monkeypatch.setattr(words, "transcribe", lambda wav: list(spoken))

    return install


def ffmpeg(*arguments):
    command = ["ffmpeg", "-v", "error", "-y", *map(str, arguments)]
    subprocess.run(command, check=True, stdin=subprocess.DEVNULL)


@pytest.fixture
def late_video(tmp_path):
    """20 s of picture whose sound, a hum, plays from 5 s to 15 s."""
    sf.write(tmp_path / "hum.wav", tone(10), 16000)
    picture = ["-f", "lavfi", "-i", "color=black:size=64x64:rate=10:duration=20"]
    sound = ["-itsoffset", 5, "-i", tmp_path / "hum.wav"]
    codecs = ["-c:v", "mpeg4", "-c:a", "aac"]
    ffmpeg(*picture, *sound, "-map", "0:v", "-map", "1:a", *codecs, tmp_path / "late.mp4")
    return tmp_path / "late.mp4"
