import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from conftest import ffmpeg, needs_ffmpeg, tone

from how_it_sounds import HowItSoundsError, config, source, words


def test_times():
    assert [source.secs(t) for t in ("80", "1:20", "1:01:05", "", None)] == [
        80,
        80,
        3665,
        None,
        None,
    ]
    with pytest.raises(HowItSoundsError, match="not a time"):
        source.secs("soon")
    assert source.mmss(80.9) == "1:20"
    assert source.mmss_fine(65.25) == "1:05.2"


def test_login_page_stops_and_no_cookies_are_used(monkeypatch):
    asked = []

    def refused(command, **kwargs):
        asked.append(command)
        return SimpleNamespace(
            returncode=1, stdout="", stderr="ERROR: Sign in to confirm you're not a bot"
        )

    monkeypatch.setattr(source, "yt_dlp_command", lambda: ["yt-dlp"])
    monkeypatch.setattr(subprocess, "run", refused)
    with pytest.raises(HowItSoundsError, match="never logs in"):
        source.fetch("https://example.com/v")
    command = asked[0]
    assert "--ignore-config" in command and "--no-cookies" in command
    assert "--no-cookies-from-browser" in command
    assert not {"--cookies", "--cookies-from-browser", "-u", "--netrc"} & set(command)
    assert command[-2:] == ["--", "https://example.com/v"]


def test_the_faster_whisper_path_gives_the_same_shape(monkeypatch, tmp_path):
    """Used away from Apple Silicon. Run here against a stand-in, never against the real library."""

    class Model:
        def __init__(self, name, **kwargs):
            assert name == "large-v3-turbo"

        def transcribe(self, samples, **kwargs):
            assert kwargs["word_timestamps"] and not kwargs["condition_on_previous_text"]
            word = SimpleNamespace(start=0.5, end=0.9, word=" hello ")
            talk = SimpleNamespace(no_speech_prob=0.1, words=[word])
            hum = SimpleNamespace(no_speech_prob=0.9, words=[word])
            return iter([talk, hum]), None

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=Model))
    monkeypatch.setattr(words, "apple_silicon", lambda: False)
    sf.write(tmp_path / "a.wav", np.zeros(16000), 16000)
    assert words.words_of(tmp_path / "a.wav") == [(0.5, 0.9, "hello")]


def test_missing_file():
    with pytest.raises(HowItSoundsError, match="No such file"):
        source.fetch("/nope/none.wav")


@pytest.mark.parametrize("text", ["nan", "inf", "-5", "1:-5", "-1:00", "1:nan", ":"])
def test_times_that_are_none(text):
    with pytest.raises(HowItSoundsError, match="not a time"):
        source.secs(text)


def test_a_minute_is_never_printed_as_sixty_seconds():
    shown = [source.mmss_fine(t) for t in (59.94, 59.96, 60, 119.97, 0.04)]
    assert shown == ["0:59.9", "1:00.0", "1:00.0", "2:00.0", "0:00.0"]


def test_a_download_that_hangs_and_an_empty_playlist(monkeypatch):
    monkeypatch.setattr(source, "yt_dlp_command", lambda: ["yt-dlp"])

    def slow(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", slow)
    with pytest.raises(HowItSoundsError, match="took longer than 15 minutes"):
        source.fetch("https://example.com/v")
    empty = SimpleNamespace(returncode=0, stdout="\n", stderr="")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: empty)
    with pytest.raises(HowItSoundsError, match="nothing to download"):
        source.fetch("https://example.com/list")


def test_a_playlist_gives_its_first_item(monkeypatch, tmp_path):
    asked = []

    def answer(command, **kwargs):
        asked.append(command)
        file = tmp_path / "x.m4a"
        file.write_bytes(b"x")
        return SimpleNamespace(returncode=0, stdout=f"Pod: One\t{file}\n", stderr="")

    monkeypatch.setattr(source, "yt_dlp_command", lambda: ["yt-dlp"])
    monkeypatch.setattr(subprocess, "run", answer)
    assert source.fetch("https://example.com/feed")[1] == "Pod: One"
    command = asked[0]
    assert command[command.index("--playlist-items") + 1] == "1"
    # The note about the download is there, so the second time nothing is asked.
    source.fetch("https://example.com/feed")
    assert len(asked) == 1
    for note in (config.cache_dir() / "audio").glob("*.json"):
        note.write_text('{"file": "')
    source.fetch("https://example.com/feed")
    assert len(asked) == 2


# ---------- real files, through ffmpeg ----------


def first_sound(path):
    samples, rate = sf.read(path)
    return np.flatnonzero(np.abs(samples) > 0.05)[0] / rate


@needs_ffmpeg
def test_sound_that_starts_late_stays_late(late_video, tmp_path):
    out = source.to_wav(late_video, tmp_path / "o.wav", 16000, 1)
    assert first_sound(out) == pytest.approx(5, abs=0.05)
    out = source.to_wav(late_video, tmp_path / "o.wav", 16000, 1, 2, 12)
    assert first_sound(out) == pytest.approx(3, abs=0.05)
    assert sf.info(out).duration == pytest.approx(10, abs=0.05)
    out = source.to_wav(late_video, tmp_path / "o.wav", 16000, 1, 7, 12)
    assert first_sound(out) == pytest.approx(0, abs=0.05)


@needs_ffmpeg
def test_a_part_without_sound_is_named(late_video, tmp_path):
    with pytest.raises(HowItSoundsError, match="no sound between 0:16 and 0:20"):
        source.to_wav(late_video, tmp_path / "o.wav", 16000, 1, 16, 20)


@needs_ffmpeg
def test_an_ordinary_file_is_converted_with_the_same_command_as_before(tmp_path, monkeypatch):
    sf.write(tmp_path / "hum.wav", tone(3), 16000)
    ffmpeg("-i", tmp_path / "hum.wav", tmp_path / "hum.m4a")
    asked = []
    real = source.run
    monkeypatch.setattr(source, "run", lambda c, *a, **k: asked.append(c) or real(c, *a, **k))
    source.to_wav(tmp_path / "hum.m4a", tmp_path / "o.wav", 16000, 1)
    file, out = tmp_path / "hum.m4a", tmp_path / "o.wav"
    old = ["ffmpeg", "-v", "error", "-y", "-i", file, "-vn", "-ac", 1, "-ar", 16000, out]
    assert asked[-1] == old


@needs_ffmpeg
def test_a_hole_in_the_sound_keeps_its_place(tmp_path):
    """As after a dropout: 2 s were never recorded, and the file says so in its times."""
    samples = np.zeros(16000 * 9, "float32")
    samples[16000 * 7 : 16000 * 8] = tone(1)
    sf.write(tmp_path / "all.wav", samples, 16000)
    drop = ("-af", "aselect='not(between(t,3,5))'", "-c:a", "aac")
    ffmpeg("-i", tmp_path / "all.wav", *drop, tmp_path / "hole.mp4")
    out = source.to_wav(tmp_path / "hole.mp4", tmp_path / "o.wav", 16000, 1)
    assert first_sound(out) == pytest.approx(7, abs=0.1)
    assert [f.name for f in tmp_path.glob("*.filled.wav")] == []


@needs_ffmpeg
def test_an_mp3_without_a_header(tmp_path):
    """ffprobe guesses the length from the first bit rate, here a quiet start."""
    noise = np.random.default_rng(0).normal(0, 0.1, 16000 * 40).astype("float32")
    noise[: 16000 * 10] = 0
    sf.write(tmp_path / "a.wav", noise, 16000)
    ffmpeg("-i", tmp_path / "a.wav", "-q:a", 6, "-write_xing", 0, tmp_path / "a.mp3")
    assert source.duration(tmp_path / "a.mp3") == pytest.approx(40, abs=0.2)


@needs_ffmpeg
def test_a_recording_without_a_length_in_it(tmp_path):
    """Browsers record WebM like this."""
    sf.write(tmp_path / "hum.wav", tone(6), 16000)
    # Written to a pipe, ffmpeg cannot go back and fill in the length.
    made = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", tmp_path / "hum.wav", "-c:a", "libopus", "-f", "webm", "-"],
        capture_output=True,
        check=True,
        stdin=subprocess.DEVNULL,
    )
    (tmp_path / "rec.webm").write_bytes(made.stdout)
    assert source.duration(tmp_path / "rec.webm") == pytest.approx(6, abs=0.1)


@needs_ffmpeg
def test_a_video_without_sound(tmp_path):
    lavfi = ["-f", "lavfi", "-i", "color=black:size=64x64:rate=10:duration=3"]
    ffmpeg(*lavfi, "-c:v", "mpeg4", tmp_path / "mute.mp4")
    with pytest.raises(HowItSoundsError, match="This file has no sound"):
        source.duration(tmp_path / "mute.mp4")


@needs_ffmpeg
def test_a_file_that_is_not_media(tmp_path):
    (tmp_path / "a.txt").write_text("hello")
    with pytest.raises(HowItSoundsError):
        source.duration(tmp_path / "a.txt")
