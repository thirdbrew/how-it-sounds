from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from conftest import tone

from how_it_sounds import measure


def test_pause_silence_and_flat_voice(tmp_path):
    samples = np.r_[tone(12), np.zeros(32000, np.float32), tone(12)]
    sf.write(tmp_path / "a.wav", samples, 16000)
    voice = measure.voice(tmp_path / "a.wav")
    ((start, length),) = voice["pauses"]
    assert start == pytest.approx(12, abs=0.05)
    assert length == pytest.approx(2, abs=0.05)
    assert measure.silences(tmp_path / "a.wav")[0][1] == pytest.approx(2, abs=0.05)
    assert voice["median_hz"] == pytest.approx(140, abs=2)
    assert measure.flat_spots(voice["windows"])


def test_pitch_movement_in_semitones(tmp_path):
    """A tone that swings one semitone either way has a spread near 1 / sqrt(2)."""
    t = np.arange(45 * 16000) / 16000
    hertz = 150 * 2 ** (np.sin(2 * np.pi * 0.5 * t) / 12)
    sf.write(tmp_path / "v.wav", 0.3 * np.sin(2 * np.pi * np.cumsum(hertz) / 16000), 16000)
    pitch = measure.overall_pitch(tmp_path / "v.wav")
    assert pitch["windows"] == 1
    assert pitch["sd"] == pytest.approx(0.71, abs=0.05)


def test_overall_figures(tmp_path):
    voiced = np.r_[tone(10), np.zeros(16000, np.float32), tone(20)]
    rest = 0.01 * np.random.default_rng(0).normal(0, 1, len(voiced))
    sf.write(tmp_path / "vocals.wav", voiced, 16000)
    sf.write(tmp_path / "no_vocals.wav", np.stack([rest, rest], 1), 16000)
    words = [(k * 0.5, k * 0.5 + 0.3, "word") for k in range(20)]
    found = measure.overall(tmp_path / "vocals.wav", tmp_path / "no_vocals.wav", words)
    assert "errors" not in found
    assert found["voice"]["talking_share"] == pytest.approx(30 / 31, abs=0.03)
    assert found["voice"]["words_per_talking_min"] > 0
    assert found["voice"]["bed_under_voice_db"] < -10
    assert found["bed"][0].startswith("clip: levels")


def test_silent_recording_is_reported_not_fatal(tmp_path):
    sf.write(tmp_path / "vocals.wav", np.zeros(160000), 16000)
    sf.write(tmp_path / "no_vocals.wav", np.zeros(160000), 16000)
    found = measure.overall(tmp_path / "vocals.wav", tmp_path / "no_vocals.wav", [])
    assert found["pitch"] is None
    assert any(error.startswith("voice:") for error in found.get("errors", []))


def test_music_drop():
    levels = np.r_[np.full(20, -15.0), np.full(6, -45.0), np.full(20, -15.0)]
    assert measure.drops(levels, 0, 23) == [(10.0, 13.0)]


def test_short_sound_found_unless_named(tmp_path):
    rng = np.random.default_rng(0)
    samples = rng.normal(0, 0.001, 160000)
    samples[80000:81600] += rng.normal(0, 0.2, 1600)
    sf.write(tmp_path / "r.wav", samples, 16000)
    assert measure.bursts(tmp_path / "r.wav", [], -20)[0][0] == pytest.approx(5, abs=0.15)
    assert measure.bursts(tmp_path / "r.wav", [(4.8, 5.2)], -20) == []


def test_loudness_is_the_whole_recording_not_its_first_moment(tmp_path):
    """ffmpeg prints a running figure that starts at -70 before it prints the result."""
    samples = np.r_[tone(4) * 0.1, tone(10)]
    sf.write(tmp_path / "a.wav", samples, 16000)
    found = measure.loudness(tmp_path / "a.wav")
    # A 140 Hz hum at -16 dB RMS, a little less after the K filter.
    assert found["lufs"] == pytest.approx(-18, abs=2)
    assert found["range_lu"] is not None


def test_levels_under_the_voice(tmp_path):
    sf.write(tmp_path / "v.wav", tone(10), 16000, subtype="FLOAT")
    sf.write(tmp_path / "r.wav", tone(10) * 0.1, 16000, subtype="FLOAT")
    speech, rest, reference = measure.under(tmp_path / "v.wav", tmp_path / "r.wav")
    assert np.median(speech) == pytest.approx(0, abs=0.1)
    assert np.median(rest) == pytest.approx(-20, abs=0.1)
    assert reference == pytest.approx(20 * np.log10(np.sqrt(0.025)), abs=0.1)


def test_pace_counts_words_per_minute_of_talking():
    words = [(k * 0.5, "word") for k in range(120)]  # two a second for a minute
    found = measure.pace(words, np.array([[0.0, 60.0]]), 60)
    assert found == {"words_per_talking_min": 120, "speed_swing": 0}


def stems(folder, voice, rest):
    sf.write(folder / "v.wav", voice, 16000, subtype="FLOAT")
    sf.write(folder / "r.wav", rest, 16000, subtype="FLOAT")
    return folder / "v.wav", folder / "r.wav"


def test_is_there_a_voice(tmp_path):
    """The splitter always leaves something in the voice file, so a voice is not a given."""
    rng = np.random.default_rng(0)
    hum, quiet = tone(60), np.zeros(60 * 16000)

    def state(voice, rest):
        return measure.find_voice(*stems(tmp_path, voice, rest)).kind

    assert state(hum, hum * 0.01) == "normal"
    assert state(hum * 0.4, hum) == "normal"  # music 8 dB over the voice
    assert state(quiet, quiet) == "none"
    assert state(quiet, hum) == "none"
    assert state(hum * 10 ** (-40 / 20), hum) == "none"  # what is left of loud music
    assert state(rng.normal(0, 3e-4, hum.shape), quiet) == "none"  # hiss at -70 dB
    few = np.r_[quiet[: 40 * 16000], tone(3), quiet[: 17 * 16000]]
    assert state(few, hum * 0.01) == "sparse"
    one_click = quiet.copy()
    one_click[1000:1400] = 0.5
    assert state(one_click, quiet) == "none"


def test_a_few_words_in_a_long_quiet(tmp_path):
    """Every threshold hangs on the loudest twentieth, which here holds no voice at all."""
    residue = np.random.default_rng(0).normal(0, 10 ** (-50 / 20), 120 * 16000)
    voice = residue.copy()
    voice[60 * 16000 : 63 * 16000] += tone(3)
    files = stems(tmp_path, voice, residue * 30)
    found = measure.find_voice(*files)
    assert found.kind == "sparse"
    gated = measure.keep_voice(files[0], found, tmp_path / "gated.wav")
    whole = measure.voice(gated, sparse=True)
    assert whole["phrases"][0][0] == pytest.approx(60, abs=0.6)
    assert whole["phrases"][-1][1] == pytest.approx(63, abs=0.6)
    speech, _, reference = measure.under(gated, files[1], sparse=True)
    assert (speech > -22).sum() == pytest.approx(6, abs=2)
    assert reference == pytest.approx(-16, abs=1)
    figures = measure.overall(gated, files[1], [(60.5, 61, "hello")], sparse=True)
    assert figures["voice"]["talking_share"] == pytest.approx(3 / 120, abs=0.01)


def test_digital_silence_is_silent(tmp_path):
    sf.write(tmp_path / "a.wav", np.zeros(30 * 16000), 16000)
    assert measure.silences(tmp_path / "a.wav") == [(0, 30)]
    sf.write(tmp_path / "b.wav", np.r_[np.zeros(60 * 16000), tone(2)], 16000)
    assert measure.silences(tmp_path / "b.wav") == [(0, 60)]


def test_the_level_of_the_loud_parts():
    hum = tone(4)
    with_pauses = np.r_[hum, np.zeros(8 * 16000, np.float32), hum]
    assert measure.active_db(with_pauses) == pytest.approx(measure.active_db(hum), abs=0.05)
    assert measure.active_db(measure.level(with_pauses, -26)) == pytest.approx(-26, abs=0.05)


def test_a_half_written_split_is_not_used_again(tmp_path, monkeypatch):
    """demucs writes the voice first. A run that is stopped then must not leave it to the next."""
    runs = []

    def demucs(command, **kwargs):
        runs.append(command)
        folder = Path(command[command.index("-o") + 1]) / "htdemucs" / "clip"
        folder.mkdir(parents=True)
        (folder / "vocals.wav").write_text("half")
        (folder / "no_vocals.wav").write_text("half")
        if len(runs) == 1:
            raise KeyboardInterrupt
        (folder / "no_vocals.wav").write_text("whole")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(measure.subprocess, "run", demucs)
    with pytest.raises(KeyboardInterrupt):
        measure.split_voice(tmp_path / "clip.wav", tmp_path)
    assert measure.split_voice(tmp_path / "clip.wav", tmp_path)[1].read_text() == "whole"
    assert measure.split_voice(tmp_path / "clip.wav", tmp_path)[1].read_text() == "whole"
    assert len(runs) == 2
