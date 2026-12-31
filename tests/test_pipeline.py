"""Pieces, sound lists, and whole runs with demucs and Whisper replaced by stand-ins."""

import contextlib
import itertools
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from conftest import needs_ffmpeg, tone

from how_it_sounds import HowItSoundsError, cli, config, measure, pipeline, words
from how_it_sounds.engines import timeline
from how_it_sounds.report import LIMITS, report


def test_pieces_cover_everything_and_stay_short():
    rng = np.random.default_rng(0)
    for seconds in (3, 29, 31, 33, 61, 200):
        cuts = pipeline.pieces(rng.normal(0, 0.1, seconds * 16000).astype(np.float32))
        assert (cuts[0][0], cuts[-1][1]) == (0, seconds)
        assert all(a[1] == b[0] for a, b in itertools.pairwise(cuts))
        assert all(end - start <= 30.01 for start, end in cuts)


def test_cuts_at_the_quiet_spot():
    samples = np.random.default_rng(0).normal(0, 0.1, 50 * 16000).astype(np.float32)
    samples[24 * 16000 : 25 * 16000] = 0
    assert 24 <= pipeline.pieces(samples)[0][1] <= 25


def test_server_list_keeps_music_and_drops_speech_and_mouths():
    own = "1.0s - piano music\n2.0s - speech\n3.0s - a breath\n10.0s - a door"
    events, unread = pipeline.server_sounds({"own": own}, 30, 1.0)
    assert [(e["start"], e["name"]) for e in events] == [(1.0, "piano music"), (10.0, "a door")]
    assert unread is None
    assert pipeline.server_sounds({"own": "nothing."}, 30, 1.0) == ([], None)
    assert pipeline.server_sounds({"own": "A dog barks."}, 30, 1.0) == ([], "A dog barks.")


def test_lines_without_a_time_are_told_also_when_others_have_one():
    own = "0.0 - speech\n3.0 - a door\n- a dog barking (throughout)\n- soft piano\nNo other sounds"
    events, unread = pipeline.server_sounds({"own": own}, 30, 1.0)
    assert [e["name"] for e in events] == ["a door"]
    assert unread == "a dog barking (throughout) / soft piano"


def test_a_time_behind_the_end_of_the_piece_is_no_time():
    own = "20.4 - a click\n20.6 - a dog barks\n45 - a bell"
    events, _ = pipeline.server_sounds({"own": own}, 20, 1.0)
    assert [(e["start"], e["end"], e["name"]) for e in events] == [(20, 20, "a click")]
    own = "23 - a click\n24 - a dog barks"  # x 0.865 = 19.9 and 20.8
    events, _ = pipeline.server_sounds({"own": own}, 20, pipeline.LATE)
    assert [e["name"] for e in events] == ["a click"]
    events = pipeline.pair_sounds({"events": [], "own": own}, 20)
    assert [e["name"] for e in events] == ["a click"]


def test_only_the_tested_model_has_its_times_corrected():
    events, _ = pipeline.server_sounds({"own": "20s - a door"}, 30, pipeline.LATE)
    assert events[0]["start"] == 17.3
    assert pipeline.SECOND_MODEL.search("Realtime1-Mini-Thinker-Q4_K_M.gguf")
    assert not pipeline.SECOND_MODEL.search("qwen2-audio")


def test_pair_sounds_join_the_two_models():
    heard = {
        "events": [
            {"start": 5, "end": 6, "kind": "sfx", "what": "a click", "name": "a door latch"},
            {"start": 8, "end": 9, "kind": "music", "what": "piano"},
        ],
        "own": "6.0s - a click\n20s - a dog barks\n25s - music",
    }
    events = pipeline.pair_sounds(heard, 30)
    assert [(e["by"], e["start"]) for e in events] == [(2, 5), (3, 17.3)]


def test_the_lock_keeps_two_runs_apart():
    with pipeline.one_run(), pytest.raises(HowItSoundsError, match="still going"):  # noqa: SIM117
        with pipeline.one_run(wait=0):
            pytest.fail("two runs at once")
    with pipeline.one_run(wait=0):
        pass


def test_the_lock_is_held_whenever_the_server_is_used(fake, monkeypatch):
    """A server that one run started ends with that run, so no other may be using it."""
    held, used = [], []
    lock, ear = pipeline.one_run, pipeline.Model.ear

    @contextlib.contextmanager
    def watched_lock():
        assert not held, "taken twice at a time: it would wait for itself"
        with lock(wait=0):
            held.append(1)
            yield
            held.pop()

    @contextlib.contextmanager
    def watched_ear(model):
        used.append(len(held))
        with ear(model) as inner:
            yield inner

    save = config.save
    monkeypatch.setattr(pipeline, "one_run", watched_lock)
    monkeypatch.setattr(pipeline.Model, "ear", watched_ear)
    monkeypatch.setattr(config, "save", lambda **new: used.append(len(held)) or save(**new))
    server = fake()
    cli.main(["use", server.url])
    cli.main(["check"])
    save(name=None)
    assert pipeline.choose_model().name == "fake-ear"
    assert used == [1] * 5


def test_a_server_without_a_name_is_asked_once(fake, monkeypatch):
    server = fake(name=None)
    cli.main(["use", server.url])
    assert config.saved()["name"] == ""
    started = []
    ear = pipeline.Model.ear
    monkeypatch.setattr(pipeline.Model, "ear", lambda model: started.append(1) or ear(model))
    model = pipeline.choose_model()
    assert model.name is None and pipeline.stored_check(model) and not started
    config.save(name=None)  # settings from before
    pipeline.choose_model()
    pipeline.choose_model()
    assert len(started) == 1


@pytest.fixture
def recording(tmp_path, monkeypatch):
    """40 s of hum and pauses; demucs passes it through as the voice and Whisper is made up."""
    samples = np.r_[tone(15), np.zeros(32000, np.float32), tone(23)]
    path = tmp_path / "take.wav"
    sf.write(path, samples, 16000)

    def split(wav, out):
        voice, rest = out / "vocals.wav", out / "no_vocals.wav"
        heard, rate = sf.read(wav)
        sf.write(voice, heard, rate)
        sf.write(rest, np.random.default_rng(0).normal(0, 0.001, heard.shape), rate)
        return voice, rest

    monkeypatch.setattr(measure, "split_voice", split)
    spoken = [(k * 0.5, k * 0.5 + 0.3, f"word{k}") for k in range(24)]
    monkeypatch.setattr(words, "transcribe", lambda wav: spoken)
    return path


@needs_ffmpeg
def test_a_run_with_no_model(recording, capsys):
    record = pipeline.work(str(recording))
    assert record["model"]["kind"] == "numbers" and not record["heard"]
    assert record["seconds"] == 40 and record["silences"]
    assert record["overall"]["voice"]["pauses_per_min_1s"] > 0
    text = report(record)
    assert "No model was used" in text and "(heard)" not in text
    assert "What this can't tell you" in text
    assert pipeline.work(str(recording))["made"] == record["made"]  # from the cache
    cli.main([str(recording), "--json"])
    assert json.loads(capsys.readouterr().out)["title"] == "take.wav"


@needs_ffmpeg
def test_a_run_with_a_server_model(recording, fake, capsys):
    real = fake()
    cli.main(["use", real.url])
    assert "PASSED" in capsys.readouterr().out
    assert config.load()["check"]["passed"]
    record = pipeline.work(str(recording))
    assert record["model"] == {"kind": "server", "name": "fake-ear", "probabilities": True}
    assert record["sfx"][0]["name"] == "a door knocks"
    assert record["rows"][0]["mood"]
    text = report(record)
    assert text.startswith("# How it sounds")
    assert "Model: fake-ear. Basic hearing check: passed, 12 of 12" in text
    assert "Not run through the full hearing test" in text and "time is rough" in text
    cli.main([str(recording), "--numbers-only"])
    assert "No model was used" in capsys.readouterr().out


@needs_ffmpeg
def test_a_model_that_failed_the_check_gets_a_warning_on_top(recording, fake, capsys):
    cli.main(["use", fake(deaf=True).url])
    assert "FAILED" in capsys.readouterr().out
    text = report(pipeline.work(str(recording)))
    assert text.startswith("> **Warning: fake-ear failed the hearing check**")
    config.save(check=None)
    assert "has not been through the hearing check" in report(pipeline.work(str(recording)))


@needs_ffmpeg
def test_compare_and_ask(recording, fake, capsys):
    cli.main(["compare", str(recording), str(recording)])
    assert "No model was used" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="needs a model server"):
        cli.main(["ask", str(recording), "High or low?", "high", "low"])
    cli.main(["use", fake().url])
    capsys.readouterr()
    cli.main(["compare", str(recording), str(recording)])
    assert "was not run through the full hearing test" in capsys.readouterr().out
    cli.main(["ask", str(recording), "High or low?", "high", "low"])
    assert "fake-ear was not run through the full hearing test" in capsys.readouterr().out


class FirstModel:
    """Stands in for the timeline engine, which needs weights."""

    def __init__(self, bits=8):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def timeline(self, wavs):
        return [
            [
                {"start": 1.0, "end": 9.0, "kind": "voice", "who": "S1", "what": "A calm voice."},
                {"start": 2.0, "end": 3.0, "kind": "sfx", "who": None, "what": "a sharp click"},
                {"start": 4.0, "end": 14.0, "kind": "music", "who": None, "what": "soft piano"},
            ]
            for _ in wavs
        ]

    def choose2(self, questions, options, wavs):
        return [(o[0], {o[0]: 0.9, o[1]: 0.1}) for o in options]


@needs_ffmpeg
def test_a_run_with_the_pair(recording, fake, monkeypatch, capsys):
    monkeypatch.setattr(timeline, "unavailable", lambda: None)
    monkeypatch.setattr(timeline, "TimelineEar", FirstModel)
    real = fake(name="/models/Realtime1-Mini-Thinker-Q4_K_M.gguf", listing="20.0 - a dog barks")
    cli.main(["use", real.url])
    record = pipeline.work(str(recording))
    assert record["model"]["kind"] == "pair"
    assert record["model"]["name"] == "Realtime1-Mini-Thinker-Q4_K_M.gguf"  # no folders
    named = next(e for e in record["sfx"] if e["by"] == 2)
    assert named["start"] == 2.0 and named["name"]
    assert any(e["by"] == 3 and e["start"] == 17.3 for e in record["sfx"])  # 20 s x 0.865
    text = report(record)
    assert "the tested pair" in text and "/models/" not in text
    assert "## Music (heard; level and drops measured)" in text and "soft piano" in text
    assert "A calm voice" in text
    assert real.requests[-1]["model"] == "/models/Realtime1-Mini-Thinker-Q4_K_M.gguf"


@needs_ffmpeg
def test_another_model_at_the_saved_address_is_refused(recording, fake, monkeypatch):
    """Its answers would go out under the name, the check and the scores of the chosen one."""
    monkeypatch.setattr(timeline, "unavailable", lambda: None)
    monkeypatch.setattr(timeline, "TimelineEar", lambda bits: pytest.fail("the slow part began"))
    other = fake(name="/m/some-other-7B.gguf")
    path = str(recording)
    ask = ["ask", path, "High or low?", "high", "low"]
    # The pair's compare asks only the captioner, so the server's model does not matter there.
    for name, commands in {
        "Realtime1-Mini-Thinker.gguf": ([path], ["check"], ask),
        "mine": ([path], ["check"], ask, ["compare", path, path]),
    }.items():
        config.save(url=other.url, name=name, serve="/no/such/program")
        for command in commands:
            with pytest.raises(SystemExit) as stopped:
                cli.main(command)
            assert "some-other-7B.gguf" in stopped.value.code and name in stopped.value.code
    before = config.saved()
    with pytest.raises(SystemExit, match=r"some-other-7B\.gguf, not mine"):
        cli.main(["use", other.url, "--name", "mine"])
    assert config.saved() == before and other.requests == []


def test_which_names_are_fine():
    def refused(name, *listed):
        try:
            pipeline.Model("server", "http://127.0.0.1:1", name).require_served(list(listed))
        except HowItSoundsError:
            return True
        return False

    assert not refused("b", "a", "b") and not refused("b")
    assert not refused("/old/m.gguf", "/new/m.gguf") and not refused("m.gguf", "/new/m.gguf")
    assert refused("b", "a", "c") and refused("b", "B-7b")


@needs_ffmpeg
def test_without_the_captioner_the_second_model_is_an_ordinary_server(recording, fake, monkeypatch):
    monkeypatch.setattr(timeline, "unavailable", lambda: "not installed")
    cli.main(["use", fake(name="Realtime1-Mini-Thinker", listing="20s - a dog").url])
    record = pipeline.work(str(recording))
    assert record["model"]["kind"] == "server"
    assert record["sfx"][0]["start"] == 17.3  # its times still need the correction


def test_check_command(fake, capsys):
    with pytest.raises(SystemExit, match="No model to check"):
        cli.main(["check"])
    config.save(url=fake().url)
    cli.main(["check"])
    assert "PASSED" in capsys.readouterr().out
    assert config.saved()["check"]["score"] == 12
    config.save(url=fake(deaf=True).url)
    with pytest.raises(SystemExit) as stopped:
        cli.main(["check"])
    assert stopped.value.code == 1


def test_use_refuses_a_remote_server_without_the_flag(capsys):
    with pytest.raises(SystemExit, match="sound would leave the computer"):
        cli.main(["use", "http://192.168.1.20:8080"])
    assert config.saved() == {}
    with pytest.raises(SystemExit, match="sound would leave the computer"):
        cli.main(["use", "https://example.com"])


def test_use_none_and_limits(capsys):
    config.save(url="http://127.0.0.1:8080", name="x", check={"passed": True})
    cli.main(["use", "none"])
    assert config.saved() == {}
    cli.main(["limits"])
    out = capsys.readouterr().out
    assert "**no**" in out and "25 to 42% with a voice over it" in out


def test_the_readme_says_what_the_tool_says():
    readme = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
    for row in LIMITS["results"]:
        assert "| " + " | ".join(row) + " |" in readme
    for line in LIMITS["cannot"] + LIMITS["cannot_numbers"]:
        assert f"- {line}" in readme
