"""Whole runs on made-up sound: what the report must say, and what it must not."""

import json
import re

import numpy as np
import pytest
import soundfile as sf
from conftest import needs_ffmpeg, strongest_hertz, tone

from how_it_sounds import HowItSoundsError, cli, config, measure, pipeline, source, words
from how_it_sounds.report import report

pytestmark = needs_ffmpeg
RATE = 16000


def as_is(mix, rate):
    return mix


def nothing(mix, rate):
    return mix * 0


def residue(mix, rate):
    """What demucs leaves in the voice file when there is no voice."""
    return mix * 10 ** (-45 / 20)


def written(path, samples):
    sf.write(path, samples, RATE)
    return str(path)


INVENTED = [(k * 3.0, k * 3 + 0.5, "Thank you.") for k in range(9)]


def says_nothing_about_a_voice(record, text):
    assert record["words"] == [] and record["flat"] == []
    assert record["voice"] == {"found": "none", "pauses": [], "windows": []}
    assert record["overall"] == {}
    assert all(row["wpm"] is None and row["mood"] is None for row in record["rows"])
    assert "no voice was found" in text
    for heading in ("The voice over time", "Pace", "Pitch movement", "Flat spots", "Voice stops"):
        assert heading not in text
    assert "the voice in the middle" not in text and "Thank you" not in text


def test_a_silent_file(tmp_path, split_as):
    split_as(as_is, nothing, INVENTED)
    record = pipeline.work(written(tmp_path / "a.wav", np.zeros(30 * RATE)))
    text = report(record)
    says_nothing_about_a_voice(record, text)
    assert record["silences"] == [[0, 30]]
    assert "The whole recording is silent." in text
    assert "**Nothing at all plays:** 0:00.0 (30.0 s)" in text
    assert "LUFS" not in text
    assert record["bursts"] == [] and record["unnamed"] == []


def test_music_without_a_voice(tmp_path, split_as):
    split_as(residue, as_is, INVENTED)
    record = pipeline.work(written(tmp_path / "a.wav", tone(30, hertz=330)))
    text = report(record)
    says_nothing_about_a_voice(record, text)
    assert "LUFS" in text and "is silent" not in text


def test_music_without_a_voice_and_a_model(tmp_path, split_as, fake):
    split_as(residue, as_is, INVENTED)
    cli.main(["use", fake(listing="0.0 - soft piano music").url])
    record = pipeline.work(written(tmp_path / "a.wav", tone(30, hertz=330)))
    text = report(record)
    says_nothing_about_a_voice(record, text)
    assert "soft piano music" in text
    assert "computer voice" not in text


def test_a_few_words_in_a_long_quiet(tmp_path, split_as):
    split_as(as_is, nothing, [(10.2, 10.6, "Thanks."), (60.2, 60.6, "hello")])
    samples = np.r_[np.zeros(60 * RATE), tone(2.5), np.zeros(60 * RATE)]
    record = pipeline.work(written(tmp_path / "a.wav", samples))
    assert record["voice"]["found"] == "sparse"
    assert "?" not in report(record).split("## What this")[0]  # too few words for a pace
    assert [w[2] for w in record["words"]] == ["hello"]
    assert record["overall"]["voice"]["talking_share"] == pytest.approx(0.02, abs=0.005)
    assert record["silences"] == [
        [0, pytest.approx(60, abs=0.1)],
        [pytest.approx(62.5, abs=0.1), pytest.approx(60, abs=0.1)],
    ]
    text = report(record)
    assert "voice in 2% of the time" in text
    assert "Voice in only 2% of the recording" not in text  # said once is enough
    table = text[text.index("The voice over time") : text.index("**Flat spots")]
    assert table.count("\n| ") == 2  # the heading and the one piece with the words


def test_words_where_there_is_no_voice_are_dropped(tmp_path, split_as):
    split_as(as_is, nothing, [(2, 2.4, "real"), (14, 14.4, "invented"), (22, 22.4, "real")])
    samples = np.r_[tone(10), np.zeros(10 * RATE), tone(10)]
    record = pipeline.work(written(tmp_path / "a.wav", samples))
    assert [w[2] for w in record["words"]] == ["real", "real"]


def test_words_per_minute_in_the_table(tmp_path, split_as):
    split_as(as_is, nothing, [(k * 0.5, k * 0.5 + 0.3, "w") for k in range(40)])
    record = pipeline.work(written(tmp_path / "a.wav", tone(20)))
    assert record["rows"][0]["wpm"] == 120
    assert "| +0 dB | 120 |" in report(record)


def test_start_moves_the_sound_and_the_times(tmp_path, split_as, fake, monkeypatch):
    split_as(as_is, nothing)
    heard = []

    def listen(wav):
        heard.append(strongest_hertz(source.read16(wav)))
        return [(1.0, 1.4, "word")]

    monkeypatch.setattr(words, "transcribe", listen)
    samples = np.r_[
        tone(60, hertz=140), tone(10, hertz=300), np.zeros(2 * RATE), tone(8, hertz=300)
    ]
    path = written(tmp_path / "a.wav", samples)
    cli.main(["use", fake(listing="5.0 - a door").url])
    text = report(pipeline.work(path, start=60))
    assert heard == [pytest.approx(300, abs=2)]
    assert "| 1:00-1:20 |" in text and "1:00 to 1:20." in text
    assert "**about 1:05.0**: a door" in text
    assert "**Nothing at all plays:** 1:10.0 (2.0 s)" in text


def test_sound_that_starts_late_in_a_video(late_video, split_as):
    split_as(as_is, nothing)
    record = pipeline.work(str(late_video))
    assert record["silences"][0] == [0, pytest.approx(5, abs=0.1)]
    with pytest.raises(HowItSoundsError, match="no sound between 0:16 and 0:20"):
        pipeline.work(str(late_video), 16, 20)
    with pytest.raises(HowItSoundsError, match="no sound between 0:16 and 0:18"):
        cli_ask(late_video, 16, 18)


def cli_ask(path, start, end):
    config.save(url="http://127.0.0.1:9", name="x")
    return pipeline.ask(str(path), "High or low?", ["high", "low"], start, end)


def test_ninety_minutes_is_the_most(tmp_path, monkeypatch):
    path = written(tmp_path / "a.wav", tone(2))
    monkeypatch.setattr(pipeline, "duration", lambda path: 5401.0)
    monkeypatch.setattr(pipeline, "to_wav", lambda *a: pytest.fail("it went on"))
    with pytest.raises(HowItSoundsError, match="90 minutes"):
        pipeline.work(path)
    with pytest.raises(HowItSoundsError, match="90 minutes"):
        pipeline.compare(path, path)


def test_the_answer_of_another_model_is_not_taken_from_the_cache(tmp_path, split_as, fake):
    split_as(as_is, nothing)
    path = written(tmp_path / "a.wav", tone(6))
    for name in ("first-model", "second-model"):
        config.save(url=fake(name=name, listing=f"2.0 - {name} heard this").url, name=name)
        record = pipeline.work(path)
        assert record["sfx"][0]["name"] == f"{name} heard this"


def test_a_damaged_result_is_made_again(tmp_path, split_as, fake):
    split_as(as_is, nothing)
    path = written(tmp_path / "a.wav", tone(6))
    config.save(url=fake().url, name="fake-ear")
    pipeline.work(path)
    (kept,) = (config.cache_dir() / "results").glob("*.json")
    kept.write_text(kept.read_text()[:50])
    assert pipeline.work(path)["seconds"] == 6
    assert json.loads(kept.read_text())["seconds"] == 6
    kept.unlink()
    kept.with_suffix(".part.json").write_text('{"0": {"ev')
    assert pipeline.work(path)["seconds"] == 6


def test_the_probability_of_a_computer_voice(tmp_path, split_as, fake):
    split_as(as_is, nothing)

    def answer(text, options, clips):
        return "a computer-generated voice" if "real person" in text else options[0]

    cli.main(["use", fake(choose=answer).url])
    record = pipeline.work(written(tmp_path / "a.wav", tone(20)))
    assert record["rows"][0]["computer"] > 0.9
    assert "**Sounds like a computer voice (heard, a hint only):** 0:00-0:20" in report(record)


def test_music_from_a_server_is_not_called_unlisted(tmp_path, split_as, fake):
    split_as(as_is, lambda mix, rate: mix * 0.3)
    path = written(tmp_path / "a.wav", tone(20))
    config.save(url=fake(name="a", listing="4.0s - soft piano music plays").url, name="a")
    record = pipeline.work(path)
    assert record["unnamed"] == []
    config.save(url=fake(name="b", listing="4.0s - a door").url, name="b")
    record = pipeline.work(path)
    assert record["unnamed"][0][0] < 7  # a door does not explain 16 s of sound
    assert "did not list" in report(record)


def test_a_server_that_names_no_model(tmp_path, split_as, fake, capsys):
    split_as(as_is, nothing)
    path = written(tmp_path / "a.wav", tone(6))
    config.save(url=fake(name=None).url)
    cli.main([path])
    cli.main(["compare", path, path])
    cli.main(["ask", path, "High or low?", "high", "low"])
    cli.main(["check"])
    out = capsys.readouterr().out
    assert "None " not in out.replace("None heard", "").replace("None listed", "")
    assert "None." not in out.replace("None listed.", "") and "the unnamed model" in out


# ---------- ask ----------


def ask(path, fake, choose, *answers, **behaviour):
    config.save(url=fake(choose=choose, **behaviour).url, name="fake-ear")
    return pipeline.ask(str(path), "Calm or nervous?", list(answers or ["nervous", "calm"]))


def test_a_tie_is_no_answer(tmp_path, fake):
    path = written(tmp_path / "a.wav", tone(3))
    always_a = ask(path, fake, lambda text, options, clips: options[0])
    assert always_a.startswith("**no clear answer** (nervous 50%, calm 50%)")
    config.save(url=fake(error=None, choose=None, logprobs=False).url, name="fake-ear")
    silent = fake(logprobs=False, choose=lambda *a: "neither")
    silent.reply = lambda body: (200, {"choices": [{"message": {"content": "I can't hear"}}]})
    config.save(url=silent.url, name="fake-ear")
    assert pipeline.ask(path, "?", ["a dog", "a cat", "a cow"]).startswith("**no clear answer**")


def test_a_near_tie_is_no_answer():
    assert not pipeline.is_clear({"a": 0.54, "b": 0.46})
    assert pipeline.is_clear({"a": 0.56, "b": 0.44})
    assert not pipeline.is_clear({"a": 0.30, "b": 0.29, "c": 0.21, "d": 0.20})


def test_the_same_answer_twice_is_refused(tmp_path, fake):
    path = written(tmp_path / "a.wav", tone(3))
    with pytest.raises(HowItSoundsError, match="the same"):
        ask(path, fake, None, "yes", "Yes ")


def test_ask_hears_the_part_that_was_asked_for(tmp_path, fake):
    samples = np.r_[tone(5, hertz=140), tone(5, hertz=900)]
    path = written(tmp_path / "a.wav", samples)

    def answer(text, options, clips):
        return "high" if strongest_hertz(clips[0]) > 600 else "low"

    config.save(url=fake(choose=answer).url, name="fake-ear")
    assert pipeline.ask(path, "?", ["low", "high"], 0, 5).startswith("**low**")
    assert pipeline.ask(path, "?", ["low", "high"], 5, 10).startswith("**high**")


def test_the_note_about_percentages(tmp_path, fake):
    path = written(tmp_path / "a.wav", tone(3))

    def calm(text, options, clips):
        return "calm"

    assert "written answers were read" not in ask(path, fake, calm)
    for behaviour in ({"letter_share": 0.01}, {"logprobs": False}):
        assert "written answers were read" in ask(path, fake, calm, **behaviour)


# ---------- compare ----------


def lower_is_livelier(text, options, clips):
    """More energy in the lower voice, flatter in the higher one."""
    lower = 1 if strongest_hertz(clips[0]) < strongest_hertz(clips[1]) else 2
    return f"Clip {lower}" if "energy" in text else f"Clip {3 - lower}"


@pytest.fixture
def two_takes(tmp_path):
    return (
        written(tmp_path / "low.wav", tone(12, hertz=140)),
        written(tmp_path / "high.wav", tone(12, hertz=200)),
    )


def test_compare_names_the_right_take(two_takes, fake):
    config.save(url=fake(choose=lower_is_livelier).url, name="fake-ear")
    for takes in (two_takes, two_takes[::-1]):
        text = pipeline.compare(*takes)
        assert re.search(r"More energy \(heard\):\*\* low\.wav", text)
        assert re.search(r"Flatter \(heard\):\*\* high\.wav", text)


def test_compare_two_files_of_the_same_name(two_takes, fake, tmp_path):
    (tmp_path / "b").mkdir()
    again = written(tmp_path / "b" / "low.wav", tone(12, hertz=200))
    config.save(url=fake(choose=lower_is_livelier).url, name="fake-ear")
    text = pipeline.compare(two_takes[0], again)
    assert "More energy (heard):** low.wav (first)" in text
    assert "Flatter (heard):** low.wav (second)" in text
    assert "**low.wav (second), measured:**" in text


def test_compare_levels_the_part_that_is_heard(tmp_path, fake):
    """As in the hearing test: the loud parts of the 30 s it hears are brought to one level."""
    quiet_start = tone(60)
    quiet_start[: 30 * RATE] *= 0.1
    pauses = np.r_[tone(4), np.zeros(8 * RATE, np.float32), tone(4)]
    levels = {}

    def look(text, options, clips):
        kind = "energy" if "energy" in text else "flat"
        levels.setdefault(kind, []).extend(measure.active_db(c) for c in clips)
        return "Clip 1"

    config.save(url=fake(choose=look).url, name="fake-ear")
    pipeline.compare(written(tmp_path / "a.wav", quiet_start), written(tmp_path / "b.wav", pauses))
    assert levels["energy"] == [pytest.approx(-26, abs=0.2)] * 8
    assert levels["flat"] == [pytest.approx(-23, abs=0.2)] * 8


def test_compare_refuses_what_it_cannot_compare(tmp_path, two_takes):
    silent = written(tmp_path / "silent.wav", np.zeros(5 * RATE))
    with pytest.raises(HowItSoundsError, match=r"silent\.wav is silent"):
        pipeline.compare(two_takes[0], silent)
    tiny = written(tmp_path / "tiny.wav", tone(0.03))
    with pytest.raises(HowItSoundsError, match="too short"):
        pipeline.compare(tiny, two_takes[0])


def test_a_short_file(tmp_path, split_as, fake):
    split_as(as_is, nothing)
    path = written(tmp_path / "tiny.wav", tone(0.03))
    with pytest.raises(HowItSoundsError, match="0:00"):
        pipeline.work(path)
    config.save(url=fake().url, name="fake-ear")
    with pytest.raises(HowItSoundsError, match="too short"):
        pipeline.ask(path, "?", ["a", "b"])
