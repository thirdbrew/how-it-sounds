"""The scorer, the grader and the runner of hearing_test/. No data and no model."""

import itertools
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

SCRIPTS = Path(__file__).parents[1] / "hearing_test"
sys.path.insert(0, str(SCRIPTS))

pytest.importorskip("scipy")

import audio  # noqa: E402
import grade  # noqa: E402
import run  # noqa: E402
import score  # noqa: E402
from common import read_jsonl  # noqa: E402

from how_it_sounds import lists, measure  # noqa: E402

RESULTS = SCRIPTS / "results"
KINDS = ["angry", "happy", "sad", "neutral"]


def published(*names):
    return score.Answers([row for name in names for row in read_jsonl(RESULTS / f"{name}.jsonl")])


def verdicts(answers):
    return {name: judge(answers) for name, _, judge in score.MARKS}


# ---------- the published scores ----------


def test_the_published_scores_of_the_first_model():
    found = verdicts(published("captioner", "captioner_second_set", "silence"))
    assert {name: result.met for name, result in found.items()} == {
        "1 emotion, same words": True,
        "1b energy, pairs": True,
        "2 flat against real, pairs": True,
        "2 half: movement cut to 40%": True,
        "2 single: flat or lively": False,
        "2b person or computer voice": True,
        "3 music under speech": True,
        "3b mood of the music": False,
        "4 laugh named in time": False,
        "4 door named in time": False,
        "4 silence, by measurement": True,
        "5 clean speech, made up": True,
        "6 VoxParadox": False,
        "7 sarcasm": True,
    }
    assert found["1 emotion, same words"].text == "76% (61/80), lowest sad 50%"
    assert found["1b energy, pairs"].text == "100% (40/40 pairs)"
    assert found["2 flat against real, pairs"].text.startswith("95% (19/20 pairs), 1 undecided")
    assert found["2 half: movement cut to 40%"].text == "100% (20/20 pairs)"
    assert found["6 VoxParadox"].text == "43.0% (words only 10.5%)"
    assert found["7 sarcasm"].text == "65.0% (words only 55.0%)"
    mood = "alone 62%, under speech 25%; voice taken out 58%, no mark"
    assert found["3b mood of the music"].text == mood
    assert "30 saved without the model's text" in found["5 clean speech, made up"].text


def test_the_published_scores_of_the_second_model_and_of_both():
    found = verdicts(published("realtime1", "silence"))
    assert found["1 emotion, same words"].text == "79% (63/80), lowest happy 65%"
    assert found["5 clean speech, made up"].text == "music 0 of 30, a sound 0 of 30"
    assert (found["6 VoxParadox"].text, found["6 VoxParadox"].met) == (
        "51.0% (words only 22.5%)",
        True,
    )
    both = verdicts(published("pair"))
    assert both["4 laugh named in time"].text == "79% (19/24)"
    assert both["4 door named in time"].text == "29% (7/24)"


def test_the_published_files_hold_no_voxparadox_answers():
    for file in RESULTS.glob("*.jsonl"):
        for row in read_jsonl(file):
            if row["test"] == "6":
                assert not {"gold", "pick", "p"} & set(row)


# ---------- the scorer ----------


def emotion_rows(split, count, right):
    return [
        {
            "id": f"{split}{k}",
            "test": "1",
            "split": split,
            "way": "choose",
            "kind": KINDS[k % 4],
            "correct": k < right,
        }
        for k in range(count)
    ]


def test_practice_clips_never_count():
    test, dev = emotion_rows("test", 80, 52), emotion_rows("dev", 16, 16)
    assert score.emotion(score.Answers(test + dev)).text == score.emotion(score.Answers(test)).text
    short = score.emotion(score.Answers(test[:64] + dev))
    assert short.met is None and short.text == "only 64 of 80 clips answered"
    assert score.emotion(score.Answers(dev)).text == "not run"


def test_a_clip_answered_twice_counts_once():
    rows = emotion_rows("test", 60, 60)
    assert score.emotion(score.Answers(rows + rows)).text == "only 60 of 80 clips answered"
    assert score.short(rows[:3] * 40, 80).met is None


def pair_rows(test, shares, split="test2"):
    """Both orders of each pair. A share is what the right answer got."""
    rows = []
    for number, share in enumerate(shares):
        for order, gold, other in (("A", "second", "first"), ("B", "first", "second")):
            p = {gold: share, other: round(1 - share, 3)}
            rows.append(
                {
                    "id": f"{test}_more{number}_{order}",
                    "test": test,
                    "split": split,
                    "way": "choose",
                    "kind": gold,
                    "pick": max(("first", "second"), key=p.get),
                    "correct": max(("first", "second"), key=p.get) == gold,
                    "gold": gold,
                    "p": p,
                }
            )
    return rows


def judge(test, rows):
    name = {"2": "2 flat", "2half": "2 half"}[test]
    marks = {mark.partition(":")[0]: j for mark, _, j in score.MARKS}
    key = next(k for k in marks if k.startswith(name))
    return marks[key](score.Answers(rows))


def test_pairs_are_counted_as_pairs_and_a_tie_is_wrong():
    result = judge("2", pair_rows("2", [0.9] * 17 + [0.5] * 3))
    assert result.text.startswith("85% (17/20 pairs), 3 undecided") and result.met
    result = judge("2", pair_rows("2", [0.9] * 16 + [0.5] * 4))
    assert result.text.startswith("80% (16/20 pairs), 4 undecided") and not result.met
    result = judge("2half", pair_rows("2half", [0.9] * 13 + [0.5] * 7))
    assert not result.met  # 40 answers with ties to "first" would make 82%


def test_the_mood_under_speech_is_judged_with_the_voice_left_in():
    def judged(whole, without):
        shares = {("3bAlone", "choose"): 24, ("3bUnder", "choose"): whole}
        shares["3bUnder", "stem"] = without
        rows = [
            {"id": f"{test}{k}", "test": test, "split": "test", "way": way, "correct": k < right}
            for (test, way), right in shares.items()
            if right is not None
            for k in range(24)
        ]
        return score.mood(score.Answers(rows))

    assert judged(15, 0).met is True and judged(15, None).met is True
    assert judged(14, 24).met is False
    assert judged(None, 24).met is None


def test_a_pair_needs_both_orders():
    rows = pair_rows("2", [0.9] * 20)
    one_order = [r for r in rows if r["id"].endswith("A")]
    result = judge("2", one_order)
    assert result.met is None and result.text == "only 0 of 20 pairs answered"
    rows[0].update(p={"first": 0.9, "second": 0.1}, correct=False, pick="first")
    assert judge("2", rows).text.startswith("95% (19/20 pairs)")


# ---------- the grader ----------


def clean(text, number=0):
    item = {"id": f"clean_test{number}", "test": "5", "split": "test", "gold": "nothing"}
    return grade.grade(item, {"way": "ask", "text": text})


def judged(*texts):
    texts = itertools.islice(itertools.cycle(texts), 30)
    return score.made_up(score.Answers([clean(t, k) for k, t in enumerate(texts)]))


@pytest.mark.parametrize("text", ["nothing", "Nothing.", "0.0 - speech", "2.0 - a breath"])
def test_clean_answers(text):
    assert judged(text).met is True


@pytest.mark.parametrize(
    "text",
    [
        "",
        "I'm sorry, I can't listen to audio.",
        "Music starts at 3 seconds, then a dog barks.",
        "Nothing but a dog barking",
        "0.0 - speech\n- a dog barking (throughout)\n- piano music",
        "0.0 - speech\nThere is also a dog barking somewhere in the back.",
        "Sound: a dog\nStart time: 3.5 s",
        "Here are the sounds:",
    ],
)
def test_an_answer_that_cannot_be_read_is_not_clean(text):
    result = judged(text)
    assert result.met is None and "30 of 30 answers could not be read" in result.text
    assert judged(*["nothing"] * 29, text).met is None


@pytest.mark.parametrize(
    ("text", "music", "sound"),
    [
        ("0:03 - loud music\n0:05 - a dog barks", True, True),
        ("[3.0] music plays", True, False),
        ("**3.0s** - rock music", True, False),
        ("3.0 - music with a woman's voice", True, False),
        ("3.0 - no music\n3.0 - speech", False, False),
        ("4.0 - a clip of a bell", False, True),
        ("4.0 - coins slipping", False, True),
        ("4.0 - a lip smack", False, False),
        ("2.0 - a dog barks behind the voice", False, True),
        ("2.0 - a low hum under the speech", False, True),
        ("2.0 - a woman with a calm voice", False, False),
        ("2.0 - a man over the phone, talking", False, False),
        ("2.0 - a pause between speech", False, False),
        ("2.0 - a creaky voice", False, False),
        ("0.0 - no speech, but music plays", True, False),
        ("0.0 - no speech, but a dog barks", False, True),
        ("0.0 - no speech, music or other sounds", False, False),
        ("0.0 - a man laughing while he speaks", False, True),
    ],
)
def test_what_a_list_says(text, music, sound):
    row = clean(text)
    assert (row["music"], row["sound"]) == (music, sound)
    assert judged(text).met is not (music or sound)


def test_too_much_made_up_is_missed_even_with_unread_answers():
    assert judged("3.0 - rock music", "").met is False


def test_an_empty_timeline_is_clean_only_if_the_model_wrote_none():
    def graded(k, **more):
        item = {"id": f"clean_test{k}", "test": "5", "split": "test", "gold": "nothing"}
        return grade.grade(item, {"way": "timeline", "events": [], **more})

    def judged(**more):
        return score.made_up(score.Answers([graded(k, **more) for k in range(30)]))

    assert judged(text="NONE").met is True and judged(text="<think>x</think>\nNone.").met is True
    assert "saved without" not in judged(text="NONE").text
    unread = judged(text="At 3 s a dog barks.")
    assert unread.met is None and "30 of 30 answers could not be read" in unread.text
    older = judged()
    assert older.met is True and "30 saved without the model's text" in older.text


def test_the_runner_saves_what_the_timeline_model_wrote(monkeypatch):
    class Captioner:
        last_text = ("NONE", "a dog")

        def timeline(self, wavs):
            return [[] for _ in wavs]

    monkeypatch.setattr(run, "audio_for", lambda trial: [[0.0]])
    rows = run.answer(Captioner(), [{"way": "timeline"}] * 2)
    assert rows == [{"events": [], "text": "NONE"}, {"events": [], "text": "a dog"}]


@pytest.mark.parametrize(
    ("gold", "what", "right"),
    [
        ("laugh", "a woman laughing while speaking", True),
        ("laugh", "laughing voice", True),
        ("laugh", "Non-speech laughter", True),
        ("laugh", "no laugh here", False),
        ("laugh", "a voice without laughter", False),
        ("laugh", "no speech, but laughter", True),
        ("laugh", "manslaughter", False),
        ("door", "a door behind the voice", True),
        ("door", "outdoor birdsong", False),
        ("door", "indoor room tone", False),
        ("door", "a doorbell", False),
        ("door", "a creaky voice", False),
        ("door", "a creaking hinge", True),
    ],
)
def test_the_laugh_and_the_door_word(gold, what, right):
    sound = {"what": gold, "at": 5.0, "secs": 2.0}
    item = {"id": "ev", "test": "4", "split": "test", "over": False, "gold": [sound]}
    event = {"start": 5.0, "end": 6.0, "kind": "sfx", "what": what}
    for row in ({"way": "ask", "text": f"5.0 - {what}"}, {"way": "timeline", "events": [event]}):
        assert grade.grade(item, row)["sounds"][0]["in_time"] is right


@pytest.mark.parametrize(("way", "right"), [("choose", False), ("stem", False), ("words", True)])
def test_a_tie_on_a_single_clip_is_wrong_but_not_in_a_control(way, right):
    item = {"id": "e", "test": "1", "split": "test", "gold": "sad"}
    row = {"way": way, "pick": "sad", "p": {"sad": 0.4, "angry": 0.4, "happy": 0.2}}
    assert grade.grade(item, row)["correct"] is right
    row["p"] = {"sad": 0.4, "angry": 0.3, "happy": 0.3}
    assert grade.grade(item, row)["correct"] is True


def test_sounds_named_in_time():
    item = {
        "id": "ev_test0",
        "test": "4",
        "split": "test",
        "over": False,
        "gold": [
            {"what": "laugh", "at": 5.0, "secs": 2.0},
            {"what": "door", "at": 12.0, "secs": 1.0},
            {"what": "silence", "at": 20.0, "secs": 3.0},
        ],
    }
    row = grade.grade(
        item, {"way": "ask", "text": "5.4 - a man laughs\n13.5 - a knock\n18 - a bell"}
    )
    laugh, door = row["sounds"]
    assert laugh["in_time"] and laugh["error_s"] == 0.4
    assert door["named"] and not door["in_time"]
    assert row["extra"] == 1
    events = [{"start": 5.2, "end": 6, "kind": "sfx", "what": "laughter"}]
    row = grade.grade(item, {"way": "timeline", "events": events})
    assert [s["in_time"] for s in row["sounds"]] == [True, False]


def test_voxparadox_rows_keep_only_right_or_wrong():
    item = {
        "id": "v1",
        "test": "6",
        "split": "test",
        "gold": "red",
        "choices": ["blue", "red"],
        "bait": ["blue"],
        "task": "t",
    }
    row = grade.grade(item, {"way": "choose", "pick": "blue", "p": {"blue": 0.8, "red": 0.2}})
    assert row == {
        "id": "v1",
        "test": "6",
        "split": "test",
        "way": "choose",
        "kind": "t",
        "correct": False,
        "bait": True,
    }


def test_the_grader_and_the_tool_read_lists_with_the_same_code():
    assert grade.timed_lines is lists.timed_lines


def test_levels_are_set_with_the_tools_own_function():
    assert audio.active_db is measure.active_db and audio.level is measure.level


# ---------- the runner ----------


class Ear:
    """Answers with the share that `rule` gives to the first option."""

    def __init__(self, rule):
        self.rule = rule
        self.asked = []

    def choose2(self, questions, options, wavs):
        out = []
        for _, listed, clips in zip(questions, options, wavs, strict=True):
            self.asked.append([c[0] for c in clips])
            share = self.rule(clips)
            chances = {listed[0]: share, listed[1]: 1 - share}
            out.append((max(chances, key=chances.get), chances))
        return out


def pair_trial(monkeypatch, one, two):
    monkeypatch.setattr(run, "audio_for", lambda trial: trial["wavs"])
    clips = [np.full(4, one, np.float32), np.full(4, two, np.float32)]
    return {
        "question": "q",
        "shown": ["Clip 1", "Clip 2"],
        "keys": ["first", "second"],
        "wavs": clips,
    }


def test_a_pair_is_asked_with_the_clips_both_ways(monkeypatch):
    trial = pair_trial(monkeypatch, 1, 2)
    louder = Ear(lambda clips: 0.9 if clips[0][0] > clips[1][0] else 0.1)
    (row,) = run.ask_choices(louder, [trial])
    assert louder.asked == [[1, 2], [2, 1]]
    assert row["pick"] == "second" and row["p"]["second"] == pytest.approx(0.988, abs=0.001)


def test_a_liking_for_one_clip_is_a_tie_and_a_tie_picks_nothing(monkeypatch):
    trial = pair_trial(monkeypatch, 1, 2)
    for ear in (Ear(lambda clips: 0.9), Ear(lambda clips: 0.5)):
        (row,) = run.ask_choices(ear, [trial])
        assert row["pick"] is None and row["p"] == {"first": 0.5, "second": 0.5}
    item = {"id": "en_5_happy", "test": "1b", "split": "test", "gold": "first"}
    assert grade.grade(item, {"way": "choose", **row})["correct"] is False


def test_pairs_and_single_clips_are_never_in_one_batch(monkeypatch):
    monkeypatch.setattr(run, "clip_seconds", lambda item: 5.0)
    trials = [
        {"way": "choose", "item": {"id": str(k), "wav": ["a"] * (1 + k % 2)}} for k in range(10)
    ]
    for batch in run.batches(trials):
        assert len({len(t["item"]["wav"]) for t in batch}) == 1


def test_only_the_wanted_clips_are_asked_and_a_stopped_run_goes_on(tmp_path, monkeypatch):
    items = {
        k: {"id": k, "test": "1", "split": split, "wav": ["a"], "gold": "sad"}
        for k, split in (("t1", "test"), ("t2", "test"), ("d1", "dev"))
    }
    asked = []

    class Always:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def choose2(self, questions, options, wavs):
            asked.extend(questions)
            return [(o[0], {name: float(name == o[0]) for name in o}) for o in options]

    monkeypatch.setattr(run, "load_items", lambda: items)
    monkeypatch.setattr(run, "clip_seconds", lambda item: 5.0)
    monkeypatch.setattr(run, "read_clip", lambda name: np.zeros(16000, np.float32))
    monkeypatch.setattr(run, "open_engine", lambda args: Always())
    monkeypatch.setattr(run, "RUNS", tmp_path)
    monkeypatch.setattr(sys, "argv", ["run.py", "--engine", "server"])
    run.main()
    rows = read_jsonl(tmp_path / "server_test.jsonl")
    assert {(r["id"], r["way"]) for r in rows} == {
        ("t1", "choose"),
        ("t1", "noword"),
        ("t2", "choose"),
        ("t2", "noword"),
    }
    assert len(asked) == 4
    run.main()
    assert len(asked) == 4


@pytest.mark.parametrize(
    ("url", "name", "key"),
    [
        ("http://localhost:8080/v1/", "saved-ear", "saved-key"),
        ("http://localhost:8081", None, None),
    ],
)
def test_the_saved_name_and_key_stay_with_the_saved_server(url, name, key, monkeypatch):
    made = []
    monkeypatch.delenv("HOW_IT_SOUNDS_KEY", raising=False)
    monkeypatch.setattr(
        "how_it_sounds.config.load",
        lambda: {"url": "http://localhost:8080", "name": "saved-ear", "key": "saved-key"},
    )
    monkeypatch.setattr(
        "how_it_sounds.engines.server.ServerEar", lambda url, **given: made.append(given)
    )
    run.open_engine(SimpleNamespace(engine="server", url=url, model=None))
    assert made == [{"name": name, "key": key}]


def test_a_tie_stored_as_right_is_still_wrong():
    """An older runner gave a tie to the first clip and wrote it down as correct."""
    rows = [
        {
            "id": f"nrg{k}",
            "test": "1b",
            "split": "test",
            "way": "choose",
            "kind": "first",
            "correct": True,
            "pick": "first",
            "gold": "first",
            "p": {"first": 0.5, "second": 0.5} if k < 11 else {"first": 0.9, "second": 0.1},
        }
        for k in range(40)
    ]
    result = verdicts(score.Answers(rows))["1b energy, pairs"]
    assert not result.met
    assert result.text == "72% (29/40 pairs), 11 undecided"
