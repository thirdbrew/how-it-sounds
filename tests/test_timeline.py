"""The timeline engine's prompts and parsing. No weights and no MLX needed."""

import pytest

from how_it_sounds.engines import timeline

SOUND = [[0.0] * 16000]


class Stop(Exception):
    pass


def ear_that_records():
    """A TimelineEar without a model: it keeps the prompts and stops before the arithmetic."""
    ear = object.__new__(timeline.TimelineEar)
    ear.prompts = []

    def pack(prompts, wavs):
        ear.prompts += prompts
        raise Stop

    ear._pack = pack
    return ear


def test_choose_starts_the_answer_with_an_empty_think_block():
    ear = ear_that_records()
    for method in (ear.choose, ear.choose2):
        with pytest.raises(Stop):
            method(["Flat or lively?"], [["flat", "lively"]], [SOUND])
    assert len(ear.prompts) == 2
    for prompt in ear.prompts:
        assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        assert "Flat or lively?\nA. flat\nB. lively\nAnswer with the letter only." in prompt
        assert prompt.count("<|AUDIO|>") == 1


def test_free_answers_and_timelines_get_no_prefix():
    ear = ear_that_records()

    def generate(prompts, wavs, *args):
        ear.prompts += prompts
        return ["x"] * len(prompts)

    ear.generate = generate
    ear.ask(["What is this?"], [SOUND])
    ear.timeline(SOUND)
    for prompt in ear.prompts:
        assert prompt.endswith("<|im_start|>assistant\n")
        assert "<think>" not in prompt


def test_two_clips_are_numbered():
    prompt = timeline.choice_prompt("Which?", ["Clip 1", "Clip 2"], [SOUND[0], SOUND[0]])
    assert "Clip 1: <|audio_bos|>" in prompt and "Clip 2: <|audio_bos|>" in prompt


def test_parsing_the_models_lines():
    text = (
        "<think>[0.00]sfx: not this[1.00]</think>"
        "[0.00]voice(S2): A man speaks.[4.50]\n[5.0]sfx: a door[5.01]\n[6]music: piano[99]"
    )
    events = timeline.parse(text, 30)
    assert [(e["kind"], e["who"], e["start"], e["end"]) for e in events] == [
        ("voice", "S2", 0.0, 4.5),
        ("music", None, 6.0, 30),
    ]
