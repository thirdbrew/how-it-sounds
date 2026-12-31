"""A short test that a model hears at all, on sounds made here with numpy.

Twelve questions in six pairs. The two questions of a pair have the same words and answers and a
different right answer, so a model that ignores the sound cannot get both. Each question is also
asked with silence in place of the sound, as a control. This is not the full hearing test.
"""

from __future__ import annotations

import datetime as dt

import numpy as np

from how_it_sounds import SAMPLE_RATE
from how_it_sounds.pipeline import model_label

PASS_SCORE = 10  # of 12; chance on two answers gets this about 2 times in 100
MARGIN = 3  # and this many more right with the sound than with silence


def times(seconds: float) -> np.ndarray:
    return np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE


def faded(samples: np.ndarray) -> np.ndarray:
    """Soft edges, so that a cut is not heard as a click."""
    edge = min(len(samples) // 2, SAMPLE_RATE // 100)
    ramp = np.linspace(0, 1, edge, dtype=np.float32)
    samples = samples.astype(np.float32)
    samples[:edge] *= ramp
    samples[len(samples) - edge :] *= ramp[::-1]
    return samples


def tone(hertz: float, seconds: float) -> np.ndarray:
    return faded(0.3 * np.sin(2 * np.pi * hertz * times(seconds)))


def sweep(start_hertz: float, end_hertz: float, seconds: float = 2.0) -> np.ndarray:
    t = times(seconds)
    phase = start_hertz * t + (end_hertz - start_hertz) * t**2 / (2 * seconds)
    return faded(0.3 * np.sin(2 * np.pi * phase))


def noise(seconds: float) -> np.ndarray:
    return faded(np.random.default_rng(0).normal(0, 0.1, int(seconds * SAMPLE_RATE)))


def silence(seconds: float = 2.0) -> np.ndarray:
    return np.zeros(int(seconds * SAMPLE_RATE), np.float32)


def beeps(count: int) -> np.ndarray:
    gap = silence(0.35)
    parts = [gap]
    for _ in range(count):
        parts += [tone(1000, 0.25), gap]
    return np.concatenate(parts)


def questions() -> list[tuple]:
    """(question, answers, clips, right answer)."""
    count = ("How many beeps are in this clip?", ["one", "two", "three", "four"])
    direction = (
        "Does the tone in this clip go up or down in pitch?",
        ["it goes up", "it goes down"],
    )
    kind = ("Is this clip a hissing noise or a pure tone?", ["a hissing noise", "a pure tone"])
    present = (
        "Is there any sound in this clip, or is it silent?",
        ["there is a sound", "it is silent"],
    )
    height = ("Is this sound high-pitched or low-pitched?", ["high-pitched", "low-pitched"])
    longer = ("Which of the two clips is longer?", ["Clip 1", "Clip 2"])
    long_tone, short_tone = tone(500, 2.5), tone(500, 0.7)
    return [
        (*count, [beeps(2)], "two"),
        (*count, [beeps(4)], "four"),
        (*direction, [sweep(300, 1500)], "it goes up"),
        (*direction, [sweep(1500, 300)], "it goes down"),
        (*kind, [noise(2)], "a hissing noise"),
        (*kind, [tone(440, 2)], "a pure tone"),
        (*present, [tone(600, 2)], "there is a sound"),
        (*present, [silence()], "it is silent"),
        (*height, [tone(2500, 2)], "high-pitched"),
        (*height, [tone(110, 2)], "low-pitched"),
        (*longer, [long_tone, short_tone], "Clip 1"),
        (*longer, [short_tone, long_tone], "Clip 2"),
    ]


def is_right(answer: str, shares: dict[str, float]) -> bool:
    """The right answer has to beat every other one; a tie is not an answer."""
    return all(shares[answer] > share for option, share in shares.items() if option != answer)


def run(ear) -> dict:
    """Ask a ServerEar (or TimelineEar) and return the result that gets saved."""
    asked = questions()
    words = [q for q, _, _, _ in asked]
    options = [o for _, o, _, _ in asked]
    heard = ear.choose2(words, options, [clips for _, _, clips, _ in asked])
    deaf = ear.choose2(words, options, [[silence()] * len(clips) for _, _, clips, _ in asked])
    right = [is_right(q[3], shares) for q, (_, shares) in zip(asked, heard, strict=True)]
    control = sum(is_right(q[3], shares) for q, (_, shares) in zip(asked, deaf, strict=True))
    score = sum(right)
    return {
        "url": getattr(ear, "url", None),
        "name": getattr(ear, "name", None),
        "passed": score >= PASS_SCORE and score - control >= MARGIN,
        "score": score,
        "of": len(asked),
        "control": control,
        "date": dt.date.today().isoformat(),
        "missed": [f"{q[0]} ({q[3]})" for q, ok in zip(asked, right, strict=True) if not ok],
    }


def describe(result: dict) -> str:
    verdict = "PASSED" if result["passed"] else "FAILED"
    lines = [
        f"Hearing check of {model_label(result['name'])}: {verdict}. "
        f"{result['score']} of {result['of']} right with sound, "
        f"{result['control']} of {result['of']} with silence in its place.",
        f"Passing takes {PASS_SCORE} right, and {MARGIN} more than with silence.",
        "This is a basic test of hearing, not the full one: it does not show how well the model "
        "judges speech, music or sounds.",
    ]
    if result["missed"]:
        lines.append("Missed (right answer in brackets): " + "; ".join(result["missed"]))
    if not result["passed"] and result["score"] <= result["control"] + 1:
        lines.append("It did no better with the sound than without it: it may ignore audio.")
    return "\n".join(lines)
