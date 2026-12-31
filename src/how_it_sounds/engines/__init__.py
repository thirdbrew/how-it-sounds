"""The two ways of hearing: a model behind a server, and the timeline model in this process.

Both answer the same calls. The arithmetic for asking in both orders is shared, so a result from
one means the same as a result from the other.
"""

from __future__ import annotations

import math

LETTERS = "ABCDEFGH"


def lettered(question: str, options: list[str]) -> str:
    """The question with its answers as A, B, C..., the form both engines were tested with."""
    listed = "\n".join(
        f"{letter}. {option}" for letter, option in zip(LETTERS, options, strict=False)
    )
    return f"{question}\n{listed}\nAnswer with the letter only."


Choice = tuple[str, dict[str, float]]


class BothOrders:
    """choose2() for any engine that has choose()."""

    def choose(self, questions: list, options: list, wavs: list) -> list[Choice]:
        raise NotImplementedError

    def choose2(self, questions: list, options: list, wavs: list) -> list[Choice]:
        """Ask with the answers in both orders and average, so a liking for A or B cancels out."""
        forward = self.choose(questions, options, wavs)
        backward = self.choose(questions, [list(o)[::-1] for o in options], wavs)
        averaged = []
        for (_, first), (_, second), listed in zip(forward, backward, options, strict=True):
            mean = [math.sqrt(max(first[o], 1e-4) * max(second[o], 1e-4)) for o in listed]
            total = sum(mean)
            shares = [value / total for value in mean]
            best = listed[shares.index(max(shares))]
            chances = {o: round(float(s), 3) for o, s in zip(listed, shares, strict=True)}
            averaged.append((best, chances))
        return averaged
