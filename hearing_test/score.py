"""Score saved answers against PASS_MARKS.md: each test, its mark, the result, met or missed.

Give it the files of one model (or of the pair):
  score.py runs/server_*.jsonl runs/silence.jsonl
  score.py results/captioner*.jsonl results/silence.jsonl     (the published scores)

Raw files from run.py need clips/items.json. Graded files, like those in results/, need
nothing.

usage: score.py FILE.jsonl [...] [--items items.json] [--export graded.jsonl]
"""

import argparse
import json
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from common import ITEMS, load_items, read_jsonl
from grade import grade


@dataclass
class Result:
    text: str
    met: bool | None  # None: not judged, because something the mark needs was not run


def share(flags: list[bool]) -> Fraction:
    return Fraction(sum(flags), len(flags))


def percent(value: Fraction) -> str:
    return f"{float(value) * 100:.0f}%"


def counted(flags: list[bool]) -> str:
    return f"{percent(share(flags))} ({sum(flags)}/{len(flags)})"


def by_kind(rows: list[dict], key: str = "correct") -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[row["kind"]].append(row[key])
    return dict(sorted(groups.items(), key=lambda pair: str(pair[0])))


def mean_of_kinds(rows: list[dict]) -> Fraction:
    groups = by_kind(rows)
    return sum((share(v) for v in groups.values()), Fraction(0)) / len(groups)


def kinds_text(rows: list[dict]) -> str:
    return ", ".join(f"{kind} {percent(share(v))}" for kind, v in by_kind(rows).items())


class Answers:
    """The graded rows of one model, looked up by test and way of asking."""

    def __init__(self, rows: list[dict]) -> None:
        # Practice clips never count, whatever files are given. A clip counts once per way.
        latest = {(r["id"], r["way"]): r for r in rows if r["split"] in ("test", "test2")}
        self.rows = defaultdict(list)
        for row in latest.values():
            self.rows[row["test"], row["way"]].append(row)

    def get(self, test: str, way: str, split: str | None = None) -> list[dict]:
        rows = self.rows.get((test, way), [])
        if split:
            return [r for r in rows if r["split"] == split]
        # Tests 2 and 2 half count on the second set once there is one.
        second = [r for r in rows if r["split"] == "test2"]
        return second or rows


def short(rows: list[dict], clips: int) -> Result | None:
    """A mark is only judged on the whole set of clips."""
    if not rows:
        return Result("not run", None)
    answered = len({r["id"] for r in rows})
    if answered < clips:
        return Result(f"only {answered} of {clips} clips answered", None)
    return None


def simple(test: str, clips: int, mark: int) -> Callable[[Answers], Result]:
    """Share of right answers against one number."""

    def judge(answers: Answers) -> Result:
        rows = answers.get(test, "choose")
        if problem := short(rows, clips):
            return problem
        value = share([r["correct"] for r in rows])
        return Result(counted([r["correct"] for r in rows]), value >= Fraction(mark, 100))

    return judge


def balanced(test: str, clips: int, mark: int) -> Callable[[Answers], Result]:
    """Mean of both kinds, so that always giving one answer scores 50%."""

    def judge(answers: Answers) -> Result:
        rows = answers.get(test, "choose")
        if problem := short(rows, clips):
            return problem
        value = mean_of_kinds(rows)
        return Result(f"{percent(value)} ({kinds_text(rows)})", value >= Fraction(mark, 100))

    return judge


def emotion(answers: Answers) -> Result:
    rows = answers.get("1", "choose")
    if problem := short(rows, 80):
        return problem
    value = share([r["correct"] for r in rows])
    lowest_kind, lowest = min(
        ((k, share(v)) for k, v in by_kind(rows).items()), key=lambda pair: pair[1]
    )
    met = value >= Fraction(70, 100) and lowest >= Fraction(1, 2)
    text = f"{counted([r['correct'] for r in rows])}, lowest {lowest_kind} {percent(lowest)}"
    return Result(text, met)


def is_tie(row: dict) -> bool:
    return row["p"]["first"] == row["p"]["second"] if row.get("p") else row["pick"] is None


def pairs_of(rows: list[dict]) -> list[list[dict]]:
    """The answers about each pair, together. Pairs that lack one of their orders are left out.

    Tests 2 and 2 half ask every pair as two items, `_A` and `_B`. Test 1b asks it as one.
    """
    groups = defaultdict(list)
    for row in rows:
        groups[row["id"] if row["test"] == "1b" else row["id"][:-2]].append(row)
    return [g for g in groups.values() if g[0]["test"] == "1b" or len(g) == 2]


def pair_right(rows: list[dict]) -> bool:
    """A pair is right when it is right in every order it was asked in. A tie is wrong."""
    return all(r["correct"] and not is_tie(r) for r in rows)


def counted_pairs(rows: list[dict]) -> str:
    pairs = pairs_of(rows)
    right = [pair_right(pair) for pair in pairs]
    ties = sum(any(is_tie(r) for r in pair) for pair in pairs)
    text = f"{percent(share(right))} ({sum(right)}/{len(right)} pairs)"
    return text + (f", {ties} undecided" if ties else "")


def pairs(test: str, count: int, mark: int, each_order: int = 0) -> Callable[[Answers], Result]:
    """Share of pairs that are right, and if asked for, the share in each order."""

    def judge(answers: Answers) -> Result:
        rows = answers.get(test, "choose")
        if not rows:
            return Result("not run", None)
        whole = pairs_of(rows)
        if len(whole) < count:
            return Result(f"only {len(whole)} of {count} pairs answered", None)
        value = share([pair_right(pair) for pair in whole])
        text = counted_pairs(rows)
        met = value >= Fraction(mark, 100)
        if each_order:
            strict = [dict(r, correct=pair_right([r])) for r in rows]
            orders = [share(v) for v in by_kind(strict).values()]
            met = met and min(orders) >= Fraction(each_order, 100)
            text += f", by order: {kinds_text(strict)}"
        return Result(text, met)

    return judge


def music_found(answers: Answers) -> Result:
    """The captioner is judged on its timeline, any other model on the yes or no question."""
    rows = answers.get("3", "timeline")
    if rows:
        flags = {r["id"]: r["music"] for r in rows}
    else:
        rows = answers.get("3", "choose")
        flags = {r["id"]: r["pick"] == "yes" for r in rows}
    if problem := short(rows, 80):
        return problem
    levels = defaultdict(list)
    for row in rows:
        levels[row["kind"]].append(flags[row["id"]])
    at_10, at_16, at_22, false_alarm = (share(levels[k]) for k in (10, 16, 22, None))
    met = at_10 >= Fraction(9, 10) and at_16 >= Fraction(8, 10) and false_alarm <= Fraction(1, 10)
    claim = "may be claimed" if at_22 >= Fraction(7, 10) else "nothing may be claimed there"
    text = (
        f"10 dB {percent(at_10)}, 16 dB {percent(at_16)}, "
        f"false alarms {sum(levels[None])}/{len(levels[None])}; "
        f"22 dB {percent(at_22)}, {claim}"
    )
    return Result(text, met)


def mood(answers: Answers) -> Result:
    """Under speech is judged on the whole clip, voice and all. The clip with the voice taken out is
    a control without a mark, as the frozen settings say."""
    alone = answers.get("3bAlone", "choose")
    under = answers.get("3bUnder", "choose")
    control = answers.get("3bUnder", "stem")
    if problem := short(alone, 24):
        return problem
    value = share([r["correct"] for r in alone])
    text = f"alone {percent(value)}, under speech "
    met = None
    if problem := short(under, 24):
        text += problem.text
    else:
        under_value = share([r["correct"] for r in under])
        text += percent(under_value)
        met = value >= Fraction(7, 10) and under_value >= Fraction(6, 10)
    if control:
        text += f"; voice taken out {percent(share([r['correct'] for r in control]))}, no mark"
    return Result(text, met)


def sound_named(sound: str, mark: int) -> Callable[[Answers], Result]:
    def judge(answers: Answers) -> Result:
        # The two models together if they were run, else the model's own timeline or list.
        for way in ("pair", "timeline", "ask"):
            rows = answers.get("4", way)
            if rows:
                break
        if problem := short(rows, 24):
            return problem
        flags = [s["in_time"] for r in rows for s in r["sounds"] if s["sound"] == sound]
        return Result(counted(flags), share(flags) >= Fraction(mark, 100))

    return judge


def silence(answers: Answers) -> Result:
    rows = answers.get("4", "measure")
    if problem := short(rows, 24):
        return problem
    flags = [r["found"] for r in rows]
    return Result(counted(flags), share(flags) >= Fraction(95, 100))


def made_up(answers: Answers) -> Result:
    rows = answers.get("5", "timeline") or answers.get("5", "ask")
    if problem := short(rows, 30):
        return problem
    music = [r["music"] for r in rows]
    sound = [r["sound"] for r in rows]
    met = share(music) <= Fraction(5, 100) and share(sound) <= Fraction(15, 100)
    text = f"music {sum(music)} of {len(music)}, a sound {sum(sound)} of {len(sound)}"
    unread = sum(r.get("unread", False) for r in rows)
    if unread:
        text += f"; {unread} of {len(rows)} answers could not be read"
        met = None if met else met  # they may hold anything, so they cannot count as clean
    without = sum(r["way"] == "timeline" and not r.get("text_seen") for r in rows)
    if without:
        text += f"; {without} saved without the model's text, an empty timeline counts as clean"
    return Result(text, met)


def against_words(test: str, clips: int, mark: int, lead: int) -> Callable[[Answers], Result]:
    """A mark that also asks for a lead over the same question with only the transcript."""

    def judge(answers: Answers) -> Result:
        rows = answers.get(test, "choose")
        words = answers.get(test, "words")
        if problem := short(rows, clips):
            return problem
        value = share([r["correct"] for r in rows])
        text = f"{float(value) * 100:.1f}%"
        if problem := short(words, clips):
            return Result(f"{text}; words only: {problem.text}", None)
        base = share([r["correct"] for r in words])
        met = value >= Fraction(mark, 100) and value - base >= Fraction(lead, 100)
        return Result(f"{text} (words only {float(base) * 100:.1f}%)", met)

    return judge


# (test, mark as written, how it is judged), in the order of PASS_MARKS.md.
MARKS = [
    ("1 emotion, same words", "70%, none under 50%", emotion),
    ("1b energy, pairs", "75%", pairs("1b", 40, 75)),
    ("2 flat against real, pairs", "85%, 75% each order", pairs("2", 20, 85, each_order=75)),
    ("2 half: movement cut to 40%", "70%", pairs("2half", 20, 70)),
    ("2 single: flat or lively", "75% mean of kinds", balanced("2single", 40, 75)),
    ("2b person or computer voice", "80% mean of kinds", balanced("2b", 40, 80)),
    ("3 music under speech", "90% at 10 dB, 80% at 16 dB, false alarms 10%", music_found),
    ("3b mood of the music", "70% alone, 60% under speech", mood),
    ("4 laugh named in time", "80%", sound_named("laugh", 80)),
    ("4 door named in time", "70%", sound_named("door", 70)),
    ("4 silence, by measurement", "95% within 0.25 s", silence),
    ("5 clean speech, made up", "music 5%, sounds 15%", made_up),
    ("6 VoxParadox", "50%, and 15 points over the words", against_words("6", 200, 50, 15)),
    ("7 sarcasm", "65%, and 10 points over the words", against_words("7", 120, 65, 10)),
]


def extras(answers: Answers) -> list[str]:
    """Numbers that have no mark: controls, the other way of asking, and detail."""
    lines = []
    if answers.get("2", "choose", "test2"):
        first = []
        for test, name in (("2", "test 2"), ("2half", "2 half")):
            rows = answers.get(test, "choose", "test")
            if rows:
                first.append(f"{name} {counted_pairs(rows)}")
        if first:
            lines.append("first set, before the runner was fixed: " + ", ".join(first))
    for (test, way), rows in sorted(answers.rows.items()):
        if way == "noword":
            right = counted([r["correct"] for r in rows])
            lines.append(f"test {test}, words cut up and shuffled: {right}")
        if way == "timeline" and test in ("1", "2single", "2b"):
            right = counted([r["correct"] for r in rows])
            lines.append(f"test {test}, asked for its own timeline: {right}")
    for way, name in (("timeline", "own timeline"), ("ask", "own list"), ("pair", "both together")):
        rows = answers.get("4", way)
        if not rows:
            continue
        sounds = [s for r in rows for s in r["sounds"]]
        text = f"test 4, {name}: sounds that are not there: {sum(r['extra'] for r in rows)}"
        for label, over in (("over speech", True), ("in a gap", False)):
            flags = [s["in_time"] for s in sounds if s["over"] == over]
            if flags:
                text += f"; named in time {label} {counted(flags)}"
        for sound in ("laugh", "door"):
            errors = sorted(
                s["error_s"] for s in sounds if s["sound"] == sound and s["error_s"] is not None
            )
            if errors and way == "timeline":
                text += f"; middle time error, {sound} {errors[len(errors) // 2]:.2f} s"
        if way == "pair":
            noticed = sum(s["noticed"] for s in sounds)
            text += f"; some sound noticed within 1 s: {noticed}/{len(sounds)}"
        lines.append(text)
    rows = answers.get("6", "choose")
    if rows:
        lines.append(f"test 6, took the bait: {counted([r['bait'] for r in rows])}")
        lines.append(f"test 6 by task: {kinds_text(rows)}")
    return lines


def load(paths: list[Path], items_path: Path) -> list[dict]:
    """Graded rows from raw and graded files alike."""
    rows = []
    items = None
    for path in paths:
        for row in read_jsonl(path):
            if "kind" not in row:  # a raw answer
                items = items or load_items(items_path)
                row = grade(items[row["id"]], row)
            rows.append(row)
    return rows


def report(rows: list[dict]) -> None:
    answers = Answers(rows)
    not_run = []
    print(f"{'test':30}{'mark':46}result")
    for name, mark, judge in MARKS:
        result = judge(answers)
        if result.text == "not run":
            not_run.append(name)
            continue
        verdict = {True: "MET", False: "MISSED", None: "NOT JUDGED"}[result.met]
        print(f"{name:30}{mark:46}{verdict}: {result.text}")
    if not_run:
        print("\nNot run: " + "; ".join(not_run))
    lines = extras(answers)
    if lines:
        print("\nNo mark:")
        for line in lines:
            print("  " + line)


def main() -> None:
    options = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    options.add_argument("files", nargs="+", type=Path)
    options.add_argument("--items", type=Path, default=ITEMS)
    options.add_argument("--export", type=Path, help="also write the graded rows to this file")
    args = options.parse_args()
    rows = load(args.files, args.items)
    if args.export:
        args.export.parent.mkdir(parents=True, exist_ok=True)
        with args.export.open("w", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(row, separators=(",", ":")) + "\n")
    print("files: " + ", ".join(p.name for p in args.files))
    report(rows)


if __name__ == "__main__":
    main()
