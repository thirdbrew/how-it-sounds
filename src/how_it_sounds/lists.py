"""Reading a model's written list of sounds, "time - what it is", one per line.

Models were asked for `seconds - what it is` and answer in many ways: "**0:03** - a door",
"[3.5 s] a door", "1) A door (3.5 s)". The tool and the hearing test both read lists with this file.
A line whose time is not clear is left out, never guessed.
"""

from __future__ import annotations

import itertools
import re

UNIT = r"(?:s|secs?|seconds?)\b"
CLOCK = r"(?:\d{1,2}:)?\d{1,3}:[0-5]\d(?:\.\d+)?(?!\d|:\d)"
# Whole or not at all: no part of "3,5", of the bad clock "0:75", or of a longer number.
NUMBER = r"\d+(?:\.\d+)?(?!\d|[.,:]\d)"
DASH = r"[-\u2013\u2014]"
RANGE = rf"(?:-+>|\u2192|{DASH}|to|until)"
ABOUT = r"(?:(?:at|around|about|approximately|from|time:?)\s+|[~\u2248]\s*)"
UNTIL = rf"\s*{RANGE}\s*(?:{CLOCK}|{NUMBER})\s*(?:{UNIT})?"

# An end time counts as one only if a separator follows it, so "8.0 - 3-second beep" has none. Two
# clocks need none: "0:03 - 0:05 a dog barks".
AT_START = re.compile(
    rf"^(?P<open>[\[(])?\s*{ABOUT}?(?:(?P<clock>{CLOCK})|(?P<number>{NUMBER}))"
    rf"\s*(?P<unit>{UNIT})?"
    rf"(?:{UNTIL}(?=\s*[:|,\])]|\s+{DASH}\s)|(?(clock)\s*{RANGE}\s*{CLOCK}(?=\s+\w)|(?!)))?"
    rf"\s*(?P<close>[\])])?\s*(?P<mark>{DASH}(?!{UNIT})|[:|,])?\s*(?P<what>\S.*)$",
    re.IGNORECASE,
)
AT_END = re.compile(
    rf"^(?P<what>.*?\w.*?)\s*(?:[(\[]|\s{DASH}|[:,](?!(?<=\d.)\d)|\||\bat\b|@)\s*{ABOUT}?"
    rf"(?:(?P<clock>{CLOCK})|(?P<number>{NUMBER})\s*{UNIT})"
    rf"(?:{UNTIL})?\s*[)\]]?$",
    re.IGNORECASE,
)
COUNTED = re.compile(r"^(\d{1,3})[.)]\s+(?=\S)")  # "1. " and "1) " only count the lines
# "1: ", "1 | ", "1 - ", "(1) " and "[1] " may count them, or be a time
MAYBE_COUNTED = re.compile(
    rf"^(?:(?P<plain>\d{{1,3}})(?::\s+|\s*\|\s*)|(?P<dash>\d{{1,3}})\s+{DASH}\s+"
    r"|\((?P<round>\d{1,3})\)\s*|\[(?P<square>\d{1,3})\]\s*)(?=\S)"
)
# "Laughter at 5.6 seconds, knocking at 16.2 seconds, and music at 0:19": several in one sentence
IN_SENTENCE = re.compile(
    rf"(?P<what>\w[^,;]*?)\s+at\s+{ABOUT}?(?:(?P<clock>{CLOCK})|(?P<number>{NUMBER})\s*{UNIT})"
    r"\s*(?:[,;.]\s*(?:and\s+)?|\s+and\s+|$)",
    re.IGNORECASE,
)
A_TIME = rf"(?:{CLOCK}|{NUMBER}\s*{UNIT})"
TIME_FIRST = re.compile(rf"[\[(]?\s*(?:{CLOCK}|{NUMBER}\s*(?:{UNIT})?\s*[:|])", re.IGNORECASE)
ANOTHER_TIME = re.compile(rf"\bat\s+{ABOUT}?{A_TIME}", re.IGNORECASE)
# "3 seconds of silence", "2 seconds later, a door": how long, or counted from something else
NOT_A_START = re.compile(
    r"^(?:of|long|or|and|later|after|before|into|in total|total|apart|is|was)\b", re.IGNORECASE
)
# "3.5 s a door, 7 s a bell": the second sound would vanish into the name of the first
TWO_IN_ONE = re.compile(
    rf"[,;]\s*(?:and\s+|then\s+)*(?:at\s+)?{A_TIME}\s+(?!of\b|long\b|later\b|after\b)\w",
    re.IGNORECASE,
)

NOTHING = re.compile(
    r"\W*(?:nothing|none|no (?:other |non-speech )?sounds?)"
    r"(?:[\s,;:\u2013\u2014-]+(?:only|just) (?:a |the |one )?(?:voices?|speech|speaker))?\W*",
    re.IGNORECASE,
)
# Words about a list and not about a sound: "Start time", "Total length", "The clip lasts",
# "Here are the sounds in the clip with their start times"
LABEL = re.compile(
    r"start(?:s|ed|ing)?|begin(?:s|ning)?|end(?:s|ed|ing)?|times?|timestamps?|durations?|lengths?"
    r"|lasts?|total|sounds?|events?|step|description",
    re.IGNORECASE,
)
FILLER = re.compile(
    r"the|an?|this|here|is|are|in|of|for|with|and|each|their|its|it|all|other|following|list|audio"
    r"|clip|recording|heard|seconds?|no|\d+",
    re.IGNORECASE,
)


def only_labels(text: str) -> bool:
    """Whether the words say what a column or a line holds, and name no sound."""
    words = re.findall(r"\w+", text)
    rest = [word for word in words if not LABEL.fullmatch(word)]
    return len(rest) < len(words) and all(FILLER.fullmatch(word) for word in rest)


def seconds_of(match: re.Match) -> float:
    if match["clock"] is None:
        return float(match["number"])
    total = 0.0
    for part in match["clock"].split(":"):
        total = total * 60 + float(part)
    return total


def tidy(what: str) -> str:
    return what.strip().rstrip(".*| ")


def named(match: re.Match) -> tuple[float, str] | None:
    """(seconds, what), unless what stands there is no name of a sound."""
    what = tidy(match["what"])
    if only_labels(what) or re.match(r"[\d.:]+\s*\|", what):  # "3 | 5 | door": which is which?
        return None
    return seconds_of(match), what


def from_start(line: str) -> tuple[float, str] | None:
    """The time in front: "3.5 - a door", "0:03 a door", "[3.5] a door"."""
    match = AT_START.match(line)
    if not match:
        return None
    mark, what = match["mark"], match["what"]
    exact = match["clock"] or match["unit"]
    if mark in (None, ","):
        # "5.2 second beep" is how long it lasts
        if NOT_A_START.match(what) or (match["unit"] or "").lower() == "second":
            return None
        # A bare number needs a mark after it: "2 dogs bark" is not a time, "2, maybe 3 dogs" too.
        if not exact and not (match["open"] and match["close"]) and "." not in match["number"]:
            return None
        if not exact and not mark and not match["close"]:
            return None
        if TWO_IN_ONE.search(what):
            return None
    elif not exact and re.match(rf"[\d.]+{DASH}\d", line) and re.match(r"\d", what):
        return None  # "2-3 knocks"
    return named(match)


def from_end(line: str) -> tuple[float, str] | None:
    """The time behind: "a door (3.5 s)", "a door at 0:03". A bare number is not enough here."""
    match = AT_END.match(line)
    if not match or ANOTHER_TIME.search(match["what"]):  # which time belongs to what?
        return None
    return named(match)


def from_sentence(line: str) -> list[tuple[float, str]]:
    """Several sounds in one sentence, or nothing if any part of it does not fit."""
    parts = list(IN_SENTENCE.finditer(line))
    whole = "".join(part[0] for part in parts) == line
    found = [named(part) for part in parts]
    if len(parts) < 2 or not whole or None in found:
        return []
    return found


def number_in_front(line: str) -> tuple[str, int, str] | None:
    """("round", 1, "a door at 5 s") for "(1) a door at 5 s": the form, the number and the rest."""
    match = MAYBE_COUNTED.match(line)
    if not match:
        return None
    return match.lastgroup, int(match[match.lastgroup]), line[match.end() :]


def time_inside(form: str, rest: str) -> list[tuple[float, str]]:
    """The time that follows a number in front, if there is one."""
    if form == "dash" and re.match(rf"{NUMBER}\s*(?:{UNIT})?\s*{DASH}\s", rest):
        return []  # "12 - 14 - silence" is from 12 to 14
    entry = from_start(rest) or from_end(rest)
    return from_sentence(rest) or ([entry] if entry else [])


def forms_that_count(lines: list[str]) -> set[str]:
    """The forms of number in front that only count the lines here: they go 1, 2, 3.

    A single "1 - a door" is what was asked for, so there a second time has to follow. So it does
    for "1: a door", "2: a bell".
    """
    numbers: dict[str, list[int]] = {}
    timed = set()
    for line in lines:
        if front := number_in_front(line):
            form, number, rest = front
            numbers.setdefault(form, []).append(number)
            if time_inside(form, rest):
                timed.add(form)
        elif from_start(line) and not COUNTED.match(line):
            return set()  # "3.5 - a bell" next to "1 - a door (2 s)": then the 1 is a time too
    counting = set()
    for form, found in numbers.items():
        in_turn = all(b in (a + 1, 1) for a, b in itertools.pairwise([0, *found]))
        if in_turn and (form in timed or (len(found) > 1 and form != "plain")):
            counting.add(form)
    return counting


def read_line(line: str, counting: set[str]) -> list[tuple[float, str]]:
    """What one line gives. `counting` = the forms of number that only count the lines."""
    if counted := COUNTED.match(line):
        line = line[counted.end() :]
    elif front := number_in_front(line):
        form, _, rest = front
        inside = time_inside(form, rest)
        if form in counting:
            return inside
        # "[3] a bell at 9 s". But in "7 - a dog barks (2 s)" the 7 is the time.
        if inside and (ANOTHER_TIME.search(rest) or TIME_FIRST.match(rest)):
            return inside
    entry = from_start(line) or from_end(line)
    return from_sentence(line) or ([entry] if entry else [])


def read_list(text: str | None) -> tuple[list[tuple[float, str]], list[str]]:
    """((seconds, what) for every line that gives a time, the lines that were not understood)."""
    written = []
    for raw in (text or "").splitlines():
        line = re.sub(r"\*\*|__|`", "", raw)
        written.append(re.sub(r"^[\s*•>#|\-\u2013\u2014]+", "", line).rstrip())
    lines = {k: line.rstrip(" .|*") for k, line in enumerate(written) if line.rstrip(" .|*")}
    counting = forms_that_count(list(lines.values()))
    found, unread = [], []
    for k, line in lines.items():
        entries = read_line(line, counting)
        found += entries
        about_the_list = only_labels(line) and not re.search(A_TIME, line)
        if not entries and not about_the_list and not says_nothing(line):
            unread.append(written[k])
    return found, unread


def timed_lines(text: str | None) -> list[tuple[float, str]]:
    """(seconds, what) for every line that gives a time."""
    return read_list(text)[0]


def says_nothing(text: str | None) -> bool:
    """Whether the whole answer is that there is nothing to list."""
    return NOTHING.fullmatch((text or "").strip()) is not None
