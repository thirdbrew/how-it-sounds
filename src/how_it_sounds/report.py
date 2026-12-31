"""The record from pipeline.work() written out as Markdown, and the text of what was tested."""

from __future__ import annotations

import json
import re
from pathlib import Path

from how_it_sounds.pipeline import LONG, MOUTH, model_label, words_around
from how_it_sounds.source import mmss, mmss_fine

LIMITS = json.loads((Path(__file__).parent / "limits.json").read_text(encoding="utf-8"))

SARCASM_WORDS = re.compile(r"\b(sarcas\w*|iron(?:y|ic\w*)|mock\w*)", re.IGNORECASE)
VOICE_OPENING = re.compile(r"^(?:An?|The) .*?\bvoice\b,?\s*(?:that |who )?")
# Words too common in sound descriptions to show that two names mean the same thing.
COMMON = {
    "sound",
    "plays",
    "made",
    "brief",
    "sharp",
    "short",
    "high-",
    "loud",
    "softl",
    "perso",
    "effec",
    "pitch",
    "high",
    "follo",
    "clip",
}


def cut(text: str, most: int = 170) -> str:
    return text if len(text) <= most else text[:most].rsplit(" ", 1)[0] + " …"


def limits() -> str:
    """What the tested pair scored, and what each level cannot judge."""
    lines = [
        "# What the listening was tested on",
        "",
        "These results are for one pair of models only: laion/timestamped-audio-captioning "
        "(8 bits, MLX) with Realtime1-Mini-Thinker (Q4_K_M, llama.cpp), on an Apple Silicon Mac. "
        "Any other model has not been run through the full hearing test.",
        "",
        "| What | Result | Pass mark | Met | Pure guessing |",
        "|---|---|---|---|---|",
        *("| " + " | ".join(row) + " |" for row in LIMITS["results"]),
    ]
    for title, key in (
        ("What the tested pair can't judge", "cannot"),
        ("With another model", "cannot_server"),
        ("With no model", "cannot_numbers"),
    ):
        lines += ["", f"## {title}", "", *(f"- {line}" for line in LIMITS[key])]
    return "\n".join(lines)


def report(record: dict, top: int = 14) -> str:
    """The report for one record. `top` caps the longest lists."""
    kind = record.get("model", {}).get("kind", "numbers")
    offset = record["start"]

    def at(seconds: float) -> str:
        return mmss(seconds + offset)

    def at_fine(seconds: float) -> str:
        return mmss_fine(seconds + offset)

    voiced = record["voice"]["found"]
    least = 0 if voiced == "sparse" else 0.1  # with only a few words, show where they are
    talk = [row for row in record["rows"] if row["talking"] > least]
    lines = [*warning(record), f"# How it sounds: {record['title']}", ""]
    lines += header(record, kind, at)
    lines += ["", "## The numbers", "", *number_lines(record)]
    if talk:
        lines += ["", "## The voice over time", "", *voice_table(kind, talk, at)]
    if voiced != "none":
        lines += ["", flat_line(record, at)]
        if kind != "numbers":
            lines.append(computer_line(talk, at))
    if kind == "pair":
        lines += music_section(record, at_fine, top)
        lines += effect_section(record, at, at_fine, top)
    if kind == "server":
        lines += listed_section(record, at, at_fine, top)
    lines += loose_sound_lines(record, kind, at, at_fine)
    lines += quiet_section(record, at_fine)
    lines += ["", "## What this can't tell you", ""]
    key = {"pair": "cannot", "server": "cannot_server", "numbers": "cannot_numbers"}[kind]
    lines += [f"- {line}" for line in LIMITS[key]]
    return "\n".join(lines)


# ---------- the top ----------


def warning(record: dict) -> list[str]:
    """On top of the report when the model failed the hearing check, or never took it."""
    model = record.get("model", {})
    if model.get("kind", "numbers") == "numbers":
        return []
    check, name = record.get("check"), model_label(model["name"])
    if check is None:
        return [
            f"> **Warning: {name} has not been through the hearing check.** "
            "It may not hear at all. Run: how-it-sounds check",
            "",
        ]
    if not check["passed"]:
        return [
            f"> **Warning: {name} failed the hearing check** ("
            f"{check['score']} of {check['of']} right with sound, {check['control']} with "
            'silence). Do not trust anything marked "heard" below.',
            "",
        ]
    return []


def header(record: dict, kind: str, at) -> list[str]:
    span = f"{at(0)} to {at(record['seconds'])}."
    if kind == "numbers":
        return [f"{span} No model was used: everything below is measured."]
    model, check = record["model"], record.get("check")
    result = "not run"
    if check:
        verdict = "passed" if check["passed"] else "failed"
        result = f"{verdict}, {check['score']} of {check['of']} on {check['date']}"
    lines = [f'{span} What a model heard is marked "heard"; everything with a number is measured.']
    if kind == "pair":
        lines.append(
            f"Models: laion/timestamped-audio-captioning and {model['name']}, the tested pair. "
            f"Basic hearing check of the server model: {result}."
        )
    else:
        lines.append(
            f"Model: {model_label(model['name'])}. Basic hearing check: {result}. "
            "Not run through the full hearing test."
        )
    if not model.get("probabilities", True):
        lines.append(
            "Some or all answers came without usable probabilities, so the written answers were "
            "read. A mood or computer-voice percentage may then only say that both answer orders "
            "agreed."
        )
    return lines


def number_lines(record: dict) -> list[str]:
    if record["voice"]["found"] == "none":
        return no_voice_lines(record)
    voice = record["overall"].get("voice") or {}
    pitch = record["overall"].get("pitch") or {}
    group = record["comparison"]
    windows = sorted(w["pitch_sd"] for w in record["voice"]["windows"])
    spread = pitch.get("sd") or (round(windows[len(windows) // 2], 2) if windows else None)
    lines = []
    if spread:
        line = (
            f"- **Pitch movement:** {spread:.1f} semitones ({group['n']} YouTube videos, 8 in 10 "
            f"of them between {group['low']:.1f} and {group['high']:.1f}, "
            f"middle {group['mid']:.1f})"
        )
        if not pitch.get("sd"):
            line += ", from short windows, so it reads a little low next to those"
        lines.append(line)
    if voice:
        lines.append(pace_line(record, voice))
    bed = voice.get("bed_under_voice_db")
    if bed is not None:
        where = "below" if bed < 0 else "above"
        lines.append(
            f"- **Under the voice:** music, effects and room sit {abs(bed):.0f} dB {where} the "
            f"voice in the middle; almost nothing there {voice['no_bed_share'] * 100:.0f}% of the "
            "time"
        )
    if record["loud"].get("lufs") is not None:
        loud = record["loud"]
        lines.append(f"- **Loudness:** {loud['lufs']} LUFS, range {loud['range_lu']} LU")
    return lines or ["- Nothing to measure."]


def no_voice_lines(record: dict) -> list[str]:
    quiet = sum(length for _, length in record["silences"])
    if quiet > record["seconds"] - 0.2:
        return ["- The whole recording is silent. So no voice was found, and nothing to measure."]
    lines = [
        "- **Voice:** no voice was found. How it is spoken cannot be measured, so that is left out."
    ]
    loud = record["loud"]
    if loud.get("lufs") is not None:
        lines.append(f"- **Loudness:** {loud['lufs']} LUFS, range {loud['range_lu']} LU")
    return lines


def pace_line(record: dict, voice: dict) -> str:
    spoken = sum(row["talking"] * (row["end"] - row["start"]) for row in record["rows"])
    pace = voice.get("words_per_talking_min")
    if not pace:
        pace = round(len(record["words"]) / spoken * 60) if spoken > 3 else None
    parts = [f"{pace} words per minute of talking" if pace else "too little talking for a pace"]
    if voice.get("pauses_per_min_half_s") is not None:
        parts.append(
            f"{voice['pauses_per_min_half_s']:.0f} pauses of half a second or more per minute"
        )
    if voice.get("median_phrase_s") is not None:
        parts.append(f"a typical phrase lasts {voice['median_phrase_s']} s")
    if voice.get("talking_share") is not None:
        parts.append(f"voice in {voice['talking_share'] * 100:.0f}% of the time")
    return "- **Pace:** " + ", ".join(parts)


# ---------- the voice ----------


def voice_table(kind: str, talk: list[dict], at) -> list[str]:
    heading = {
        "pair": ["Voice (heard)", "Mood (heard)"],
        "server": ["Mood (heard)"],
        "numbers": [],
    }[kind]
    columns = ["Time", *heading, "Pitch moves", "Level", "Words/min"]
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in talk:
        cells = [f"{at(row['start'])}-{at(row['end'])}"]
        if kind == "pair":
            cells.append(heard_voice(row))
        if kind != "numbers":
            cells.append(mood_cell(row))
        cells.append("" if row["pitch_sd"] is None else str(round(row["pitch_sd"], 1)))
        cells.append("" if row["level"] is None else f"{row['level']:+.0f} dB")
        cells.append(str(row["wpm"] or ""))
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def heard_voice(row: dict) -> str:
    """The three longest descriptions of the voice in this piece, in order of time."""
    longest = sorted(row["voice"], key=lambda e: e["start"] - e["end"])[:3]
    seen: list[str] = []
    for event in sorted(longest, key=lambda e: e["start"]):
        short = VOICE_OPENING.sub("", event["what"]).strip().rstrip(".") or event["what"]
        if short not in seen:
            seen.append(short)
    if not seen:
        return "nothing noted"
    text = "; ".join(cut(re.sub(r"^speaks? ", "", words), 80) for words in seen)
    return cut(SARCASM_WORDS.sub(r"\1 (?)", text), 220)


def mood_cell(row: dict) -> str:
    moods = row.get("mood") or {}
    if not moods:
        return ""
    best = max(moods, key=moods.get)
    return f"{best} {moods[best] * 100:.0f}%" if moods[best] >= 0.6 else "unclear"


def flat_line(record: dict, at) -> str:
    spots = [
        f"{at(f['start'])}-{at(f['end'])} (moves {f['pitch_sd']:.1f} semitones): "
        f'"{words_around(record["words"], f["start"], f["end"])}"'
        for f in record["flat"]
    ]
    return "**Flat spots (measured):** " + ("; ".join(spots[:8]) if spots else "none")


def computer_line(talk: list[dict], at) -> str:
    found = [
        f"{at(row['start'])}-{at(row['end'])} ({row['computer'] * 100:.0f}%)"
        for row in talk
        if (row["computer"] or 0) >= 0.7
    ]
    return "**Sounds like a computer voice (heard, a hint only):** " + (
        ", ".join(found) or "nowhere"
    )


# ---------- music and sounds ----------


def music_section(record: dict, at_fine, top: int) -> list[str]:
    lines = ["", "## Music (heard; level and drops measured)", ""]
    for stretch in record["music"][:top]:
        main = max(stretch["parts"], key=lambda e: e["end"] - e["start"])
        level = stretch["db"]
        beside = f", {abs(level):.0f} dB {'under' if level < 0 else 'over'} the voice"
        if record["voice"]["found"] == "none":
            beside = ""
        line = (
            f"- **{at_fine(stretch['start'])} to {at_fine(stretch['end'])}**{beside}: "
            f"{cut(main['what'], 220)}"
        )
        if stretch["drops"]:
            gaps = ", ".join(f"{at_fine(a)}-{at_fine(b)}" for a, b in stretch["drops"][:6])
            line += f" Drops out at {gaps}."
        if level < -38:
            line += " *Doubtful: the measurement finds almost nothing there.*"
        lines.append(line)
    if not record["music"]:
        lines.append("None heard.")
    return lines


def told(event: dict) -> str:
    """One sound of the pair in words.

    The first model describes; the second one's name follows when it shares no word with that,
    so a doubtful one shows.
    """
    long = event["end"] - event["start"] > LONG
    if event["by"] == 1:
        only = "" if long else " *(only one of the two models heard it)*"
        return cut(event["what"], 120) + only
    if event["by"] == 3:
        return event["name"] + " *(only one of the two models heard it, time is rough)*"

    def stems(text: str) -> set[str]:
        return {word[:5] for word in re.findall(r"[a-z]{4,}", text.lower())} - COMMON

    described = cut(event["what"], 110).rstrip(".")
    if stems(event["name"]) & stems(event["what"]):
        return described
    return f"{described} **or** {cut(event['name'], 70)}"


def sound_line(event: dict, at_fine, text: str) -> str:
    about = "about " if event["by"] == 3 else ""
    line = f"- **{about}{at_fine(event['start'])}**: {text}"
    return line + (f' | words then: "{event["words"]}"' if event["words"] else "")


def background(events: list[dict]) -> list[tuple]:
    """Long sounds less than 2 s apart, joined: (start, end, first description)."""
    stretches: list[list] = []
    for event in events:
        if stretches and event["start"] - stretches[-1][1] <= 2:
            stretches[-1][1] = max(stretches[-1][1], event["end"])
        else:
            stretches.append([event["start"], event["end"], event["what"]])
    return [tuple(stretch) for stretch in stretches]


def effect_section(record: dict, at, at_fine, top: int) -> list[str]:
    real = [e for e in record["sfx"] if not MOUTH.search(e["what"])]
    mouth = sum(1 for e in record["sfx"] if MOUTH.search(e["what"]))
    lines = []
    long_ones = background([e for e in real if e["end"] - e["start"] > LONG])
    if long_ones:
        listed = "; ".join(f"{at(a)}-{at(b)}: {cut(what, 110)}" for a, b, what in long_ones[:10])
        lines += ["", f"**In the background (heard):** {listed}"]
    short = [e for e in real if e["end"] - e["start"] <= LONG]
    lines += [
        "",
        "## Sound effects and other sounds (heard)",
        "",
        'Two models name each sound. An "or" means they disagree: the time is good, the name '
        "isn't.",
        "",
    ]
    lines += [sound_line(e, at_fine, told(e)) for e in short[: top * 2]] or ["None heard."]
    if len(short) > top * 2:
        lines.append(f"- and {len(short) - top * 2} more")
    if mouth:
        lines.append(f"- plus {mouth} breaths and mouth sounds")
    return lines


def listed_section(record: dict, at, at_fine, top: int) -> list[str]:
    """One server model: its own list. It gives no end times, so music cannot be followed."""
    sounds = record["sfx"]
    lines = [
        "",
        "## Sounds and music (heard)",
        "",
        "The model's own list. It gives a start for each, and the time is rough.",
        "",
    ]
    lines += [sound_line(e, at_fine, e["name"]) for e in sounds[: top * 2]] or ["None listed."]
    if len(sounds) > top * 2:
        lines.append(f"- and {len(sounds) - top * 2} more")
    for start, end, text in record.get("unread", [])[:6]:
        lines.append(f"- {at(start)}-{at(end)}, written without a time: {cut(text, 160)}")
    return lines


def loose_sound_lines(record: dict, kind: str, at, at_fine) -> list[str]:
    lines = []
    if record["bursts"]:
        missed = {"pair": " and the model did not name", "server": " and the model did not list"}
        times = ", ".join(at_fine(time) for time, _ in record["bursts"][:20])
        lines += ["", f"**Short sounds the measurement found{missed.get(kind, '')}:** {times}"]
    if record["unnamed"]:
        verb = "name" if kind == "pair" else "list"
        times = ", ".join(f"{at(a)}-{at(b)}" for a, b in record["unnamed"][:10])
        lines += [
            "",
            f"**Sound under or between the voice that the model did not {verb}:** {times}",
        ]
    return lines


def quiet_section(record: dict, at_fine) -> list[str]:
    long_pauses = [p for p in record["voice"]["pauses"] if p[1] >= 1.5]
    count = f", {len(long_pauses)} times" if len(long_pauses) > 1 else ""
    pauses = ", ".join(f"{at_fine(a)} ({length:.1f} s)" for a, length in long_pauses[:20])
    more = " …" if len(long_pauses) > 20 else ""
    voice_stops = [f"- **Voice stops for 1.5 s or more{count}:** {pauses or 'never'}{more}"]
    if record["voice"]["found"] == "none":
        voice_stops = []
    silent = ", ".join(f"{at_fine(a)} ({length:.1f} s)" for a, length in record["silences"][:12])
    return [
        "",
        "## Pauses and quiet (measured)",
        "",
        *voice_stops,
        f"- **Nothing at all plays:** {silent or 'never for a second or more'}",
    ]
