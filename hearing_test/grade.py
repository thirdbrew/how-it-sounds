"""Turn saved model answers into scores and per-item picks, with no dataset text in them.

A graded row is what score.py counts and what results/ publishes.
"""

import re

from common import DOOR, LAUGH, MOUTH, names_a_sound, stated

from how_it_sounds.lists import read_list, says_nothing, timed_lines

CHOICE_WAYS = ("choose", "words", "noword", "stem")
# Here a tie at the top is wrong. In the controls it stays as it fell: calling it wrong there would
# lower the score that the model has to beat.
HEARD_WAYS = ("choose", "stem")

# Words that name an emotion, or a flat or computer voice, in a free description.
EMOTION_WORDS = {
    "angry": r"angr|furious|rage|irritat|aggress|hostil|frustrat|outrag|shout|yell",
    "happy": r"happ|cheer|joy|excit|upbeat|enthus|bright|playful|amus|delight|elat|warm",
    "sad": (
        r"\bsad|sorrow|melanchol|\bcry|tear|mourn|weep|somber|grie[fv]|distress|trembl|despair|deject"
    ),
    "neutral": r"neutral|calm|matter-of-fact|measured|flat|monoton|even\b|steady|conversational",
}
FLAT = re.compile(r"monoton|flat\b|robotic|unvar|mechanical|expressionless", re.I)
ROBOT = re.compile(
    r"synth|robot|computer|text-to-speech|artificial|mechanical|automated|digital", re.I
)
MUSIC = re.compile(r"\bmusic", re.I)
# The timeline model writes NONE when it hears nothing.
WROTE_NONE = re.compile(r"\W*none\W*", re.I)


def emotion_of(events: list[dict]) -> str:
    """The emotion the voice descriptions name most often."""
    text = " ".join(e["what"] for e in events if e["kind"] == "voice")
    counts = {k: len(re.findall(v, text, re.I)) for k, v in EMOTION_WORDS.items()}
    if not any(counts.values()):
        return "none"
    # A tie goes to the stronger emotion, not to "neutral".
    return max(counts, key=lambda k: (counts[k], k != "neutral"))


def kind_of(item: dict):
    """The group whose share of right answers is averaged into the "mean of kinds"."""
    if item["test"] == "3":
        return item.get("db")
    if item["test"] == "6":
        return item.get("task")
    return item["gold"] if isinstance(item["gold"], str) else None


def choice_row(item: dict, row: dict) -> dict:
    pick, gold, p = row["pick"], item["gold"], row.get("p")
    if row["way"] in HEARD_WAYS and p and tied(p):
        pick = None  # a tie is no answer, whichever option comes first
    out = {"correct": pick == gold}
    if item["test"] == "6":
        # Only right or wrong is kept: the answers to VoxParadox are not ours to publish.
        out["bait"] = row["pick"] in item["bait"]
        return out
    out.update(pick=pick, gold=gold)
    if p is not None:
        out["p"] = p
    return out


def tied(p: dict) -> bool:
    first, second = sorted(p.values(), reverse=True)[:2]
    return first == second


def planted(item: dict) -> list[dict]:
    """The sounds of a test 4 clip that a model has to name. Silence is measured instead."""
    return [g for g in item["gold"] if g["what"] != "silence"]


def near_a_planted_sound(item: dict, start: float, end: float) -> bool:
    return any(start < g["at"] + g["secs"] + 1 and end > g["at"] - 1 for g in planted(item))


def graded_events(item: dict, events: list[dict]) -> dict:
    """Test 4 from a timeline: each sound named, and named within 1 s of its start."""
    sounds = []
    for g in planted(item):
        pattern = LAUGH if g["what"] == "laugh" else DOOR
        errors = [
            abs(e["start"] - g["at"])
            for e in events
            if e["kind"] == "sfx" and pattern.search(stated(e["what"]))
        ]
        sounds.append(
            {
                "sound": g["what"],
                "over": item["over"],
                "named": bool(errors),
                "in_time": bool(errors) and min(errors) <= 1,
                "error_s": round(min(errors), 2) if errors else None,
            }
        )
    extra = sum(
        1
        for e in events
        if e["kind"] == "sfx"
        and not MOUTH.search(e["what"])
        and not near_a_planted_sound(item, e["start"], e["end"])
    )
    return {"sounds": sounds, "extra": extra, "music": any(e["kind"] == "music" for e in events)}


def listed_sounds(text: str) -> list[tuple[float, str]]:
    """The "seconds - what it is" lines of a free answer that name a sound."""
    return [(time, what) for time, what in timed_lines(text) if names_a_sound(what)]


def graded_found(item: dict, found: list) -> dict:
    """Test 4 from a list of (time, name): right = a fitting name within 1 s of the start."""
    sounds = []
    for g in planted(item):
        pattern = LAUGH if g["what"] == "laugh" else DOOR
        near = [(abs(time - g["at"]), name) for time, name in found if abs(time - g["at"]) <= 1]
        errors = [error for error, name in near if pattern.search(stated(name))]
        sounds.append(
            {
                "sound": g["what"],
                "over": item["over"],
                "noticed": bool(near),
                "named": any(pattern.search(stated(name)) for _, name in found),
                "in_time": bool(errors),
                "error_s": round(min(errors), 2) if errors else None,
            }
        )
    extra = sum(
        1
        for time, _ in found
        if not any(g["at"] - 1 < time < g["at"] + g["secs"] + 1 for g in planted(item))
    )
    return {"sounds": sounds, "extra": extra}


def timeline_row(item: dict, events: list[dict], text: str | None = None) -> dict:
    """What a model's own timeline says about one clip, per test. `text` = what the model wrote,
    which older runs did not save."""
    test = item["test"]
    voice = " ".join(e["what"] for e in events if e["kind"] == "voice")
    music = any(e["kind"] == "music" for e in events)
    if test == "1":
        pick = emotion_of(events)
        return {"pick": pick, "correct": pick == item["gold"]}
    if test == "2single":
        pick = "flat" if FLAT.search(voice) else "lively"
        return {"pick": pick, "correct": pick == item["gold"]}
    if test == "2b":
        pick = "computer" if ROBOT.search(voice) else "person"
        return {"pick": pick, "correct": pick == item["gold"]}
    if test == "3":
        return {"music": music}
    if test == "4":
        return graded_events(item, events)
    if test == "5":
        sound = any(e["kind"] == "sfx" and not MOUTH.search(e["what"]) for e in events)
        out = {"music": music, "sound": sound}
        if text is not None:
            out["text_seen"] = True
            # No events: did it hear nothing, or could nobody read what it wrote?
            if not events and not WROTE_NONE.fullmatch(text.split("</think>")[-1]):
                out["unread"] = True
        return out
    return {}


def free_list_row(item: dict, text: str) -> dict:
    """A free list of sounds, for tests 4 and 5. Times are taken as the model gives them."""
    if item["test"] == "4":
        return graded_found(item, listed_sounds(text))
    # Music comes first: "music with a woman's voice" is music, although it names a voice.
    lines, unread = read_list(text)
    music = [what for _, what in lines if MUSIC.search(stated(what))]
    others = [what for _, what in lines if names_a_sound(what) and what not in music]
    out = {"music": bool(music), "sound": bool(others)}
    if unread or (not lines and not says_nothing(text)):
        out["unread"] = True  # a line nobody could read may name a sound
    return out


def grade(item: dict, row: dict) -> dict:
    """One raw answer from run.py or names.py as a graded row."""
    way = row["way"]
    out = {
        "id": item["id"],
        "test": item["test"],
        "split": item["split"],
        "way": way,
        "kind": kind_of(item),
    }
    if way in CHOICE_WAYS:
        out.update(choice_row(item, row))
    elif way == "timeline":
        out.update(timeline_row(item, row["events"], row.get("text")))
    elif way == "ask":
        out.update(free_list_row(item, row["text"]))
    elif way == "pair":
        out.update(graded_found(item, row["found"]))
    else:
        raise ValueError(f"unknown way: {way}")
    return out
