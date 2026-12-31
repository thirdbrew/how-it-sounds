"""Paths, files and word lists shared by the hearing test scripts."""

import json
import os
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Data, clips and runs sit next to the scripts unless HEARING_TEST_WORK points elsewhere.
WORK = Path(os.environ.get("HEARING_TEST_WORK", HERE))
DATA = WORK / "data"
CLIPS = WORK / "clips"
STEMS = WORK / "stems"
RUNS = WORK / "runs"
ITEMS = CLIPS / "items.json"

SR = 16000
# Both answer orders of a pair are scored as one question, so they need no shuffling.
PAIR_TESTS = ("1b", "2", "2half")

# The words that count in tests 4 and 5, as written down with the pass marks. From the start of a
# word, or "outdoor" would be a door. Neither a doorbell nor a creaky voice is one.
LAUGH = re.compile(r"\b(?:laugh|chuckl|giggl|cackl|guffaw|titter)", re.I)
DOOR = re.compile(r"\b(?:door(?!bell)|knock|(?:creak|squeak)(?!y[\w ]* voice)|hinge)", re.I)
MOUTH = re.compile(
    r"breath|inhal|exhal|sigh|\blips?\b|mouth|tongue|swallow|sniff|saliva|throat|gasp", re.I
)
# Lines of a free list that name no sound.
NOT_A_SOUND = re.compile(r"silen|speech|voice|speak|talk|nothing", re.I)
# "no laughter", "no speech or music": up to a "but", a new part of the sentence or its end.
NEGATED = re.compile(
    r"\b(?:no|not|without|nothing|never)\b"
    r"(?:(?!\b(?:but|only|just|yet)\b|,\s*(?:an?|the|some|then)\b)[^;.])*",
    re.I,
)
# "a dog barks behind the voice": what comes first is the sound.
BESIDE_SPEECH = re.compile(
    r"(?P<first>.+?)\s+(?:behind|under|underneath|beneath|below|over|during|while|between)\b", re.I
)
# First words that are no sound: "a man over the phone, talking", "a pause between speech".
ONLY_SPEECH = re.compile(
    r"\b(?:m[ae]n|wom[ae]n|person|people|male|female|speaker|narrator|child|girl|boy|someone)$"
    r"|\b(?:pause|gap|break|quiet)",
    re.I,
)


def stated(what: str) -> str:
    """A name without what it says is not there."""
    return NEGATED.sub(" ", what)


def names_a_sound(what: str) -> bool:
    """Whether a line of a free list names a sound, and not only speech, silence or a breath."""
    what = stated(what)
    if not re.search(r"\w", what):
        return False
    # Before the filter for speech: "a woman laughing while speaking" is a laugh.
    if LAUGH.search(what) or DOOR.search(what):
        return True
    if (match := BESIDE_SPEECH.match(what)) and not ONLY_SPEECH.search(match["first"]):
        what = match["first"]
    return not NOT_A_SOUND.search(what) and not MOUTH.search(what)


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=0), encoding="utf-8")


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def append_jsonl(path: Path, rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("a", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")


def load_items(path: Path = ITEMS) -> dict[str, dict]:
    """The list of trials that build_clips.py wrote, by id."""
    if not Path(path).exists():
        raise SystemExit(f"{path} is missing. Run get_data.py, get_music.py and build_clips.py.")
    return {item["id"]: item for item in read_json(path)}


def read_clip(name: str):
    import soundfile as sf

    return sf.read(CLIPS / name, dtype="float32")[0]
