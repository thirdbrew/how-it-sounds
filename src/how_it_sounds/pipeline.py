"""All of it for one source: get the sound, measure it, let a model hear it, put it together."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from how_it_sounds import SAMPLE_RATE, HowItSoundsError, config, files, measure, words
from how_it_sounds.engines import launch, server, timeline
from how_it_sounds.lists import read_list, timed_lines
from how_it_sounds.source import duration, fetch, mmss, read16, samples_in, short_id, to_wav

VERSION = 2  # part of the cache name: raise it when results would come out differently
LONGEST = 5400  # seconds in one run
ONE_RUN_WAIT = 660  # seconds to wait for another run to finish

# The questions, worded as they were tested. Changing one voids the published results.
MOOD = "What emotion is in the speaker's voice? Judge by the sound of the voice, not by the words."
MOODS = ["angry", "happy", "sad", "neutral"]
PERSON = "Is this a real person speaking, or a computer-generated voice?"
PERSON_OPTIONS = ["a real person", "a computer-generated voice"]
OWN = (
    "List every sound in this clip that is not speech, and any music, each with its start time in "
    "seconds. If there is only a voice, write: nothing."
)
NAME = (
    "What sound is in this clip, apart from any speech? "
    "Name the sound and what makes it, in at most eight words."
)
MORE = (
    "Both clips have the same words. In which clip does the speaker put in more energy and "
    "intensity?"
)
FLATTER = (
    "Both clips have the same words and the same speaker. In which clip is the voice flatter and "
    "more monotone, with less rise and fall in pitch?"
)

# The tested pair's second model. Its listed times run late in a steady way.
SECOND_MODEL = re.compile(r"realtime1[-_ ]mini[-_ ]thinker", re.IGNORECASE)
LATE = 0.865  # true time = LATE x the time Realtime1-Mini-Thinker says; no other model
UNTESTED = "was not run through the full hearing test."
OVER = 0.5  # seconds a stated time may lie behind the end of the piece
LONG = 6  # seconds; longer is background, and naming was only tested on short sounds

NOTSOUND = re.compile(r"silen|speech|voice|speak|talk|nothing|music|no (?:other )?sound", re.I)
# Whole words, so that "piano music" is not read as "no music".
NOT_LISTED = re.compile(
    r"\b(?:silen|speech\b|voice|speak(?:s|ing)?\b|talk|nothing\b|no (?:other )?(?:sound|music))",
    re.IGNORECASE,
)
# A server model gives a start and no end. These go on, so they are not taken for one second.
GOES_ON = re.compile(
    r"music|song|melod|piano|guitar|drum|beat\b|orchestra|synth|violin|strings|jingle|tune\b", re.I
)
MOUTH = re.compile(r"breath|inhal|exhal|\blip\b|mouth|tongue|swallow|sniff|saliva|throat", re.I)

_started = time.time()


def say(message: str) -> None:
    """Progress, on stderr so it never mixes with the report."""
    print(f"[{time.time() - _started:.0f} s] {message}", file=sys.stderr, flush=True)


@contextlib.contextmanager
def one_run(wait: float = ONE_RUN_WAIT) -> Iterator[None]:
    """A file lock, so that two runs never load models and split voices at the same time."""
    path = files.private_folder(config.cache_dir()) / "run.lock"
    with os.fdopen(os.open(path, os.O_RDWR | os.O_CREAT, 0o600), "r+") as handle:
        deadline = time.time() + wait
        told = False
        while not try_lock(handle):
            if time.time() > deadline:
                raise HowItSoundsError("Another how-it-sounds run is still going. Try again later.")
            if not told:
                say("waiting for another run to finish")
                told = True
            time.sleep(1)
        yield  # closing the file releases the lock


def try_lock(handle) -> bool:
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


# ---------- which model ----------


@dataclass(frozen=True)
class Model:
    """kind: "numbers" (no model), "server", or "pair" (timeline model plus the tested server)."""

    kind: str
    url: str | None = None
    name: str | None = None
    key: str | None = None
    serve: str | None = None  # the command that starts the server, if we are to do it

    @property
    def tag(self) -> str:
        """Results from different models are cached apart."""
        if self.kind == "numbers":
            return self.kind
        return f"{self.kind}-{short_id(f'{self.url} {self.name}')}"

    @contextlib.contextmanager
    def ear(self) -> Iterator[server.ServerEar]:
        """The server, started if need be, and known to hold this model. Take one_run() first: a
        server that another run started goes away with that run."""
        with (
            launch.running(self.url, self.serve, tell=say),
            server.ServerEar(self.url, self.name, self.key) as ear,
        ):
            if self.name:
                self.require_served(ear.served_models())
            yield ear

    def require_served(self, listed: list[str]) -> None:
        """Refuse another model than the chosen one: a report would go out under the wrong name."""
        names = [short_name(name) for name in listed]
        if names and short_name(self.name) not in names:
            more = f" and {len(names) - 5} more" if len(names) > 5 else ""
            raise HowItSoundsError(
                f"The server at {self.url} holds {', '.join(names[:5])}{more}, not "
                f"{short_name(self.name)}. Start the right one, or run `how-it-sounds use` again "
                "to choose what is there."
            )


def choose_model(numbers_only: bool = False, name: str | None = None) -> Model:
    """What will listen, from the settings. `name` overrides the server's model name."""
    settings = config.load()
    url = settings.get("url")
    if numbers_only or not url:
        if name and not numbers_only:
            raise HowItSoundsError("--model needs a model server: how-it-sounds use URL")
        return Model("numbers")
    server.require_allowed(url)
    key = settings.get("key")
    serve = settings.get("serve")
    name = name or settings.get("name")
    if name is None:
        with one_run():
            with Model("server", server.base_url(url), None, key, serve).ear() as ear:
                name = ear.name
            if not name and server.same_server(config.saved().get("url"), url):
                config.save(name="")  # it gives no name: do not start it again just to ask
    name = name or None
    paired = bool(name and SECOND_MODEL.search(name)) and timeline.unavailable() is None
    return Model("pair" if paired else "server", server.base_url(url), name, key, serve)


def short_name(name: str | None) -> str | None:
    """llama-server may give the whole path of the model file; a report should not carry it."""
    if name and name.endswith(".gguf"):
        return re.split(r"[/\\]", name)[-1]
    return name


def model_label(name: str | None) -> str:
    """What to call the model in a sentence. Some servers do not say what they run."""
    return short_name(name) or "the unnamed model on your server"


def stored_check(model: Model) -> dict | None:
    """The saved hearing check, if it was run on this very server and model."""
    found = config.load().get("check")
    if found and found.get("url") == model.url and found.get("name") == model.name:
        return found
    return None


# ---------- pieces and hearing ----------


def pieces(samples: np.ndarray, low: float = 20, high: float = 30) -> list[tuple[float, float]]:
    """Cut into 20 to 30 s at the quietest spot, the length the models were tested on."""
    size = SAMPLE_RATE // 20
    count = len(samples) // size
    energy = (samples[: count * size].reshape(count, size) ** 2).mean(1)
    energy = np.convolve(energy, np.ones(5) / 5, "same")
    cuts = []
    start = 0.0
    total = len(samples) / SAMPLE_RATE
    while total - start > high:
        first, last = int((start + low) * 20), int((start + high) * 20)
        cut = (first + int(energy[first:last].argmin())) / 20
        if total - cut < 4:  # no stub of a piece at the end
            cut = start + (total - start) / 2
        cuts.append((start, cut))
        start = cut
    return [*cuts, (start, total)]


def clip(samples: np.ndarray, start: float, end: float) -> np.ndarray:
    """The samples from start to end, padded to at least a second."""
    part = samples[max(0, int(start * SAMPLE_RATE)) : int(end * SAMPLE_RATE)]
    if len(part) >= SAMPLE_RATE:
        return part
    return np.pad(part, (0, SAMPLE_RATE - len(part)))


class Progress:
    """What has been heard of each piece, saved as it goes so that a stopped run resumes."""

    def __init__(self, path: Path, count: int):
        self.path = path
        known = files.read_json(path) or {}
        self.done = {key: found for key, found in known.items() if isinstance(found, dict)}
        self.keys = [str(number) for number in range(count)]

    def todo(self, field: str) -> list[list[str]]:
        """Batches of six pieces that still lack this field."""
        left = [k for k in self.keys if field not in self.done.get(k, {})]
        return [left[i : i + 6] for i in range(0, len(left), 6)]

    def keep(self) -> None:
        files.write_private(self.path, json.dumps(self.done))

    def all(self) -> list[dict]:
        return [self.done[k] for k in self.keys]


def hear(
    model: Model,
    samples: np.ndarray,
    cuts: list[tuple[float, float]],
    save: Path,
    talk: list[float],
) -> list[dict]:
    """One dict per piece. `talk` = seconds of voice in each piece."""
    if model.kind == "numbers":
        return [{"events": [], "computer": None} for _ in cuts]
    progress = Progress(save, len(cuts))
    if not progress.todo("own"):
        return progress.all()

    def cut_of(key: str) -> np.ndarray:
        return clip(samples, *cuts[int(key)])

    if model.kind == "pair":
        if not model.serve or launch.is_ready(model.url):
            with model.ear():  # fail now if nothing or another model is there, not after an hour
                pass
        hear_times(progress, cut_of)  # the first model is out of memory again after this
    with model.ear() as second:
        for batch in progress.todo("own"):
            if model.kind == "pair":
                hear_names(second, progress, batch, samples, cuts, cut_of)
            else:
                hear_server(second, progress, batch, cut_of)
            for key in batch:
                if talk[int(key)] <= 3:  # too little voice to have a mood
                    progress.done[key]["mood"] = None
                progress.done[key]["probabilities"] = not second.read_answers
            progress.keep()
            say(f"heard {int(batch[-1]) + 1}/{len(cuts)} pieces")
    return progress.all()


def hear_times(progress: Progress, cut_of: Callable) -> None:
    """The pair's first model: when things happen, and whether the voice is a person."""
    batches = progress.todo("events")
    if not batches:
        return
    with timeline.TimelineEar(8) as first:
        say(f"first model loaded, {sum(map(len, batches))} pieces to hear")
        for batch in batches:
            wavs = [cut_of(k) for k in batch]
            events = first.timeline(wavs)
            real = first.choose2(
                [PERSON] * len(batch), [PERSON_OPTIONS] * len(batch), [[w] for w in wavs]
            )
            for key, found, (_, chances) in zip(batch, events, real, strict=True):
                progress.done[key] = {"events": found, "computer": chances[PERSON_OPTIONS[1]]}
            progress.keep()
            say(f"first model: {int(batch[-1]) + 1}/{len(progress.keys)}")


def ask_mood(ear, wavs: list) -> list:
    count = len(wavs)
    return ear.choose2([MOOD] * count, [MOODS] * count, wavs)


def hear_names(ear, progress: Progress, batch: list, samples, cuts, cut_of: Callable) -> None:
    """The pair's second model: its own list, the mood, and a name for each short sound."""
    wavs = [[cut_of(k)] for k in batch]
    own = ear.ask([OWN] * len(batch), wavs, 200)
    moods = ask_mood(ear, wavs)
    short = [
        (
            event,
            clip(
                samples,
                cuts[int(k)][0] + event["start"] - 0.3,
                cuts[int(k)][0] + event["end"] + 0.3,
            ),
        )
        for k in batch
        for event in progress.done[k]["events"]
        if event["kind"] == "sfx"
        and event["end"] - event["start"] <= LONG
        and not MOUTH.search(event["what"])
    ]
    names = ear.ask([NAME] * len(short), [[wav] for _, wav in short], 40)
    for (event, _), name in zip(short, names, strict=True):
        event["name"] = name.strip().rstrip(".")
    for key, listed, (_, mood) in zip(batch, own, moods, strict=True):
        progress.done[key].update(own=listed, mood=mood)


def hear_server(ear, progress: Progress, batch: list, cut_of: Callable) -> None:
    """A server model alone: what it lists, the mood, and person or computer."""
    wavs = [[cut_of(k)] for k in batch]
    own = ear.ask([OWN] * len(batch), wavs, 400)
    moods = ask_mood(ear, wavs)
    real = ear.choose2([PERSON] * len(batch), [PERSON_OPTIONS] * len(batch), wavs)
    for key, listed, (_, mood), (_, person) in zip(batch, own, moods, real, strict=True):
        progress.done[key] = {
            "events": [],
            "own": listed,
            "mood": mood,
            "computer": person[PERSON_OPTIONS[1]],
        }


# ---------- the events of one piece ----------


def pair_sounds(heard: dict, length: float) -> list[dict]:
    """The first model's times with the second one's names, plus what only the second one lists.

    by: 1 = only the first model, 2 = both, 3 = only the second (its times are rough).
    """
    events = [
        dict(e, by=2 if e.get("name") and not NOTSOUND.search(e["name"]) else 1)
        for e in heard["events"]
        if e["kind"] == "sfx"
    ]
    for stated, what in timed_lines(heard.get("own")):
        if stated * LATE > length + OVER:
            continue
        start = min(stated * LATE, length)
        if NOTSOUND.search(what) or MOUTH.search(what):
            continue
        if all(abs(start - e["start"]) > 2 and not e["start"] <= start <= e["end"] for e in events):
            events.append(listed_sound(start, what, length))
    return sorted(events, key=lambda e: e["start"])


def listed_sound(start: float, what: str, length: float) -> dict:
    """A sound from a list: it has a start and a name, so it is given one second."""
    return {
        "start": round(start, 1),
        "end": round(min(start + 1, length), 1),
        "kind": "sfx",
        "what": "",
        "name": what.strip().rstrip("."),
        "by": 3,
    }


def server_sounds(heard: dict, length: float, late: float) -> tuple[list[dict], str | None]:
    """A server model's list as events. Also the lines from which no time could be read."""
    lines, unread = read_list(heard.get("own"))
    events = [
        listed_sound(min(seconds * late, length), what, length)
        for seconds, what in lines
        if seconds * late <= length + OVER
        and not NOT_LISTED.search(what)
        and not MOUTH.search(what)
    ]
    left = [line for line in unread if not re.match(r"\W*(nothing|none|no )", line, re.IGNORECASE)]
    text = " / ".join(" ".join(line.split()) for line in left)[:200]
    return sorted(events, key=lambda e: e["start"]), text or None


# ---------- putting it together ----------


def work(
    source: str,
    start: float | None = None,
    end: float | None = None,
    redo: bool = False,
    numbers_only: bool = False,
    model_name: str | None = None,
) -> dict:
    """Everything known about one source, as a dict. The answer is cached."""
    path, title, key = fetch(source)
    full = duration(path)
    start = start or 0.0
    end = min(end or full, full)
    if end - start < 1:
        raise HowItSoundsError(
            f"Nothing between {mmss(start)} and {mmss(end)}; it is {mmss(full)} long."
        )
    refuse_long(end - start)
    model = choose_model(numbers_only, model_name)
    name = f"{key}_{int(start * 10)}_{int(end * 10)}_v{VERSION}_{model.tag}"
    results = config.cache_folder("results")
    kept, part = results / f"{name}.json", results / f"{name}.part.json"
    known = None if redo else files.read_json(kept)  # a damaged one is made again
    if known and "rows" in known:
        return with_check(known, model)
    with one_run():
        began = time.time()
        if redo:
            part.unlink(missing_ok=True)
        folder = files.private_folder(config.cache_folder("work") / name)
        wav = to_wav(path, folder / "clip.wav", 44100, 2, start, end)
        wav16 = to_wav(path, folder / "clip16.wav", SAMPLE_RATE, 1, start, end)
        if samples_in(wav16) < SAMPLE_RATE:
            raise HowItSoundsError(
                f"There is less than a second of sound between {mmss(start)} and {mmss(end)}."
            )
        say(f"{title}: {mmss(end - start)} of sound")
        found = measure_and_hear(model, wav, wav16, folder, part, began)
        record = {
            "title": title,
            "source": source,
            "start": start,
            "end": end,
            "seconds": round(end - start, 1),
            "made": time.strftime("%Y-%m-%d %H:%M"),
            **found,
            "took": round(time.time() - began),
        }
        record = json.loads(json.dumps(record, default=float))
        shutil.rmtree(folder, ignore_errors=True)  # the split copies are large
        files.write_private(kept, json.dumps(record))
        part.unlink(missing_ok=True)
    return with_check(record, model)


def refuse_long(seconds: float) -> None:
    if seconds > LONGEST:
        raise HowItSoundsError(
            f"That is {mmss(seconds)} long. Take at most 90 minutes at a time. The report takes "
            "--start and --end."
        )


def with_check(record: dict, model: Model) -> dict:
    """The hearing check is looked up each time, as it may be newer than the cached result."""
    record["check"] = None if model.kind == "numbers" else stored_check(model)
    return record


def measure_and_hear(
    model: Model, wav: Path, wav16: Path, folder: Path, part: Path, began: float
) -> dict:
    voice_file, rest_file = measure.split_voice(wav, folder)
    say(f"voice split from the rest, {time.time() - began:.0f} s")
    samples = read16(wav16)
    found = measure.find_voice(voice_file, rest_file)
    sparse = found.kind == "sparse"
    if sparse:  # so that what the splitter left elsewhere is not measured as speech
        voice_file = measure.keep_voice(voice_file, found, folder / "voice.wav")
    speech_db, rest_db, reference = measure.under(voice_file, rest_file, sparse)
    talking = speech_db > -22  # per half second
    spoken, overall, loud_part = [], {}, None
    detail = {"pauses": [], "windows": []}
    if found.kind == "none":
        # Nothing to measure against but the sound itself, and nothing said to write down.
        talking = np.zeros(len(talking), bool)
        loudest = max(float(np.percentile(rest_db, 95)) + reference, measure.FAINT)
        rest_db, reference = rest_db + reference - loudest, loudest
    else:
        spoken = words.transcribe(wav16)
        # Whisper invents words over music, so keep only those where there is a voice.
        spoken = [w for w in spoken if talking[max(0, int(w[0] * 2) - 1) : int(w[1] * 2) + 2].any()]
        overall = measure.overall(voice_file, rest_file, spoken, sparse=sparse)
        if sparse or talking.mean() > 0.03:
            detail = measure.voice(voice_file, sparse)
    if sparse:
        loud_part = reference
    say(f"measured, {time.time() - began:.0f} s")
    cuts = pieces(samples)
    talk_seconds = [talking[int(a * 2) : int(b * 2)].sum() / 2 for a, b in cuts]
    heard = hear(model, samples, cuts, part, talk_seconds)

    events, rows, unread, going_on = [], [], [], []
    late = LATE if model.name and SECOND_MODEL.search(model.name) else 1.0
    for (a, b), piece in zip(cuts, heard, strict=True):
        other = [e for e in piece["events"] if e["kind"] != "sfx"]
        if model.kind == "server":
            listed, text = server_sounds(piece, b - a, late)
            if text:
                unread.append((round(a, 1), round(b, 1), text))
            going_on += [
                {"start": e["start"] + a, "end": b} for e in listed if GOES_ON.search(e["name"])
            ]
        else:
            listed = pair_sounds(piece, b - a)
        events += [
            dict(e, start=round(e["start"] + a, 2), end=round(e["end"] + a, 2))
            for e in other + listed
        ]
        rows.append(row_of(a, b, piece, events, detail, speech_db, talking, spoken))

    music = join_music(events)
    for stretch in music:
        i = int(stretch["start"] * 2)
        j = max(int(stretch["end"] * 2), i + 1)
        stretch["db"] = round(float(np.median(rest_db[i:j])), 1)
        stretch["drops"] = measure.drops(rest_db, stretch["start"], stretch["end"])
    effects = [with_level_and_words(e, rest_db, spoken) for e in events if e["kind"] == "sfx"]
    record = {
        "loud": measure.loudness(wav),
        "overall": overall,
        "comparison": measure.COMPARISON,
        "voice": {"found": found.kind, **{k: detail[k] for k in ("pauses", "windows")}},
        "flat": measure.flat_spots(detail["windows"]),
        "silences": measure.silences(wav, reference=loud_part),
        "rows": rows,
        "music": music,
        "sfx": effects,
        "bursts": measure.bursts(rest_file, [(e["start"], e["end"]) for e in effects], reference),
        "unnamed": []
        if model.kind == "numbers"
        else uncovered(rest_db, [*music, *effects, *going_on]),
        "words": spoken,
        "heard": model.kind != "numbers",
        "model": {
            "kind": model.kind,
            "name": short_name(model.name),
            "probabilities": all(p.get("probabilities", True) for p in heard),
        },
    }
    if unread:
        record["unread"] = unread
    return record


def row_of(a, b, piece, events, detail, speech_db, talking, spoken) -> dict:
    """One line of the voice-over-time table."""
    i = int(a * 2)
    j = max(int(b * 2), i + 1)
    on = talking[i:j]
    count = sum(1 for start, _, _ in spoken if a <= start < b)
    speech_seconds = on.sum() / 2
    windows = [w["pitch_sd"] for w in detail["windows"] if w["start"] < b and w["end"] > a]
    enough = speech_seconds > 5
    return {
        "start": round(a, 1),
        "end": round(b, 1),
        "voice": [e for e in events if e["kind"] == "voice" and a - 0.01 <= e["start"] < b],
        "pitch_sd": float(np.median(windows)) if windows else None,
        "level": round(float(np.median(speech_db[i:j][on])), 1) if on.any() else None,
        "wpm": round(count / speech_seconds * 60) if enough else None,
        "talking": round(float(on.mean()), 2),
        "computer": piece["computer"] if enough else None,
        "mood": piece.get("mood"),
    }


def join_music(events: list[dict]) -> list[dict]:
    """Music lines less than 1.5 s apart are one stretch of music."""
    stretches: list[dict] = []
    for event in sorted((e for e in events if e["kind"] == "music"), key=lambda e: e["start"]):
        if stretches and event["start"] - stretches[-1]["end"] <= 1.5:
            stretches[-1]["end"] = max(stretches[-1]["end"], event["end"])
            stretches[-1]["parts"].append(event)
        else:
            stretches.append({"start": event["start"], "end": event["end"], "parts": [event]})
    return stretches


def with_level_and_words(event: dict, rest_db: np.ndarray, spoken: list) -> dict:
    i, j = int(event["start"] * 2), int(event["end"] * 2) + 1
    level = round(float(rest_db[i:j].max()), 1) if i < len(rest_db) else None
    return dict(event, db=level, words=words_around(spoken, event["start"], event["end"]))


def words_around(spoken: list, start: float, end: float, most: int = 14) -> str:
    near = [text for a, b, text in spoken if a <= end + 0.2 and b >= start - 0.2]
    return " ".join(near[:most]) + (" …" if len(near) > most else "")


def uncovered(rest_db: np.ndarray, events: list[dict]) -> list[tuple[float, float]]:
    """Stretches of 4 s or more with sound beside the voice that no event covers."""
    covered = np.zeros(len(rest_db), bool)
    for event in events:
        covered[max(0, int(event["start"] * 2) - 1) : int(event["end"] * 2) + 2] = True
    loose = (rest_db > -26) & ~covered
    return [(a / 2, b / 2) for a, b in measure.runs(loose) if b - a >= 8]


# ---------- two takes, and one question ----------


def compare(take_a: str, take_b: str, numbers_only: bool = False) -> str:
    """Two takes of the same words: the numbers for both, and with a model, which is livelier.

    The model hears the first 30 seconds of each at the same loudness, in both orders.
    """
    model = choose_model(numbers_only)
    lines = []
    with one_run(), work_folder("compare") as folder:
        takes = [read_take(s, folder / f"{k}.wav") for k, s in enumerate((take_a, take_b))]
        titles = [take["title"] for take in takes]
        if titles[0] == titles[1]:
            titles = [f"{titles[0]} (first)", f"{titles[1]} (second)"]
        if model.kind != "numbers":
            lines = heard_comparison(model, [take["heard"] for take in takes], titles)
    for title, take in zip(titles, takes, strict=True):
        pitch = (
            f"pitch moves {take['pitch']} semitones"
            if take["pitch"]
            else "too short to measure the pitch"
        )
        lines.append(
            f"- **{title}, measured:** {take['seconds']} s, {pitch}, "
            f"{take['pauses']} pauses of half a second or more, {take['loud']} LUFS"
        )
    if model.kind != "numbers" and max(take["seconds"] for take in takes) > 31:
        lines.append("- Only the first 30 seconds of each were heard.")
    lines.append(comparison_note(model))
    return "\n".join(lines)


@contextlib.contextmanager
def work_folder(name: str) -> Iterator[Path]:
    """A folder for one call, deleted afterwards."""
    folder = files.private_folder(config.cache_folder("work") / f"{name}_{os.getpid()}")
    try:
        yield folder
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def read_take(source: str, wav: Path) -> dict:
    """The numbers for one take, and its first 30 seconds for the model."""
    path, title, _ = fetch(source)
    refuse_long(duration(path))
    to_wav(path, wav, SAMPLE_RATE, 1)
    samples = read16(wav)
    if len(samples) < SAMPLE_RATE:
        raise HowItSoundsError(f"{title} is too short to compare. It needs a second or more.")
    heard = samples[: 30 * SAMPLE_RATE]
    if measure.active_db(heard) < measure.FAINT:
        silent = "is silent" if measure.active_db(samples) < measure.FAINT else "starts silent"
        raise HowItSoundsError(f"{title} {silent}, so there is nothing to compare.")
    detail = measure.voice(wav)
    spreads = [w["pitch_sd"] for w in detail["windows"]]
    return {
        "title": title,
        "seconds": round(len(samples) / SAMPLE_RATE, 1),
        "pitch": round(float(np.median(spreads)), 2) if spreads else None,
        "pauses": len(detail["pauses"]),
        "loud": measure.loudness(wav)["lufs"],
        "heard": heard,
    }


def at_level(samples: np.ndarray, db: float) -> np.ndarray:
    """Set as the hearing test set its clips: the loud parts at `db`, and no peak cut off."""
    samples = measure.level(samples, db)
    return samples * min(1, 0.98 / np.abs(samples).max())


def heard_comparison(model: Model, clips: list, titles: list[str]) -> list[str]:
    """Which take has more energy and which is flatter, asked with the takes both ways."""
    options = [["Clip 1", "Clip 2"]] * 2
    questions = [MORE, FLATTER]
    # Each question at the level it was tested with.
    levelled = [[at_level(clip, db) for clip in clips] for db in (-26, -23)]
    both = levelled, [pair[::-1] for pair in levelled]
    if model.kind == "pair":
        with timeline.TimelineEar(8) as ear:
            as_given, swapped = [ear.choose2(questions, options, wavs) for wavs in both]
    else:
        with model.ear() as ear:
            as_given, swapped = [ear.choose2(questions, options, wavs) for wavs in both]
    shares = []
    for (_, first), (_, second) in zip(as_given, swapped, strict=True):
        one = first["Clip 1"] * second["Clip 2"]
        two = first["Clip 2"] * second["Clip 1"]
        shares.append(one / (one + two) if one + two > 0 else 0.5)

    def which(share: float) -> str:
        if 0.35 < share < 0.65:
            return "too close to call"
        return (
            f"{titles[0] if share > 0.5 else titles[1]} ({max(share, 1 - share) * 100:.0f}% sure)"
        )

    return [
        f"- **More energy (heard):** {which(shares[0])}",
        f"- **Flatter (heard):** {which(shares[1])}",
    ]


def is_clear(shares: dict[str, float], lead: float = 0.1) -> bool:
    """Whether one answer is far enough ahead of every other. A tie names nobody."""
    first, second = sorted(shares.values(), reverse=True)[:2]
    return first - second >= lead


def comparison_note(model: Model) -> str:
    note = "Only fair when both say the same words."
    if model.kind == "pair":
        return (
            f"{note} Tested on pairs saying the same sentence: right on energy 40 of 40 times, "
            "on flatness 19 of 20, with one undecided."
        )
    if model.kind == "server":
        return f"{note} {told_of(model)}"
    return f"{note} No model was used, so only the numbers are given."


def told_of(model: Model) -> str:
    return f"{short_name(model.name) or 'The unnamed model on your server'} {UNTESTED}"


def ask(
    source: str,
    question: str,
    answers: list[str],
    start: float | None = None,
    end: float | None = None,
) -> str:
    """One question with fixed answers about up to 30 seconds, asked in both orders."""
    if not 2 <= len(answers) <= 8:
        raise HowItSoundsError("Give two to eight possible answers.")
    if len({answer.strip().lower() for answer in answers}) < len(answers):
        raise HowItSoundsError("Two of the answers are the same.")
    model = choose_model()
    if model.kind == "numbers":
        raise HowItSoundsError("ask needs a model server. Run: how-it-sounds use URL")
    path, _, _ = fetch(source)
    full = duration(path)
    start = start or 0.0
    end = min(end or full, full)
    note = ""
    if end - start > 30:
        end = start + 30
        note = f" Only {mmss(start)} to {mmss(end)} was heard."
    if end <= start:
        raise HowItSoundsError(f"The sound is {mmss(full)} long.")
    with one_run(), work_folder("ask") as folder:
        wav = to_wav(path, folder / "a.wav", SAMPLE_RATE, 1, start, end)
        samples = read16(wav)
        if len(samples) < SAMPLE_RATE / 5:
            raise HowItSoundsError("That is too short to hear anything in.")
        prompt = f"{question} Judge by how it sounds, not by what the words say."
        with model.ear() as ear:
            ((best, shares),) = ear.choose2([prompt], [list(answers)], [[samples]])
            written = ear.read_answers
    if written:
        note += (
            " No usable probabilities came back, so the written answers were read: a percentage "
            "only says whether both answer orders agreed."
        )
    if model.kind == "pair":
        tail = (
            "A pick, not a fact: right 51% of the time on trick questions, where guessing "
            "gets about 28%. "
            "Best at emotion, a man or a woman, and how many people speak; poor at speed, "
            "loudness and pitch range. The full report measures speed, loudness and pitch."
        )
    else:
        tail = f"A pick, not a fact. {told_of(model)}"
    return f"{verdict(best, shares)}.{note} {tail}"


def verdict(best: str, shares: dict[str, float]) -> str:
    ranked = sorted(shares.items(), key=lambda item: -item[1])
    listed = [f"{name} {share * 100:.0f}%" for name, share in ranked if name != best]
    if is_clear(shares):
        return ", ".join([f"**{best}** ({shares[best] * 100:.0f}%)", *listed])
    return f"**no clear answer** ({', '.join([f'{best} {shares[best] * 100:.0f}%', *listed])})"
