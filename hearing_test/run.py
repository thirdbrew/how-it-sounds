"""Ask a model every trial and save what it says to runs/. Resumes where it stopped.

--engine server    your own model, on a server with an OpenAI-style chat API that takes audio
--engine timeline  the timeline model the published results used (Apple Silicon only)

usage: run.py --engine server|timeline [--url URL] [--model NAME] [--split test|dev]
              [--tests 1 1b ...] [--tag NAME]
"""

import argparse
import os
import random
from contextlib import nullcontext

import numpy as np
from common import (
    CLIPS,
    DATA,
    HERE,
    PAIR_TESTS,
    RUNS,
    SR,
    STEMS,
    append_jsonl,
    load_items,
    read_clip,
    read_json,
    read_jsonl,
)

PROMPTS = read_json(HERE / "prompts.json")
# Which tests are asked for the model's own timeline, and which for a free list.
TIMELINE_TESTS = ("1", "2single", "2b", "3", "3bUnder", "4", "5")
ASK_TESTS = ("4", "5")
BATCH_SIZE = {"timeline": 6, "ask": 6}
# Seconds of sound in one batch at most.
BATCH_SECONDS = 150
# The VoxParadox tasks where the voice can give the answer without the words.
SHUFFLED_TASKS = ("emotion_recognition", "age_prediction", "gender_prediction")


def scramble(x: np.ndarray, seed: int = 0) -> np.ndarray:
    """Cut into 0.28 s pieces, shuffle and fade the joins: the voice stays, the words go."""
    size, fade = 4480, 160
    ramp = np.linspace(0, 1, fade, dtype=np.float32)
    pieces = [x[a : a + size].copy() for a in range(0, len(x) - size + 1, size)]
    if len(pieces) < 3:
        return x[::-1].copy()
    random.Random(seed).shuffle(pieces)
    for piece in pieces:
        piece[:fade] *= ramp
        piece[-fade:] *= ramp[::-1]
    return np.concatenate(pieces)


def stem_path(clip: str):
    return STEMS / "htdemucs" / clip.removesuffix(".wav") / "no_vocals.wav"


def read_music_only(clip: str) -> np.ndarray:
    """The part of a clip without the voice, brought up to a normal level."""
    import soundfile as sf
    from scipy.signal import resample_poly

    y, rate = sf.read(stem_path(clip), dtype="float32")
    if y.ndim > 1:
        y = y.mean(1)
    if rate != SR:
        y = resample_poly(y, SR // 100, rate // 100).astype(np.float32)
    loudness = np.sqrt((y**2).mean()) + 1e-9
    return y * min(0.07 / loudness, 100.0)


def audio_for(trial: dict) -> list[np.ndarray]:
    way, clips = trial["way"], trial["item"]["wav"]
    if way == "words":
        return []
    if way == "stem":
        return [read_music_only(c) for c in clips]
    if way == "noword":
        return [scramble(read_clip(c)) for c in clips]
    return [read_clip(c) for c in clips]


def question_for(item: dict) -> tuple[str, dict[str, str]] | None:
    """The fixed-choice question of a trial, as (question, {answer key: answer as shown})."""
    if item["test"] == "6":
        return item["q"] + PROMPTS["suffix6"], {c: c for c in item["choices"]}
    prompt = PROMPTS["choose"].get(item["test"])
    return (prompt["q"], prompt["options"]) if prompt else None


def choice_trials(item: dict, words: dict) -> list[dict]:
    """The direct question and its controls for one item."""
    asked = question_for(item)
    if not asked:
        return []
    question, options = asked
    test = item["test"]
    keys = list(options)
    if test not in PAIR_TESTS:  # pairs are asked in both orders instead
        random.Random(item["id"]).shuffle(keys)

    def trial(way: str, text: str) -> dict:
        shown = [options[k] for k in keys]
        return {"item": item, "way": way, "question": text, "shown": shown, "keys": keys}

    out = [trial("choose", question)]
    if test in ("1", "7") or (test == "6" and item["task"] in SHUFFLED_TASKS):
        out.append(trial("noword", PROMPTS["noword"] + question))
    if test == "3bUnder" and stem_path(item["wav"][0]).exists():
        out.append(trial("stem", PROMPTS["choose"]["3bAlone"]["q"]))
    # Where the words could give the answer away, ask with the words alone too.
    text = words.get(item["id"]) if test == "6" else item.get("text")
    if test in ("6", "7") and text:
        out.append(trial("words", PROMPTS["words"].format(text) + question))
    return out


def trials_for(items: list[dict], engine: str, words: dict) -> list[dict]:
    out = []
    for item in items:
        test = item["test"]
        out += choice_trials(item, words)
        if engine == "timeline" and test in TIMELINE_TESTS:
            out.append({"item": item, "way": "timeline"})
        if engine == "server" and test in ASK_TESTS:
            out.append({"item": item, "way": "ask", "question": PROMPTS["ask"][test]})
    return out


def clip_seconds(item: dict) -> float:
    import soundfile as sf

    return sum(sf.info(CLIPS / clip).duration for clip in item["wav"])


def batches(trials: list[dict]) -> list[list[dict]]:
    """Trials of one way with the same number of clips and similar length together.

    Pairs must be batched apart from single clips: mixing them once made the runner skip
    the swapped order for some pairs.
    """
    lengths = {t["item"]["id"]: clip_seconds(t["item"]) for t in trials}

    def key(trial: dict):
        return trial["way"], len(trial["item"]["wav"]), lengths[trial["item"]["id"]]

    out: list[list[dict]] = []
    for trial in sorted(trials, key=key):
        way, clips, length = key(trial)
        last = out[-1] if out else None
        fits = (
            last
            and key(last[0])[:2] == (way, clips)
            and len(last) < BATCH_SIZE.get(way, 12)
            and length * (len(last) + 1) <= BATCH_SECONDS
        )
        if fits:
            last.append(trial)
        else:
            out.append([trial])
    return out


def ask_choices(ear, batch: list[dict]) -> list[dict]:
    """Both answer orders, and for pairs both clip orders, so that a liking cancels out."""
    questions = [t["question"] for t in batch]
    shown = [t["shown"] for t in batch]
    wavs = [audio_for(t) for t in batch]

    def answers(clips: list) -> list[dict]:
        out = []
        for trial, (best, p) in zip(batch, ear.choose2(questions, shown, clips), strict=True):
            names = dict(zip(trial["shown"], trial["keys"], strict=True))
            out.append({"pick": names[best], "p": {names[k]: v for k, v in p.items()}})
        return out

    rows = answers(wavs)
    if all(len(w) == 2 for w in wavs):
        for row, swapped in zip(rows, answers([w[::-1] for w in wavs]), strict=True):
            one, other = row["p"], swapped["p"]
            both = {
                "first": one["first"] * other["second"],
                "second": one["second"] * other["first"],
            }
            total = sum(both.values()) or 1
            row["pick1"] = row["pick"]
            row["p"] = {k: round(v / total, 3) for k, v in both.items()}
            # A tie is no answer. Without this the first clip would get it.
            tie = row["p"]["first"] == row["p"]["second"]
            row["pick"] = None if tie else max(both, key=both.get)
    return rows


def answer(ear, batch: list[dict]) -> list[dict]:
    way = batch[0]["way"]
    if way == "timeline":
        events = ear.timeline([audio_for(t)[0] for t in batch])
        # The text too: no events can mean that nothing was heard, or that nothing could be read.
        return [{"events": e, "text": t} for e, t in zip(events, ear.last_text, strict=True)]
    if way == "ask":
        texts = ear.ask([t["question"] for t in batch], [audio_for(t) for t in batch])
        return [{"text": text} for text in texts]
    return ask_choices(ear, batch)


def open_engine(args: argparse.Namespace):
    """A context manager around the engine. Imported here so that --help needs no package."""
    if args.engine == "timeline":
        from how_it_sounds.engines.timeline import TimelineEar

        ear = TimelineEar(bits=8)
        return ear if hasattr(ear, "__enter__") else nullcontext(ear)
    from how_it_sounds.address import same_server
    from how_it_sounds.config import load
    from how_it_sounds.engines.server import ServerEar

    config = load()
    url = args.url or config.get("url")
    if not url:
        raise SystemExit("No server. Give --url, set HOW_IT_SOUNDS_URL or run `how-it-sounds use`.")
    # A saved model name and key belong to the saved server, not to another one given here.
    if not same_server(url, config.get("url")):
        config = {}
    name = args.model or config.get("name")
    key = os.environ.get("HOW_IT_SOUNDS_KEY") or config.get("key")
    return ServerEar(url, name=name, key=key)


def parse_args() -> argparse.Namespace:
    options = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    options.add_argument("--engine", required=True, choices=("server", "timeline"))
    options.add_argument("--url", help="server address, e.g. http://127.0.0.1:8080")
    options.add_argument("--model", help="model name to send to the server")
    options.add_argument("--split", default="test", choices=("test", "dev"))
    options.add_argument("--tests", nargs="*", help="only these tests")
    options.add_argument("--tag", help="name of the output file, e.g. the model's name")
    return options.parse_args()


def main() -> None:
    args = parse_args()
    # The second set of pairs (split "test2") is part of the test run.
    splits = ("test", "test2") if args.split == "test" else ("dev",)
    items = [
        i
        for i in load_items().values()
        if i["split"] in splits and (not args.tests or i["test"] in args.tests)
    ]
    words_file = DATA / "vox" / "words.json"
    words = read_json(words_file) if words_file.exists() else {}
    if not words and any(i["test"] == "6" for i in items):
        print("No words.json: run transcribe.py first, or test 6 cannot be judged.")
    name = "_".join(filter(None, [args.engine, args.tag, args.split]))
    target = RUNS / f"{name}.jsonl"
    done = {(r["id"], r["way"]) for r in read_jsonl(target)} if target.exists() else set()
    todo = [
        t for t in trials_for(items, args.engine, words) if (t["item"]["id"], t["way"]) not in done
    ]
    groups = batches(todo)
    print(f"{len(todo)} trials in {len(groups)} batches -> {target}", flush=True)
    if not todo:
        return
    unable: set[tuple[str, int]] = set()
    with open_engine(args) as ear:
        for number, batch in enumerate(groups, 1):
            kind = batch[0]["way"], len(batch[0]["item"]["wav"])
            if kind in unable:
                continue
            try:
                rows = answer(ear, batch)
            except Exception as problem:
                if kind[1] < 2:
                    raise
                # Some models take only one clip in a message. Their other tests still run.
                print(f"Two clips in one question failed, pair tests are left out: {problem}")
                unable.add(kind)
                continue
            append_jsonl(
                target,
                [
                    {
                        "id": t["item"]["id"],
                        "test": t["item"]["test"],
                        "way": t["way"],
                        "gold": t["item"]["gold"],
                        **row,
                    }
                    for t, row in zip(batch, rows, strict=True)
                ],
            )
            if number % 5 == 0 or number == len(groups):
                print(f"{number}/{len(groups)} {batch[0]['way']}", flush=True)


if __name__ == "__main__":
    main()
