"""Test 4 with both models together: the timeline model times a sound, the server model names it.

The server model hears a short cut around each moment the timeline model noticed. Sounds
that only the server model lists are added, at the time it says times `--time-factor`.
The published factor, 0.865, is for Realtime1-Mini-Thinker, whose times ran late by that
much on all five practice clips. For another model use 1 or measure it on the practice set.

Run `run.py --engine timeline --tests 4` and `run.py --engine server --tests 4` first.

usage: names.py [--url URL] [--model NAME] [--split test|dev] [--time-factor 1.0]
                [--server-run FILE] [--timeline-run FILE]
"""

import argparse
from pathlib import Path

from common import MOUTH, RUNS, SR, append_jsonl, load_items, read_clip, read_jsonl
from grade import listed_sounds
from run import open_engine

QUESTION = (
    "What sound is in this clip, apart from any speech? "
    "Name the sound and what makes it, in at most eight words."
)
# Seconds of the clip kept on each side of the moment.
AROUND = 0.3


def cuts(rows: list[dict], items: dict) -> list[tuple[str, dict, object]]:
    """(clip id, event, its audio) for every sound the timeline noticed."""
    out = []
    for row in rows:
        x = read_clip(items[row["id"]]["wav"][0])
        for event in row["events"]:
            if event["kind"] != "sfx" or MOUTH.search(event["what"]):
                continue
            start = max(0, int((event["start"] - AROUND) * SR))
            out.append((row["id"], event, x[start : int((event["end"] + AROUND) * SR)]))
    return out


def merge(named: list[tuple[float, str]], own_list: str, factor: float) -> list:
    """The timeline's moments with the server's names, plus sounds only the server lists."""
    found = list(named)
    for time, what in listed_sounds(own_list):
        time *= factor
        if all(abs(time - other) > 2 for other, _ in found):
            found.append((round(time, 1), what))
    return found


def parse_args() -> argparse.Namespace:
    options = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    options.add_argument("--url")
    options.add_argument("--model")
    options.add_argument("--split", default="test", choices=("test", "dev"))
    options.add_argument("--time-factor", type=float, default=1.0)
    options.add_argument("--server-run", type=Path)
    options.add_argument("--timeline-run", type=Path)
    args = options.parse_args()
    args.engine = "server"
    args.server_run = args.server_run or RUNS / f"server_{args.split}.jsonl"
    args.timeline_run = args.timeline_run or RUNS / f"timeline_{args.split}.jsonl"
    return args


def main() -> None:
    args = parse_args()
    items = load_items()
    timelines = [
        r for r in read_jsonl(args.timeline_run) if r["test"] == "4" and r["way"] == "timeline"
    ]
    lists = {
        r["id"]: r["text"]
        for r in read_jsonl(args.server_run)
        if r["test"] == "4" and r["way"] == "ask"
    }
    moments = cuts(timelines, items)
    with open_engine(args) as ear:
        names = ear.ask([QUESTION] * len(moments), [[audio] for *_, audio in moments], 40)
    rows = []
    for row in timelines:
        named = [
            (event["start"], name)
            for (clip, event, _), name in zip(moments, names, strict=True)
            if clip == row["id"]
        ]
        found = merge(named, lists.get(row["id"], ""), args.time_factor)
        rows.append({"id": row["id"], "test": "4", "way": "pair", "found": found})
    target = RUNS / f"pair_{args.split}.jsonl"
    target.unlink(missing_ok=True)
    append_jsonl(target, rows)
    print(f"{len(rows)} clips -> {target}")


if __name__ == "__main__":
    main()
