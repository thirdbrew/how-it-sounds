"""The second set of 20 recordings for tests 2 and 2 half (split "test2").

It was made after a bug in the runner spoiled the first test run: see PASS_MARKS.md. The
marks for tests 2 and 2 half count on this set. build_clips.py calls it.
"""

import random
from concurrent.futures import ProcessPoolExecutor

import audio
from librispeech import Speakers


def pair_items(split: str, name: str, files: dict) -> list[tuple[str, list[dict]]]:
    """A recording against its changed copy, in both orders."""
    out = []
    for kind, test in (("flat", "2"), ("half", "2half")):
        shared = {"test": test, "split": split}
        pair = [
            dict(
                **shared,
                id=f"{test}_{name}_A",
                wav=[files["orig"], files[kind]],
                gold="second",
            ),
            dict(
                **shared,
                id=f"{test}_{name}_B",
                wav=[files[kind], files["orig"]],
                gold="first",
            ),
        ]
        out.append((test, pair))
    return out


def second_set(speakers: Speakers, used_by_first_set: set[str]) -> list[dict]:
    """20 other recordings, from speakers the first set did not hear where possible."""
    used = set(used_by_first_set)
    draw = random.Random(2026)
    jobs: list = []
    for speaker in speakers.test[::-1] * 2:
        if len(jobs) == 20:
            break
        row = speakers.one(speaker, 7, 13, used=used, draw=draw)
        if row:
            jobs.append((f"more{len(jobs)}", speaker, audio.read(row["audio"]["bytes"])))
    with ProcessPoolExecutor(6) as pool:
        done = [result for result in pool.map(audio.pitch_pair, jobs) if result]
    items = []
    for name, _speaker, files in done:
        for _test, pair in pair_items("test2", name, files):
            items += pair
    return items
