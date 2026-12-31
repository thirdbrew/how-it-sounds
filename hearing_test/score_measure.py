"""Test 4's silence and test 2's flatness by measurement alone, with no model.

Writes runs/silence.jsonl for score.py, and prints how far the pitch numbers of lively and
flattened recordings are apart.

usage: score_measure.py [--split test|dev]
"""

import argparse

import numpy as np
from common import CLIPS, RUNS, append_jsonl, load_items


def measure_silence(item: dict) -> dict:
    """Found = a silence of 2 s or more that starts and ends within 0.25 s of the real one."""
    from how_it_sounds.measure import silences

    gold = next(g for g in item["gold"] if g["what"] == "silence")
    long_ones = [s for s in silences(CLIPS / item["wav"][0]) if s[1] >= 2]
    found = any(
        abs(start - gold["at"]) <= 0.25 and abs(start + length - gold["at"] - 3) <= 0.25
        for start, length in long_ones
    )
    return {
        "id": item["id"],
        "test": "4",
        "split": item["split"],
        "way": "measure",
        "kind": None,
        "found": found,
        "extra": len(long_ones) - found,
    }


def pitch_spread(items: list[dict]) -> None:
    from how_it_sounds.measure import voice

    spread: dict[str, list[float]] = {"lively": [], "flat": []}
    for item in items:
        windows = voice(CLIPS / item["wav"][0])["windows"]
        values = [w["pitch_sd"] for w in windows]
        spread[item["gold"]].append(float(np.median(values)) if values else np.nan)
    for kind, values in spread.items():
        low, middle, high = np.nanmin(values), np.nanmedian(values), np.nanmax(values)
        print(f"pitch movement, {kind}: {low:.2f} / {middle:.2f} / {high:.2f} semitones")


def main() -> None:
    options = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    options.add_argument("--split", default="test", choices=("test", "dev"))
    split = options.parse_args().split
    items = [i for i in load_items().values() if i["split"] == split]
    rows = [measure_silence(i) for i in items if i["test"] == "4"]
    target = RUNS / "silence.jsonl"
    target.unlink(missing_ok=True)
    append_jsonl(target, rows)
    print(
        f"silence {sum(r['found'] for r in rows)}/{len(rows)} within 0.25 s, "
        f"{sum(r['extra'] for r in rows)} extra over 2 s -> {target}"
    )
    pitch_spread([i for i in items if i["test"] == "2single"])


if __name__ == "__main__":
    main()
