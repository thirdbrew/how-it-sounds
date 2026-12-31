"""Fetch the first 4 MB of the 32 music tracks listed in tracks.json.

The music is by Kevin MacLeod (incompetech.com), CC BY 4.0.

How the list was made, once: from the composer's own track list, 8 tracks for each of four
moods, drawn at random (seed 20261225) among tracks of 75 seconds or more without voices
whose feel tags fit the mood:
  happy       Bright and Bouncy, none of the dark or tense tags
  scary       Dark, with Eerie or Unnerving, nothing cheerful, calm or driving
  calm        Calming and Relaxed, nothing dark, tense, bouncy or driving
  aggressive  Aggressive, with Driving, Action or Intense, nothing calm, eerie or humorous
The list is frozen here because the composer's list changes over time.

usage: get_music.py
"""

import argparse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from common import DATA, HERE, read_json, write_json


def fetch_start(track: dict) -> None:
    target = DATA / "music" / track["file"]
    if target.exists():
        return
    headers = {"User-Agent": "how-it-sounds", "Range": "bytes=0-4000000"}
    request = urllib.request.Request(track["url"], headers=headers)
    with urllib.request.urlopen(request, timeout=50) as answer:
        data = answer.read()
    target.write_bytes(data)


def main() -> None:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    tracks = read_json(HERE / "tracks.json")
    (DATA / "music").mkdir(parents=True, exist_ok=True)
    write_json(DATA / "music.json", tracks)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch_start, tracks))
    size = sum(path.stat().st_size for path in (DATA / "music").iterdir())
    print(f"music done, {size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
