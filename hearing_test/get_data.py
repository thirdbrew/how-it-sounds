"""Fetch the public datasets the hearing test needs. See DATA.md for their licences.

usage: get_data.py [all | ravdess | libri | esc50 | mustard | vox]
"""

import random
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import DATA, read_json, write_json

HUB = "https://huggingface.co/datasets/"
# Every file is pinned to one commit, so the clips come out the same for everyone.
RAVDESS = HUB + "birgermoell/ravdess/resolve/801611132d134432b0344b04c1545da4fdc93e17"
LIBRI = HUB + "openslr/librispeech_asr/resolve/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"
ESC50 = HUB + "ashraq/esc50/resolve/e3e2a63ffff66b9a9735524551e3818e96af03ee"
MUSTARD = (
    HUB + "DynamicSuperb/SarcasmDetection_Mustard/resolve/0e17424de42b825878bfdc015e8a749852dad585"
)
VOX = HUB + "IHP-Lab/VoxParadox/resolve/49e3119ff4ce73ad879ab8d8924f0b7a7532222e"


def fetch(url: str, target: Path, tries: int = 6) -> None:
    """Download one file, whole or not at all."""
    if target.exists() and target.stat().st_size > 1000:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    error: Exception | None = None
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "how-it-sounds"})
            with urllib.request.urlopen(request, timeout=60) as answer, partial.open("wb") as out:
                wanted = int(answer.headers.get("Content-Length") or 0)
                got = 0
                while chunk := answer.read(1 << 20):
                    out.write(chunk)
                    got += len(chunk)
            if wanted and got != wanted:
                raise OSError(f"short file: {got} of {wanted} bytes")
            partial.replace(target)
            return
        except OSError as problem:
            error = problem
            time.sleep(2 * attempt + 1)
    raise SystemExit(f"Could not download {url}: {error}")


def fetch_many(jobs: list[tuple[str, Path]], workers: int = 8) -> None:
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda job: fetch(*job), jobs))


def ravdess() -> None:
    """Both statements of neutral, happy, sad and angry, from all 24 actors."""
    jobs = []
    for actor in range(1, 25):
        for emotion in ("01", "03", "04", "05"):
            for intensity in ("01", "02"):
                if emotion == "01" and intensity == "02":
                    continue  # neutral has no strong version
                for statement in ("01", "02"):
                    name = f"03-01-{emotion}-{intensity}-{statement}-01-{actor:02d}.wav"
                    jobs.append((f"{RAVDESS}/Actor_{actor:02d}/{name}", DATA / "ravdess" / name))
    fetch_many(jobs)


def libri() -> None:
    fetch(f"{LIBRI}/clean/test/0000.parquet", DATA / "libri" / "test.parquet")


def esc50() -> None:
    names = (
        "train-00000-of-00002-2f1ab7b824ec751f.parquet",
        "train-00001-of-00002-27425e5c1846b494.parquet",
    )
    fetch_many([(f"{ESC50}/data/{name}", DATA / "esc50" / name) for name in names], 2)


def mustard() -> None:
    name = "test-00000-of-00001-63805acfd9334e76.parquet"
    fetch(f"{MUSTARD}/data/{name}", DATA / "mustard" / "test.parquet")


def vox() -> None:
    """20 test and 6 practice questions from each VoxParadox task, by a fixed draw."""
    listing = DATA / "vox" / "voxparadox.json"
    fetch(f"{VOX}/voxparadox.json", listing)
    rows = read_json(listing)
    draw = random.Random(20261225)
    picked: dict[str, list[dict]] = {"test": [], "dev": []}
    for task in sorted({row["task_name"] for row in rows}):
        chosen = draw.sample([row for row in rows if row["task_name"] == task], 26)
        picked["test"] += chosen[:20]
        picked["dev"] += chosen[20:]
    write_json(DATA / "vox" / "sample.json", picked)
    wanted = picked["test"] + picked["dev"]
    fetch_many([(f"{VOX}/{row['audio_path']}", DATA / "vox" / row["audio_path"]) for row in wanted])


SETS = {"ravdess": ravdess, "libri": libri, "esc50": esc50, "mustard": mustard, "vox": vox}


def main() -> None:
    wanted = sys.argv[1:] or ["all"]
    if "all" in wanted:
        wanted = list(SETS)
    unknown = [name for name in wanted if name not in SETS]
    if unknown:
        raise SystemExit(__doc__)
    for name in wanted:
        SETS[name]()
        print(name, "done", flush=True)


if __name__ == "__main__":
    main()
