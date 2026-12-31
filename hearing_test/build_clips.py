"""Make every test clip and the list of trials: clips/*.wav (16 kHz mono) and clips/items.json.

Fixed random seeds, so a second run gives the same clips. The order of the random draws
matters: moving a step changes every clip after it.

Test 2b needs the macOS `say` command for the computer voices and is left out without it.
The last step separates voice from music for the mood-under-speech test with demucs.

usage: build_clips.py [--no-stems]
"""

import argparse
import platform
import random
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import audio
import more_pairs
import numpy as np
import pyarrow.parquet as pq
from common import CLIPS, DATA, ITEMS, SR, STEMS, read_json, write_json
from librispeech import Speakers

EMOTIONS = {"01": "neutral", "03": "happy", "04": "sad", "05": "angry"}
# The macOS voices that played the computer in test 2b.
VOICES = [
    "Daniel",
    "Eddy (English (US))",
    "Flo (English (UK))",
    "Fred",
    "Junior",
    "Karen",
    "Kathy",
    "Moira",
    "Ralph",
    "Reed (English (US))",
    "Rishi",
    "Samantha",
    "Sandy (English (US))",
    "Shelley (English (UK))",
    "Tara",
    "Tessa",
    "Rocko (English (UK))",
    "Grandpa (English (US))",
    "Aman",
    "Grandma (English (US))",
    "Albert",
    "Flo (English (US))",
    "Reed (English (UK))",
    "Sandy (English (UK))",
    "Eddy (English (UK))",
]


def emotion_clips(items: list[dict]) -> None:
    """Tests 1 and 1b, from RAVDESS. Actors 1 to 4 are the practice set."""
    for actor in range(1, 25):
        split = "dev" if actor <= 4 else "test"
        for code, label in EMOTIONS.items():
            statement = f"{(actor + int(code)) % 2 + 1:02d}"
            intensity = "01" if code == "01" else "02"
            source = f"03-01-{code}-{intensity}-{statement}-01-{actor:02d}.wav"
            name = f"emo_{actor}_{label}"
            clip = audio.save(name, audio.read(DATA / "ravdess" / source))
            items.append({"test": "1", "split": split, "id": name, "wav": [clip], "gold": label})
        for code in ("03", "05"):
            label = EMOTIONS[code]
            statement = f"{(actor + int(code)) % 2 + 1:02d}"
            clips = {}
            for strength, intensity in (("normal", "01"), ("strong", "02")):
                source = f"03-01-{code}-{intensity}-{statement}-01-{actor:02d}.wav"
                wav = audio.level(audio.read(DATA / "ravdess" / source), -26)
                clips[strength] = audio.save(f"en_{actor}_{label}_{strength}", wav)
            strong_first = (actor + int(code) // 2) % 2 == 0
            order = ("strong", "normal") if strong_first else ("normal", "strong")
            items.append(
                {
                    "test": "1b",
                    "split": split,
                    "id": f"en_{actor}_{label}",
                    "wav": [clips[strength] for strength in order],
                    "gold": "first" if strong_first else "second",
                }
            )


def plan_speech(speakers: Speakers, counts: dict, shortest: float, longest: float, rounds: int = 3):
    """(split, number, recording) for each split, taking one recording per speaker in turn."""
    for split, wanted in counts.items():
        found = 0
        for speaker in (speakers.dev if split == "dev" else speakers.test) * rounds:
            if found == wanted:
                break
            row = speakers.one(speaker, shortest, longest)
            if row:
                yield split, found, speaker, row
                found += 1


def pitch_clips(items: list[dict], speakers: Speakers) -> None:
    """Tests 2, 2 half and 2 single: the same recording with its pitch movement changed."""
    jobs = [
        (f"{split}{number}", speaker, audio.read(row["audio"]["bytes"]))
        for split, number, speaker, row in plan_speech(speakers, {"dev": 6, "test": 20}, 7, 13)
    ]
    used_by_first_set = set(speakers.used)
    with ProcessPoolExecutor(8) as pool:
        done = [result for result in pool.map(audio.pitch_pair, jobs) if result]
    for name, _speaker, files in done:
        split = "dev" if name.startswith("dev") else "test"
        for _test, pair in more_pairs.pair_items(split, name, files):
            items += pair
        for tag, gold in (("orig", "lively"), ("flat", "flat")):
            items.append(
                {
                    "test": "2single",
                    "split": split,
                    "id": f"single_{name}_{tag}",
                    "wav": [files[tag]],
                    "gold": gold,
                }
            )
    items += more_pairs.second_set(speakers, used_by_first_set)


def say(numbered: tuple[int, tuple]) -> Path:
    """One sentence read by one of the macOS voices."""
    number, (_split, _position, _speaker, row) = numbered
    target = Path(tempfile.mkdtemp()) / "said.aiff"
    text = row["text"].lower()
    command = ["say", "-o", str(target), text]
    voice = VOICES[number % len(VOICES)]
    try:
        subprocess.run([*command, "-v", voice], check=True, timeout=90)
    except subprocess.CalledProcessError:
        print(f"voice {voice!r} is not installed, using the default voice", file=sys.stderr)
        subprocess.run(command, check=True, timeout=90)
    return target


def robot_clips(items: list[dict], speakers: Speakers, noise: np.random.Generator) -> None:
    """Test 2b: a person and a computer saying the same words, one clip at a time."""
    plan = list(plan_speech(speakers, {"dev": 5, "test": 20}, 5, 9))
    if not shutil.which("say"):
        print("No `say` command (macOS only): test 2b is left out.", file=sys.stderr)
        return
    with ThreadPoolExecutor(6) as pool:
        spoken = list(pool.map(say, enumerate(plan)))

    def with_floor(x: np.ndarray) -> np.ndarray:
        # The same faint noise under both, so that digital silence cannot give the computer away.
        return x + noise.standard_normal(len(x)) * 10 ** (-70 / 20)

    for number, ((split, position, _speaker, row), path) in enumerate(
        zip(plan, spoken, strict=True)
    ):
        person = audio.level(audio.read(row["audio"]["bytes"]), -23)
        computer = audio.level(audio.read(path), -23)
        shutil.rmtree(path.parent)
        stem = f"rob_{split}{position}"
        voice = VOICES[number % len(VOICES)]
        clip = audio.save(f"{stem}_human", with_floor(person))
        items.append(
            {"test": "2b", "split": split, "id": f"{stem}_human", "wav": [clip], "gold": "person"}
        )
        clip = audio.save(f"{stem}_computer", with_floor(computer))
        items.append(
            {
                "test": "2b",
                "split": split,
                "id": f"{stem}_{voice}",
                "wav": [clip],
                "gold": "computer",
                "voice": voice,
            }
        )


def music_piece(track: dict, start: float, duration: float) -> np.ndarray:
    return audio.decode(DATA / "music" / track["file"], start, duration)


def under(voice: np.ndarray, music: np.ndarray, below_db: float) -> np.ndarray:
    """Mix music a fixed number of dB below speech that sits at -23 dB."""
    return voice + music * 10 ** ((-23 - below_db - audio.rms_db(music)) / 20)


def fitted_music(track: dict, start: float, length: int) -> np.ndarray:
    music = music_piece(track, start, length / SR + 0.1)[:length]
    return np.pad(music, (0, length - len(music)))


def mood_clips(items: list[dict], speakers: Speakers, tracks: list[dict]) -> None:
    """Test 3b: each track alone, and 16 dB under speech."""
    for track in tracks:
        split, short = track["split"], track["file"][:-4]
        piece = music_piece(track, 20, 15)
        clip = audio.save(f"mood_{short}", piece * 10 ** ((-23 - audio.rms_db(piece)) / 20))
        shared = {"split": split, "gold": track["mood"], "title": track["title"]}
        items.append(dict(test="3bAlone", id=f"mood_{short}", wav=[clip], **shared))
        row = None
        while row is None:
            speaker = speakers.draw.choice(speakers.dev if split == "dev" else speakers.test)
            row = speakers.one(speaker, 13, 17)
        voice = audio.level(audio.read(row["audio"]["bytes"]), -23)
        mixed = under(voice, fitted_music(track, 20, len(voice)), 16)
        clip = audio.save(f"moodu_{short}", mixed)
        items.append(dict(test="3bUnder", id=f"moodu_{short}", wav=[clip], **shared))


def music_clips(items: list[dict], speakers: Speakers, tracks: list[dict]) -> None:
    """Test 3: the same speech with no music and with music 10, 16 and 22 dB below."""
    by_split = {s: [t for t in tracks if t["split"] == s] for s in ("dev", "test")}
    for split, position, _speaker, row in plan_speech(speakers, {"dev": 5, "test": 20}, 12, 18):
        voice = audio.level(audio.read(row["audio"]["bytes"]), -23)
        track = by_split[split][(position * 5 + 1) % len(by_split[split])]
        music = fitted_music(track, 40, len(voice))
        for db in (None, 10, 16, 22):
            mixed = voice if db is None else under(voice, music, db)
            name = f"mus_{split}{position}_{db}"
            items.append(
                {
                    "test": "3",
                    "split": split,
                    "id": name,
                    "wav": [audio.save(name, mixed)],
                    "gold": "no" if db is None else "yes",
                    "db": db,
                    "title": track["title"],
                }
            )


def sound_pools(draw: random.Random) -> dict:
    """Laughs and door sounds from ESC-50. Fold 1 is for practice, folds 2 to 5 for the test."""
    parts = sorted((DATA / "esc50").glob("train-*.parquet"))
    rows = [row for part in parts for row in pq.read_table(part).to_pylist()]
    pools = {}
    for label, categories in (
        ("laugh", ["laughing"]),
        ("door", ["door_wood_knock", "door_wood_creaks"]),
    ):
        for split, folds in (("dev", (1,)), ("test", (2, 3, 4, 5))):
            found = [
                (row["category"], audio.trim_sound(audio.read(row["audio"]["bytes"]), 3.0))
                for row in rows
                if row["category"] in categories and row["fold"] in folds
            ]
            found = [(c, x) for c, x in found if x is not None and len(x) > 0.35 * SR]
            draw.shuffle(found)
            pools[label, split] = found
    return pools


def event_clip(
    speech: list[np.ndarray],
    sounds: dict,
    slots: list[str],
    over: bool,
    noise: np.random.Generator,
) -> tuple[np.ndarray, list[dict]]:
    """Join four pieces of speech with a laugh, a door and 3 s of silence at the joins."""

    def room(duration: float) -> np.ndarray:
        return noise.standard_normal(int(duration * SR)) * 1e-4

    out = speech[0]
    events = []
    for slot, following in zip(slots, speech[1:], strict=True):
        if slot == "silence":
            events.append((slot, len(out) / SR, 3.0))
            out = np.r_[out, np.zeros(3 * SR), following]
            continue
        sound = sounds[slot]
        if over:  # laid over the speech, starting 1.5 s before the join
            at = len(out) - int(1.5 * SR)
            out = np.r_[out, room(0.25), following]
            out[at : at + len(sound)] += sound[: len(out) - at]
        else:
            out = np.r_[out, room(0.3)]
            at = len(out)
            out = np.r_[out, sound, room(0.3), following]
        events.append((slot, at / SR, len(sound) / SR))
    gold = [{"what": w, "at": round(a, 2), "secs": round(s, 2)} for w, a, s in events]
    return out, gold


def event_clips(items: list[dict], speakers: Speakers, noise: np.random.Generator) -> None:
    """Test 4: known sounds at known times."""
    pools = sound_pools(speakers.draw)
    for split, wanted in (("dev", 5), ("test", 24)):
        made = 0
        for speaker in (speakers.dev if split == "dev" else speakers.test) * 4:
            if made == wanted:
                break
            rows = [speakers.one(speaker, 4, 9) for _ in range(4)]
            if any(row is None for row in rows):
                continue
            speech = [
                audio.level(audio.trim_edges(audio.read(row["audio"]["bytes"])), -23)
                for row in rows
            ]
            _, laugh = pools["laugh", split][made % len(pools["laugh", split])]
            door_kind, door = pools["door", split][made % len(pools["door", split])]
            sounds = {"laugh": audio.level(laugh, -23), "door": audio.level(door, -23)}
            slots = ["laugh", "door", "silence"]
            speakers.draw.shuffle(slots)
            over = made % 2 == 1
            out, gold = event_clip(speech, sounds, slots, over, noise)
            name = f"ev_{split}{made}"
            items.append(
                {
                    "test": "4",
                    "split": split,
                    "id": name,
                    "wav": [audio.save(name, out)],
                    "gold": gold,
                    "over": over,
                    "door": door_kind,
                    "secs": round(len(out) / SR, 1),
                }
            )
            made += 1


def clean_clips(items: list[dict], speakers: Speakers) -> None:
    """Test 5: speech with nothing added, one unbroken recording each."""
    plan = plan_speech(speakers, {"dev": 6, "test": 30}, 18, 32, rounds=5)
    for split, position, _speaker, row in plan:
        name = f"clean_{split}{position}"
        clip = audio.save(name, audio.level(audio.read(row["audio"]["bytes"]), -23))
        items.append({"test": "5", "split": split, "id": name, "wav": [clip], "gold": "nothing"})


def vox_clips(items: list[dict]) -> None:
    """Test 6, from the questions get_data.py drew."""
    for split, rows in read_json(DATA / "vox" / "sample.json").items():
        for row in rows:
            choices = [row[f"choice_{letter}"] for letter in "abcd"]
            clip = audio.save(row["id"], audio.read(DATA / "vox" / row["audio_path"]))
            items.append(
                {
                    "test": "6",
                    "split": split,
                    "id": row["id"],
                    "wav": [clip],
                    "q": row["question"],
                    "choices": [c for c in choices if c not in ("null", None, "")],
                    "gold": row["answer_gt"],
                    "bait": row["adversarial_labels"],
                    "task": row["task_name"],
                }
            )


def sarcasm_clips(items: list[dict], draw: random.Random) -> None:
    """Test 7, from MUStARD: half sarcastic, half sincere."""
    rows = pq.read_table(DATA / "mustard" / "test.parquet").to_pylist()
    draw.shuffle(rows)
    sarcastic = [row for row in rows if row["label"]]
    sincere = [row for row in rows if not row["label"]]
    for split, first, last in (("dev", 0, 12), ("test", 12, 72)):
        for row in sarcastic[first:last] + sincere[first:last]:
            name = "sar_" + row["file"][:-4]
            items.append(
                {
                    "test": "7",
                    "split": split,
                    "id": name,
                    "wav": [audio.save(name, audio.read(row["audio"]["bytes"]))],
                    "gold": "sarcastic" if row["label"] else "sincere",
                    "text": row["utterance"],  # stays on your machine, for the words-only control
                    "show": row["show"],
                }
            )


def separate_voices(items: list[dict]) -> None:
    """Take the voice out of the mood-under-speech clips, for the second way of asking."""
    clips = [str(CLIPS / i["wav"][0]) for i in items if i["test"] == "3bUnder"]
    on_apple = sys.platform == "darwin" and platform.machine() == "arm64"
    command = [sys.executable, "-m", "demucs", "--two-stems", "vocals", "-n", "htdemucs"]
    command += ["-d", "mps"] if on_apple else []
    command += ["-o", str(STEMS), *clips]
    subprocess.run(command, check=True)


def main() -> None:
    options = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    options.add_argument("--no-stems", action="store_true", help="skip the demucs step")
    args = options.parse_args()
    CLIPS.mkdir(parents=True, exist_ok=True)

    items: list[dict] = []
    draw = random.Random(7)
    noise = np.random.default_rng(7)
    emotion_clips(items)
    speakers = Speakers(draw)
    pitch_clips(items, speakers)
    robot_clips(items, speakers, noise)
    tracks = read_json(DATA / "music.json")
    mood_clips(items, speakers, tracks)
    music_clips(items, speakers, tracks)
    event_clips(items, speakers, noise)
    clean_clips(items, speakers)
    vox_clips(items)
    sarcasm_clips(items, draw)
    write_json(ITEMS, items)
    for (test, split), count in sorted(Counter((i["test"], i["split"]) for i in items).items()):
        print(f"test {test:8} {split:6} {count}")
    if not args.no_stems:
        separate_voices(items)


if __name__ == "__main__":
    main()
