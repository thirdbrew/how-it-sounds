"""The numbers: pauses, pitch, pace, loudness and what lies under the voice. Measured, not heard.

There are two sets on purpose. `voice`, `flat_spots`, `silences` and the rest say *where* something
happens. `overall` gives whole-recording figures with fixed settings, the same ones used on the
comparison group of videos, so its pitch figure can be held against theirs. The two use slightly
different thresholds; do not merge them without measuring the comparison group again.
"""

from __future__ import annotations

import itertools
import re
import shutil
import subprocess
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from how_it_sounds import HowItSoundsError, files, programs

# Pitch movement, in semitones, across 39 YouTube videos measured with `overall_pitch`:
# the 10th percentile, the middle and the 90th.
COMPARISON = {"n": 39, "low": 2.74, "mid": 3.62, "high": 4.14}

PITCH_FLOOR_HZ = 65
PITCH_CEILING_HZ = 400


def split_voice(wav: Path, out: Path) -> tuple[Path, Path]:
    """demucs: the voice in one file, everything else in the other.

    demucs writes straight into its output folder. So it gets a folder of its own, which is renamed
    once both files are whole: a run that was stopped halfway leaves nothing that looks finished.
    """
    stems = Path(out) / "stems"
    folder = stems / "htdemucs" / Path(wav).stem
    if not stems.exists():
        unfinished = Path(out) / "stems.part"
        shutil.rmtree(unfinished, ignore_errors=True)
        run_demucs(wav, unfinished)
        unfinished.rename(stems)
    return folder / "vocals.wav", folder / "no_vocals.wav"


def run_demucs(wav: Path, out: Path) -> None:
    from how_it_sounds.words import apple_silicon

    command = [sys.executable, "-P", "-m", "demucs", "--two-stems", "vocals", "-n", "htdemucs"]
    if apple_silicon():
        command += ["-d", "mps"]  # elsewhere demucs picks CUDA if there is one, else the CPU
    command += ["-o", str(out), str(wav)]
    environment = {**programs.environment(), "PYTORCH_ENABLE_MPS_FALLBACK": "1"}
    environment["HF_HUB_DISABLE_TELEMETRY"] = "1"
    result = subprocess.run(
        command,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        errors="replace",
        env=environment,
        **files.PRIVATE,
    )
    if result.returncode:
        raise HowItSoundsError("demucs failed: " + result.stderr[-400:])


def read_mono(path: Path) -> tuple[np.ndarray, int]:
    import soundfile as sf

    samples, rate = sf.read(str(path))
    if samples.ndim > 1:
        samples = samples.mean(1)
    return samples, rate


def mean_squares(samples: np.ndarray, size: int) -> np.ndarray:
    """The mean square of each whole frame of `size` samples."""
    count = len(samples) // size
    return (samples[: count * size].reshape(count, size) ** 2).mean(1)


def frame_db(samples: np.ndarray, rate: int, step: float = 0.02) -> np.ndarray:
    return 10 * np.log10(mean_squares(samples, int(rate * step)) + 1e-12)


def runs(mask: np.ndarray) -> np.ndarray:
    """[(first, one past last)] for every unbroken stretch where the mask is true."""
    return np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0])).reshape(-1, 2)


def semitones(frequencies: np.ndarray) -> np.ndarray:
    """Semitones above 100 Hz, with NaN where there is no pitch."""
    return np.where(frequencies > 0, 12 * np.log2(np.maximum(frequencies, 1) / 100), np.nan)


def pitch_track(sound, **settings) -> np.ndarray:
    """Praat's pitch every 10 ms in Hz, 0 where unvoiced."""
    pitch = sound.resample(16000).to_pitch_ac(
        time_step=0.01,
        pitch_floor=PITCH_FLOOR_HZ,
        pitch_ceiling=PITCH_CEILING_HZ,
        **settings,
    )
    return pitch.selected_array["frequency"]


def active_db(samples: np.ndarray) -> float:
    """Level of the loud parts only (frames within 30 dB of the loudest), in dB.

    Quiet stretches would otherwise make a clip with pauses come out too loud. The hearing test
    set the level of its clips with this function.
    """
    energy = mean_squares(samples, 320) + 1e-12  # 20 ms at 16 kHz
    db = 10 * np.log10(energy)
    return 10 * np.log10(energy[db > np.percentile(db, 98) - 30].mean())


def level(samples: np.ndarray, db: float) -> np.ndarray:
    """The samples with their loud parts at `db`."""
    return samples * 10 ** ((db - active_db(samples)) / 20)


# ---------- is there a voice at all ----------

# Every threshold below hangs on the loudest twentieth of the voice file. That is right for a
# recording of someone talking. Without this check a file with no voice, or with a few words in a
# long quiet, would have its hiss measured as speech.
#
# The limits were set on 8 minutes of music with no voice in it. There the splitter left one half
# second within 6 dB of the mix, and 0.5% within 10 dB.
FAINT = -60  # dB; a voice under this is not one
CLEAR = 6  # dB; two half seconds this close to the whole mix are enough for a voice
NEAR = 10  # dB; a half second this close counts as voice, and so do STEADY of them with no better
STEADY = 10
FEW = 0.1  # with voice in less than this share, the loudest twentieth may miss it
SILENT = -80  # dB; under this nothing plays


@dataclass(frozen=True)
class Voice:
    """kind: "none", "sparse" (a few words in a long recording) or "normal"."""

    kind: str
    blocks: np.ndarray  # per half second, whether a voice is there


def find_voice(voice_file: Path, rest_file: Path) -> Voice:
    """Whether the voice file holds a voice, or only what the splitter left behind."""
    speech, rate = read_mono(voice_file)
    rest, _ = read_mono(rest_file)
    speech, rest = frame_db(speech, rate, 0.5), frame_db(rest, rate, 0.5)
    count = min(len(speech), len(rest))
    speech, rest = speech[:count], rest[:count]
    mix = 10 * np.log10(10 ** (speech / 10) + 10 ** (rest / 10))
    blocks = (speech > FAINT) & (speech > mix - NEAR)
    clear = blocks & (speech > mix - CLEAR)
    buried = blocks.sum() >= STEADY and blocks.mean() >= 0.02  # under loud music all the way
    if clear.sum() < 2 and not buried:
        return Voice("none", np.zeros(count, bool))
    return Voice("sparse" if blocks.mean() < FEW else "normal", blocks)


def keep_voice(voice_file: Path, found: Voice, out: Path) -> Path:
    """A copy of the voice file with digital silence everywhere but at the voice."""
    import soundfile as sf

    samples, rate = read_mono(voice_file)
    wide = np.convolve(found.blocks, np.ones(3), "same") > 0  # half a second more on each side
    keep = np.repeat(wide, rate // 2)
    keep = np.pad(keep, (0, max(0, len(samples) - len(keep))))[: len(samples)]
    sf.write(str(out), samples * keep, rate, subtype="FLOAT")
    return out


def loud_level(db: np.ndarray, sparse: bool = False) -> float:
    """The level only the loudest twentieth exceeds. With a sparse voice, of the voice alone."""
    if sparse and (db > FAINT).any():
        db = db[db > FAINT]
    return np.percentile(db, 95)


# ---------- where things happen ----------


def voice(path: Path, sparse: bool = False) -> dict:
    """Pauses, phrases, pitch movement and loudness of the voice alone, each with its time."""
    import parselmouth

    samples, rate = read_mono(path)
    db = frame_db(samples, rate)
    reference = loud_level(db, sparse)
    total = len(db) * 0.02
    phrases = phrases_of(db > reference - 28)
    pauses = [
        (round(before[1], 2), round(after[0] - before[1], 2))
        for before, after in itertools.pairwise(phrases)
        if after[0] - before[1] >= 0.5
    ]
    sound = parselmouth.Sound(samples, rate)
    pitch = semitones(pitch_track(sound, voicing_threshold=0.6, octave_jump_cost=0.7))
    middle = np.nanmedian(pitch) if np.isfinite(pitch).any() else np.nan
    return {
        "seconds": round(total, 1),
        "phrases": [(round(a, 2), round(b, 2)) for a, b in phrases],
        "pauses": pauses,
        "windows": pitch_windows(pitch, db, reference, middle, total),
        "median_hz": round(float(100 * 2 ** (middle / 12)), 0) if np.isfinite(middle) else None,
    }


def phrases_of(sounding: np.ndarray) -> list[tuple[float, float]]:
    """Join holes under 0.25 s in 20 ms frames and drop blips under 0.12 s."""
    joined: list[list[int]] = []
    for first, end in runs(sounding):
        if joined and first - joined[-1][1] < 12:
            joined[-1][1] = end
        else:
            joined.append([first, end])
    return [(a * 0.02, b * 0.02) for a, b in joined if b - a >= 6]


def pitch_windows(
    pitch: np.ndarray, db: np.ndarray, reference: float, middle: float, total: float
) -> list[dict]:
    """Pitch movement and level in 10 s windows, every 5 s."""
    windows = []
    for start in np.arange(0, max(0.01, total - 4), 5.0):
        values = pitch[int(start * 100) : int((start + 10) * 100)]
        values = values[np.isfinite(values)]
        values = values[np.abs(values - middle) < 12]
        if len(values) < 150:  # under 1.5 s of voiced sound says nothing
            continue
        values = values[np.abs(values - np.median(values)) < 9]
        levels = db[int(start / 0.02) : int((start + 10) / 0.02)]
        levels = levels[levels > reference - 28]
        windows.append(
            {
                "start": round(float(start), 1),
                "end": round(min(total, float(start) + 10), 1),
                "pitch_sd": round(float(values.std()), 2),
                "level": round(float(10 * np.log10((10 ** (levels / 10)).mean()) - reference), 1),
            }
        )
    return windows


def flat_spots(windows: list[dict], limit: float = 1.7) -> list[dict]:
    """Stretches where the pitch moves under `limit` semitones, or far less than usual."""
    if not windows:
        return []
    middle = np.median([window["pitch_sd"] for window in windows])
    spots: list[dict] = []
    for window in windows:
        if not (window["pitch_sd"] < limit or window["pitch_sd"] < 0.6 * middle):
            continue
        if spots and window["start"] <= spots[-1]["end"]:
            spots[-1]["end"] = window["end"]
            spots[-1]["pitch_sd"] = min(spots[-1]["pitch_sd"], window["pitch_sd"])
        else:
            spots.append({key: window[key] for key in ("start", "end", "pitch_sd")})
    return spots


def silences(
    path: Path, floor: float = -55, least: float = 1.0, reference: float | None = None
) -> list[tuple[float, float]]:
    """(start, length) where nothing at all plays: the whole mix, not only the voice.

    `reference` is the level of the loud parts, for a recording that is quiet nearly throughout.
    """
    samples, rate = read_mono(path)
    db = frame_db(samples, rate)
    if reference is None:
        reference = np.percentile(db, 95)
    quiet = db < max(SILENT, min(reference - 38, floor + max(0, reference + 20)))
    return [
        (round(a * 0.02, 2), round((b - a) * 0.02, 2))
        for a, b in runs(quiet)
        if (b - a) * 0.02 >= least
    ]


def loudness(path: Path) -> dict:
    """Integrated loudness and loudness range, as ffmpeg's ebur128 filter reports them."""
    command = ["ffmpeg", "-hide_banner", "-nostats", "-i", str(path)]
    command += ["-af", "ebur128", "-f", "null", "-"]
    log = subprocess.run(
        command,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        errors="replace",
        env=programs.environment(),
    ).stderr
    integrated = re.findall(r"I:\s+(-?[\d.]+) LUFS", log)
    spread = re.findall(r"LRA:\s+([\d.]+) LU", log)
    return {
        "lufs": float(integrated[-1]) if integrated else None,
        "range_lu": float(spread[-1]) if spread else None,
    }


def under(
    voice_file: Path, rest_file: Path, sparse: bool = False
) -> tuple[np.ndarray, np.ndarray, float]:
    """Voice and everything else, in dB per half second next to the middle talking level.

    The third value is that talking level itself.
    """
    speech, rate = read_mono(voice_file)
    rest, _ = read_mono(rest_file)
    speech, rest = frame_db(speech, rate, 0.5), frame_db(rest, rate, 0.5)
    count = min(len(speech), len(rest))
    speech, rest = speech[:count], rest[:count]
    talking = speech > loud_level(speech, sparse) - 28
    reference = np.median(speech[talking]) if talking.any() else -23.0
    return speech - reference, rest - reference, reference


def drops(rest_db: np.ndarray, start: float, end: float, least: float = 1.5) -> list[tuple]:
    """Where the sound under the voice falls away for a moment inside start..end (seconds)."""
    first, last = int(start * 2), int(end * 2)
    middle = np.median(rest_db[first:last]) if last > first else -99
    if last - first < 16 or middle < -35:
        return []
    return [
        (round(start + a * 0.5, 1), round(start + b * 0.5, 1))
        for a, b in runs(rest_db[first:last] < middle - 14)
        if (b - a) * 0.5 >= least and a > 0 and first + b < last
    ]


def bursts(rest_file: Path, known: list, reference: float, jump: float = 16) -> list[tuple]:
    """Short sounds outside the voice that stick out of what is around them.

    `known` holds the (start, end) of sounds already named, which are left out.
    Returns [(time, dB next to the voice)].
    """
    samples, rate = read_mono(rest_file)
    db = frame_db(samples, rate, 0.05) - reference
    found: list[tuple] = []
    for k in range(1, len(db) - 1):
        if db[k] < -16 or db[k] < db[k - 1] or db[k] < db[k + 1]:
            continue
        if db[k] - np.median(db[max(0, k - 40) : k + 41]) < jump:
            continue
        time = k * 0.05
        if any(start - 0.7 <= time <= end + 0.7 for start, end in known):
            continue
        entry = (round(time, 1), round(float(db[k]), 1))
        if found and time - found[-1][0] < 1:
            if db[k] > found[-1][1]:
                found[-1] = entry
        else:
            found.append(entry)
    return found


# ---------- whole-recording figures ----------


def overall(
    voice_file: Path, rest_file: Path, words: list, name: str = "clip", sparse: bool = False
) -> dict:
    """Voice, pitch and bed figures for one recording. A part that cannot be measured is listed."""
    # Whisper's times are cut to whole milliseconds, as caption files store them.
    words = [(int(start * 1000) / 1000, text.strip()) for start, _, text in words if text.strip()]
    parts = {
        "voice": lambda: overall_voice(voice_file, rest_file, words, sparse),
        "pitch": lambda: overall_pitch(voice_file),
        "bed": lambda: bed_lines(voice_file, rest_file, words, name, sparse),
    }
    found: dict = {}
    for part, measure_it in parts.items():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # medians of nothing
                found[part] = measure_it()
        except Exception as error:  # a silent or very odd recording must not lose the report
            found.setdefault("errors", []).append(f"{part}: {error}"[:200])
    return found


def number(value, digits: int | None = None):
    """A rounded float for JSON, or None where there is nothing to measure."""
    if value is None or not np.isfinite(value):
        return None
    return round(float(value), digits) if digits is not None else round(float(value))


def overall_voice(
    voice_file: Path, rest_file: Path | None, words: list, sparse: bool = False
) -> dict:
    """Talking share, pitch movement, pauses, pace and the level under the voice."""
    import parselmouth

    samples, rate = read_mono(voice_file)
    size = int(rate * 0.02)
    db = 20 * np.log10(np.sqrt(mean_squares(samples, size)) + 1e-9)
    frames = len(db)
    reference = loud_level(db, sparse)
    on = db > reference - 28
    close = 6  # fill holes of up to 0.12 s on each side
    on = np.array([on[max(0, a - close) : a + close + 1].any() for a in range(frames)])
    spans = runs(on) * 0.02
    spans = spans[(spans[:, 1] - spans[:, 0]) > 0.3]
    lengths = spans[:, 1] - spans[:, 0]
    gaps = spans[1:, 0] - spans[:-1, 1] + 0.24  # undo the hole closing
    talking = lengths.sum() - 0.24 * len(spans)
    total = len(samples) / rate

    frequencies = pitch_track(parselmouth.Sound(samples, rate), voicing_threshold=0.55)
    middle = np.median(frequencies[frequencies > 0])
    spread = 12 * np.log2(frequencies[frequencies > 0] / middle)
    spread = spread[np.abs(spread) < 14]
    phrase_pitch, phrase_level = [], []
    for start, end in spans:
        voiced = frequencies[int(start * 100) : int(end * 100)]
        voiced = voiced[voiced > 0]
        if len(voiced) > 30:
            phrase_pitch.append(12 * np.log2(np.median(voiced) / middle))
        levels = db[int(start / 0.02) : int(end / 0.02)]
        levels = levels[levels > reference - 28]
        phrase_level.append(levels.mean() if len(levels) else np.nan)

    result = {
        "minutes": number(total / 60, 1),
        "talking_share": number(talking / total, 2),
        "pitch_sd": number(spread.std(), 2),
        "pitch_range_5_95": number(np.percentile(spread, 95) - np.percentile(spread, 5), 1),
        "phrase_pitch_sd": number(np.std(phrase_pitch), 2),
        "phrase_loud_sd": number(np.nanstd(phrase_level), 2),
        "pauses_per_min_half_s": number((gaps >= 0.5).sum() / total * 60, 1),
        "pauses_per_min_1s": number((gaps >= 1).sum() / total * 60, 1),
        "median_phrase_s": number(np.median(lengths), 1),
        "phrase_len_cv": number(np.std(lengths) / np.mean(lengths), 2),
    }
    if words:
        result.update(pace(words, spans, total))
    if rest_file:
        result.update(bed_levels(rest_file, db, on, size, total))
    return result


def pace(words: list, spans: np.ndarray, total: float) -> dict:
    """Words per minute of talking in 15 s blocks, and how much that swings."""
    times = np.array([time for time, _ in words])
    counts = np.array([len(text.split()) for _, text in words])
    blocks = []
    for start in np.arange(0, total - 15, 15):
        overlap = np.minimum(spans[:, 1], start + 15) - np.maximum(spans[:, 0], start)
        spoken = np.clip(overlap, 0, None).sum()
        if spoken > 7:
            blocks.append(counts[(times >= start) & (times < start + 15)].sum() / spoken * 60)
    return {
        "words_per_talking_min": number(np.median(blocks)) if blocks else None,
        "speed_swing": number(np.percentile(blocks, 90) - np.percentile(blocks, 10))
        if blocks
        else None,
    }


def bed_levels(
    rest_file: Path, voice_db: np.ndarray, on: np.ndarray, size: int, total: float
) -> dict:
    """How loud everything that is not voice is, next to the voice."""
    samples, _ = read_mono(rest_file)
    db = 20 * np.log10(np.sqrt(mean_squares(samples[: len(voice_db) * size], size)) + 1e-9)
    half = 25
    smooth = np.array(
        [np.median(db[max(0, a - half) : a + half + 1]) for a in range(0, len(voice_db), 10)]
    )
    talking = on[::10][: len(smooth)]
    voice_level = np.median(voice_db[on])
    quiet = smooth < voice_level - 38
    under_voice = smooth[talking & ~quiet]
    in_gaps = smooth[~talking & ~quiet]
    return {
        "bed_under_voice_db": number(np.median(under_voice) - voice_level, 1)
        if len(under_voice)
        else None,
        "bed_in_gaps_db": number(np.median(in_gaps) - voice_level, 1) if len(in_gaps) else None,
        "no_bed_share": number(quiet.mean(), 2),
        "bed_switches_per_min": number((np.diff(quiet.astype(int)) != 0).sum() / 2 / total * 60, 1),
        "total_quiet_share": number((quiet & ~talking).mean(), 3),
    }


def overall_pitch(voice_file: Path) -> dict | None:
    """How much the pitch moves inside 40 s windows of talking, in semitones.

    This is the figure that COMPARISON is made of. None when there is too little voice.
    """
    import parselmouth

    sound = parselmouth.Sound(str(voice_file))
    if sound.n_channels > 1:
        sound = sound.convert_to_mono()
    pitch = semitones(pitch_track(sound, voicing_threshold=0.6, octave_jump_cost=0.7))
    length = min(4000, len(pitch))
    spreads, ranges = [], []
    for start in range(0, len(pitch) - length + 1, 2000):
        window = pitch[start : start + length]
        voiced = np.isfinite(window)
        if voiced.sum() < length * 0.3:
            continue
        middle = np.nanmedian(window)
        window = window[voiced]
        window = window[np.abs(window - middle) < 9]  # drop octave slips
        spreads.append(window.std())
        ranges.append(np.percentile(window, 95) - np.percentile(window, 5))
    if not spreads:
        return None
    return {
        "windows": len(spreads),
        "sd": number(np.median(spreads), 2),
        "lo": number(np.percentile(spreads, 10), 2),
        "hi": number(np.percentile(spreads, 90), 2),
        "range": number(np.median(ranges), 1),
    }


def bed_lines(
    voice_file: Path, rest_file: Path, words: list, name: str, sparse: bool = False
) -> list[str]:
    """Where the sound under the voice drops out, swells, or carries a stretch with no words."""
    import soundfile as sf

    def levels(path: Path) -> np.ndarray:
        samples, rate = sf.read(str(path), always_2d=True)
        return 20 * np.log10(np.sqrt(mean_squares(samples.mean(1), rate // 2)) + 1e-6)

    speech, rest = levels(voice_file), levels(rest_file)
    reference = np.median(speech[speech > (FAINT if sparse else np.percentile(speech, 40))])
    speech, rest = speech - reference, rest - reference

    def clock(seconds: float) -> str:
        return f"{int(seconds // 60)}:{int(seconds % 60):02d}"

    def near(start: float, end: float) -> str:
        return " ".join(text for time, text in words if start <= time < end)[:170]

    def stretches(mask: np.ndarray, least: float) -> list[tuple]:
        return [(a * 0.5, b * 0.5) for a, b in runs(mask) if (b - a) * 0.5 >= least]

    lines = [
        f"{name}: levels in dB next to the middle talking level (0). "
        "bed = everything that is not voice (music, effects, room).",
        "minute map, bed level every 10 s: "
        + " ".join(
            f"{clock(k * 0.5)}={np.median(rest[k : k + 20]):.0f}" for k in range(0, len(rest), 20)
        ),
    ]
    for a, b in stretches(rest < -38, 2):
        lines.append(
            f"BED OUT {clock(a)}-{clock(b)} ({b - a:.0f}s) | "
            f'before: "{near(a - 5, a)}" | during: "{near(a, b)}"'
        )
    for a, b in stretches(speech < -25, 2):
        lines.append(
            f"NO VOICE {clock(a)}-{clock(b)} ({b - a:.1f}s, "
            f"bed {np.median(rest[int(a * 2) : int(b * 2)]):.0f}) | "
            f'before: "{near(a - 6, a + 0.3)}" | after: "{near(b - 0.3, b + 4)}"'
        )
    step = np.array(
        [
            np.median(rest[k : k + 4]) - np.median(rest[k - 4 : k]) if k >= 4 else 0
            for k in range(len(rest))
        ]
    )
    for k in np.flatnonzero(step > 14):
        if k == 0 or step[k - 1] <= 14:
            lines.append(
                f"BED COMES IN {clock(k * 0.5)} (+{step[k]:.0f} dB) | "
                f'"{near(k * 0.5 - 3, k * 0.5 + 4)}"'
            )
    return lines
