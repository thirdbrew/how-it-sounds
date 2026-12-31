"""The words and when each one is said, from Whisper on this computer.

Apple Silicon uses mlx-whisper and everything else faster-whisper, both with the large-v3-turbo
weights. It runs as its own process so that its memory is given back before any model loads.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path

from how_it_sounds import HowItSoundsError, files, programs
from how_it_sounds.source import read16

Word = tuple[float, float, str]

MLX_MODEL = "mlx-community/whisper-large-v3-turbo"
FASTER_MODEL = "large-v3-turbo"
NO_SPEECH = 0.8  # segments Whisper itself thinks are not speech are dropped


def apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def words_of(wav: Path) -> list[Word]:
    """(start, end, word) for every word in a 16 kHz WAV file."""
    samples = read16(wav)
    segments = mlx_segments(samples) if apple_silicon() else faster_segments(samples)
    return [
        (round(float(start), 2), round(float(end), 2), text.strip())
        for no_speech, words in segments
        if no_speech < NO_SPEECH
        for start, end, text in words
        if text.strip()
    ]


def mlx_segments(samples) -> list:
    import mlx_whisper

    result = mlx_whisper.transcribe(
        samples,
        path_or_hf_repo=MLX_MODEL,
        word_timestamps=True,
        condition_on_previous_text=False,
    )
    return [
        (
            segment.get("no_speech_prob", 0),
            [(w["start"], w["end"], w["word"]) for w in segment.get("words", [])],
        )
        for segment in result["segments"]
    ]


def faster_segments(samples) -> list:
    from faster_whisper import WhisperModel

    model = WhisperModel(FASTER_MODEL, device="auto", compute_type="default")
    segments, _ = model.transcribe(samples, word_timestamps=True, condition_on_previous_text=False)
    return [
        (segment.no_speech_prob, [(w.start, w.end, w.word) for w in segment.words or []])
        for segment in segments
    ]


def transcribe(wav: Path) -> list[Word]:
    """words_of() in a process of its own.

    -P keeps the current folder off the import path: a stray demucs.py or json.py lying next to
    someone's recordings must not run.
    """
    result = subprocess.run(
        [sys.executable, "-P", "-m", "how_it_sounds.words", str(wav)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        errors="replace",
        env={**programs.environment(), "HF_HUB_DISABLE_TELEMETRY": "1"},
        **files.PRIVATE,
    )
    if result.returncode:
        raise HowItSoundsError("Reading the words failed: " + result.stderr.strip()[-400:])
    lines = result.stdout.strip().split("\n")
    return [tuple(word) for word in json.loads(lines[-1])]


if __name__ == "__main__":
    print(json.dumps(words_of(Path(sys.argv[1]))))
