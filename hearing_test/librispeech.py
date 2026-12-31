"""LibriSpeech recordings by speaker, each used at most once."""

import random

import audio
import pyarrow.parquet as pq
from common import DATA


class Speakers:
    """Practice and test speakers are kept apart, so tuning cannot help on the test set."""

    def __init__(self, draw: random.Random) -> None:
        self.recordings: dict[int, list[dict]] = {}
        for row in pq.read_table(DATA / "libri" / "test.parquet").to_pylist():
            row["seconds"] = audio.seconds(row["audio"]["bytes"])
            self.recordings.setdefault(row["speaker_id"], []).append(row)
        everyone = sorted(self.recordings)
        draw.shuffle(everyone)
        self.dev, self.test = everyone[:10], everyone[10:]
        self.used: set[str] = set()
        self.draw = draw

    def one(
        self,
        speaker: int,
        shortest: float,
        longest: float,
        used: set[str] | None = None,
        draw: random.Random | None = None,
    ) -> dict | None:
        """An unused recording of this speaker within the length limits, or None."""
        used = self.used if used is None else used
        fitting = [
            row
            for row in self.recordings[speaker]
            if shortest <= row["seconds"] <= longest and row["id"] not in used
        ]
        if not fitting:
            return None
        row = (draw or self.draw).choice(fitting)
        used.add(row["id"])
        return row
