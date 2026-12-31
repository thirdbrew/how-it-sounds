"""The sound handling used to make the test clips."""

import io
import subprocess
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from common import CLIPS, SR
from scipy.signal import resample_poly

from how_it_sounds.measure import active_db, level  # noqa: F401  (level is used by the builders)


def mono16(x: np.ndarray, rate: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(1)
    if rate != SR:
        common_factor = gcd(rate, SR)
        x = resample_poly(x, SR // common_factor, rate // common_factor)
    return x


def read(source: Path | bytes) -> np.ndarray:
    """A file, or the bytes of one, as 16 kHz mono."""
    x, rate = sf.read(io.BytesIO(source) if isinstance(source, bytes) else source)
    return mono16(x, rate)


def seconds(data: bytes) -> float:
    info = sf.info(io.BytesIO(data))
    return info.frames / info.samplerate


def frame_db(x: np.ndarray, hop: int) -> np.ndarray:
    frames = len(x) // hop
    return 10 * np.log10((x[: frames * hop].reshape(frames, hop) ** 2).mean(1) + 1e-12)


def rms_db(x: np.ndarray) -> float:
    return 10 * np.log10((x**2).mean() + 1e-12)


def trim_edges(x: np.ndarray) -> np.ndarray:
    """Cut the quiet before the first and after the last word.

    A silence put in afterwards then starts where the talking stops.
    """
    hop = 160
    db = frame_db(x, hop)
    loud = np.flatnonzero(db > np.percentile(db, 95) - 35)
    return x[loud[0] * hop : (loud[-1] + 1) * hop]


def trim_sound(x: np.ndarray, longest: float) -> np.ndarray | None:
    """The sound itself: from its onset to the first real quiet, or `longest` seconds."""
    hop = 160
    db = frame_db(x, hop)
    loud = np.flatnonzero(db > db.max() - 25)
    if not len(loud):
        return None
    first = loud[0]
    last = first
    for frame in loud:
        if frame - last > 60:
            break
        last = frame
    end = min((last + 5) * hop, first * hop + int(longest * SR))
    return x[first * hop : end]


def decode(path: Path, start: float, duration: float) -> np.ndarray:
    """A piece of a compressed file, through ffmpeg."""
    command = ["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(duration), "-i", str(path)]
    command += ["-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    out = subprocess.run(command, capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.float32).astype(np.float64)


def save(name: str, x: np.ndarray) -> str:
    peak = np.abs(x).max()
    if peak > 0.98:
        x = x * 0.98 / peak
    sf.write(CLIPS / f"{name}.wav", x.astype(np.float32), SR, subtype="PCM_16")
    return f"{name}.wav"


def scale_pitch_movement(x: np.ndarray, factor: float) -> np.ndarray | None:
    """Resynthesize in Praat with pitch movement scaled around the median.

    1 leaves it unchanged and 0 makes it monotone. Even the unchanged version goes through
    Praat, so that the resynthesis artifacts cannot give the answer away.
    """
    import parselmouth
    from parselmouth.praat import call

    sound = parselmouth.Sound(x, SR)
    manipulation = call(sound, "To Manipulation", 0.01, 65, 400)
    tier = call(manipulation, "Extract pitch tier")
    points = call(tier, "Get number of points")
    if points < 20:
        return None
    values = [call(tier, "Get value at index", i) for i in range(1, points + 1)]
    median = float(np.median(values))
    if factor != 1:
        call(tier, "Formula", f"{median} * (self / {median}) ^ {factor}")
    call([tier, manipulation], "Replace pitch tier")
    return call(manipulation, "Get resynthesis (overlap-add)").values[0]


def pitch_pair(job: tuple[str, int, np.ndarray]) -> tuple[str, int, dict] | None:
    """One recording as it is, flattened, and with 40% of its movement. Runs in a worker."""
    name, speaker, wav = job
    files = {}
    for tag, factor in (("orig", 1), ("flat", 0), ("half", 0.4)):
        changed = scale_pitch_movement(wav, factor)
        if changed is None:
            return None
        files[tag] = save(f"flat_{name}_{tag}", level(changed, -23))
    return name, speaker, files
