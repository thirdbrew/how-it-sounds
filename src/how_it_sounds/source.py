"""Getting the sound: from a file, or from a link through yt-dlp, and turning it into WAV."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

from how_it_sounds import SAMPLE_RATE, HowItSoundsError, config, files, programs

DOWNLOAD_WAIT = 900  # seconds
HOLE = 0.05  # seconds of missing sound that are worth filling in
LOGIN_WALL = re.compile(r"sign in|log ?in|cookies|not a bot", re.IGNORECASE)


def secs(text: str | float | None) -> float | None:
    """Read a time such as 80, 1:20 or 1:01:05 as seconds."""
    if text in (None, ""):
        return None
    try:
        parts = [float(part) for part in str(text).split(":")]
    except ValueError:
        parts = [math.nan]
    if not all(math.isfinite(part) and part >= 0 for part in parts):
        raise HowItSoundsError(f'"{text}" is not a time. Use 1:20 or 80.')
    return sum(part * 60**power for power, part in enumerate(reversed(parts)))


def mmss(seconds: float) -> str:
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


def mmss_fine(seconds: float) -> str:
    """With a tenth of a second, for single sounds."""
    seconds = round(seconds, 1)  # first, or 59.96 would come out as 0:60.0
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


def run(command: list, what: str, timeout: float = 1800) -> str:
    """Run a program and return what it printed. `what` names the step in the error message."""
    return finished(command, what, timeout).stdout


def finished(command: list, what: str, timeout: float = 1800) -> subprocess.CompletedProcess:
    command = [str(part) for part in command]
    try:
        result = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            env=programs.environment(),
            **files.PRIVATE,
        )
    except FileNotFoundError:
        raise HowItSoundsError(
            f"{command[0]} is not installed. {what} needs it (ffmpeg and ffprobe come together)."
        ) from None
    except subprocess.TimeoutExpired:
        raise HowItSoundsError(f"{what} took longer than {timeout:.0f} seconds.") from None
    if result.returncode:
        raise HowItSoundsError(f"{what} failed: " + (result.stderr or result.stdout).strip()[-400:])
    return result


def yt_dlp_command() -> list[str]:
    if importlib.util.find_spec("yt_dlp") is not None:
        return [sys.executable, "-P", "-m", "yt_dlp"]
    if program := shutil.which("yt-dlp"):
        return [program]
    raise HowItSoundsError(
        "Links need yt-dlp. Install the extra how-it-sounds[links], or download the file yourself."
    )


def fetch(source: str) -> tuple[Path, str, str]:
    """A link or a path -> (audio file, title, short id for the cache)."""
    if re.match(r"https?://", source):
        return fetch_link(source)
    path = Path(source).expanduser().resolve()
    if not path.is_file():
        raise HowItSoundsError(f"No such file: {path}")
    status = path.stat()
    # Size and change time are part of the id, so an edited file is heard again.
    return path, path.name, short_id(f"{path}{status.st_size}{status.st_mtime_ns}")


def short_id(text: str) -> str:
    return hashlib.sha1(text.encode(), usedforsecurity=False).hexdigest()[:11]


def fetch_link(link: str) -> tuple[Path, str, str]:
    """Download the sound only. Never with a login or cookies: a site that asks for one stops us."""
    folder = config.cache_folder("audio")
    key = short_id(link)
    info = folder / f"{key}.json"
    known = files.read_json(info)
    if known and {"file", "title"} <= set(known) and Path(known["file"]).exists():
        return Path(known["file"]), known["title"], key
    command = [
        *yt_dlp_command(),
        "--ignore-config",  # a user's config file may name cookies
        "--no-cookies",
        "--no-cookies-from-browser",
        "--no-update",
        "--no-playlist",
        *("--playlist-items", "1"),  # a feed or a list: its first item, under that item's name
        "-q",
        *("-f", "ba[ext=m4a]/ba/b"),
        *("-o", str(folder / f"{key}.%(ext)s")),
        *("--print", "after_move:%(channel,uploader&{}: |)s%(title)s\t%(filepath)s"),
        "--",  # so a link can never be read as an option
        link,
    ]
    try:
        result = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=DOWNLOAD_WAIT,
            env=programs.environment(),
            **files.PRIVATE,
        )
    except subprocess.TimeoutExpired:
        raise HowItSoundsError(
            f"The download took longer than {DOWNLOAD_WAIT // 60} minutes. Stopped it. "
            "Download the file yourself and give it the file."
        ) from None
    if result.returncode:
        error = result.stderr.strip()
        if LOGIN_WALL.search(error):
            raise HowItSoundsError(
                "The site asks for a login. Stopped there: this tool never logs in or uses your "
                "cookies. Download the file yourself and give it the file."
            )
        raise HowItSoundsError("Could not download it: " + error[-300:])
    title, tab, file = result.stdout.strip().split("\n")[-1].rpartition("\t")
    if not tab:
        raise HowItSoundsError("There is nothing to download at that link.")
    files.write_private(info, json.dumps({"file": file, "title": title, "link": link}))
    return Path(file), title, key


def stated_length(path: Path) -> float | None:
    """The length in seconds, if the file states one. An MP3 without a header does not, and what
    ffprobe guesses for it can be minutes off."""
    fields = "format=duration:stream=codec_type"
    command = ["ffprobe", "-v", "warning", "-show_entries", fields, "-of", "json", path]
    result = finished(command, "Reading the file")
    found = json.loads(result.stdout)
    if not any(s.get("codec_type") == "audio" for s in found.get("streams", [])):
        raise HowItSoundsError("This file has no sound.")
    if "Estimating duration" in result.stderr:
        return None
    return number(found.get("format", {}).get("duration"))


def number(text: str | None) -> float | None:
    """ffprobe writes N/A, or nothing, for what a file does not state."""
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def duration(path: Path) -> float:
    return stated_length(path) or played_length(path)


def played_length(path: Path) -> float:
    """The end of the last piece of sound, for recordings that do not state their length."""
    command = ["ffprobe", "-v", "error", "-select_streams", "a:0"]
    command += ["-show_entries", "packet=pts_time,duration_time", "-of", "json", path]
    pieces = json.loads(run(command, "Reading the file")).get("packets", [])
    ends = [
        (number(p.get("pts_time")) or 0) + (number(p.get("duration_time")) or 0) for p in pieces
    ]
    if not ends or max(ends) <= 0:
        raise HowItSoundsError("There is no sound in it that ffmpeg can read.")
    return max(ends)


def to_wav(
    path: Path,
    out: Path,
    rate: int,
    channels: int,
    start: float | None = None,
    end: float | None = None,
) -> Path:
    """Write the part from `start` to `end` as a WAV file."""

    def convert(target: Path, *extra) -> float:
        """Returns the seconds of sound written."""
        command = ["ffmpeg", "-v", "error", "-y"]
        if start:
            command += ["-ss", start]
        if end:
            command += ["-to", end]
        command += ["-i", path, "-vn", *extra, "-ac", channels, "-ar", rate, target]
        run(command, "Reading the sound")
        return samples_in(target) / rate

    written = convert(out)
    if (end or duration(path)) - (start or 0) - written > HOLE:
        # Sound can start after the picture, or stop for a while. ffmpeg closes such a hole, and
        # every time after it would be too early. This fills it with silence instead. If that is no
        # longer, the sound only ends before the file does, and the first result stands.
        filled = out.with_suffix(".filled.wav")
        if convert(filled, "-af", "aresample=async=1:first_pts=0") > written + HOLE:
            filled.replace(out)
        else:
            filled.unlink(missing_ok=True)
    if not samples_in(out):
        until = mmss(end) if end else "the end"
        raise HowItSoundsError(f"There is no sound between {mmss(start or 0)} and {until}.")
    return out


def samples_in(wav: Path) -> int:
    import soundfile as sf

    try:
        return sf.info(str(wav)).frames
    except sf.LibsndfileError:  # ffmpeg wrote a header and nothing else, or no file
        return 0


def read16(path: Path):
    """A 16 kHz WAV file as float32 samples, the form every model here takes."""
    import soundfile as sf

    samples, rate = sf.read(str(path), dtype="float32")
    if rate != SAMPLE_RATE:
        raise HowItSoundsError(f"{path} is {rate} Hz, not {SAMPLE_RATE} Hz.")
    return samples
