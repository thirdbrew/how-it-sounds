"""Where the settings and the cache live, and what the settings are.

Settings are one small JSON file. The environment wins over the file, so a script can point at
another server for one run without touching what the user saved.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

from how_it_sounds import HowItSoundsError, files
from how_it_sounds.address import same_server

APP = "how-it-sounds"

# What this tool keeps in its cache folder. `how-it-sounds clear` deletes these and nothing else.
CACHE_PARTS = ("audio", "results", "work", "models")

# Environment variable -> the setting it overrides.
ENVIRONMENT = {
    "HOW_IT_SOUNDS_URL": "url",
    "HOW_IT_SOUNDS_MODEL": "name",
    "HOW_IT_SOUNDS_KEY": "key",
}


def config_dir() -> Path:
    """The platform's folder for settings. HOW_IT_SOUNDS_CONFIG_DIR moves it."""
    if own := os.environ.get("HOW_IT_SOUNDS_CONFIG_DIR"):
        return Path(own)
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP
    if sys.platform == "win32":
        return Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming") / APP
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / APP


def cache_dir() -> Path:
    """The platform's folder for things that can be made again.

    HOW_IT_SOUNDS_CACHE_DIR moves it into a folder of ours inside that one: `clear` deletes parts
    with everyday names such as "models" and "work", which the user's own folder may have too.
    """
    if own := os.environ.get("HOW_IT_SOUNDS_CACHE_DIR"):
        return Path(own) / APP
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / APP
    if sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local"
        return Path(local) / APP / "Cache"
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / APP


def config_file() -> Path:
    return config_dir() / "config.json"


def saved() -> dict[str, Any]:
    """Only what is in the file, without the environment."""
    path = config_file()
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise HowItSoundsError(f"Cannot read the settings file {path}: {error}") from error
    return data if isinstance(data, dict) else {}


def load() -> dict[str, Any]:
    """The settings in force: the file, then the environment on top."""
    data = saved()
    url = os.environ.get("HOW_IT_SOUNDS_URL")
    if url and not same_server(url, data.get("url")):
        # These belong to the saved server. Above all the key: another server must never get it.
        for stale in ("name", "check", "allow_remote", "key", "serve"):
            data.pop(stale, None)
    for variable, setting in ENVIRONMENT.items():
        if value := os.environ.get(variable):
            data[setting] = value
    return data


def save(**settings: Any) -> None:
    """Merge these settings into the file. A value of None removes the setting."""
    data = saved()
    for name, value in settings.items():
        if value is None:
            data.pop(name, None)
        else:
            data[name] = value
    # A folder the user chose and that is already there keeps its mode: it may hold other things.
    if not (os.environ.get("HOW_IT_SOUNDS_CONFIG_DIR") and config_dir().is_dir()):
        files.private_folder(config_dir())
    files.write_private(config_file(), json.dumps(data, indent=2) + "\n")


def cache_folder(name: str) -> Path:
    """One of CACHE_PARTS, made if it is missing."""
    return files.private_folder(files.private_folder(cache_dir()) / name)


def clear_cache() -> int:
    """Delete what this tool put in its cache folder, and nothing else. Returns the bytes freed.

    Only the parts we make are touched, and a link is removed without following it.
    """
    freed = 0
    for name in CACHE_PARTS:
        part = cache_dir() / name
        if part.is_symlink():
            part.unlink()
        elif part.is_dir():
            inside = [p for p in part.rglob("*") if p.is_file() and not p.is_symlink()]
            freed += sum(p.stat().st_size for p in inside)
            shutil.rmtree(part)
    return freed
