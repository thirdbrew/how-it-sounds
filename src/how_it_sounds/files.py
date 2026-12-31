"""Files only the user can read, written whole or not at all."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

# For programs that write files for us: nobody else may read those either. Windows has no umask.
PRIVATE = {"umask": 0o077} if os.name == "posix" else {}


def private_folder(path: Path) -> Path:
    """Make the folder if it is missing, and close it to other users."""
    path.mkdir(parents=True, exist_ok=True)
    path.chmod(0o700)
    return path


def write_private(path: Path, text: str) -> None:
    """Write to a temporary file and rename it, so that a stopped run leaves no half file."""
    handle, name = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)  # mode 0600
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            out.write(text)
        Path(name).replace(path)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


def read_json(path: Path) -> dict | None:
    """What the file holds, or None if it is missing or damaged. It can be made again."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None
