"""Write down the words of the VoxParadox clips, for the transcript-only control of test 6.

Uses mlx-whisper on Apple Silicon and faster-whisper elsewhere (whisper large-v3 turbo,
downloaded on first use). The words stay in data/vox/words.json on your machine.

usage: transcribe.py
"""

import argparse
from collections.abc import Callable

from common import CLIPS, DATA, load_items, read_json, write_json


def whisper() -> Callable[[str], str]:
    try:
        import mlx_whisper
    except ImportError:
        from faster_whisper import WhisperModel

        model = WhisperModel("large-v3-turbo")

        def run(path: str) -> str:
            segments, _ = model.transcribe(path, language="en")
            return " ".join(s.text.strip() for s in segments)

        return run

    def run_mlx(path: str) -> str:
        repo = "mlx-community/whisper-large-v3-turbo"
        return mlx_whisper.transcribe(path, path_or_hf_repo=repo, language="en")["text"].strip()

    return run_mlx


def main() -> None:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    target = DATA / "vox" / "words.json"
    words = read_json(target) if target.exists() else {}
    todo = [i for i in load_items().values() if i["test"] == "6" and i["id"] not in words]
    if not todo:
        print(f"words for {len(words)} clips already written")
        return
    transcribe = whisper()
    for count, item in enumerate(todo, 1):
        words[item["id"]] = transcribe(str(CLIPS / item["wav"][0]))
        if count % 20 == 0:
            write_json(target, words)
    write_json(target, words)
    print(f"words for {len(words)} clips")


if __name__ == "__main__":
    main()
