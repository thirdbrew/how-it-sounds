"""The timeline model: the LAION audio captioner, run through Apple's MLX in this process.

Needs the `timeline` extra, an Apple Silicon Mac and the weights already downloaded. It writes
what it hears with a start and end time for each line, and answers fixed-choice questions.

The request (`ANNOTATE` and the text around it in `timeline`), `EVENT` and `parse` come from the
model card and `pipeline_tac.py` of laion/timestamped-audio-captioning,
Apache-2.0, and were changed.
"""

from __future__ import annotations

import gc
import importlib.util
import os
import platform
import re
import time
from pathlib import Path

import numpy as np

from how_it_sounds import SAMPLE_RATE, HowItSoundsError, config
from how_it_sounds.engines import LETTERS, BothOrders, Choice, lettered

REPO = "laion/timestamped-audio-captioning"
COMMIT = "eb1584d630669a9ed1836525a8aa02293a382aa4"
AUDIO = "<|audio_bos|><|AUDIO|><|audio_eos|>"
PAD = 151643
STOP = 151645
NOTHINK = "<think>\n\n</think>\n\n"  # the model was trained to think first; this skips it

EVENT = re.compile(
    r"\[(\d+(?:\.\d+)?)\]\s*(sfx|music|voice(?:\(([^)]+)\))?)\s*:\s*(.+?)\s*\[(\d+(?:\.\d+)?)\]",
    re.IGNORECASE,
)

# The request as the model card gives it.
ANNOTATE = (
    "Annotate all speaker voice/delivery descriptions (voice(S1), voice(S2), ...), non-speech "
    "sound effects (sfx), and music (music) chronologically using [start]category: caption[end] "
    "(seconds to 2 decimals), one per line sorted by start time. Output NONE if the clip is silent."
)


def snapshot() -> Path:
    """The downloaded weights at the pinned commit. Never downloads."""
    from huggingface_hub import snapshot_download

    how = f"hf download {REPO} --revision {COMMIT}"
    try:
        path = Path(snapshot_download(REPO, revision=COMMIT, local_files_only=True))
    except Exception:
        raise HowItSoundsError(f"{REPO} is not downloaded. Run: {how}") from None
    if not (path / "config.json").exists() or not list(path.glob("model-*.safetensors")):
        raise HowItSoundsError(f"{REPO} is only partly downloaded. Run: {how}")
    return path


def unavailable() -> str | None:
    """Why the timeline model cannot run here, or None if it can."""
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return "it needs an Apple Silicon Mac"
    if not all(importlib.util.find_spec(name) for name in ("mlx", "transformers", "torchaudio")):
        return "the extra how-it-sounds[timeline] is not installed"
    try:
        snapshot()
    except HowItSoundsError as error:
        return str(error)
    return None


def chat(user: str, prefix: str = "") -> str:
    return (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{prefix}"
    )


def clip_tags(wavs: list) -> str:
    if len(wavs) == 1:
        return f"{AUDIO}\n"
    return "".join(f"Clip {number}: {AUDIO}\n" for number in range(1, len(wavs) + 1))


def choice_prompt(question: str, options: list[str], wavs: list) -> str:
    """The prompt for a fixed-choice question. The empty think block at the start of the answer is
    part of how the published scores were measured, so it is added here and not by the caller.
    """
    tags = clip_tags(wavs) if wavs else ""
    return chat(tags + lettered(question, options), NOTHINK)


def parse(text: str, length: float) -> list[dict]:
    """The model's lines, `[start]kind: caption[end]`, as dicts. `length` caps the times."""
    events = []
    for match in EVENT.finditer(text.split("</think>")[-1]):
        start, end = min(length, float(match[1])), min(length, float(match[5]))
        if end <= start + 0.02:
            continue
        is_voice = match[2].lower().startswith("voice")
        events.append(
            {
                "start": round(start, 2),
                "end": round(end, 2),
                "kind": "voice" if is_voice else match[2].lower(),
                "who": (match[3] or "S1") if is_voice else None,
                "what": " ".join(match[4].split()),
            }
        )
    return events


class TimelineEar(BothOrders):
    """The captioner with the same calls as ServerEar, plus `timeline`.

    bits=8 packs the language half (the setting the published results were measured with);
    bits=None keeps the original weights.
    """

    def __init__(self, bits: int | None = 8):
        if reason := unavailable():
            raise HowItSoundsError(f"The timeline model cannot run: {reason}.")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        from how_it_sounds.engines import mlx_net
        from how_it_sounds.engines.moss_audio.processing_moss_audio import MossAudioProcessor

        started = time.time()
        path = snapshot()
        self.processor = MossAudioProcessor.from_pretrained(str(path), local_files_only=True)
        self.tokenizer = self.processor._base_tokenizer
        packed = None
        if bits:
            packed = config.cache_folder("models") / f"{path.name}-{bits}bit.safetensors"
        self.net = mlx_net.load(path, bits, packed)
        self.load_s = time.time() - started
        self.last_mass: list[float] = []
        self.last_text: list[str] = []
        self.last_tokens: list[int] = []

    def __enter__(self) -> TimelineEar:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        """Give the memory back."""
        import mlx.core as mx

        self.net = self.processor = self.tokenizer = None
        gc.collect()
        mx.clear_cache()

    def _pack(self, prompts: list[str], wavs: list) -> tuple:
        """Tokens left-padded into one batch, their mask, and the mel pictures of each row."""
        import mlx.core as mx

        rows = [
            self.processor(
                text=prompt,
                audios=[np.asarray(w, dtype=np.float32) for w in clips] or None,
                sampling_rate=SAMPLE_RATE,
            )
            for prompt, clips in zip(prompts, wavs, strict=True)
        ]
        width = max(row["input_ids"].shape[1] for row in rows)
        ids = np.full((len(rows), width), PAD)
        mask = np.zeros((len(rows), width), bool)
        mels = []
        for number, row in enumerate(rows):
            tokens = row["input_ids"][0].numpy()
            ids[number, width - len(tokens) :] = tokens
            mask[number, width - len(tokens) :] = True
            clips = []
            for i in range(len(row["audio_data"]) if "audio_data" in row else 0):
                length = int(row["audio_data_seqlens"][i])
                mel = row["audio_data"][i, :, :length].float().numpy()
                clips.append(mx.array(mel).astype(mx.bfloat16))
            mels.append(clips)
        return ids, mask, mels

    def generate(
        self, prompts: list[str], wavs: list, max_new: int = 1024, retry: bool = False
    ) -> list[str]:
        sampling = {"temp": 0.25, "rep": 1.08} if retry else {}
        output = self.net.generate(*self._pack(prompts, wavs), max_new, **sampling)
        self.last_tokens = [int((row != PAD).sum()) for row in output]
        return [
            self.tokenizer.decode(
                [t for t in row.tolist() if t not in (PAD, STOP)], skip_special_tokens=True
            ).strip()
            for row in output
        ]

    def ask(self, questions: list[str], wavs: list, max_new: int = 300) -> list[str]:
        """Free answers. With several clips in one question, call them clip 1 and clip 2."""
        prompts = [chat(clip_tags(c) + q) for q, c in zip(questions, wavs, strict=True)]
        return [
            text.split("</think>")[-1].strip() for text in self.generate(prompts, wavs, max_new)
        ]

    def choose(self, questions: list, options: list, wavs: list) -> list[Choice]:
        """Pick one option per question. Returns [(option, probability of each)].

        One pass with no writing, so it cannot talk itself into something.
        """
        prompts = [
            choice_prompt(question, listed, clips)
            for question, listed, clips in zip(questions, options, wavs, strict=True)
        ]
        packed = self._pack(prompts, wavs)
        import mlx.core as mx

        scores, _ = self.net.start(*packed)
        scores = np.array(scores.astype(mx.float32))
        letter_ids = [self.tokenizer.encode(c, add_special_tokens=False)[0] for c in LETTERS]
        results, self.last_mass = [], []
        for row, listed in zip(scores, options, strict=True):
            wanted = letter_ids[: len(listed)]
            chances = softmax(row[wanted])
            self.last_mass.append(float(softmax(row)[wanted].sum()))
            best = listed[int(chances.argmax())]
            shares = {o: round(float(p), 3) for o, p in zip(listed, chances, strict=True)}
            results.append((best, shares))
        return results

    def timeline(
        self, wavs: list, turns: list | None = None, max_new: int = 1100, retry: bool = False
    ) -> list[list[dict]]:
        """Voice, sound and music lines with start and end, one list per clip.

        `turns` is, per clip, [(start, end, speaker, words)] or None.
        """
        prompts = []
        for samples, spoken in zip(wavs, turns or [None] * len(wavs), strict=True):
            if spoken is None:
                speech = "(not provided)"
            else:
                lines = [f'[{a:.2f}-{b:.2f}] {who}: "{said}"' for a, b, who, said in spoken[:60]]
                speech = "\n".join(lines) or "(none)"
            seconds = len(samples) / SAMPLE_RATE
            user = f"{AUDIO}\nAudio duration: {seconds:.2f}s.\nSpeech:\n{speech}\n{ANNOTATE}"
            prompts.append(chat(user))
        self.last_text = self.generate(prompts, [[w] for w in wavs], max_new, retry)
        return [
            parse(text, len(samples) / SAMPLE_RATE)
            for text, samples in zip(self.last_text, wavs, strict=True)
        ]


def softmax(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float32)
    exp = np.exp(values - values.max())
    return exp / exp.sum()
