"""A model behind any server with an OpenAI-style /v1/chat/completions that takes input_audio.

llama.cpp's llama-server (started with --mmproj), vLLM and others fit. The user starts the server.
The sound goes into the request itself, so the address decides where the sound goes: this computer,
unless the user has said otherwise.
"""

from __future__ import annotations

import base64
import http.client
import io
import json
import math
import queue
import re
import threading
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable

from how_it_sounds import SAMPLE_RATE, HowItSoundsError, config
from how_it_sounds.address import base_url, is_loopback, parse, same_server
from how_it_sounds.engines import LETTERS, BothOrders, Choice, lettered

TIMEOUT = 300  # seconds for one request
ROOM_TO_THINK = 2000  # extra tokens for a model that thinks although asked not to
LEAST_ON_LETTERS = 0.5  # under this the model was about to write something else than a letter

# Fields some servers do not know. On a 400 they are left out, in this order.
OPTIONAL = {
    "chat_template_kwargs": ("chat_template_kwargs",),
    "cache_prompt": ("cache_prompt",),
    "logprobs": ("logprobs", "top_logprobs"),
}
ERROR_NAMES = {
    "chat_template_kwargs": re.compile(r"chat_template|enable_thinking", re.IGNORECASE),
    "cache_prompt": re.compile(r"cache_prompt", re.IGNORECASE),
    "logprobs": re.compile(r"logprob", re.IGNORECASE),
}
TEXT_ONLY = re.compile(
    r"not a multimodal|text[- ]only|content must be a string|multimodal (input )?is not", re.I
)
NO_AUDIO = re.compile(r"audio|input_audio|modalit|mmproj", re.IGNORECASE)

_allowed_remote: set[str] = set()


def allow_remote(url: str) -> None:
    """Allow this other computer for this process, while `use URL --allow-remote` checks it."""
    _allowed_remote.add(base_url(url))


def allowed_by_settings(url: str) -> bool:
    """True if the user saved this very address with --allow-remote."""
    saved = config.saved()
    return bool(saved.get("allow_remote")) and same_server(saved.get("url"), url)


def require_allowed(url: str) -> None:
    address = parse(url)
    if address.is_loopback or address.url in _allowed_remote or allowed_by_settings(url):
        return
    raise HowItSoundsError(
        f"Refused: {address.host} is not this computer, so the sound would leave the computer. "
        "Every clip is sent to the server inside the request. If that is what you want, run: "
        f"how-it-sounds use {url} --allow-remote"
    )


class ServerLost(HowItSoundsError):
    """The server does not listen, or hung up. launch.py adds why, if it had started the server."""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """A server must not be able to pass the sound on to another address."""

    def redirect_request(self, *args, **kwargs):
        return None


def opener(url: str) -> urllib.request.OpenerDirector:
    handlers: list = [NoRedirect()]
    if is_loopback(url):
        handlers.append(urllib.request.ProxyHandler({}))  # a proxy would take the sound outside
    return urllib.request.build_opener(*handlers)


def strip_thinking(text: str) -> str:
    """The answer without a <think> block, closed or cut off."""
    if "</think>" in text:
        text = text.split("</think>")[-1]
    elif "<think>" in text:
        text = text.split("<think>")[0]
    return text.strip()


def audio_part(samples) -> dict:
    import soundfile as sf

    buffer = io.BytesIO()
    sf.write(buffer, samples, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    data = base64.b64encode(buffer.getvalue()).decode()
    return {"type": "input_audio", "input_audio": {"data": data, "format": "wav"}}


def user_content(text: str, wavs: list) -> list[dict]:
    """The clips, numbered when there are several, then the question."""
    content = []
    for number, samples in enumerate(wavs, 1):
        if len(wavs) > 1:
            content.append({"type": "text", "text": f"Clip {number}:"})
        content.append(audio_part(samples))
    return [*content, {"type": "text", "text": text}]


def chances_from_logprobs(choice: dict, count: int) -> tuple[list[float], float] | None:
    """(probability of each letter, how much of the model's probability the letters hold).

    None when the server gives no probabilities, or when less than half falls on the letters: a
    model that wants to start with "The" or to think has not picked the letter that comes next.
    """
    steps = (choice.get("logprobs") or {}).get("content") or []
    if not steps:
        return None
    tokens: dict[str, float] = {}
    for candidate in steps[0].get("top_logprobs") or []:
        token = candidate["token"].strip().lstrip("▁Ġ")
        tokens[token] = tokens.get(token, 0) + math.exp(candidate["logprob"])
    letters = LETTERS[:count]
    mass = sum(tokens.get(letter, 0) for letter in letters)
    if mass < LEAST_ON_LETTERS:
        return None
    found = [tokens.get(letter, 1e-6) for letter in letters]
    total = sum(found)
    return [value / total for value in found], total


def picked_option(answer: str, options: list[str]) -> int | None:
    """Which option a written answer means, when the server gives no probabilities."""
    letters = LETTERS[: len(options)]
    bare = answer.strip().strip("*.\"' ").lower()
    lowered = [option.lower() for option in options]
    if bare in lowered:
        return lowered.index(bare)
    # A letter on its own or before punctuation. "A real person" is not the letter A.
    patterns = (
        rf"^[\W_]*([{letters}])(?=$|[.):,\]*]|\s*\n|\s+[-–—])",
        rf"(?i:answer|option|letter|choice)(?:\s+is)?\s*[:\-]?\s*[*(]*([{letters}])\b(?!\s+[a-z])",
    )
    for pattern in patterns:
        if match := re.search(pattern, answer.strip()):
            return letters.index(match[1])
    named = [k for k, option in enumerate(lowered) if re.search(rf"\b{re.escape(option)}\b", bare)]
    return named[0] if len(named) == 1 else None


def side_by_side(work: Callable, items: Iterable, slots: int) -> list:
    """work(item) for every item, `slots` at a time, in order. The first error ends it.

    Not a ThreadPoolExecutor: Python waits for its threads before it ends, and a request can take
    minutes. Nobody waits for these after an error or Ctrl-C.
    """
    todo: queue.SimpleQueue = queue.SimpleQueue()
    done: queue.SimpleQueue = queue.SimpleQueue()
    stopped = threading.Event()

    def loop() -> None:
        while not stopped.is_set():
            try:
                number, item = todo.get_nowait()
            except queue.Empty:
                return
            try:
                done.put((number, work(item), None))
            except BaseException as error:
                done.put((number, None, error))

    count = 0
    for pair in enumerate(items):
        todo.put(pair)
        count += 1
    for _ in range(min(slots, count)):
        threading.Thread(target=loop, daemon=True).start()
    answers = [None] * count
    try:
        for _ in range(count):
            number, answer, error = done.get()
            if error is not None:
                raise error
            answers[number] = answer
    finally:
        stopped.set()
    return answers


class ServerEar(BothOrders):
    """Ask a model server about sound.

    `wavs` is one list of float32 16 kHz mono arrays per question. `has_logprobs` turns False if
    the server gives no probabilities. `read_answers` turns True once a choice was read from a
    written answer, for that reason or because the model was not about to write a letter. Such a
    choice shows only which answer was written, not how sure the model was.
    """

    def __init__(self, url: str, name: str | None = None, key: str | None = None, slots: int = 4):
        require_allowed(url)
        self.url = base_url(url)
        self.key = key
        self.has_logprobs = True
        self.read_answers = False
        self.last_mass: list[float | None] = []
        self._dropped: set[str] = set()
        self._opener = opener(self.url)
        self.slots = max(1, slots)
        self.name = name or next(iter(self.served_models()), None)

    def __enter__(self) -> ServerEar:
        return self

    def __exit__(self, *exc) -> None:
        """Nothing to give back: the model is the server's."""

    # ---------- the calls ----------

    def ask(self, questions: list[str], wavs: list, max_new: int = 300) -> list[str]:
        """Free answers. With several clips in one question, call them clip 1 and clip 2."""

        def one(pair):
            question, clips = pair
            answer, cut_off = self._answer(self._chat(question, clips, max_new))
            if not answer and cut_off:
                answer, _ = self._answer(self._chat(question, clips, max_new + ROOM_TO_THINK))
            return answer

        return side_by_side(one, zip(questions, wavs, strict=True), self.slots)

    def choose(self, questions: list, options: list, wavs: list) -> list[Choice]:
        """Pick one option per question. Returns [(option, probability of each)]."""

        def one(item):
            question, listed, clips = item
            return self._choose_one(lettered(question, listed), list(listed), clips)

        results = side_by_side(one, zip(questions, options, wavs, strict=True), self.slots)
        self.last_mass = [mass for _, mass in results]
        return [choice for choice, _ in results]

    def _choose_one(self, prompt: str, options: list[str], clips: list):
        if self.has_logprobs:
            choice = self._chat(prompt, clips, 1, logprobs=True, top_logprobs=20)
            if found := chances_from_logprobs(choice, len(options)):
                chances, mass = found
                return as_choice(options, chances), mass
            if not choice.get("logprobs"):
                self.has_logprobs = False
        self.read_answers = True
        answer, cut_off = self._answer(self._chat(prompt, clips, 16))
        picked = picked_option(answer, options)
        if picked is None and (cut_off or not answer):
            answer, _ = self._answer(self._chat(prompt, clips, ROOM_TO_THINK))
            picked = picked_option(answer, options)
        if picked is None:
            chances = [1 / len(options)] * len(options)  # no answer counts for no side
        else:
            chances = [float(k == picked) for k in range(len(options))]
        return as_choice(options, chances), None

    @staticmethod
    def _answer(choice: dict) -> tuple[str, bool]:
        """(text without thinking, whether it ran out of tokens)."""
        content = (choice.get("message") or {}).get("content") or ""
        return strip_thinking(content), choice.get("finish_reason") == "length"

    # ---------- the wire ----------

    def served_models(self) -> list[str]:
        """The names the server lists: vLLM and others need one in each request. Some list none."""
        try:
            listed = self._request("/models", None, timeout=60)["data"]
            return [model["id"] for model in listed if model["id"]]
        except urllib.error.HTTPError as error:
            if error.code in (401, 403):
                raise self._explain(error.code, "") from None
            return []
        except (KeyError, TypeError, ValueError):
            return []

    def _request(self, path: str, body: dict | None, timeout: float = TIMEOUT) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(self.url + path, data, headers)
        try:
            with self._opener.open(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError:
            raise
        except TimeoutError:
            raise HowItSoundsError(
                f"The model server at {self.url} did not answer within {timeout:.0f} seconds."
            ) from None
        except urllib.error.URLError as error:
            if isinstance(error.reason, (BrokenPipeError, ConnectionResetError)):
                raise self._hung_up(error.reason) from None
            raise ServerLost(
                f"Nothing is listening at {self.url} ({error.reason}). "
                "Start your model server first, or run: how-it-sounds use none"
            ) from None
        except (http.client.HTTPException, ConnectionError) as error:
            raise self._hung_up(error) from None
        except ValueError as error:
            if body is None:
                raise
            raise HowItSoundsError(
                f"{self.url} did not answer like an OpenAI-style server ({error})."
            ) from None

    def _hung_up(self, error: Exception) -> ServerLost:
        return ServerLost(
            f"The model server at {self.url} dropped the connection ({error!r}). Look at its log."
        )

    def _chat(self, text: str, wavs: list, max_tokens: int, **extra) -> dict:
        body = {
            "messages": [{"role": "user", "content": user_content(text, wavs)}],
            "temperature": 0,
            "max_tokens": max_tokens,
            "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
            **extra,
        }
        if self.name:
            body["model"] = self.name
        dropped = set(self._dropped)
        while True:
            left_out = {field for group in dropped for field in OPTIONAL[group]}
            sent = {key: value for key, value in body.items() if key not in left_out}
            try:
                reply = self._request("/chat/completions", sent)
                break
            except urllib.error.HTTPError as error:
                detail = error.read().decode(errors="replace")
                group = self._field_to_drop(error.code, detail, sent, dropped)
                if group is None:
                    raise self._explain(error.code, detail) from None
                dropped.add(group)
        self._dropped |= dropped
        try:
            return reply["choices"][0]
        except (KeyError, IndexError, TypeError):
            raise HowItSoundsError(
                f"{self.url} did not answer like an OpenAI-style server: {str(reply)[:200]}"
            ) from None

    @staticmethod
    def _field_to_drop(code: int, detail: str, sent: dict, dropped: set) -> str | None:
        """Which optional field to leave out next, or None when that will not help."""
        if code not in (400, 422):
            return None
        left = [g for g in OPTIONAL if g not in dropped and any(f in sent for f in OPTIONAL[g])]
        for group in left:
            if ERROR_NAMES[group].search(detail):
                return group
        if TEXT_ONLY.search(detail) or NO_AUDIO.search(detail):
            return None
        return left[0] if left else None

    def _explain(self, code: int, detail: str) -> HowItSoundsError:
        said = " ".join(detail.split())[:300]
        if code in (401, 403):
            return HowItSoundsError(
                f"The model server refused the request ({code}). Set HOW_IT_SOUNDS_KEY to its key."
            )
        if TEXT_ONLY.search(detail):
            return HowItSoundsError(
                "This is a text-only model: it cannot take sound. Serve an audio model. "
                f"The server said: {said}"
            )
        if NO_AUDIO.search(detail):
            return HowItSoundsError(
                "This server refuses audio. It needs an audio model, and llama-server needs that "
                f"model's --mmproj file as well. The server said: {said}"
            )
        if code == 404 and not said:
            return HowItSoundsError(f"No OpenAI-style chat endpoint at {self.url} (404).")
        return HowItSoundsError(f"The model server answered {code}: {said}")


def as_choice(options: list[str], chances: list[float]) -> Choice:
    best = options[chances.index(max(chances))]
    return best, {o: round(float(p), 3) for o, p in zip(options, chances, strict=True)}
