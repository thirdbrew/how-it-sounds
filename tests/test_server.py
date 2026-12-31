import numpy as np
import pytest
from conftest import tone

from how_it_sounds import HowItSoundsError, check, config
from how_it_sounds.engines import server

CLIPS = [[tone(1)]]
QUESTION = ["Is this sound high-pitched or low-pitched?"]
OPTIONS = [["high-pitched", "low-pitched"]]


def test_choice_with_probabilities(fake):
    real = fake()
    with server.ServerEar(real.url) as ear:
        assert ear.name == "fake-ear"
        ((best, shares),) = ear.choose(QUESTION, OPTIONS, CLIPS)
        assert best == "low-pitched" and shares["low-pitched"] > 0.9
        assert ear.has_logprobs
        assert ear.last_mass[0] == pytest.approx(0.98, abs=0.01)
    body = real.requests[0]
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["temperature"] == 0 and body["model"] == "fake-ear"
    assert [part["type"] for part in body["messages"][0]["content"]] == ["input_audio", "text"]


def test_choice_without_probabilities_reads_the_letter(fake):
    real = fake(logprobs=False)
    with server.ServerEar(real.url) as ear:
        ((best, shares),) = ear.choose2(QUESTION, OPTIONS, CLIPS)
        assert best == "low-pitched" and shares["low-pitched"] > 0.99
        assert not ear.has_logprobs


def test_two_clips_are_numbered(fake):
    real = fake()
    with server.ServerEar(real.url) as ear:
        ear.ask(["What differs?"], [[tone(1), tone(2)]])
    texts = [p["text"] for p in real.requests[0]["messages"][0]["content"] if p["type"] == "text"]
    assert texts == ["Clip 1:", "Clip 2:", "What differs?"]


@pytest.mark.parametrize("logprobs", [True, False])
def test_think_blocks_are_stripped(fake, logprobs):
    real = fake(think=True, logprobs=logprobs, listing="nothing")
    with server.ServerEar(real.url) as ear:
        assert ear.ask(["What sounds?"], CLIPS) == ["nothing"]
        ((best, _),) = ear.choose2(QUESTION, OPTIONS, CLIPS)
    assert best == "low-pitched"


def test_a_400_on_chat_template_kwargs_drops_the_field_once(fake):
    real = fake(reject_field="chat_template_kwargs")
    with server.ServerEar(real.url) as ear:
        ear.ask(["a"], CLIPS)
        ear.ask(["b"], CLIPS)
    sent = [("chat_template_kwargs" in body) for body in real.requests]
    assert sent == [True, False, False]
    assert all("cache_prompt" in body for body in real.requests)  # nothing else was given up


def test_a_server_that_refuses_logprobs_still_answers(fake):
    real = fake(reject_field="logprobs")
    with server.ServerEar(real.url) as ear:
        ((best, _),) = ear.choose2(QUESTION, OPTIONS, CLIPS)
    assert best == "low-pitched"


def test_nothing_listening():
    with pytest.raises(HowItSoundsError, match="Nothing is listening"):
        server.ServerEar("http://127.0.0.1:9")
    listening = pytest.raises(HowItSoundsError, match="Nothing is listening")
    with server.ServerEar("http://127.0.0.1:9", name="x") as ear, listening:
        ear.ask(["a"], CLIPS)


@pytest.mark.parametrize(
    ("status", "message", "expected"),
    [
        (500, "audio input is not supported - you may need to provide the mmproj", "refuses audio"),
        (400, "At most 0 audio(s) may be provided in one request.", "refuses audio"),
        (400, "some-model is not a multimodal model", "text-only model"),
        (400, "messages[0].content must be a string", "text-only model"),
        (401, "bad key", "HOW_IT_SOUNDS_KEY"),
        (500, "out of memory", "answered 500: .*out of memory"),
    ],
)
def test_clear_errors(fake, status, message, expected):
    real = fake(error=(status, message))
    with server.ServerEar(real.url) as ear, pytest.raises(HowItSoundsError, match=expected):
        ear.ask(["a"], CLIPS)


def test_check_passes_for_a_model_that_hears(fake):
    with server.ServerEar(fake().url) as ear:
        result = check.run(ear)
    assert result["passed"] and result["score"] == 12 and result["control"] <= 6
    assert "PASSED" in check.describe(result)
    assert "not the full one" in check.describe(result)


@pytest.mark.parametrize("logprobs", [True, False])
def test_check_fails_a_server_that_ignores_audio(fake, logprobs):
    with server.ServerEar(fake(deaf=True, logprobs=logprobs).url) as ear:
        result = check.run(ear)
    assert not result["passed"]
    assert result["score"] <= 6 and result["score"] == result["control"]
    assert "may ignore audio" in check.describe(result)


@pytest.mark.parametrize(
    "url",
    [
        "http://192.168.1.20:8080",
        "https://api.example.com/v1",
        "http://127.0.0.1@example.com/",
        "http://0.0.0.0:8080",
        "http://localhost.example.com",
    ],
)
def test_remote_address_is_refused(url):
    with pytest.raises(HowItSoundsError, match="sound would leave the computer"):
        server.ServerEar(url, name="x")


@pytest.mark.parametrize(
    "url", ["http://127.0.0.1:8080", "http://localhost:8000/v1", "http://[::1]:8080"]
)
def test_loopback_is_allowed(url):
    server.require_allowed(url)


def test_remote_is_allowed_only_for_the_saved_address():
    config.save(url="http://192.168.1.20:8080", allow_remote=True)
    server.require_allowed("http://192.168.1.20:8080/v1")
    with pytest.raises(HowItSoundsError):
        server.require_allowed("http://192.168.1.21:8080")


def test_no_proxy_for_loopback_and_no_redirects(monkeypatch):
    monkeypatch.setenv("http_proxy", "http://proxy.example.com:3128")
    handlers = server.opener("http://127.0.0.1:8080").handlers
    assert not [h for h in handlers if getattr(h, "proxies", None)]
    redirect = next(h for h in handlers if isinstance(h, server.NoRedirect))
    assert redirect.redirect_request(None, None, 307, "", {}, "http://example.com") is None


def test_base_url():
    for typed in ("http://h:1", "http://h:1/", "http://h:1/v1", "http://h:1/v1/chat/completions"):
        assert server.base_url(typed) == "http://h:1/v1"


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("A", 0),
        ("B.", 1),
        ("**B**", 1),
        ("(B) a pure tone", 1),
        ("The answer is B.", 1),
        ("A pure tone", 1),  # the article, not the letter A
        ("It is a hissing noise, I think.", 0),
        ("I cannot hear anything.", None),
        ("A clip of some kind", None),
    ],
)
def test_reading_a_written_answer(answer, expected):
    assert server.picked_option(answer, ["a hissing noise", "a pure tone"]) == expected


def test_probabilities_that_miss_the_letters_are_not_used():
    step = {"token": "The", "top_logprobs": [{"token": "The", "logprob": np.log(0.99)}]}
    assert server.chances_from_logprobs({"logprobs": {"content": [step]}}, 2) is None
    assert server.chances_from_logprobs({}, 2) is None


@pytest.mark.parametrize(("share", "read"), [(0.01, True), (0.4, True), (0.6, False)])
def test_a_stray_letter_is_not_an_answer(fake, share, read):
    """A thinking model wants to write "The"; what little falls on a letter falls on A."""
    real = fake(letter_share=share)
    with server.ServerEar(real.url) as ear:
        ((best, _),) = ear.choose(QUESTION, OPTIONS, CLIPS)
        assert ear.read_answers is read
    assert best == ("low-pitched" if read else "high-pitched")


def test_a_model_that_thinks_anyway_gets_room_for_it(fake, monkeypatch):
    real = fake(listing="1.0 - a door")
    plain = real.reply

    def out_of_room(body):
        status, reply = plain(body)
        if body["max_tokens"] < server.ROOM_TO_THINK:
            reply["choices"][0]["message"]["content"] = "<think>Let me listen"
            reply["choices"][0]["finish_reason"] = "length"
        return status, reply

    monkeypatch.setattr(real, "reply", out_of_room)
    with server.ServerEar(real.url) as ear:
        assert ear.ask(["What sounds?"], CLIPS) == ["1.0 - a door"]


def test_both_orders_are_asked_and_a_liking_for_a_letter_cancels_out(fake):
    real = fake(choose=lambda text, options, clips: options[0])
    with server.ServerEar(real.url) as ear:
        ((_, shares),) = ear.choose2(QUESTION, OPTIONS, CLIPS)
    assert shares == {"high-pitched": 0.5, "low-pitched": 0.5}
    texts = [body["messages"][0]["content"][-1]["text"] for body in real.requests]
    assert "A. high-pitched\nB. low-pitched" in texts[0]
    assert "A. low-pitched\nB. high-pitched" in texts[1]


def test_a_redirect_is_not_followed(fake, monkeypatch):
    elsewhere, real = fake(), fake()
    handler = real.httpd.RequestHandlerClass

    def move(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(307)
        self.send_header("Location", elsewhere.url + self.path)
        self.send_header("Content-Length", "0")
        self.end_headers()

    monkeypatch.setattr(handler, "do_POST", move)
    with server.ServerEar(real.url) as ear, pytest.raises(HowItSoundsError, match="307"):
        ear.ask(["a"], CLIPS)
    assert elsewhere.requests == []


def test_a_proxy_never_sees_the_sound(fake, monkeypatch):
    proxy, real = fake(), fake()
    for name in ("http_proxy", "HTTP_PROXY", "all_proxy"):
        monkeypatch.setenv(name, proxy.url)
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    with server.ServerEar(real.url) as ear:
        ear.ask(["a"], CLIPS)
    assert proxy.requests == [] and len(real.requests) == 1


class Ear:
    """Gets `right` questions right with sound and `control` with silence."""

    def __init__(self, right, control):
        self.counts = [right, control]

    def choose2(self, questions, options, wavs):
        right = self.counts.pop(0)
        out = []
        for number, (*_, answer) in enumerate(check.questions()):
            chances = {o: float((o == answer) == (number < right)) for o in options[number]}
            out.append((max(chances, key=chances.get), chances))
        return out


@pytest.mark.parametrize(
    ("right", "control", "passed"),
    [(12, 0, True), (10, 7, True), (9, 0, False), (10, 8, False), (12, 12, False)],
)
def test_what_it_takes_to_pass_the_check(right, control, passed):
    result = check.run(Ear(right, control))
    assert (result["score"], result["control"]) == (right, control)
    assert result["passed"] is passed
