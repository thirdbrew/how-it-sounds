"""Which server addresses count as this computer. A mistake here sends sound away."""

import socket

import pytest

from how_it_sounds import HowItSoundsError, address, config
from how_it_sounds.engines import server


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:x.evil.example:80",
        "http://127.0.0.1:8080:x.evil.example",
        "http://127.0.0.1:",
        "http://127.0.0.1:0",
        "http://127.0.0.1:65536",
        "http://127.0.0.1:+80",
        "http://127.0.0.1:８０",
        "http://user@127.0.0.1:8080",
        "http://evil.example%2F@127.0.0.1:80",
        "http://127.0.0.1\\@evil.example",
        "http://evil.example#@127.0.0.1",
        "http://127.0.0.1%2eevil.example",
        "http://[::1%25evil.example]:80",
        "http://127.0.0.1\t.evil.example",
        "http://127.0.0.1 .evil.example",
        "http://127.0.0.1:8080\n",
        "http://ⓛocalhost",
        "http://127.0.0.1:8080/v1?to=x",
        "ftp://127.0.0.1",
        "127.0.0.1:8080",
        "",
    ],
)
def test_an_odd_address_is_refused_before_anything_is_sent(url, monkeypatch):
    def no_network(*args, **kwargs):
        pytest.fail("a name was looked up")

    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    assert not server.is_loopback(url)
    with pytest.raises(HowItSoundsError, match="is not a plain server address"):
        address.parse(url)
    with pytest.raises(HowItSoundsError, match="sound would leave the computer"):
        server.ServerEar(url, name="x")
    server._allowed_remote.add(url)  # not even with the flag
    with pytest.raises(HowItSoundsError):
        server.allow_remote(url)


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost.",
        "http://localhost.evil.example",
        "http://my-localhost",
        "http://127.0.0.1.nip.io",
        "http://127.1",
        "http://0.0.0.0:8080",
        "http://2130706433",
        "http://[::]:80",
    ],
)
def test_other_names_are_not_this_computer(url):
    assert not server.is_loopback(url)
    with pytest.raises(HowItSoundsError, match="sound would leave the computer"):
        server.require_allowed(url)


def test_the_address_that_is_used_is_built_from_the_checked_parts():
    assert address.base_url("HTTP://LocalHost:08080/v1/") == "http://localhost:8080/v1"
    assert address.base_url("http://[::1]:8080") == "http://[::1]:8080/v1"
    assert address.base_url("http://127.0.0.1/api/v1/chat/completions") == "http://127.0.0.1/api/v1"
    assert server.is_loopback("http://127.9.9.9:1")
    with server.ServerEar("http://LOCALHOST:8080", name="x") as ear:
        assert ear.url == "http://localhost:8080/v1"


def test_same_server():
    assert address.same_server("http://127.0.0.1:80/", "http://127.0.0.1:80/v1")
    assert not address.same_server("http://127.0.0.1:80", "http://127.0.0.1:81")
    assert not address.same_server("nonsense", "nonsense")
    assert not address.same_server(None, "http://127.0.0.1:81")


def test_a_damaged_saved_address_allows_nothing():
    config.save(url="http://127.0.0.1:x.evil.example:80", allow_remote=True)
    with pytest.raises(HowItSoundsError):
        server.require_allowed("http://127.0.0.1:x.evil.example:80")
