"""Reading a server's address strictly, because the sound goes where the address points.

Two readers of one odd address can see two different hosts: one stops at the first colon, another
at the last. So an address has to match one plain form as a whole, and the address that is used is
built from the parts that were checked, never from the text that was typed.
"""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass

from how_it_sounds import HowItSoundsError

# No user name, no %, no spaces, no backslash, no query: nothing that could hide another host.
PLAIN = re.compile(
    r"(?P<scheme>https?)://"
    r"(?:\[(?P<six>[0-9a-f:.]+)\]|(?P<host>[a-z0-9._-]+))"
    r"(?::(?P<port>[0-9]{1,5}))?"
    r"(?P<path>(?:/[a-z0-9._~-]*)*)",
    re.IGNORECASE | re.ASCII,
)


@dataclass(frozen=True)
class Address:
    scheme: str
    host: str
    port: int | None
    path: str  # up to and including /v1

    @property
    def url(self) -> str:
        host = f"[{self.host}]" if ":" in self.host else self.host
        port = "" if self.port is None else f":{self.port}"
        return f"{self.scheme}://{host}{port}{self.path}"

    @property
    def is_loopback(self) -> bool:
        """This computer: the name localhost, or a loopback IP address. No name is looked up."""
        if self.host == "localhost":
            return True
        try:
            return ipaddress.ip_address(self.host).is_loopback
        except ValueError:
            return False


def parse(url: str | None) -> Address:
    """The checked parts of an address, or an error that says why it is refused."""
    match = PLAIN.fullmatch(str(url or ""))
    port = int(match["port"]) if match and match["port"] else None
    if not match or port == 0 or (port or 0) > 65535:
        raise HowItSoundsError(
            f'Refused: "{url}" is not a plain server address. It could point to another computer, '
            "and then the sound would leave the computer. Use the form http://127.0.0.1:8080."
        )
    if match["six"]:
        try:
            ipaddress.IPv6Address(match["six"])
        except ValueError:
            return parse(None)
    path = match["path"].rstrip("/").removesuffix("/chat/completions")
    if not path.endswith("/v1"):
        path += "/v1"
    return Address(match["scheme"].lower(), (match["six"] or match["host"]).lower(), port, path)


def base_url(url: str) -> str:
    """The address up to and including /v1, however much of it the user typed."""
    return parse(url).url


def is_loopback(url: str) -> bool:
    try:
        return parse(url).is_loopback
    except HowItSoundsError:
        return False


def same_server(one: str | None, other: str | None) -> bool:
    try:
        return parse(one) == parse(other)
    except HowItSoundsError:
        return False
