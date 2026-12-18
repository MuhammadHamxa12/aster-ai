"""Read bounded public HTML for evidence. Page content is always treated as data."""

import ipaddress
import re
import socket
import ssl
from dataclasses import dataclass
from functools import lru_cache
from html.parser import HTMLParser
from http.client import HTTPSConnection
from urllib.parse import urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser


USER_AGENT = "AsterAI/1.0 (https://github.com/MuhammadHamxa12/aster-ai)"
TLS = ssl.create_default_context()
SKIP = {"script", "style", "nav", "header", "footer", "aside", "noscript", "form", "svg", "sup", "button"}
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
DATES = {"article:published_time", "article:modified_time", "og:updated_time", "datepublished", "datemodified"}


@dataclass(frozen=True)
class Block:
    heading: str
    kind: str
    text: str


@dataclass(frozen=True)
class WebPage:
    blocks: tuple[Block, ...]
    dates: tuple[str, ...]


class PageParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []
        self.heading = ""
        self.kind = ""
        self.parts = []
        self.blocks = []
        self.dates = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        hidden = (bool(self.stack and self.stack[-1][1]) or tag in SKIP
                  or attributes.get("aria-hidden") == "true" or "hidden" in attributes)
        if tag not in VOID:
            self.stack.append((tag, hidden))
        if hidden:
            return
        if tag == "meta":
            name = (attributes.get("property") or attributes.get("name") or attributes.get("itemprop") or "").casefold()
            if name in DATES and attributes.get("content"):
                self.dates.append(attributes["content"])
        if not self.kind and (tag in HEADINGS or tag in {"p", "li", "tr"}):
            self.kind = tag
            self.parts = []
        if self.kind == "tr" and tag in {"td", "th"}:
            self.parts.append(" | ")

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                hidden = self.stack[i][1]
                del self.stack[i:]
                break
        else:
            return
        if hidden or tag != self.kind:
            return
        text = " ".join("".join(self.parts).split()).strip(" |")
        if tag in HEADINGS and text:
            self.heading = text[:160]
        elif text and len(self.blocks) < 500:
            self.blocks.append(Block(self.heading, tag, text[:1600]))
        self.kind = ""
        self.parts = []

    def handle_data(self, data):
        if self.kind and not (self.stack and self.stack[-1][1]):
            self.parts.append(data)


def parse_page(text):
    parser = PageParser()
    parser.feed(text)
    parser.close()
    return WebPage(tuple(parser.blocks), tuple(parser.dates))


def public_host(url):
    info = urlsplit(url)
    if info.scheme != "https" or not info.hostname or info.username or info.password or info.port not in {None, 443}:
        raise ValueError("Only public HTTPS pages on port 443 are supported.")
    host = info.hostname.encode("idna").decode("ascii")
    if "." not in host or "\\" in url:
        raise ValueError("Invalid public hostname.")
    return info, host


def resolve_public_ips(host):
    addresses = tuple(dict.fromkeys(info[4][0] for info in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)))
    parsed = [ipaddress.ip_address(address) for address in addresses]
    if not parsed or any(not ip.is_global or ip.is_multicast or getattr(ip, "sixtofour", None)
                         or getattr(ip, "teredo", None) for ip in parsed):
        raise ValueError("Destination resolves to a non-public address.")
    return sorted(addresses, key=lambda address: ":" in address)


class PinnedConnection(HTTPSConnection):
    def __init__(self, hostname, address):
        super().__init__(hostname, timeout=2, context=TLS)
        self.address = address

    def connect(self):
        with socket.create_connection((self.address, 443), timeout=self.timeout) as connection:
            self.sock = self._context.wrap_socket(connection, server_hostname=self.host)


def read_https(url, limit, accepted, *, redirect_bucket=None):
    info, host = public_host(url)
    addresses = resolve_public_ips(host)
    path = urlunsplit(("", "", info.path or "/", info.query, ""))
    for address in addresses[:2]:
        connection = PinnedConnection(host, address)
        try:
            connection.request("GET", path, headers={"User-Agent": USER_AGENT, "Accept": ", ".join(accepted)})
            response = connection.getresponse()
            if redirect_bucket is not None and response.status in {301, 302, 307, 308}:
                target = urljoin(url, response.headers.get("Location", ""))
                if public_host(target)[1] == host and robots_rules(host, redirect_bucket).can_fetch("AsterAI", target):
                    return read_https(target, limit, accepted)
                return response.status, ""
            if response.status != 200 or response.headers.get_content_type() not in accepted:
                return response.status, ""
            data = response.read(limit + 1)
            if len(data) > limit:
                return response.status, ""
            try:
                return response.status, data.decode(response.headers.get_content_charset() or "utf-8", errors="replace")
            except LookupError:
                return response.status, data.decode("utf-8", errors="replace")
        except OSError:
            continue
        finally:
            connection.close()
    return 0, ""


@lru_cache(maxsize=128)
def robots_rules(host, bucket):
    status, text = read_https(f"https://{host}/robots.txt", 64_000, ("text/plain",))
    rules = RobotFileParser()
    if status == 404:
        rules.allow_all = True
    elif status == 200 and text:
        rules.parse(text.splitlines())
    else:
        rules.disallow_all = True
    return rules


@lru_cache(maxsize=128)
def read_public_page(url, bucket):
    _, host = public_host(url)
    if not robots_rules(host, bucket).can_fetch("AsterAI", url):
        return WebPage((), ())
    _, text = read_https(url, 600_000, ("text/html", "application/xhtml+xml"))
    return parse_page(text) if text else WebPage((), ())
