"""Outbound URL guard for model and judge endpoints (SSRF protection).

In remote mode (Cloud Build) ``BASE_URL`` and the judge ``baseUrl`` come from
user-controlled configuration, so the runner must not be pointed at the
metadata server, link-local, loopback or private (VPC) addresses.

This is a port of ``decision/decisioneval/egress.py`` without the aiohttp
resolver: the main runner talks to providers through many SDKs, so the guard
runs once before the run starts. It checks the scheme, refuses credentials in
the URL and well-known internal host names, and resolves host names so that
every address they map to must be public.

``EVAL_EGRESS_ALLOW_PRIVATE=1`` turns the guard off. It exists for QA/dev
stacks whose mock model runs on localhost; never set it in production.
"""

from __future__ import annotations

import ipaddress
import os
import socket
from typing import Callable, Iterable
from urllib.parse import urlsplit

ALLOW_PRIVATE_ENV = "EVAL_EGRESS_ALLOW_PRIVATE"

BLOCKED_HOSTS = frozenset({"localhost", "metadata", "metadata.google.internal"})

# IPv6 forms that carry an IPv4 address a gateway may route to; a model host has no need of them.
TRANSITION_NETWORKS = tuple(
    ipaddress.ip_network(network)
    for network in (
        "::/96",
        "::ffff:0:0:0/96",
        "64:ff9b::/96",
        "64:ff9b:1::/48",
        "2002::/16",
        "2001::/32",
    )
)

Resolver = Callable[[str], Iterable[str]]


class EgressRefused(ValueError):
    """The URL, or an address it resolves to, is not on the public internet."""


def private_egress_allowed() -> bool:
    """True when the QA/dev override is set (default: off)."""
    return os.getenv(ALLOW_PRIVATE_ENV, "").strip().lower() in {"1", "true", "yes"}


def is_public_address(address: str) -> bool:
    """True only for globally routable IP addresses."""
    ip = ipaddress.ip_address(address.split("%", 1)[0])
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return ip.ipv4_mapped.is_global
        if any(ip in network for network in TRANSITION_NETWORKS):
            return False
    return ip.is_global


def _system_resolver(host: str) -> list[str]:
    infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
    return sorted({str(info[4][0]) for info in infos})


def check_url(url: str, *, what: str = "model url", resolver: Resolver | None = None) -> None:
    """Refuse a URL an outbound model/judge call must never reach.

    Raises:
        EgressRefused: scheme is not http(s), the URL carries credentials, or
            the host is (or resolves to) a non-public address.
    """
    parts = urlsplit(url.strip())
    if parts.scheme not in ("http", "https"):
        raise EgressRefused(f"{what} must be http(s), not {parts.scheme or 'missing'}")
    if parts.username is not None or parts.password is not None:
        raise EgressRefused(f"{what} must not carry credentials")
    host = parts.hostname
    if not host:
        raise EgressRefused(f"{what} has no host")
    if host.rstrip(".").lower() in BLOCKED_HOSTS:
        raise EgressRefused(f"{what} host {host} is not public")
    try:
        public = is_public_address(host)
    except ValueError:
        public = None  # a host name, not an IP literal
    if public is not None:
        if not public:
            raise EgressRefused(f"{what} address {host} is not public")
        return
    # A host name: every address it resolves to must be public.
    try:
        addresses = list((resolver or _system_resolver)(host))
    except OSError:
        return  # unresolvable now: the call itself will fail to connect
    for address in addresses:
        if not is_public_address(address):
            raise EgressRefused(f"{what} host {host} resolves to a non-public address")


def guard_url(url: str | None, *, what: str = "model url", resolver: Resolver | None = None) -> None:
    """Apply ``check_url`` unless the URL is empty or the QA/dev override is set."""
    if not url or private_egress_allowed():
        return
    check_url(url, what=what, resolver=resolver)
