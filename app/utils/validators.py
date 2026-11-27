"""URL validation and SSRF protection.

Every URL we fetch (the submitted one, every redirect hop and every sub-page) goes through
``resolve_and_validate``. It:

1. normalises the URL and only allows http/https on standard web ports,
2. rejects credentials in the URL and obviously internal hostnames,
3. resolves DNS and rejects the request if *any* resolved address is not a public,
   globally routable address (private, loopback, link-local / cloud metadata,
   multicast, reserved, CGNAT, IPv4-mapped IPv6 ...).

The resolved IP is returned so the fetcher can *pin* the connection to it, which closes
the DNS-rebinding window between "check" and "connect".
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from dataclasses import dataclass
from urllib.parse import urlsplit, urlunsplit

ALLOWED_SCHEMES = {"http", "https"}
ALLOWED_PORTS = {80, 443, 8080, 8443}
BLOCKED_HOST_SUFFIXES = (".local", ".localhost", ".internal", ".intranet", ".lan", ".home.arpa", ".corp")
BLOCKED_HOSTS = {"localhost", "metadata.google.internal", "metadata"}


class URLValidationError(ValueError):
    """Raised when a URL is malformed or not allowed."""

    def __init__(self, message: str, code: str = "INVALID_URL"):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class ValidatedURL:
    url: str  # normalised URL
    scheme: str
    host: str  # hostname (IDNA-encoded)
    port: int
    ip: str  # pinned public IP to connect to


def normalize_url(raw: str) -> str:
    """Add a scheme if missing, lowercase scheme/host, drop fragment."""
    raw = raw.strip()
    if not raw:
        raise URLValidationError("URL is empty")
    if any(c.isspace() for c in raw) or any(ord(c) < 32 for c in raw):
        raise URLValidationError("URL contains whitespace or control characters")
    if "://" not in raw:
        raw = "https://" + raw

    parts = urlsplit(raw)
    scheme = parts.scheme.lower()
    if scheme not in ALLOWED_SCHEMES:
        raise URLValidationError(f"Only http and https URLs are supported (got '{scheme}')")
    if parts.username or parts.password:
        raise URLValidationError("URLs with embedded credentials are not allowed")
    if not parts.hostname:
        raise URLValidationError("URL has no hostname")

    try:
        host = parts.hostname.encode("idna").decode("ascii").lower().rstrip(".")
    except UnicodeError as exc:
        raise URLValidationError("Hostname is not a valid domain name") from exc

    try:
        port = parts.port
    except ValueError as exc:
        raise URLValidationError("URL has an invalid port") from exc

    netloc = f"[{host}]" if ":" in host else host
    default_port = 443 if scheme == "https" else 80
    if port and port != default_port:
        netloc += f":{port}"
    return urlunsplit((scheme, netloc, parts.path or "/", parts.query, ""))


def is_public_ip(ip_str: str) -> bool:
    ip = ipaddress.ip_address(ip_str)
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped:
            return is_public_ip(str(ip.ipv4_mapped))
        if ip.sixtofour:
            return is_public_ip(str(ip.sixtofour))
        if ip.teredo:
            return False
    # `is_global` excludes private, loopback, link-local (169.254/16 incl. cloud metadata),
    # CGNAT 100.64/10, reserved, documentation and unspecified ranges.
    return ip.is_global and not ip.is_multicast and not ip.is_reserved


def _check_host_syntax(host: str, port: int) -> None:
    if port not in ALLOWED_PORTS:
        raise URLValidationError(f"Port {port} is not allowed", code="BLOCKED_URL")
    if host in BLOCKED_HOSTS or host.endswith(BLOCKED_HOST_SUFFIXES):
        raise URLValidationError("Internal hostnames are not allowed", code="BLOCKED_URL")
    try:
        ipaddress.ip_address(host)
        is_ip_literal = True
    except ValueError:
        is_ip_literal = False
    if not is_ip_literal and "." not in host:
        raise URLValidationError("Hostname must be a fully qualified domain", code="INVALID_URL")


async def resolve_and_validate(raw_url: str) -> ValidatedURL:
    """Normalise, resolve and SSRF-check a URL. Returns the pinned IP to connect to."""
    url = normalize_url(raw_url)
    parts = urlsplit(url)
    scheme = parts.scheme
    host = parts.hostname or ""
    port = parts.port or (443 if scheme == "https" else 80)
    _check_host_syntax(host, port)

    loop = asyncio.get_running_loop()
    try:
        infos = await asyncio.wait_for(loop.getaddrinfo(host, port, type=socket.SOCK_STREAM), timeout=5)
    except (socket.gaierror, UnicodeError) as exc:
        raise URLValidationError(
            f"Domain '{host}' could not be resolved", code="DNS_RESOLUTION_FAILED"
        ) from exc
    except TimeoutError as exc:
        raise URLValidationError(f"DNS lookup for '{host}' timed out", code="DNS_RESOLUTION_FAILED") from exc

    addresses = sorted({info[4][0] for info in infos})
    if not addresses:
        raise URLValidationError(f"Domain '{host}' has no addresses", code="DNS_RESOLUTION_FAILED")
    blocked = [a for a in addresses if not is_public_ip(a.split("%")[0])]
    if blocked:
        raise URLValidationError(
            "URL resolves to a private, loopback or otherwise non-public address", code="BLOCKED_URL"
        )

    # Prefer IPv4 for broader connectivity on typical hosting.
    ip = next((a for a in addresses if ":" not in a), addresses[0])
    return ValidatedURL(url=url, scheme=scheme, host=host, port=port, ip=ip)
