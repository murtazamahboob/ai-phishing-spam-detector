"""URL risk analysis, from scratch. Pure string analysis — no network."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from urllib.parse import urlparse

from .corpus import ALLOWLISTED_DOMAINS

_CREDENTIAL_WORDS = ("login", "verify", "secure", "password", "update",
                     "account", "confirm", "unlock", "billing")
_IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")

# Flag weights; the URL score is the capped sum.
_WEIGHTS = {
    "ip_literal": 0.45,
    "lookalike_domain": 0.45,
    "brand_as_subdomain": 0.40,
    "punycode": 0.30,
    "credential_path": 0.25,
    "homograph_digit": 0.25,
    "excessive_subdomains": 0.15,
    "at_sign": 0.15,
    "many_hyphens": 0.10,
    "long_url": 0.10,
}


@dataclass
class UrlReport:
    url: str
    score: float
    flags: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)


def levenshtein(a: str, b: str) -> int:
    """Classic edit distance (insert/delete/substitute, cost 1)."""
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (0 if ca == cb else 1)))
        prev = cur
    return prev[-1]


def _registrable(host: str) -> str:
    """Last two labels of a host (good enough for this fictional data)."""
    parts = host.split(".")
    return ".".join(parts[-2:]) if len(parts) >= 2 else host


def analyse_url(url: str) -> UrlReport:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    path = (parsed.path or "").lower()
    flags: list[str] = []
    evidence: list[str] = []

    if _IP_RE.match(host):
        flags.append("ip_literal")
        evidence.append(f"host is a raw IP address ({host}), not a domain name")

    if "xn--" in host:
        flags.append("punycode")
        evidence.append("host uses punycode (xn--), which can hide lookalike letters")

    registrable = _registrable(host)
    if registrable not in ALLOWLISTED_DOMAINS:
        for allowed in sorted(ALLOWLISTED_DOMAINS):
            dist = levenshtein(registrable, allowed)
            if 0 < dist <= 2:
                flags.append("lookalike_domain")
                evidence.append(
                    f"domain {registrable} is {dist} edit(s) away from "
                    f"allowlisted {allowed}")
                break
        # Brand name used as a subdomain of some other domain.
        for allowed in sorted(ALLOWLISTED_DOMAINS):
            brand_label = allowed.split(".")[0]
            if brand_label in host.split(".")[:-2]:
                flags.append("brand_as_subdomain")
                evidence.append(
                    f"brand name '{brand_label}' appears as a subdomain of "
                    f"{registrable}, not as the real domain")
                break

    labels = host.split(".") if host else []
    if len(labels) > 3:
        flags.append("excessive_subdomains")
        evidence.append(f"host has {len(labels)} labels ({host})")

    # Digit-for-letter substitution inside an alphabetic label (e.g. paypa1).
    for label in labels:
        if any(ch.isdigit() for ch in label) and any(ch.isalpha() for ch in label):
            if "homograph_digit" not in flags:
                flags.append("homograph_digit")
                evidence.append(
                    f"domain label '{label}' mixes digits into letters "
                    "(possible homograph substitution)")
            break

    if host.count("-") >= 3:
        flags.append("many_hyphens")
        evidence.append(f"host contains {host.count('-')} hyphens ({host})")

    hits = [w for w in _CREDENTIAL_WORDS if w in path]
    if hits:
        flags.append("credential_path")
        evidence.append(
            f"URL path contains credential-harvest word(s): {', '.join(hits)}")

    if "@" in url.split("://", 1)[-1].split("/", 1)[0]:
        flags.append("at_sign")
        evidence.append("URL contains '@' before the host, which can mask the real destination")

    if len(url) > 75:
        flags.append("long_url")
        evidence.append(f"URL is unusually long ({len(url)} characters)")

    score = min(1.0, sum(_WEIGHTS[f] for f in flags))
    return UrlReport(url=url, score=score, flags=flags, evidence=evidence)


def analyse_urls(urls: list[str]) -> tuple[float, list[UrlReport]]:
    """Return (max score, per-URL reports). No URLs -> score 0."""
    reports = [analyse_url(u) for u in urls]
    return (max((r.score for r in reports), default=0.0), reports)
