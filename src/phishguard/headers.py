"""Simulated header alignment checks.

SPF/DKIM results arrive as fields on the synthetic Email objects; this
module never performs a live DNS lookup. It checks the three classic
spoofing signals that can be read off the headers themselves.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .corpus import ALLOWLISTED_DOMAINS, BRANDS, Email

_WEIGHTS = {
    "display_name_spoof": 0.40,
    "reply_to_mismatch": 0.30,
    "spf_fail": 0.25,
    "spf_softfail": 0.10,
    "dkim_fail": 0.20,
}


@dataclass
class HeaderReport:
    score: float
    flags: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)


def _domain(address: str) -> str:
    return address.rsplit("@", 1)[-1].strip().lower() if "@" in address else ""


def analyse_headers(email: Email) -> HeaderReport:
    flags: list[str] = []
    evidence: list[str] = []
    sender_domain = _domain(email.sender_email)

    for brand, domain in BRANDS.items():
        if brand.lower() in email.sender_name.lower() and sender_domain != domain:
            flags.append("display_name_spoof")
            evidence.append(
                f"display name claims '{brand}' but the sender domain is "
                f"{sender_domain}, not {domain}")
            break

    if email.reply_to:
        reply_domain = _domain(email.reply_to)
        if reply_domain and reply_domain != sender_domain:
            flags.append("reply_to_mismatch")
            evidence.append(
                f"Reply-To domain ({reply_domain}) differs from sender "
                f"domain ({sender_domain})")

    if email.spf == "fail":
        flags.append("spf_fail")
        evidence.append("simulated SPF alignment: fail")
    elif email.spf == "softfail":
        flags.append("spf_softfail")
        evidence.append("simulated SPF alignment: softfail")

    if email.dkim == "fail":
        flags.append("dkim_fail")
        evidence.append("simulated DKIM alignment: fail")

    score = min(1.0, sum(_WEIGHTS[f] for f in flags))
    return HeaderReport(score=score, flags=flags, evidence=evidence)


def sender_is_allowlisted(email: Email) -> bool:
    return _domain(email.sender_email) in ALLOWLISTED_DOMAINS
