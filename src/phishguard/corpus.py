"""Synthetic email corpus for the phishing/spam detector.

Every sender, brand, domain and message in this module is fictional and
generated in code from templates with a fixed seed. No real mail, no real
brands and no live lookups are involved anywhere in this project.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

LABELS = ("legit", "spam", "phishing")

# Fictional brands used across the corpus, URL allowlist and header checks.
BRANDS = {
    "Northwind Bank": "northwindbank.com",
    "Portside Mail": "portsidemail.com",
    "Verdian University": "verdianuniversity.edu",
    "Zarnia Post": "zarniapost.com",
}

ALLOWLISTED_DOMAINS = frozenset(BRANDS.values())


@dataclass
class Email:
    subject: str
    body: str
    sender_name: str
    sender_email: str
    reply_to: str = ""
    urls: list[str] = field(default_factory=list)
    spf: str = "pass"  # simulated alignment result: pass / softfail / fail
    dkim: str = "pass"  # simulated alignment result: pass / fail
    label: str = "legit"

    @property
    def text(self) -> str:
        return f"{self.subject} {self.body}"


_LEGIT_TEMPLATES = [
    ("Your {brand} statement is ready",
     "Hello, your monthly statement is ready to view in the app. "
     "No action is needed. Thank you for banking with us."),
    ("Meeting reminder: project sync",
     "Hi team, a reminder that our project sync is scheduled for tomorrow "
     "morning. Please bring your progress notes and open questions."),
    ("Your parcel is on its way",
     "Good news, your parcel has left the sorting centre and should arrive "
     "within two working days. You can follow its journey with the tracking "
     "number in your account."),
    ("Course timetable update",
     "Dear student, the timetable for next term has been published. "
     "Please check your course page for room changes and reading lists."),
    ("Receipt for your recent payment",
     "Thank you for your payment. This receipt confirms the amount paid "
     "and the reference number for your records. Keep it for your files."),
    ("Library book due soon",
     "A friendly reminder that the book you borrowed is due back next week. "
     "You can renew it online if you need more time."),
]

_SPAM_TEMPLATES = [
    ("HUGE SALE ends tonight!!!",
     "Discount discount discount! Save up to ninety percent on everything. "
     "Limited offer, buy now, cheap prices, order today and get a free gift."),
    ("You won a prize, claim now",
     "Congratulations winner! You have been selected for a cash prize. "
     "Claim your reward now, offer expires soon, act fast and buy today."),
    ("Cheap deals, lowest prices online",
     "Best prices guaranteed, wholesale discount, clearance sale. "
     "Order now for a free bonus gift, limited stock, cheap cheap cheap."),
    ("Grow your income fast",
     "Make money from home with our amazing system. Buy our course today, "
     "special discount for early buyers, limited offer, act now."),
    ("Free webinar: sell more stuff",
     "Join our free webinar and learn how to sell more. Special offer for "
     "attendees, discount code inside, register now, limited seats."),
]

_PHISHING_TEMPLATES = [
    ("URGENT: verify your account now",
     "Dear customer, we detected unusual activity on your account. "
     "Verify your identity immediately or your account will be suspended. "
     "Click the link below and enter your password to confirm."),
    ("Your password expires today",
     "Your password will expire today. Update your credentials now to avoid "
     "losing access. Sign in using the secure link below and confirm your "
     "account details."),
    ("Unusual sign-in attempt blocked",
     "We blocked an unusual sign-in attempt. To secure your account, "
     "verify your login details right away using the link below. "
     "Failure to verify will lock your account."),
    ("Payment failed: update billing details",
     "Your recent payment failed. Update your billing information and "
     "card details immediately to keep your service active. "
     "Confirm your account using the link below."),
    ("Account suspended: action required",
     "Your account has been suspended for security reasons. "
     "Restore access by verifying your identity and password now. "
     "Click below to unlock your account."),
]

_LEGIT_SENDERS = [
    ("Northwind Bank", "alerts@northwindbank.com"),
    ("Portside Mail", "team@portsidemail.com"),
    ("Verdian University", "registrar@verdianuniversity.edu"),
    ("Zarnia Post", "tracking@zarniapost.com"),
]

_SPAM_SENDERS = [
    ("Mega Deals", "promo@mega-deals.example.com"),
    ("Prize Centre", "winner@prize-centre.example.com"),
    ("Shop Now", "offers@shop-now.example.com"),
]

# Lookalike / spoofed senders: fictional brands imitated by fake domains.
_PHISHING_SENDERS = [
    ("Northwind Bank", "support@northwindbnak.com"),
    ("Northwind Bank Security", "security@northwind-bank-secure.com"),
    ("Portside Mail", "verify@portsidemail-verify.com"),
    ("Verdian University", "admin@verdianuniversity-login.com"),
    ("Zarnia Post", "delivery@zarnia-post-tracking.com"),
]

_LEGIT_URLS = [
    "https://northwindbank.com/statements",
    "https://portsidemail.com/inbox",
    "https://verdianuniversity.edu/timetable",
    "https://zarniapost.com/track",
]

_SPAM_URLS = [
    "https://mega-deals.example.com/sale",
    "https://prize-centre.example.com/claim",
    "https://shop-now.example.com/offers",
]

_PHISHING_URLS = [
    "http://northwindbnak.com/login/verify",
    "http://northwind-bank-secure.com/account/update",
    "http://portsidemail-verify.com/secure/login",
    "http://185.220.101.47/verdianuniversity/login",
    "http://zarnia-post-tracking.com/account/verify",
]


def _make_email(rng: random.Random, label: str) -> Email:
    if label == "legit":
        subject, body = rng.choice(_LEGIT_TEMPLATES)
        name, addr = rng.choice(_LEGIT_SENDERS)
        urls = [rng.choice(_LEGIT_URLS)] if rng.random() < 0.6 else []
        return Email(subject.format(brand=name), body, name, addr,
                     reply_to=addr, urls=urls, spf="pass", dkim="pass",
                     label=label)
    if label == "spam":
        subject, body = rng.choice(_SPAM_TEMPLATES)
        name, addr = rng.choice(_SPAM_SENDERS)
        return Email(subject, body, name, addr, reply_to=addr,
                     urls=[rng.choice(_SPAM_URLS)], spf="pass", dkim="pass",
                     label=label)
    subject, body = rng.choice(_PHISHING_TEMPLATES)
    name, addr = rng.choice(_PHISHING_SENDERS)
    reply_to = rng.choice(["", "help@quick-reply.example.com", addr])
    spf = rng.choice(["fail", "softfail", "pass"])
    dkim = rng.choice(["fail", "pass"])
    return Email(subject, body, name, addr, reply_to=reply_to,
                 urls=[rng.choice(_PHISHING_URLS)], spf=spf, dkim=dkim,
                 label=label)


def generate_corpus(n_per_class: int = 40, seed: int = 42) -> list[Email]:
    """Generate a balanced, deterministic synthetic corpus."""
    rng = random.Random(seed)
    emails: list[Email] = []
    for label in LABELS:
        for _ in range(n_per_class):
            emails.append(_make_email(rng, label))
    rng.shuffle(emails)
    return emails


def split_corpus(emails: list[Email], test_fraction: float = 0.25,
                 seed: int = 7) -> tuple[list[Email], list[Email]]:
    """Stratified deterministic train/test split."""
    rng = random.Random(seed)
    train: list[Email] = []
    test: list[Email] = []
    for label in LABELS:
        group = [e for e in emails if e.label == label]
        rng.shuffle(group)
        n_test = max(1, int(round(len(group) * test_fraction)))
        test.extend(group[:n_test])
        train.extend(group[n_test:])
    return train, test


def adversarial_cases() -> list[tuple[Email, str]]:
    """Hand-built edge cases with the maximum acceptable verdict.

    Returns (email, max_verdict) pairs where max_verdict is one of
    "Safe", "Suspicious", "Phishing" ordered by severity.
    """
    homograph = Email(
        subject="Verify your Northwind Bank account",
        body="Dear customer, verify your identity immediately. "
             "Enter your password using the link below to unlock your account.",
        sender_name="Northwind Bank",
        sender_email="support@northwindbnak.com",
        reply_to="help@quick-reply.example.com",
        urls=["http://northwindbnak.com/login/verify"],
        spf="fail", dkim="fail", label="phishing",
    )
    urgent_legit = Email(
        subject="Urgent: planned maintenance tonight",
        body="Hi team, urgent notice: planned maintenance tonight from "
             "midnight. Email will be unavailable for one hour. "
             "No action is needed from you.",
        sender_name="Portside Mail",
        sender_email="team@portsidemail.com",
        reply_to="team@portsidemail.com",
        urls=[], spf="pass", dkim="pass", label="legit",
    )
    legit_receipt = Email(
        subject="Receipt for your recent payment",
        body="Thank you for your payment. This receipt confirms the amount "
             "paid and the reference number for your records.",
        sender_name="Northwind Bank",
        sender_email="alerts@northwindbank.com",
        reply_to="alerts@northwindbank.com",
        urls=["https://northwindbank.com/statements"],
        spf="pass", dkim="pass", label="legit",
    )
    ip_phishing = Email(
        subject="Account suspended: action required",
        body="Your account has been suspended. Restore access by verifying "
             "your identity and password now using the link below.",
        sender_name="Verdian University",
        sender_email="admin@verdianuniversity-login.com",
        reply_to="",
        urls=["http://185.220.101.47/verdianuniversity/login"],
        spf="fail", dkim="fail", label="phishing",
    )
    return [
        (homograph, "Phishing"),
        (urgent_legit, "Suspicious"),
        (legit_receipt, "Safe"),
        (ip_phishing, "Phishing"),
    ]
