"""Command-line interface: demo, benchmark, check."""

from __future__ import annotations

import argparse
import os
import sys

from .benchmark import format_report, run_benchmark
from .corpus import Email, adversarial_cases
from .detector import Detector


def _demo_emails() -> list[Email]:
    legit = Email(
        subject="Your Northwind Bank statement is ready",
        body="Hello, your monthly statement is ready to view in the app. "
             "No action is needed. Thank you for banking with us.",
        sender_name="Northwind Bank",
        sender_email="alerts@northwindbank.com",
        reply_to="alerts@northwindbank.com",
        urls=["https://northwindbank.com/statements"],
        spf="pass", dkim="pass", label="legit")
    spam = Email(
        subject="HUGE SALE ends tonight!!!",
        body="Discount discount discount! Save up to ninety percent on "
             "everything. Limited offer, buy now, cheap prices, order "
             "today and get a free gift.",
        sender_name="Mega Deals",
        sender_email="promo@mega-deals.example.com",
        reply_to="promo@mega-deals.example.com",
        urls=["https://mega-deals.example.com/sale"],
        spf="pass", dkim="pass", label="spam")
    phishing = Email(
        subject="URGENT: verify your account now",
        body="Dear customer, we detected unusual activity on your account. "
             "Verify your identity immediately or your account will be "
             "suspended. Click the link below and enter your password.",
        sender_name="Northwind Bank",
        sender_email="support@northwindbnak.com",
        reply_to="help@quick-reply.example.com",
        urls=["http://northwindbnak.com/login/verify"],
        spf="fail", dkim="fail", label="phishing")
    return [legit, spam, phishing] + [e for e, _ in adversarial_cases()]


def _run_demo(out_dir: str) -> int:
    detector = Detector.trained_on_default_corpus()
    lines = ["Phishing & Spam Detector demo (fictional messages only)"]
    for email in _demo_emails():
        verdict = detector.classify(email)
        lines.append(f"\n[{email.label}] {email.subject}")
        lines.append(f"  from: {email.sender_name} <{email.sender_email}>")
        lines.append(f"  verdict: {verdict.summary()}")
        for item in verdict.evidence:
            lines.append(f"  evidence: {item}")
        lines.append(f"  why not: {verdict.why_not}")
    report = "\n".join(lines)
    print(report)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "demo_report.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(report + "\n")
    print(f"\nreport written to {path}")
    return 0


def _run_benchmark(out_dir: str) -> int:
    report = format_report(run_benchmark())
    print(report)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "benchmark_report.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(report + "\n")
    print(f"\nreport written to {path}")
    return 0


def _run_check(args: argparse.Namespace) -> int:
    email = Email(subject=args.subject, body=args.body,
                  sender_name=args.from_name, sender_email=args.from_email,
                  reply_to=args.reply_to or "", urls=args.url or [],
                  spf=args.spf, dkim=args.dkim, label="legit")
    verdict = Detector.trained_on_default_corpus().classify(email)
    print(verdict.summary())
    for item in verdict.evidence:
        print(f"  evidence: {item}")
    print(f"  why not: {verdict.why_not}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="phishguard",
        description="Offline phishing & spam detector (fictional data demo).")
    parser.add_argument("--out-dir", default="outputs",
                        help="directory for report files (default: outputs)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="classify the bundled fictional messages")
    sub.add_parser("benchmark", help="run the held-out benchmark")
    check = sub.add_parser("check", help="classify one message")
    check.add_argument("--subject", required=True)
    check.add_argument("--body", required=True)
    check.add_argument("--from-name", required=True)
    check.add_argument("--from-email", required=True)
    check.add_argument("--reply-to", default="")
    check.add_argument("--url", action="append", default=[])
    check.add_argument("--spf", default="pass",
                       choices=["pass", "softfail", "fail"])
    check.add_argument("--dkim", default="pass", choices=["pass", "fail"])
    args = parser.parse_args(argv)
    if args.command == "demo":
        return _run_demo(args.out_dir)
    if args.command == "benchmark":
        return _run_benchmark(args.out_dir)
    return _run_check(args)


if __name__ == "__main__":
    sys.exit(main())
