import pytest

from phishguard.corpus import Email, adversarial_cases
from phishguard.detector import Detector


@pytest.fixture(scope="module")
def detector():
    return Detector.trained_on_default_corpus()


def _email(**kw):
    base = dict(subject="s", body="b", sender_name="Northwind Bank",
                sender_email="alerts@northwindbank.com",
                reply_to="alerts@northwindbank.com", urls=[],
                spf="pass", dkim="pass", label="legit")
    base.update(kw)
    return Email(**base)


def test_untrained_detector_refuses():
    with pytest.raises(RuntimeError):
        Detector().classify(_email())


def test_legit_receipt_is_safe(detector):
    verdict = detector.classify(_email(
        subject="Receipt for your recent payment",
        body="Thank you for your payment. This receipt confirms the amount "
             "paid and the reference number for your records.",
        urls=["https://northwindbank.com/statements"]))
    assert verdict.verdict == "Safe"
    assert verdict.evidence


def test_lookalike_phishing_is_phishing(detector):
    verdict = detector.classify(_email(
        subject="URGENT: verify your account now",
        body="Dear customer, verify your identity immediately or your "
             "account will be suspended. Enter your password below.",
        sender_email="support@northwindbnak.com",
        reply_to="help@quick-reply.example.com",
        urls=["http://northwindbnak.com/login/verify"],
        spf="fail", dkim="fail", label="phishing"))
    assert verdict.verdict == "Phishing"
    assert verdict.phishing_risk >= 0.55
    assert any("lookalike" in e or "edit" in e for e in verdict.evidence)


def test_spam_is_suspicious_not_phishing(detector):
    verdict = detector.classify(_email(
        subject="HUGE SALE ends tonight!!!",
        body="Discount discount discount! Save up to ninety percent. "
             "Limited offer, buy now, cheap prices, free gift.",
        sender_name="Mega Deals",
        sender_email="promo@mega-deals.example.com",
        reply_to="promo@mega-deals.example.com",
        urls=["https://mega-deals.example.com/sale"], label="spam"))
    assert verdict.verdict == "Suspicious"
    assert verdict.spam_prob >= 0.5


def test_every_verdict_has_evidence_and_why_not(detector):
    for email, _ in adversarial_cases():
        verdict = detector.classify(email)
        assert verdict.evidence
        assert verdict.why_not
        assert 0.0 <= verdict.phishing_risk <= 1.0


def test_adversarial_cases_pass(detector):
    from phishguard.detector import VERDICTS
    for email, max_verdict in adversarial_cases():
        verdict = detector.classify(email)
        if max_verdict == "Phishing":
            assert verdict.verdict == "Phishing", email.subject
        else:
            assert VERDICTS.index(verdict.verdict) <= \
                VERDICTS.index(max_verdict), email.subject
