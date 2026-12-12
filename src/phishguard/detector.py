"""Explainable detector: text model + URL risk + header checks.

phishing_risk = 0.5 * text_phishing_prob + 0.3 * url_score + 0.2 * header_score

Verdicts: Phishing (risk >= 0.55, or a very risky URL with supporting text),
Suspicious (risk >= 0.35, or text model says spam), otherwise Safe.
Every verdict carries at least one checkable evidence item and a short
"why not" note for the runner-up outcome.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .corpus import Email, generate_corpus
from .features import TfidfVectorizer
from .headers import analyse_headers, sender_is_allowlisted
from .models import (LogisticRegressionOvR, MultinomialNB, ensemble_proba,
                     predict_label)
from .urlrisk import analyse_urls

VERDICTS = ("Safe", "Suspicious", "Phishing")


@dataclass
class Verdict:
    verdict: str
    phishing_risk: float
    spam_prob: float
    text_probs: dict[str, float]
    url_score: float
    header_score: float
    evidence: list[str] = field(default_factory=list)
    why_not: str = ""

    def summary(self) -> str:
        return (f"{self.verdict} (phishing risk {self.phishing_risk:.2f}, "
                f"spam prob {self.spam_prob:.2f}, URL {self.url_score:.2f}, "
                f"headers {self.header_score:.2f})")


class Detector:
    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer()
        self.nb = MultinomialNB()
        self.lr = LogisticRegressionOvR()
        self._trained = False

    def train(self, emails: list[Email]) -> "Detector":
        docs = [e.text for e in emails]
        labels = [e.label for e in emails]
        self.vectorizer.fit(docs)
        counts = [self.vectorizer.count_vector(d) for d in docs]
        tfidf = self.vectorizer.transform(docs)
        self.nb.fit(counts, labels)
        self.lr.fit(tfidf, labels)
        self._trained = True
        return self

    @classmethod
    def trained_on_default_corpus(cls) -> "Detector":
        return cls().train(generate_corpus())

    def text_proba(self, email: Email) -> dict[str, float]:
        counts = self.vectorizer.count_vector(email.text)
        tfidf = self.vectorizer.transform_one(email.text)
        return ensemble_proba(self.nb, self.lr, counts, tfidf)

    def classify(self, email: Email) -> Verdict:
        if not self._trained:
            raise RuntimeError("Detector.classify called before train()")
        probs = self.text_proba(email)
        url_score, url_reports = analyse_urls(email.urls)
        header_report = analyse_headers(email)
        risk = (0.5 * probs["phishing"] + 0.3 * url_score
                + 0.2 * header_report.score)

        if risk >= 0.55 or (url_score >= 0.8 and probs["phishing"] >= 0.3):
            verdict = "Phishing"
        elif risk >= 0.35 or probs["spam"] >= 0.6:
            verdict = "Suspicious"
        else:
            verdict = "Safe"

        evidence: list[str] = []
        top_label = predict_label(probs)
        counts = self.vectorizer.count_vector(email.text)
        tokens = self.nb.top_tokens(counts, self.vectorizer.vocabulary,
                                    top_label)
        if tokens:
            evidence.append(
                f"text model leans '{top_label}' "
                f"(p={probs[top_label]:.2f}); strongest tokens: "
                f"{', '.join(tokens)}")
        for report in url_reports:
            evidence.extend(f"URL {report.url}: {e}" for e in report.evidence)
        evidence.extend(f"headers: {e}" for e in header_report.evidence)
        if sender_is_allowlisted(email) and not header_report.flags:
            evidence.append("sender domain is allowlisted and header "
                            "alignment checks pass")
        if not evidence:
            evidence.append("no risk signals found in text, URLs or headers")

        ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
        runner_up, runner_p = ranked[1]
        if verdict == "Phishing":
            why_not = (f"not merely Suspicious: combined risk {risk:.2f} "
                       f"clears the 0.55 phishing bar")
        elif verdict == "Suspicious":
            why_not = (f"not Phishing: combined risk {risk:.2f} stays under "
                       f"0.55; runner-up text class is '{runner_up}' "
                       f"(p={runner_p:.2f})")
        else:
            why_not = (f"not Suspicious: combined risk {risk:.2f} stays under "
                       f"0.35 and spam prob is {probs['spam']:.2f}")

        return Verdict(verdict=verdict, phishing_risk=risk,
                       spam_prob=probs["spam"], text_probs=probs,
                       url_score=url_score,
                       header_score=header_report.score,
                       evidence=evidence, why_not=why_not)
