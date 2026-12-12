"""Held-out benchmark + adversarial cases. Deterministic, offline."""

from __future__ import annotations

from .corpus import adversarial_cases, generate_corpus, split_corpus
from .detector import VERDICTS, Detector
from .models import classification_metrics, predict_label

# Corpus label -> expected detector verdict.
_EXPECTED_VERDICT = {"legit": "Safe", "spam": "Suspicious",
                     "phishing": "Phishing"}


def run_benchmark() -> dict:
    corpus = generate_corpus()
    train, test = split_corpus(corpus)
    detector = Detector().train(train)

    y_true: list[str] = []
    y_pred: list[str] = []
    verdict_correct = 0
    for email in test:
        probs = detector.text_proba(email)
        y_true.append(email.label)
        y_pred.append(predict_label(probs))
        if detector.classify(email).verdict == _EXPECTED_VERDICT[email.label]:
            verdict_correct += 1
    metrics = classification_metrics(y_true, y_pred)
    metrics["verdict_accuracy"] = verdict_correct / len(test) if test else 0.0
    metrics["n_train"] = len(train)
    metrics["n_test"] = len(test)

    full = Detector.trained_on_default_corpus()
    cases = []
    for email, max_verdict in adversarial_cases():
        verdict = full.classify(email)
        ok = VERDICTS.index(verdict.verdict) <= VERDICTS.index(max_verdict) \
            if max_verdict != "Phishing" else verdict.verdict == "Phishing"
        cases.append({"subject": email.subject, "expected_max": max_verdict,
                      "verdict": verdict.verdict, "ok": ok,
                      "risk": round(verdict.phishing_risk, 3)})
    metrics["adversarial"] = cases
    metrics["adversarial_pass"] = all(c["ok"] for c in cases)
    return metrics


def format_report(metrics: dict) -> str:
    lines = [
        "Phishing & Spam Detector benchmark (synthetic fictional corpus)",
        f"train={metrics['n_train']} test={metrics['n_test']}",
        f"text-model accuracy: {metrics['accuracy']:.3f} "
        f"(majority baseline: {metrics['majority_accuracy']:.3f})",
        f"verdict accuracy (Safe/Suspicious/Phishing): "
        f"{metrics['verdict_accuracy']:.3f}",
    ]
    for lab, m in metrics["per_class"].items():
        lines.append(f"  {lab:9s} precision={m['precision']:.3f} "
                     f"recall={m['recall']:.3f} f1={m['f1']:.3f}")
    lines.append("confusion (rows=true, cols=pred):")
    for true_lab, row in metrics["confusion"].items():
        cells = "  ".join(f"{p}={row[p]}" for p in row)
        lines.append(f"  {true_lab:9s} {cells}")
    lines.append("adversarial cases:")
    for case in metrics["adversarial"]:
        status = "PASS" if case["ok"] else "FAIL"
        lines.append(f"  [{status}] '{case['subject']}' -> {case['verdict']} "
                     f"(risk {case['risk']:.2f}, expected max "
                     f"{case['expected_max']})")
    return "\n".join(lines)
