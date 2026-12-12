# AI Phishing & Spam Detector — Explainable Email Security from Scratch (Offline, No API Key)

An offline AI phishing and spam detector built from scratch in pure Python: multinomial Naive Bayes + one-vs-rest logistic regression over TF-IDF features, URL risk analysis with lookalike-domain (edit-distance) detection, simulated SPF/DKIM header alignment checks, and explainable **Safe / Suspicious / Phishing** verdicts where every decision carries checkable evidence — the exact tokens, URL parts and header mismatches that drove it. No LLM, no model download, no API key, no network: standard library only, fully deterministic, trained on a bundled synthetic corpus of fictional brands and messages.

## Why this is different

- **Three independent signals, one explainable verdict.** Text classification alone misses credential-harvest links; URL checks alone miss social-engineering language. The detector fuses text probability (0.5), URL risk (0.3) and header risk (0.2) into one phishing-risk score, and shows its working for each signal.
- **Lookalike-domain detection from scratch.** Levenshtein edit distance against an allowlist catches `northwindbnak.com` impersonating `northwindbank.com`, plus brand-as-subdomain, punycode, IP-literal hosts, digit-for-letter homographs and credential-harvest URL paths.
- **A "why not" for every verdict.** Each result explains the runner-up outcome (e.g. "not Phishing: combined risk 0.03 stays under 0.55"), so a reviewer can see how close the call was.
- **Honest benchmark.** The bundled corpus is template-generated, so held-out accuracy is 1.000 by construction — that number proves the pipeline is correct, not that it would score 100% on real mail. The meaningful gates are the adversarial cases: a homograph phishing mail must be flagged, and an urgent-but-legit maintenance notice from an allowlisted sender must **not** be blocked as phishing.

## Features

- Synthetic corpus generator (120 fictional emails, 40 per class: legit / spam / phishing) with stratified train/test split — all brands, domains and messages invented in code.
- TF-IDF vectorizer from scratch (log-TF, smoothed IDF, L2 normalisation, sorted vocabulary for determinism).
- Multinomial Naive Bayes (Laplace smoothing) with per-token contribution explanations.
- One-vs-rest logistic regression trained by full-batch gradient descent (zero init, fixed epochs — bit-identical reruns).
- URL analyser: edit-distance lookalikes, brand-as-subdomain, punycode (`xn--`), IP-literal hosts, excessive subdomains, homograph digits, credential-path keywords, `@` masking, length/hyphen heuristics — each flag explained in plain English.
- Header analyser: display-name spoofing (brand name + wrong domain), Reply-To mismatch, simulated SPF/DKIM alignment (fields on the message — never a live DNS lookup).
- Verdict engine with evidence list and runner-up explanation; spam maps to Suspicious with its own reported probability.
- Benchmark: per-class precision/recall/F1, confusion matrix, verdict accuracy, majority-baseline comparison, 4 adversarial cases.
- CLI: `demo`, `benchmark`, and `check` for a single message.

## Architecture

```
corpus.py     fictional email generator + split + adversarial cases
features.py   tokenizer + TF-IDF vectorizer
models.py     Naive Bayes, logistic regression (OvR), ensemble, metrics
urlrisk.py    URL flags + weighted risk score (Levenshtein from scratch)
headers.py    display-name / Reply-To / SPF / DKIM alignment checks
detector.py   score fusion -> Safe / Suspicious / Phishing + evidence
benchmark.py  held-out evaluation + adversarial gates
cli.py        demo / benchmark / check commands
```

Risk fusion: `phishing_risk = 0.5 * text_phishing_prob + 0.3 * url_score + 0.2 * header_score`. Phishing at risk >= 0.55 (or URL >= 0.8 with supporting text), Suspicious at risk >= 0.35 or spam prob >= 0.6, otherwise Safe.

## Installation

```bash
git clone https://github.com/murtazamahboob/ai-phishing-spam-detector
cd ai-phishing-spam-detector
python -m venv .venv
.venv/bin/pip install -r requirements.txt   # test-only dependency (pytest)
```

Runtime is standard library only (Python >= 3.10). Nothing is downloaded at run time.

## Usage

```bash
# Demo over bundled fictional messages (writes outputs/demo_report.txt)
PYTHONPATH=src .venv/bin/python -m phishguard demo

# Held-out benchmark (writes outputs/benchmark_report.txt)
PYTHONPATH=src .venv/bin/python -m phishguard benchmark

# Classify one message
PYTHONPATH=src .venv/bin/python -m phishguard check \
  --subject "Verify your account" \
  --body "Enter your password to unlock your account now" \
  --from-name "Northwind Bank" \
  --from-email support@northwindbnak.com \
  --url http://northwindbnak.com/login/verify --spf fail --dkim fail

# Tests
.venv/bin/python -m pytest -q
```

## Example output (real run)

Benchmark (train=90, test=30, synthetic corpus):

```
text-model accuracy: 1.000 (majority baseline: 0.333)
verdict accuracy (Safe/Suspicious/Phishing): 1.000
  legit     precision=1.000 recall=1.000 f1=1.000
  spam      precision=1.000 recall=1.000 f1=1.000
  phishing  precision=1.000 recall=1.000 f1=1.000
adversarial cases:
  [PASS] 'Verify your Northwind Bank account' -> Phishing (risk 0.83)
  [PASS] 'Urgent: planned maintenance tonight' -> Safe (risk 0.06)
  [PASS] 'Receipt for your recent payment' -> Safe (risk 0.04)
  [PASS] 'Account suspended: action required' -> Phishing (risk 0.85)
```

Demo verdict for the lookalike-domain phishing mail:

```
[phishing] URGENT: verify your account now
  verdict: Phishing (phishing risk 0.85, spam prob 0.05, URL 0.70, headers 1.00)
  evidence: text model leans 'phishing' (p=0.88); strongest tokens: verify, account, below, link, password
  evidence: URL http://northwindbnak.com/login/verify: domain northwindbnak.com is 2 edit(s) away from allowlisted northwindbank.com
  evidence: headers: display name claims 'Northwind Bank' but the sender domain is northwindbnak.com, not northwindbank.com
  why not: not merely Suspicious: combined risk 0.85 clears the 0.55 phishing bar
```

29/29 tests pass, verified twice including a brand-new venv installed from `requirements.txt` only, with identical demo and benchmark outputs.

## Honest limitations

- The corpus is synthetic and template-based; the 1.000 held-out score shows the implementation is correct, not real-world detection accuracy. Real mail needs a real labelled corpus.
- Header SPF/DKIM values are simulated fields on the synthetic messages. A production system would read the `Authentication-Results` header from a real mail server — this project never performs DNS lookups.
- The allowlist covers four fictional brands. Lookalike detection only protects domains on that list.
- URL analysis is purely lexical (string-based); it never fetches a URL.

## Tech stack

Python 3.10+ standard library only (no NumPy, no scikit-learn, no LLM/API key). pytest for tests. Fully offline and deterministic — no randomness without a fixed seed, no date/time dependence.

## Project structure

```
src/phishguard/   corpus, features, models, urlrisk, headers, detector, benchmark, cli
tests/            29 tests across corpus/features, URL risk, headers/models, detector, benchmark/CLI
examples/demo.py  runnable demo entry point
outputs/          generated reports (git-ignored)
```

## License

MIT — see `LICENSE`.
