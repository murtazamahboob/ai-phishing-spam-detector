from phishguard.corpus import Email, generate_corpus, split_corpus
from phishguard.features import TfidfVectorizer
from phishguard.headers import analyse_headers, sender_is_allowlisted
from phishguard.models import (LogisticRegressionOvR, MultinomialNB,
                               classification_metrics, ensemble_proba,
                               predict_label)


def _email(**kw):
    base = dict(subject="s", body="b", sender_name="Northwind Bank",
                sender_email="alerts@northwindbank.com",
                reply_to="alerts@northwindbank.com", urls=[],
                spf="pass", dkim="pass", label="legit")
    base.update(kw)
    return Email(**base)


def test_clean_headers_score_zero():
    report = analyse_headers(_email())
    assert report.score == 0.0 and report.flags == []
    assert sender_is_allowlisted(_email())


def test_display_name_spoof_flagged():
    report = analyse_headers(_email(sender_email="support@northwindbnak.com",
                                    reply_to=""))
    assert "display_name_spoof" in report.flags


def test_reply_to_mismatch_and_alignment_failures():
    report = analyse_headers(_email(reply_to="help@other.example.com",
                                    spf="fail", dkim="fail"))
    assert "reply_to_mismatch" in report.flags
    assert "spf_fail" in report.flags
    assert "dkim_fail" in report.flags
    assert report.score > 0.5


def _trained_models():
    corpus = generate_corpus()
    train, test = split_corpus(corpus)
    vec = TfidfVectorizer().fit([e.text for e in train])
    counts = [vec.count_vector(e.text) for e in train]
    tfidf = vec.transform([e.text for e in train])
    labels = [e.label for e in train]
    nb = MultinomialNB().fit(counts, labels)
    lr = LogisticRegressionOvR().fit(tfidf, labels)
    return vec, nb, lr, test


def test_ensemble_beats_majority_baseline():
    vec, nb, lr, test = _trained_models()
    y_true, y_pred = [], []
    for email in test:
        probs = ensemble_proba(nb, lr, vec.count_vector(email.text),
                               vec.transform_one(email.text))
        assert abs(sum(probs.values()) - 1.0) < 1e-6
        y_true.append(email.label)
        y_pred.append(predict_label(probs))
    metrics = classification_metrics(y_true, y_pred)
    assert metrics["accuracy"] >= 0.85
    assert metrics["accuracy"] > metrics["majority_accuracy"]


def test_nb_top_tokens_explain_prediction():
    vec, nb, _, _ = _trained_models()
    counts = vec.count_vector("verify your password and unlock your account")
    tokens = nb.top_tokens(counts, vec.vocabulary, "phishing")
    assert tokens  # at least one checkable token
    assert all(t in vec.vocabulary for t in tokens)
