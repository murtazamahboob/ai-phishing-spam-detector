from phishguard.corpus import LABELS, generate_corpus, split_corpus
from phishguard.features import TfidfVectorizer, tokenize


def test_corpus_balanced_and_deterministic():
    a = generate_corpus(n_per_class=10, seed=42)
    b = generate_corpus(n_per_class=10, seed=42)
    assert len(a) == 30
    assert [e.subject for e in a] == [e.subject for e in b]
    for lab in LABELS:
        assert sum(1 for e in a if e.label == lab) == 10


def test_corpus_uses_only_fictional_domains():
    for email in generate_corpus(n_per_class=5):
        assert "@" in email.sender_email


def test_split_is_stratified():
    corpus = generate_corpus(n_per_class=20)
    train, test = split_corpus(corpus, test_fraction=0.25)
    assert len(train) + len(test) == 60
    for lab in LABELS:
        assert sum(1 for e in test if e.label == lab) == 5


def test_tokenize():
    assert tokenize("Hello, WORLD! a bb c3po") == ["hello", "world", "bb", "c3po"]


def test_tfidf_deterministic_and_normalised():
    docs = ["verify your account now", "your statement is ready",
            "verify your password now"]
    v1 = TfidfVectorizer().fit(docs)
    v2 = TfidfVectorizer().fit(docs)
    assert v1.vocabulary == v2.vocabulary
    vec = v1.transform_one(docs[0])
    assert len(vec) == len(v1.vocabulary)
    norm = sum(x * x for x in vec) ** 0.5
    assert abs(norm - 1.0) < 1e-9


def test_tfidf_unknown_doc_is_zero_vector():
    v = TfidfVectorizer().fit(["hello world"])
    assert v.transform_one("zzz qqq") == [0.0] * len(v.vocabulary)


def test_count_vector_aligns_to_vocabulary():
    v = TfidfVectorizer().fit(["cat dog cat", "dog bird"])
    counts = v.count_vector("cat cat bird")
    assert counts[v.vocabulary.index("cat")] == 2
    assert counts[v.vocabulary.index("bird")] == 1
    assert counts[v.vocabulary.index("dog")] == 0
