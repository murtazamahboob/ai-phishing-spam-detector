from phishguard.urlrisk import analyse_url, analyse_urls, levenshtein


def test_levenshtein_known_values():
    assert levenshtein("bank", "bank") == 0
    assert levenshtein("bank", "bnak") == 2
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("", "abc") == 3


def test_allowlisted_url_is_clean():
    report = analyse_url("https://northwindbank.com/statements")
    assert report.score == 0.0
    assert report.flags == []


def test_lookalike_domain_flagged():
    report = analyse_url("http://northwindbnak.com/login/verify")
    assert "lookalike_domain" in report.flags
    assert "credential_path" in report.flags
    assert report.score >= 0.6
    assert report.evidence


def test_ip_literal_flagged():
    report = analyse_url("http://185.220.101.47/verdianuniversity/login")
    assert "ip_literal" in report.flags
    assert report.score >= 0.45


def test_brand_as_subdomain_flagged():
    report = analyse_url("http://northwindbank.evil-host.example.com/login")
    assert "brand_as_subdomain" in report.flags


def test_punycode_and_homograph_digit():
    assert "punycode" in analyse_url("http://xn--nrthwindbank-9we.com/").flags
    assert "homograph_digit" in analyse_url("http://northwindbank1.com/").flags


def test_analyse_urls_takes_max_and_handles_empty():
    score, reports = analyse_urls([])
    assert score == 0.0 and reports == []
    score, reports = analyse_urls(
        ["https://northwindbank.com/", "http://northwindbnak.com/login"])
    assert score == reports[1].score > 0
