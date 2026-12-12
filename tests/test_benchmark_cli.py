from phishguard.benchmark import format_report, run_benchmark
from phishguard.cli import main


def test_benchmark_quality_gates():
    metrics = run_benchmark()
    assert metrics["accuracy"] >= 0.85
    assert metrics["verdict_accuracy"] >= 0.85
    assert metrics["adversarial_pass"]
    for lab, m in metrics["per_class"].items():
        assert m["f1"] >= 0.7, lab


def test_benchmark_is_deterministic():
    a = run_benchmark()
    b = run_benchmark()
    assert a["accuracy"] == b["accuracy"]
    assert a["confusion"] == b["confusion"]
    assert "accuracy" in format_report(a)


def test_cli_demo_and_benchmark(tmp_path):
    assert main(["--out-dir", str(tmp_path), "demo"]) == 0
    assert (tmp_path / "demo_report.txt").exists()
    assert main(["--out-dir", str(tmp_path), "benchmark"]) == 0
    assert (tmp_path / "benchmark_report.txt").exists()


def test_cli_check(capsys):
    rc = main(["check", "--subject", "Verify your account",
               "--body", "Enter your password to unlock your account now",
               "--from-name", "Northwind Bank",
               "--from-email", "support@northwindbnak.com",
               "--url", "http://northwindbnak.com/login/verify",
               "--spf", "fail", "--dkim", "fail"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Phishing" in out
    assert "evidence:" in out
