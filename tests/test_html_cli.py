"""main() wiring for the HTML companion and --smoke, with a stub engine."""
import sys

import pytest

import asr_bench


@pytest.fixture
def corpus(tmp_path):
    d = tmp_path / "corpus"
    d.mkdir()
    for name in ("a", "b"):
        (d / f"{name}.mp4").write_bytes(b"x")
        (d / f"{name}.txt").write_text("hello", encoding="utf-8")
    return d


@pytest.fixture
def seen(monkeypatch):
    calls = []

    class StubEngine:
        def run(self, entry, pairs, cfg):
            calls.append((entry["model_id"] if "model_id" in entry else entry["display"], len(pairs)))
            return asr_bench.ModelResult(
                model_id="small", display=entry["display"], fw_name="small", params="",
                developer="", languages="", notes="", disk_bytes=None, load_sec=0.0,
                engine="faster-whisper", clips=[])

    monkeypatch.setitem(asr_bench.ENGINES, "faster-whisper", StubEngine)
    return calls


def _main(monkeypatch, corpus, *extra):
    monkeypatch.setattr(sys, "argv", ["asr_bench.py", "--corpus", str(corpus),
                                      "--device", "cpu", *extra])
    return asr_bench.main()


def test_smoke_runs_two_models_on_one_clip(monkeypatch, corpus, seen, tmp_path):
    assert _main(monkeypatch, corpus, "--smoke", "--output", str(tmp_path / "r.md")) == 0
    assert [n for _, n in seen] == [1, 1]


def test_smoke_respects_explicit_models_and_limit(monkeypatch, corpus, seen, tmp_path):
    assert _main(monkeypatch, corpus, "--smoke", "--models", "medium", "--limit", "2",
                 "--output", str(tmp_path / "r.md")) == 0
    assert [n for _, n in seen] == [2]


def test_output_named_html_does_not_overwrite_markdown(monkeypatch, corpus, seen, tmp_path):
    out = tmp_path / "r.html"
    assert _main(monkeypatch, corpus, "--smoke", "--output", str(out)) == 0
    assert out.read_text(encoding="utf-8").startswith("# ASR Benchmark Results")


def test_html_failure_keeps_json_sidecar(monkeypatch, corpus, seen, tmp_path, capsys):
    import asr_html_report

    def boom(*a, **k):
        raise RuntimeError("render broke")

    monkeypatch.setattr(asr_html_report, "render_html_report", boom)
    assert _main(monkeypatch, corpus, "--smoke", "--output", str(tmp_path / "r.md")) == 0
    assert (tmp_path / "r.json").exists()
    assert "render broke" in capsys.readouterr().err
