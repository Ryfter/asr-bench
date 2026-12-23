import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import asr_bench
import asr_setup
import fit
from engines import phonon
from engines.base import Pair
from machine_info import MachineInfo

GIB = 2**30
WORDS_CLI = {"text": "hello world", "engine": "mlx", "decode_seconds": 2.0, "truncated": False,
             "segments": [{"start": 0.0, "end": 1.0, "text": "hello world"}],
             "words": [{"text": "hello", "start": 0.0, "end": 0.5}]}
WORDS_HTTP = {"text": "hello world", "segments": WORDS_CLI["segments"],
              "words": [{"word": "hello", "start": 0.0, "end": 0.5}],
              "x_fermion": {"engine": "mlx", "decode_seconds": 2.0, "truncated": False}}


def _cfg(**kw):
    return asr_bench.RunConfig(device="cpu", compute_type="int8", **kw)


def test_both_transports_give_the_same_result():
    a, b = phonon.from_cli_json(WORDS_CLI), phonon.from_http_json(WORDS_HTTP)
    for field in ("segments", "words", "transcribe_sec", "truncated", "notes", "full_text"):
        assert getattr(a, field) == getattr(b, field), field


def test_words_null_is_empty_list():
    assert phonon.from_cli_json(dict(WORDS_CLI, words=None)).words == []


def test_error_object_is_not_an_empty_transcript():
    with pytest.raises(RuntimeError):
        phonon.from_cli_json({"error": "x"})


def test_cli_argv_keeps_a_path_with_spaces_whole(tmp_path, monkeypatch):
    seen = {}

    def fake(cmd, **kwargs):
        seen["cmd"] = cmd
        return WORDS_CLI

    monkeypatch.setattr(phonon, "run_json_subprocess", fake)
    audio = tmp_path / "Lecture ü 1.wav"
    audio.write_bytes(b"")
    phonon.CliPhonon("py").transcribe(audio, "phonon-2.5")
    assert seen["cmd"] == ["py", "-m", "fermion.cli", "transcribe", "phonon-2.5",
                           str(audio), "--json"]


@contextmanager
def server(served="FermionResearch/Phonon-2.5", status=200, seen=None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, payload):
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if status != 200:
                return self._send(status, {"error": {"message": "no", "code": "x"}})
            self._send(200, {"data": [{"id": served}]})

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            if seen is not None:
                seen.update(headers=dict(self.headers), body=body)
            if status != 200:
                return self._send(status, {"error": {"message": "too large", "code": "big"}})
            self._send(200, WORDS_HTTP)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}"
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_http_posts_both_granularities_with_a_length(tmp_path):
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"RIFF")
    seen = {}
    with server(seen=seen) as url:
        res = phonon.HttpPhonon(url, "k").transcribe(audio, "phonon-2.5")
    assert res.text() == "hello world"
    assert seen["headers"]["Authorization"] == "Bearer k"
    assert "Transfer-Encoding" not in seen["headers"]
    for piece in (b"verbose_json", b"\r\n\r\nword\r\n", b"\r\n\r\nsegment\r\n", b"RIFF"):
        assert piece in seen["body"]


def test_http_check_and_errors(tmp_path):
    with server() as url:
        assert phonon.HttpPhonon(url).check("phonon-2.5") == (True, "ok")
        ok, why = phonon.HttpPhonon(url).check("phonon-nano")
        assert not ok and "Phonon-2.5" in why
    with server(status=401) as url:
        assert "--phonon-api-key" in phonon.HttpPhonon(url).check("phonon-2.5")[1]
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"")
    with server(status=413) as url, pytest.raises(RuntimeError, match="too large"):
        phonon.HttpPhonon(url).transcribe(audio, "phonon-2.5")


def test_transport_choice_and_nano_over_http():
    nano = asr_bench.resolve_model_entry("phonon-nano")
    big = asr_bench.resolve_model_entry("phonon-2.5")
    assert phonon.resolve_phonon_transport(_cfg(), big) == "cli"
    assert phonon.resolve_phonon_transport(_cfg(phonon_url="u"), big) == "http"
    assert phonon.resolve_phonon_transport(_cfg(phonon_url="u"), nano) == "cli"
    with pytest.raises(RuntimeError, match="does not serve"):
        phonon.make_phonon_adapter(_cfg(phonon_transport="http"), nano)


def test_engine_scores_and_names_truncated_clips(tmp_path):
    (tmp_path / "a.wav").write_bytes(b"")
    (tmp_path / "a.txt").write_text("hello world", encoding="utf-8")

    class Adapter:
        name = "cli"

        def transcribe(self, audio, model):
            return phonon.from_cli_json(dict(WORDS_CLI, truncated=True))

    r = phonon.PhononEngine(adapter_factory=lambda c, e: Adapter(),
                            duration_fn=lambda p: 10.0).run(
        asr_bench.resolve_model_entry("phonon-2.5"),
        [Pair(tmp_path / "a.wav", tmp_path / "a.txt")], _cfg())
    assert r.clips[0].wer == 0 and r.clips[0].rtfx == 5.0
    assert "Transport: cli." in r.notes and "Truncated: a.wav." in r.notes


def test_judged_on_ram_and_nano_needs_apple():
    pc = MachineInfo(os="Windows 11", cpu="c", ram_bytes=16 * GIB, gpu="g", vram_bytes=8 * GIB,
                     apple_silicon=False, disk_free_bytes=100 * GIB, label=None, nvml=True)
    assert "RAM" in fit.evaluate(asr_bench.MODELS["phonon-2.5"], pc, "cuda").reason
    assert fit.evaluate(asr_bench.MODELS["phonon-nano"], pc, "cuda").status == "wont_fit"


def test_url_counts_as_set_up_without_an_environment():
    assert not fit.is_set_up("phonon", {})
    assert fit.is_set_up("phonon", {}, frozenset({"phonon"}))


@pytest.mark.parametrize("system", ["Darwin", "Linux", "Windows"])
def test_setup_steps_have_no_cuda(system):
    flat = " ".join(" ".join(s) for s in asr_setup.setup_steps(
        "phonon", system, "cu128", Path("r"), ["python3.12"]))
    assert "fermion-research" in flat and "cuda" not in flat


def test_preflight_skips_only_the_unserved_model():
    skipped = []
    with server() as url:
        kept = asr_bench._preflight(
            ["small", "phonon-2.5", "phonon-nano"],
            _cfg(phonon_url=url, phonon_python="/nonexistent"), skipped)
    assert kept == ["small", "phonon-2.5"]
    assert [s["model_id"] for s in skipped] == ["phonon-nano"]


def test_api_key_is_never_recorded():
    assert "secret" not in json.dumps(asr_bench._config_to_dict(_cfg(phonon_api_key="secret")))


def test_apple_gpu_failure_retries_on_the_processor(tmp_path, monkeypatch):
    envs = []

    def fake(cmd, *, env, **kwargs):
        envs.append(env.get("FERMION_DEVICE"))
        if env.get("FERMION_DEVICE") != "cpu":
            raise RuntimeError("fermion failed (1)")
        return WORDS_CLI

    monkeypatch.delenv("FERMION_DEVICE", raising=False)
    monkeypatch.setattr(phonon, "run_json_subprocess", fake)
    monkeypatch.setattr(phonon.machine_info, "is_apple_silicon", lambda: True)
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"")
    cli = phonon.CliPhonon("py")
    res = cli.transcribe(audio, "phonon-2.5")
    cli.transcribe(audio, "phonon-2.5")
    assert envs == [None, "cpu", "cpu"]
    assert any("processor" in n for n in res.notes)
    monkeypatch.setattr(phonon.machine_info, "is_apple_silicon", lambda: False)
    with pytest.raises(RuntimeError):
        phonon.CliPhonon("py").transcribe(audio, "phonon-2.5")


def test_skip_reason_is_not_shared():
    from run_record import shareable_copy
    out = shareable_copy({"skipped": [{"model_id": "m", "verdict": "not_set_up",
                                       "reason": "no such model file: /Users/x/m.gguf"}],
                          "models": []})
    assert "/Users/x" not in json.dumps(out)


def test_help_does_not_print_the_key(monkeypatch, capsys):
    monkeypatch.setenv("PHONON_API_KEY", "SECRET123")
    monkeypatch.setattr("sys.argv", ["asr-bench", "--help"])
    with pytest.raises(SystemExit):
        asr_bench.main()
    assert "SECRET123" not in capsys.readouterr().out
