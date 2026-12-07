"""The three subprocess runners share one stdout contract.

2199593 made whisperx_runner emit pure JSON after library chatter broke
json.loads. e2ba2e1 and 48444a1 copied the redirect into nemo_runner and
hf_runner without a test, so a later edit could drop it on one runner.
7c2014e turned NeMo's TimeoutExpired into RuntimeError and left WhisperX
raising the raw exception.
"""
import io
import json
import subprocess
import sys

import pytest

import hf_runner
import nemo_runner
import runner_json
import whisperx_runner


@pytest.mark.parametrize("module, run_name", [
    (whisperx_runner, "run_whisperx"),
    (nemo_runner, "run_nemo"),
    (hf_runner, "run_hf"),
])
def test_runner_main_emits_only_json_on_stdout(module, run_name, monkeypatch, capsys):
    def fake_run(*args, **kwargs):
        print("INFO: downloading model")
        print("Downloading: 100%")
        return {"text": "hello", "segments": [], "words": []}

    monkeypatch.setattr(module, run_name, fake_run)
    monkeypatch.setattr(sys, "argv", ["runner", "--audio", "a.wav", "--model", "m", "--device", "cpu"])
    assert module.main() == 0
    captured = capsys.readouterr()
    assert "INFO:" not in captured.out
    assert "Downloading:" not in captured.out
    assert json.loads(captured.out)["text"] == "hello"


def test_whisperx_subprocess_timeout_is_runtime_error(monkeypatch):
    """7c2014e wrapped only NeMo. WhisperX used to let TimeoutExpired escape."""
    def boom(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="whisperx_runner", timeout=1)

    monkeypatch.setattr(runner_json.subprocess, "run", boom)
    from engines.whisperx import SubprocessWhisperX
    from engines.base import RunConfig

    with pytest.raises(RuntimeError, match="timed out"):
        SubprocessWhisperX("python").transcribe(
            "a.wav", "small", RunConfig(device="cpu", compute_type="int8"), None)


def test_setup_scripts_fail_when_cuda_wheel_is_cpu_only():
    """setup_nemo_venv.ps1 and setup_hf_venv.ps1 exit 1 when cuda is false.
    setup_whisperx_venv.ps1 used to only print the flag (e9013d3 fixed its
    encoding and left the missing exit)."""
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    missing = []
    for name in ("setup_whisperx_venv.ps1", "setup_nemo_venv.ps1", "setup_hf_venv.ps1"):
        text = (root / name).read_text(encoding="utf-8")
        if "torch.cuda.is_available()" not in text or "exit 1" not in text:
            missing.append(name)
    assert not missing, (
        "each setup_*.ps1 must exit 1 when torch.cuda.is_available() is false "
        f"(CPU wheel). Missing that guard: {missing}. See setup_nemo_venv.ps1."
    )


def test_emit_json_document_restores_stdout_when_produce_raises(monkeypatch):
    real = sys.stdout
    buf = io.StringIO()
    monkeypatch.setattr(sys, "stdout", buf)

    def boom():
        print("chatter")
        raise RuntimeError("load failed")

    with pytest.raises(RuntimeError, match="load failed"):
        runner_json.emit_json_document(boom)
    assert sys.stdout is buf
    assert buf.getvalue() == ""
