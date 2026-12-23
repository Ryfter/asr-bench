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

import cohere_runner
import hf_runner
import nemo_runner
import nemotron_runner
import runner_json
import vibevoice_runner
import wtm_runner
import whisperx_runner


@pytest.mark.parametrize("module, run_name", [
    (whisperx_runner, "run_whisperx"),
    (nemo_runner, "run_nemo"),
    (hf_runner, "run_hf"),
    (cohere_runner, "run_cohere"),
    (wtm_runner, "run_wtm"),
    (vibevoice_runner, "run_vibevoice"),
    (nemotron_runner, "run_nemotron"),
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


def test_setup_scripts_delegate_to_asr_setup():
    """The install steps live once, in asr_setup.py (the cuda check used to be
    copied into three scripts, and one copy lost its exit 1)."""
    import re
    from pathlib import Path

    import asr_setup

    root = Path(__file__).resolve().parent.parent
    for family in ("whisperx", "nemo", "hf"):  # the CUDA families with a wrapper
        text = (root / f"setup_{family}_venv.ps1").read_text(encoding="utf-8")
        assert re.search(rf'asr_setup\.py"?\s+{family}\b', text), family
        assert "exit $LASTEXITCODE" in text, family
        steps = asr_setup.setup_steps(family, "Windows", "cu128", root, ["py", "-3.12"])
        assert any("torch.cuda.is_available()" in " ".join(s) for s in steps), family


def test_emit_json_document_restores_stdout_when_produce_raises(monkeypatch):
    buf = io.StringIO()
    monkeypatch.setattr(sys, "stdout", buf)

    def boom():
        print("chatter")
        raise RuntimeError("load failed")

    with pytest.raises(RuntimeError, match="load failed"):
        runner_json.emit_json_document(boom)
    assert sys.stdout is buf
    assert buf.getvalue() == ""
