import subprocess
import sys
import urllib.request
from pathlib import Path

import asr_bench
import fit
from machine_info import MachineInfo

GIB = 2**30
ROOT = Path(__file__).resolve().parent.parent


def laptop(nvml=True):
    return MachineInfo(os="Windows 11", cpu="i7", ram_bytes=16 * GIB,
                       gpu="NVIDIA GeForce RTX 2070", vram_bytes=8 * GIB,
                       apple_silicon=False, disk_free_bytes=200 * GIB, nvml=nvml)


def lines(monkeypatch, m=None, device="cuda"):
    monkeypatch.setattr(fit, "weights_cached", lambda entry, cache_dir=None: False)
    return fit.check_lines(asr_bench.MODELS, m or laptop(), device)


def line(out, display):
    return next(x for x in out if x.startswith(display + " "))


def test_wont_fit_line_carries_the_reason(monkeypatch):
    out = lines(monkeypatch)
    assert out[0].startswith("NVIDIA GeForce RTX 2070")
    canary = line(out, "Canary-Qwen 2.5B (NeMo)")
    assert "won't fit" in canary and "needs about 9.8 GiB" in canary
    turbo = line(out, "Whisper Large V3 Turbo")
    assert "fits" in turbo and "download 1.6 GiB" in turbo


def test_engines_without_a_venv_name_the_setup_command(monkeypatch):
    out = lines(monkeypatch)
    assert "asr-bench setup nemo" in line(out, "Parakeet TDT 0.6B v2 (NeMo)")
    assert "asr-bench setup hf" in line(out, "Wav2Vec2 Large 960h")
    assert "setup" not in line(out, "Whisper Small")
    assert not any(x.startswith("Canary (NIM)") for x in out)


def test_nvml_hint_only_when_gpu_tracking_is_missing(monkeypatch):
    hint = 'pip install -e ".[gpu]"'
    assert any(hint in x for x in lines(monkeypatch, laptop(nvml=False)))
    assert not any(hint in x for x in lines(monkeypatch, laptop()))


def test_check_downloads_and_runs_nothing(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("check must not download or run anything")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    monkeypatch.setattr(subprocess, "run", boom)
    assert len(lines(monkeypatch)) > 5


def test_check_command_runs():
    res = subprocess.run(
        [sys.executable, "asr_bench.py", "check", "--device", "cpu", "--machine-label", "box"],
        capture_output=True, text=True, cwd=str(ROOT))
    assert res.returncode == 0, res.stderr
    assert "box:" in res.stdout and "Whisper Small" in res.stdout
