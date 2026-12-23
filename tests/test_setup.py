from pathlib import Path
from types import SimpleNamespace

import pytest

import asr_setup

ROOT = Path("/repo")
PY = ["py", "-3.12"]


def flat(steps):
    return [" ".join(s) for s in steps]


@pytest.mark.parametrize("family, package", [
    ("whisperx", "whisperx"), ("nemo", "nemo_toolkit[asr]"), ("hf", "transformers>=5.27")])
def test_torch_is_installed_before_the_family_package(family, package):
    lines = flat(asr_setup.setup_steps(family, "Windows", "cu128", ROOT, PY))
    assert lines[0].startswith("py -3.12 -m venv") and f".venv-{family}" in lines[0]
    torch = next(i for i, c in enumerate(lines) if "install torch torchvision torchaudio" in c)
    pkg = next(i for i, c in enumerate(lines) if f"install {package}" in c)
    assert torch < pkg


def test_windows_cuda_uses_index_and_checks_before_versions():
    lines = flat(asr_setup.setup_steps("nemo", "Windows", "cu128", ROOT, PY))
    assert any("--index-url https://download.pytorch.org/whl/cu128" in c for c in lines)
    assert "torch.cuda.is_available()" in lines[-2]
    assert "version" in lines[-1]


@pytest.mark.parametrize("system, index", [("Darwin", "cu128"), ("Windows", "cpu")])
def test_no_index_and_no_cuda_check(system, index):
    lines = flat(asr_setup.setup_steps("hf", system, index, ROOT, ["python3.12"]))
    assert not any("--index-url" in c or "cuda.is_available" in c for c in lines)


def test_linux_cpu_uses_cpu_index_without_cuda_check():
    lines = flat(asr_setup.setup_steps("hf", "Linux", "cpu", ROOT, ["python3.12"]))
    assert any("whl/cpu" in c for c in lines)
    assert not any("cuda.is_available" in c for c in lines)


def test_venv_python_path_per_system():
    assert asr_setup.venv_python(ROOT, "nemo", "Windows") == ROOT / ".venv-nemo/Scripts/python.exe"
    assert asr_setup.venv_python(ROOT, "nemo", "Darwin") == ROOT / ".venv-nemo/bin/python"


def test_failing_step_stops_and_returns_1(monkeypatch):
    calls = []

    def fake_run(cmd, *a, **k):
        calls.append(cmd)
        return SimpleNamespace(returncode=0 if len(calls) == 1 else 1)

    monkeypatch.setattr(asr_setup, "find_python312", lambda system: ["python3.12"])
    monkeypatch.setattr(asr_setup.subprocess, "run", fake_run)
    assert asr_setup.setup_main(["nemo"]) == 1
    assert len(calls) == 2


def test_missing_python312_is_explained(monkeypatch, capsys):
    monkeypatch.setattr(asr_setup.sys, "version_info", (3, 14, 0))
    monkeypatch.setattr(asr_setup.shutil, "which", lambda name: None)
    assert asr_setup.setup_main(["hf"]) == 2
    assert "3.12" in capsys.readouterr().err
