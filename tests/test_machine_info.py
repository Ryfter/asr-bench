import getpass
import json
import socket
import subprocess
from types import SimpleNamespace

import pytest

import machine_info

GIB = 2**30


def _machine(**over):
    base = dict(os="macOS 27", cpu="Apple M4", ram_bytes=24 * GIB, gpu="Apple M4",
                vram_bytes=None, apple_silicon=True, disk_free_bytes=100 * GIB)
    base.update(over)
    return machine_info.MachineInfo(**base)


def _no_nvml(monkeypatch):
    monkeypatch.setattr(machine_info, "gpu_name", lambda: None)
    monkeypatch.setattr(machine_info, "gpu_total_and_free_bytes", lambda: (None, None))


def test_apple_budget_is_70_percent_of_ram():
    assert machine_info.gpu_budget_bytes(_machine()) == int(0.7 * 24 * GIB)


def test_non_apple_budget_is_vram():
    m = _machine(apple_silicon=False, vram_bytes=8 * GIB)
    assert machine_info.gpu_budget_bytes(m) == 8 * GIB


def test_nvidia_smi_used_when_nvml_missing(monkeypatch, tmp_path):
    _no_nvml(monkeypatch)
    monkeypatch.setattr(machine_info.platform, "system", lambda: "Windows")
    monkeypatch.setattr(machine_info.subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=0, stdout="NVIDIA GeForce RTX 2070, 8192\n"))
    m = machine_info.detect_machine(tmp_path)
    assert m.gpu == "NVIDIA GeForce RTX 2070"
    assert m.vram_bytes == 8 * GIB
    assert m.nvml is False


@pytest.mark.parametrize("system", ["Darwin", "Linux", "Windows"])
def test_junk_and_missing_tools_give_none(monkeypatch, tmp_path, system):
    _no_nvml(monkeypatch)
    monkeypatch.setattr(machine_info.platform, "system", lambda: system)
    monkeypatch.setattr(machine_info.platform, "machine", lambda: "x86_64")

    def fake_run(cmd, *a, **k):
        if cmd[0] == "nvidia-smi":
            return SimpleNamespace(returncode=0, stdout="[N/A], [N/A]\n")
        raise FileNotFoundError(cmd[0])

    def boom(*a, **k):
        raise OSError("not available")

    monkeypatch.setattr(machine_info.subprocess, "run", fake_run)
    monkeypatch.setattr(machine_info.Path, "read_text", boom)
    monkeypatch.setattr(machine_info.os, "sysconf", boom, raising=False)
    monkeypatch.setattr(machine_info.shutil, "disk_usage", boom)
    m = machine_info.detect_machine(tmp_path)
    assert m.vram_bytes is None
    assert m.disk_free_bytes is None
    if system != "Windows":
        assert m.ram_bytes is None


def test_record_has_no_host_or_user():
    record = machine_info.machine_record(_machine(label="Mac M4"))
    assert set(record) == {"label", "os", "cpu", "ram_bytes", "gpu",
                           "vram_bytes", "apple_silicon"}
    blob = json.dumps(record)
    assert socket.gethostname() not in blob
    assert getpass.getuser() not in blob


def test_describe_nvidia_and_unknown():
    m = _machine(os="Windows 11", gpu="RTX 2070", vram_bytes=8 * GIB,
                 ram_bytes=16 * GIB, apple_silicon=False)
    assert machine_info.describe(m) == "RTX 2070, 8.0 GiB GPU memory, 16 GiB RAM, Windows 11"
    nothing = _machine(cpu=None, gpu=None, ram_bytes=None, apple_silicon=False)
    assert "RAM unknown" in machine_info.describe(nothing)
