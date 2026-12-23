"""What computer is this? Used to say which models fit and to label results.

Standard library only. Every probe may fail; a failed probe leaves that field
None. Nothing here reads a host name or a user name.
"""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

from engines.base import gpu_name, gpu_total_and_free_bytes

_GIB = 2**30
APPLE_GPU_SHARE = 0.7  # share of RAM counted as GPU memory on Apple silicon


@dataclass
class MachineInfo:
    os: str
    cpu: Optional[str]
    ram_bytes: Optional[int]
    gpu: Optional[str]
    vram_bytes: Optional[int]
    apple_silicon: bool
    disk_free_bytes: Optional[int]
    label: Optional[str] = None
    nvml: bool = False
    cpu_only: bool = False  # --device cpu was asked for


def _output(cmd: list) -> Optional[str]:
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return None
    return (res.stdout.strip() or None) if res.returncode == 0 else None


def _cpu(system: str) -> Optional[str]:
    try:
        if system == "Darwin":
            return _output(["sysctl", "-n", "machdep.cpu.brand_string"])
        if system == "Windows":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except (OSError, ImportError):
        pass
    return None


def _ram(system: str) -> Optional[int]:
    try:
        if system == "Darwin":
            text = _output(["sysctl", "-n", "hw.memsize"])
            return int(text) if text else None
        if system == "Windows":
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (name, ctypes.c_ulonglong) for name in (
                        "total", "avail", "total_page", "avail_page",
                        "total_virtual", "avail_virtual", "avail_extended")]

            status = Status()
            status.length = ctypes.sizeof(Status)
            ok = ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return int(status.total) if ok else None
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (OSError, ValueError, AttributeError, ImportError):
        return None


def _nvidia() -> Tuple[Optional[str], Optional[int], bool]:
    """(name, total VRAM bytes, seen through NVML) for the first GPU."""
    try:
        name, total = gpu_name(), gpu_total_and_free_bytes()[0]
    except Exception:
        name, total = None, None
    if name and total:
        return name, total, True
    text = _output(["nvidia-smi", "--query-gpu=name,memory.total",
                    "--format=csv,noheader,nounits"])
    if text:
        parts = [p.strip() for p in text.splitlines()[0].rsplit(",", 1)]
        if len(parts) == 2 and parts[1].isdigit():
            return parts[0], int(parts[1]) * 1024**2, False
    return None, None, False


def is_apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def detect_machine(disk_path: Path, label: Optional[str] = None) -> MachineInfo:
    system = platform.system()
    apple = system == "Darwin" and platform.machine() == "arm64"
    release = platform.mac_ver()[0] if system == "Darwin" else platform.release()
    os_name = f"{'macOS' if system == 'Darwin' else system} {release}".strip()
    cpu = _cpu(system)
    gpu, vram, nvml = (cpu, None, False) if apple else _nvidia()
    try:
        free = shutil.disk_usage(disk_path).free
    except OSError:
        free = None
    return MachineInfo(os=os_name, cpu=cpu, ram_bytes=_ram(system), gpu=gpu,
                       vram_bytes=vram, apple_silicon=apple, disk_free_bytes=free,
                       label=label, nvml=nvml)


def gpu_budget_bytes(m: MachineInfo) -> Optional[int]:
    if m.apple_silicon:
        return int(APPLE_GPU_SHARE * m.ram_bytes) if m.ram_bytes else None
    return m.vram_bytes


def machine_record(m: MachineInfo) -> dict:
    return {"label": m.label, "os": m.os, "cpu": m.cpu, "ram_bytes": m.ram_bytes,
            "gpu": m.gpu, "vram_bytes": m.vram_bytes,
            "apple_silicon": m.apple_silicon}


def describe(m: MachineInfo) -> str:
    parts = [m.gpu or m.cpu or "unknown processor"]
    if m.vram_bytes:
        parts.append(f"{m.vram_bytes / _GIB:.1f} GiB GPU memory")
    parts.append(f"{m.ram_bytes / _GIB:.0f} GiB RAM" if m.ram_bytes else "RAM unknown")
    parts.append(m.os)
    return ", ".join(parts)
