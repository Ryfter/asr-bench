"""Does a model fit this computer? Reads MODELS "needs"; downloads nothing."""
from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from machine_info import MachineInfo, gpu_budget_bytes

_GIB = 2**30
MARGIN = 0.2  # within this share of what the computer has, a model "might fit"


@dataclass
class Verdict:
    status: str  # fits | might_fit | wont_fit | untested | unknown
    reason: str
    basis: str = ""  # measured | estimate | ""


def _system_of(m: MachineInfo) -> str:
    name = m.os.lower() if m.os else platform.system().lower()
    if name.startswith(("macos", "darwin")):
        return "darwin"
    return "windows" if name.startswith("windows") else "linux"


def evaluate(entry: dict, m: MachineInfo, device: str, cached: bool = False) -> Verdict:
    if entry.get("untested"):
        return Verdict("untested", entry["untested"])
    needs = entry.get("needs")
    if not needs:
        return Verdict("unknown", "no requirements recorded for this model")
    systems = needs.get("systems")
    if systems and _system_of(m) not in systems:
        return Verdict("wont_fit", f"runs only on {', '.join(systems)}")
    if (not cached and m.disk_free_bytes is not None
            and m.disk_free_bytes < needs["download_gib"] * _GIB):
        return Verdict("wont_fit", f"needs {needs['download_gib']} GiB of free disk, "
                                   f"you have {m.disk_free_bytes / _GIB:.1f}", "estimate")

    # faster-whisper (CTranslate2) has no Mac GPU support.
    on_cpu = device == "cpu" or (m.apple_silicon and entry.get("engine") == "faster-whisper")
    if on_cpu:
        if not needs["cpu_ok"]:
            return Verdict("wont_fit", "needs a graphics card", "estimate")
        need, have_bytes, what = needs["ram_gib"], m.ram_bytes, "RAM"
        measured, suffix = None, " (runs on the processor)"
    else:
        need, have_bytes, what = needs["gpu_gib"], gpu_budget_bytes(m), "GPU memory"
        measured, suffix = needs["measured"], ""

    basis = "measured" if measured else "estimate"
    if have_bytes is None:
        return Verdict("unknown", f"could not read this computer's {what}", basis)
    have = have_bytes / _GIB
    source = f" (measured on {measured})" if measured else ""
    reason = f"needs about {need} GiB of {what}{source}, you have {have:.1f}{suffix}"
    if need <= (1 - MARGIN) * have or (measured and need <= have):
        status = "fits"
    elif need > (1 + MARGIN) * have:
        status = "wont_fit"
    else:
        status = "might_fit"
    return Verdict(status, reason, basis)


def _hub_cache() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    home = os.environ.get("HF_HOME")
    base = Path(home) if home else Path.home() / ".cache" / "huggingface"
    return base / "hub"


def weights_cached(entry: dict, cache_dir: Optional[Path] = None) -> bool:
    repos = (entry.get("needs") or {}).get("repos")
    if not repos:
        return False
    cache = cache_dir or _hub_cache()

    def present(repo: str) -> bool:
        snapshots = cache / f"models--{repo.replace('/', '--')}" / "snapshots"
        return snapshots.is_dir() and any(snapshots.glob("*/*"))

    return all(present(r) for r in repos)
