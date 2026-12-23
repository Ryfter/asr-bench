"""Does a model fit this computer? Reads MODELS "needs"; downloads nothing."""
from __future__ import annotations

import argparse
import importlib.util
import os
import platform
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import machine_info
from engines.base import _HAS_NVML, _NVML_DEVICE_COUNT
from engines.runner import ENGINE_FAMILY, venv_python
from machine_info import MachineInfo, describe, gpu_budget_bytes

_GIB = 2**30
MARGIN = 0.2  # within this share of what the computer has, a model "might fit"
# These use the Apple GPU on a Mac, so they are judged on shared memory there.
MPS_ENGINES = {"cohere", "vibevoice", "mlx-whisper"}
GPU_HINT = ('NVIDIA GPU found but not enabled: pip install "asr-bench[gpu]" '
            '(in a source checkout: pip install -e ".[gpu]")')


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


def _disk_short(needs: dict, m: MachineInfo, cached: bool) -> bool:
    return (not cached and m.disk_free_bytes is not None
            and m.disk_free_bytes < needs["download_gib"] * _GIB)


def evaluate(entry: dict, m: MachineInfo, device: str, cached: bool = False) -> Verdict:
    needs = entry.get("needs")
    if entry.get("untested"):
        known = dict(entry, untested=None)
        if needs:
            v = evaluate(known, m, device, cached=cached)
            if v.status == "wont_fit":
                return Verdict("wont_fit", f"{entry['untested']}; {v.reason}", v.basis)
        return Verdict("untested", entry["untested"])
    if not needs:
        return Verdict("unknown", "no requirements recorded for this model")
    systems = needs.get("systems")
    if systems and _system_of(m) not in systems:
        return Verdict("wont_fit", f"runs only on {', '.join(systems)}")
    if needs.get("apple_silicon") and not m.apple_silicon:
        return Verdict("wont_fit", "runs only on Apple silicon")
    if _disk_short(needs, m, cached):
        return Verdict("wont_fit", f"needs {needs['download_gib']} GiB of free disk, "
                                   f"you have {m.disk_free_bytes / _GIB:.1f}", "estimate")

    # faster-whisper (CTranslate2) has no Mac GPU support.
    if m.apple_silicon:
        on_cpu = m.cpu_only or entry.get("engine") not in MPS_ENGINES
    else:
        on_cpu = device == "cpu"
    # Phonon runs on the processor on a PC, and in shared memory on a Mac.
    on_cpu = on_cpu or entry.get("engine") == "phonon"
    if on_cpu:
        if not needs["cpu_ok"]:
            if m.vram_bytes and not m.nvml:
                return Verdict("wont_fit", f"needs a graphics card. {GPU_HINT}", "estimate")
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


def engine_python(engine: str, pythons: Dict[str, Optional[str]]) -> Optional[str]:
    """The venv python an engine would use, or None."""
    family = ENGINE_FAMILY.get(engine, engine)
    if pythons.get(family):
        return pythons[family]
    if family in ("wtm", "phonon"):
        return venv_python(family)
    from engines.hf import _default_hf_python
    from engines.nemo import _default_nemo_python
    from engines.whisperx import _default_whisperx_python
    default = {"nemo": _default_nemo_python, "hf": _default_hf_python,
               "whisperx": _default_whisperx_python}.get(family)
    return default() if default else None


def is_set_up(engine: str, pythons: Dict[str, Optional[str]],
              servers: frozenset = frozenset()) -> bool:
    """Is this engine's environment there? Nothing is installed by asking."""
    if engine not in ENGINE_FAMILY or engine in servers:
        return True
    if engine_python(engine, pythons):
        return True
    return engine == "whisperx" and importlib.util.find_spec("torch") is not None


def select_models(requested: Optional[List[str]], models: dict, m: MachineInfo,
                  device: str, pythons: Dict[str, Optional[str]], force: bool,
                  resolve: Callable[[str], dict],
                  servers: frozenset = frozenset()) -> Tuple[List[str], List[dict]]:
    """(ids to run, skipped). requested=None means the user named no models."""
    ids = requested
    if ids is None:
        ids = [mid for mid, entry in models.items() if entry["engine"] != "nim"]
    run: List[str] = []
    skipped: List[dict] = []
    for mid in ids:
        entry = resolve(mid)
        v = evaluate(entry, m, device, cached=weights_cached(entry))
        verdict, reason = None, v.reason
        if requested is None:
            # "unknown" stays in: a failed probe must not block anything.
            if v.status not in ("fits", "unknown"):
                verdict = v.status
        elif v.status == "wont_fit" and not force:
            verdict = "wont_fit"
        if verdict is None and not is_set_up(entry["engine"], pythons, servers):
            verdict = "not_set_up"
            engine = entry["engine"]
            family = ENGINE_FAMILY[engine]
            reason = (f"no .venv-{family} found: run `asr-bench setup {family}` "
                      f"(or setup_{engine}_venv.ps1)")
        if verdict is None:
            run.append(mid)
        else:
            skipped.append({"model_id": mid, "display": entry["display"],
                            "verdict": verdict, "reason": reason})
    return run, skipped


def skip_hint(item: dict, explicit: bool) -> str:
    """How to run a skipped model anyway. --force only acts on named models."""
    name = item["model_id"]
    if item["verdict"] == "wont_fit":
        flags = "--force" if explicit else f"--models {name} --force"
        return f" ({flags} runs it anyway)"
    if item["verdict"] in ("might_fit", "untested") and not explicit:
        return f" (--models {name} tries it)"
    return ""


def download_note(entries: List[dict]) -> Optional[str]:
    """One line naming what a run is about to download, or None."""
    missing = [e for e in entries if e.get("needs") and not weights_cached(e)]
    if not missing:
        return None
    sizes = {tuple(e["needs"]["repos"]): e["needs"]["download_gib"] for e in missing}
    names = ", ".join(e["display"] for e in missing)
    return f"Weights to download: {sum(sizes.values()):.1f} GiB ({names})"


_LABELS = {"fits": "fits", "might_fit": "might fit", "wont_fit": "won't fit",
           "untested": "untested", "unknown": "unknown"}


def check_lines(models: dict, m: MachineInfo, device: str,
                pythons: Optional[Dict[str, Optional[str]]] = None) -> List[str]:
    out = [f"{m.label}: {describe(m)}" if m.label else describe(m)]
    if m.vram_bytes and not m.nvml:
        out.append(GPU_HINT)
    for entry in models.values():
        if entry["engine"] == "nim":
            continue
        cached = weights_cached(entry)
        v = evaluate(entry, m, device, cached=cached)
        if v.status == "fits":
            size = (entry.get("needs") or {}).get("download_gib")
            tail = "downloaded" if cached else f"download {size} GiB"
        else:
            tail = v.reason
        if not is_set_up(entry["engine"], pythons or {}):
            tail += f"   not set up: asr-bench setup {ENGINE_FAMILY[entry['engine']]}"
        out.append(f"{entry['display']:<36} {_LABELS[v.status]:<10} {v.basis:<9} {tail}")
    return out


def default_device() -> str:
    """The same rule a benchmark run uses for --device auto."""
    return "cuda" if (_HAS_NVML and _NVML_DEVICE_COUNT > 0) else "cpu"


def download_disk() -> Path:
    """The nearest existing folder to where model weights are stored."""
    path = _hub_cache()
    while not path.exists() and path != path.parent:
        path = path.parent
    return path


def check_main(argv: List[str], models: dict) -> int:
    ap = argparse.ArgumentParser(
        prog="asr-bench check",
        description="Which models fit this computer? Downloads and installs nothing.")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--machine-label", default=None, help="Name for this computer.")
    for engine in ("whisperx", "nemo", "hf", "wtm", "phonon"):
        ap.add_argument(f"--{engine}-python", default=None,
                        help=f"Your own {engine} environment, as for a benchmark run.")
    args = ap.parse_args(argv)
    pythons = {e: getattr(args, f"{e}_python") for e in ("whisperx", "nemo", "hf", "wtm", "phonon")}
    for engine, path in pythons.items():
        if path and not (Path(path).is_file() or shutil.which(path)):
            print(f"ERROR: --{engine}-python: no such file: {path}", file=sys.stderr)
            return 2
    device = default_device() if args.device == "auto" else args.device
    m = machine_info.detect_machine(download_disk(), label=args.machine_label)
    m.cpu_only = args.device == "cpu"
    print("\n".join(check_lines(models, m, device, pythons)))
    return 0
