"""asr-bench setup <family>: build one engine's Python 3.12 virtual environment.

Standard library only, so the setup_*.ps1 wrappers can run it with a bare
Python. The install steps for every system live here and nowhere else.
"""
from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

FAMILIES = ("whisperx", "nemo", "hf", "wtm", "phonon")

_PACKAGES = {
    "whisperx": ["whisperx"],
    "nemo": ["nemo_toolkit[asr]"],
    "hf": ["transformers>=5.27", "soundfile", "librosa", "accelerate", "sentencepiece",
           "pyannote.metrics"],
    "wtm": ["whisper-turbo-mlx"],
    "phonon": ["fermion-research"],
}
_REPORTED = {"whisperx": "whisperx", "nemo": "nemo_toolkit", "hf": "transformers",
             "wtm": "whisper-turbo-mlx",
             "phonon": "fermion-research"}
_TORCH_INDEX = "https://download.pytorch.org/whl/"


def venv_root(folder: Optional[Path] = None) -> Path:
    """Where the .venv-* folders live: the checkout, or ~/.asr-bench when the
    package is installed, so they stay out of Python's own packages folder."""
    folder = Path(folder or Path(__file__).resolve().parent)
    if {"site-packages", "dist-packages"} & set(folder.parts):
        return Path.home() / ".asr-bench"
    return folder


def find_python312(system: str) -> List[str]:
    if tuple(sys.version_info[:2]) == (3, 12):
        return [sys.executable]
    command = ["py", "-3.12"] if system == "Windows" else ["python3.12"]
    # On Windows the `py` launcher can be there without any 3.12 behind it.
    if shutil.which(command[0]) and (
            system != "Windows"
            or subprocess.run(command + ["-c", ""], capture_output=True).returncode == 0):
        return command
    raise RuntimeError("Python 3.12 not found. The engine packages have no wheels for "
                       "newer Python; install Python 3.12 and run this again.")


def venv_python(root: Path, family: str, system: str) -> Path:
    tail = "Scripts/python.exe" if system == "Windows" else "bin/python"
    return root / f".venv-{family}" / tail


def setup_steps(family: str, system: str, cuda_index: str, root: Path,
                python: List[str]) -> List[List[str]]:
    py = str(venv_python(root, family, system))
    pip = [py, "-m", "pip", "install"]
    venv = python + ["-m", "venv", str(root / f".venv-{family}")]
    version = [py, "-c", "import importlib.metadata as m; "
               f"print('{_REPORTED[family]}', m.version('{_REPORTED[family]}'))"]
    if family == "wtm":  # MLX: no torch, Apple only
        return [venv, pip + ["--upgrade", "pip"], pip + _PACKAGES[family], version]
    if family == "phonon":  # processor or MLX; no CUDA build
        torch = pip + ["torch"]
        if system == "Linux":
            torch += ["--index-url", _TORCH_INDEX + "cpu"]
        package = "fermion-research"
        if system == "Darwin" and platform.machine() == "arm64":
            package += "[mlx]"
        return [venv, pip + ["--upgrade", "pip"], torch, pip + [package], version]
    # torch FIRST: a bare install of the family package can pull the CPU-only
    # torch wheel on Windows and then run on the processor without saying so.
    torch = pip + ["torch", "torchvision", "torchaudio"]
    if family == "nemo" and cuda_index != "cu124":  # cu124 stops before 2.11
        # nemo_toolkit 3.1 fails to import on torch 2.16 (no torch.jit.script);
        # 2.11 is the version it was validated with.
        torch = pip + ["torch==2.11.*", "torchvision==0.26.*", "torchaudio==2.11.*"]
    if system != "Darwin" and not (system == "Windows" and cuda_index == "cpu"):
        torch += ["--index-url", _TORCH_INDEX + cuda_index]
    steps = [venv,
             pip + ["--upgrade", "pip"], torch, pip + _PACKAGES[family]]
    if system != "Darwin" and cuda_index != "cpu":
        steps.append([py, "-c",
                      "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"])
    steps.append([py, "-c", "import importlib.metadata as m; "
                  f"print('torch', m.version('torch'), '| {_REPORTED[family]}', "
                  f"m.version('{_REPORTED[family]}'))"])
    return steps


def setup_main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="asr-bench setup",
        description="Create the virtual environment one engine needs.")
    ap.add_argument("family", choices=FAMILIES)
    ap.add_argument("--cuda-index", default="cu128",
                    help="PyTorch CUDA build (cu128, cu124 or cpu). Ignored on macOS.")
    args = ap.parse_args(argv)
    system = platform.system()
    if args.family == "wtm" and system != "Darwin":
        print("ERROR: MLX runs only on Apple silicon Macs.", file=sys.stderr)
        return 2
    root = venv_root()
    try:
        python = find_python312(system)
    except RuntimeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    for step in setup_steps(args.family, system, args.cuda_index, root, python):
        print(f"> {' '.join(step)}", flush=True)
        try:
            code = subprocess.run(step).returncode
        except OSError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1
        if code != 0:
            if "cuda.is_available" in step[-1]:
                print("ERROR: torch.cuda.is_available() is False -- the CPU-only wheel "
                      f"got installed. Delete .venv-{args.family} and run this again.",
                      file=sys.stderr)
            else:
                print("ERROR: setup stopped at the step above.", file=sys.stderr)
            return 1
    print(f"\nDone. asr-bench finds .venv-{args.family} by itself.")
    return 0


if __name__ == "__main__":
    sys.exit(setup_main(sys.argv[1:]))
