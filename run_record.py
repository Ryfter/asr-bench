"""What a results file records about the run besides the numbers."""
from __future__ import annotations

import hashlib
import importlib.metadata
import subprocess
from pathlib import Path
from typing import Dict, Optional

_PACKAGES = {"faster-whisper": "faster-whisper", "whisperx": "whisperx",
             "nemo": "nemo_toolkit", "hf": "transformers"}


def audio_digests(pairs) -> Dict[str, str]:
    """audio file name -> sha256 of its bytes."""
    out: Dict[str, str] = {}
    for pair in pairs:
        h = hashlib.sha256()
        with Path(pair.audio).open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        out[Path(pair.audio).name] = h.hexdigest()
    return out


def audio_fingerprint(digests: Dict[str, str]) -> str:
    """One value for the whole test audio, independent of names and folders."""
    return hashlib.sha256("\n".join(sorted(digests.values())).encode()).hexdigest()


def _version(package: str, python: Optional[str]) -> Optional[str]:
    try:
        if python is None:
            return importlib.metadata.version(package)
        res = subprocess.run(
            [python, "-c", f"import importlib.metadata as m; print(m.version('{package}'))"],
            capture_output=True, text=True, timeout=60)
        return res.stdout.strip() or None if res.returncode == 0 else None
    except (OSError, subprocess.SubprocessError, importlib.metadata.PackageNotFoundError):
        return None


def runtime_info(engine: str, compute_type: str, python: Optional[str]) -> dict:
    package = _PACKAGES.get(engine)
    if engine == "faster-whisper":
        python = None
    return {"name": engine,
            "version": _version(package, python) if package else None,
            "compression": compute_type if engine in ("faster-whisper", "whisperx") else None}
