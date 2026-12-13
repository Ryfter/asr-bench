"""What a results file records about the run besides the numbers."""
from __future__ import annotations

import hashlib
import importlib.metadata
import re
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


# ---- A copy safe to show other people ---------------------------------------
# Built from an allowlist: a field added to results later stays private until it
# is listed here.
_RUN_KEYS = ("device", "compute_type", "reference_quality", "clips_count",
             "total_audio_sec", "vram_tracking", "audio_fingerprint", "machine")
_CONFIG_KEYS = ("device", "compute_type", "beam_size", "vad_filter", "batch_size")
_MODEL_KEYS = ("model_id", "display", "engine", "params", "developer", "disk_bytes",
               "load_sec", "vram_is_total", "aggregates", "runtime")
_CLIP_KEYS = ("audio_sec", "transcribe_sec", "rtfx", "vram_peak_bytes", "wer", "mer",
              "wil", "cer", "hits", "substitutions", "deletions", "insertions",
              "cue_count", "num_speakers", "der", "repeat_coverage",
              "compression_ratio", "hallucination_suspect")
_SKIPPED_KEYS = ("model_id", "display", "verdict", "reason")
_LOCAL_NAME = re.compile(r"^(?:[/~.]|[A-Za-z]:)|\\")


def _pick(source: dict, keys) -> dict:
    return {k: source[k] for k in keys if k in source}


def _hide_local_model(item: dict) -> dict:
    """'hf:/home/me/model' -> 'hf:local-model'. Hub ids like hf:org/name stay."""
    prefix, sep, name = str(item.get("model_id", "")).partition(":")
    # A hub id is "name" or "org/name"; anything deeper, or on this disk, is local.
    if sep and (_LOCAL_NAME.search(name) or name.count("/") > 1
                or ("/" in name and Path(name).exists())):
        item["model_id"] = f"{prefix}:local-model"
        item["display"] = f"{prefix}:local-model"
    return item


def shareable_copy(document: dict, digests: Dict[str, str]) -> dict:
    """The results without transcripts, file names or paths."""
    run = document.get("run", {})
    safe_run = _pick(run, _RUN_KEYS)
    safe_run["config"] = _pick(run.get("config", {}), _CONFIG_KEYS)
    safe_run["skipped"] = [_hide_local_model(_pick(s, _SKIPPED_KEYS))
                           for s in run.get("skipped", [])]
    models = []
    for model in document.get("models", []):
        safe = _hide_local_model(_pick(model, _MODEL_KEYS))
        safe["clips"] = []
        for i, clip in enumerate(model.get("clips", []), start=1):
            digest = digests.get(Path(clip.get("audio", "")).name)
            name = f"clip-{digest[:8]}" if digest else f"clip-{i}"
            safe["clips"].append(dict(_pick(clip, _CLIP_KEYS), audio=name))
        models.append(safe)
    return {"schema_version": document.get("schema_version"),
            "generated_at": document.get("generated_at"),
            "run": safe_run, "models": models}
