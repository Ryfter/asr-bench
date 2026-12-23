"""Torch-free I/O shared by the subprocess runners.

Each runner's contract is one JSON document on stdout. The libraries those
runners import write progress bars to stdout; emit_json_document sends that
chatter to stderr for the duration of the call (2199593). NeMo and HF share
the ffmpeg front-decode (9696e8d). The parent-side adapters share
run_json_subprocess so a TimeoutExpired becomes a RuntimeError on every
engine, not only NeMo (7c2014e).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from typing import Callable, Optional

SAMPLE_RATE = 16000


def emit_json_document(produce: Callable[[], dict]) -> None:
    """Run produce() and write exactly one JSON document to the real stdout."""
    saved_stdout = sys.stdout
    sys.stdout.flush()
    saved_stdout_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    try:
        out = produce()
    finally:
        sys.stderr.flush()
        os.dup2(saved_stdout_fd, 1)
        os.close(saved_stdout_fd)
        sys.stdout = saved_stdout
    sys.stdout.write(json.dumps(out, ensure_ascii=False))
    sys.stdout.flush()


def needs_wav_decode(audio: str) -> bool:
    """True unless the input is already a .wav.

    torchaudio >= 2.11 removed torchaudio.io, so NeMo and the HF pipeline
    cannot open mp4/m4a themselves.
    """
    return not audio.lower().endswith(".wav")


def read_wav(path: str):
    """float32 samples from a 16-bit mono wav made by ffmpeg_to_wav."""
    import wave

    import numpy as np
    with wave.open(path, "rb") as f:
        raw = f.readframes(f.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype("float32") / 32768.0


def ffmpeg_to_wav(audio: str, *, prefix: str, engine_label: str,
                  rate: int = SAMPLE_RATE) -> str:
    """Decode audio to a temp mono WAV (16 kHz by default). Caller deletes the file."""
    fd, wav = tempfile.mkstemp(suffix=".wav", prefix=prefix)
    os.close(fd)
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
           "-i", audio, "-ac", "1", "-ar", str(rate), "-vn", wav]
    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError:
        if os.path.exists(wav):
            os.remove(wav)
        raise RuntimeError(
            "ffmpeg not found on PATH -- required to decode non-wav audio for "
            f"{engine_label} (torchaudio.io was removed in torchaudio >=2.11). "
            "Install ffmpeg or pass a .wav file."
        )
    except subprocess.CalledProcessError as e:
        if os.path.exists(wav):
            os.remove(wav)
        raise RuntimeError(
            f"ffmpeg failed to decode {audio!r}: exit {e.returncode}"
        ) from e
    return wav


def coerce_timestamp(value) -> float:
    """Missing timestamps stay 0.0 so a segment keeps its text (9c8eeed)."""
    return float(value) if value is not None else 0.0


def peak_vram_bytes(torch_mod, device: str) -> Optional[int]:
    try:
        if device == "cuda" and torch_mod.cuda.is_available():
            return int(torch_mod.cuda.max_memory_allocated())
    except Exception:
        return None
    return None


def pick_device(torch_mod, device: str, use_mps: bool = False) -> str:
    """cuda, mps or cpu. MPS (Apple GPU) only when the caller allows it, so
    --device cpu on a Mac still means the processor."""
    if device == "cuda" and torch_mod.cuda.is_available():
        return "cuda"
    if use_mps and torch_mod.backends.mps.is_available():
        return "mps"
    return "cpu"


def run_json_subprocess(cmd, *, timeout: float, env, runner_name: str) -> dict:
    """Run a runner script and parse its stdout JSON.

    TimeoutExpired is raised as RuntimeError. NeMo grew that wrapper in
    7c2014e; WhisperX still let the raw TimeoutExpired escape.
    """
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True,
            timeout=timeout, check=False, env=env,
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"{runner_name} timed out after {timeout}s — increase the adapter timeout"
        ) from None
    if proc.returncode != 0:
        raise RuntimeError(
            f"{runner_name} failed ({proc.returncode}): {proc.stderr[-800:]}"
        )
    return json.loads(proc.stdout)
