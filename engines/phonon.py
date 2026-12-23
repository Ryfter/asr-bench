"""Phonon-2.5 and Phonon-Nano (Fermion Research), over two transports.

cli   <venv python> -m fermion.cli transcribe <model> <wav> --json, one per clip
http  a `fermion serve <model>` the user started (OpenAI-compatible)

A change to one transport is made to the other, or recorded in the parity ledger
in docs/superpowers/specs/2026-10-04-v0.6-phonon-engine-design.md."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import uuid
import wave
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from engines.base import RunConfig, decode_to_pcm16
from engines.runner import RunnerEngine, RunnerResult, venv_python
import machine_info
from runner_json import run_json_subprocess

DEFAULT_PHONON_URL = "http://127.0.0.1:8000"
_READABLE = {".wav", ".flac", ".ogg", ".mp3", ".aif", ".aiff"}


@contextmanager
def as_wav(audio: Path):
    """Phonon's readers do not take video, so other containers are decoded first."""
    if audio.suffix.lower() in _READABLE:
        yield audio
        return
    fd, name = tempfile.mkstemp(suffix=".wav", prefix="phonon_")
    os.close(fd)
    try:
        pcm, _ = decode_to_pcm16(audio)
        with wave.open(name, "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(16000)
            f.writeframes(pcm)
        yield Path(name)
    finally:
        os.remove(name)


def _timeout(audio: Path) -> float:
    try:
        with wave.open(str(audio), "rb") as f:
            return max(600.0, 2.0 * f.getnframes() / f.getframerate())
    except (OSError, EOFError, wave.Error):
        return 7200.0


def _result(data: Dict, word_key: str, extra: Dict) -> RunnerResult:
    if "text" not in data:
        raise RuntimeError(f"Phonon returned no transcript: {data}")
    words = [{"word": w[word_key], "start": w["start"], "end": w["end"]}
             for w in data.get("words") or []]
    engine = extra.get("engine")
    res = RunnerResult.from_dict({
        "text": data["text"] or "", "segments": data.get("segments") or [], "words": words,
        "transcribe_sec": extra.get("decode_seconds"),
        "notes": [f"Ran on {engine}."] if engine else []})
    res.truncated = bool(extra.get("truncated"))
    return res


def from_cli_json(data: Dict) -> RunnerResult:
    return _result(data, "text", data)


def from_http_json(data: Dict) -> RunnerResult:
    return _result(data, "word", data.get("x_fermion") or {})


class CliPhonon:
    name = "cli"

    def __init__(self, python: str, cpu_only: bool = False):
        self.python = python
        self.cpu_only = cpu_only  # --device cpu on a Mac
        self.force_cpu = False  # set once the Apple GPU path has failed

    def check(self, model: str) -> Tuple[bool, str]:
        """Also fetches the weights, so the first clip is not timed with a download."""
        cmd = [self.python, "-m", "fermion.cli", "transcribe", model, "--download-only"]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        except (OSError, subprocess.TimeoutExpired) as e:
            return False, str(e)
        return proc.returncode == 0, (proc.stderr or proc.stdout)[-300:].strip()

    def transcribe(self, audio: Path, model: str) -> RunnerResult:
        with as_wav(audio) as path:
            cmd = [self.python, "-m", "fermion.cli", "transcribe", model, str(path), "--json"]

            def run() -> RunnerResult:
                env = dict(os.environ)
                if self.force_cpu or self.cpu_only:
                    env["FERMION_DEVICE"] = "cpu"
                return from_cli_json(run_json_subprocess(
                    cmd, timeout=_timeout(path), env=env, runner_name="fermion"))

            try:
                res = run()
            except RuntimeError as e:
                # Phonon-2.5 crashed in Fermion's Apple GPU decoder (0.2.20 and
                # 0.2.22) and ran on the processor. Say so in the results.
                if self.force_cpu or os.environ.get("FERMION_DEVICE") or not (
                        machine_info.is_apple_silicon() and model == "phonon-2.5"):
                    raise
                print(f"  WARNING: {model} failed on the Apple GPU, using the processor: {e}",
                      file=sys.stderr)
                self.force_cpu = True
                res = run()
            if self.force_cpu:
                res.notes.append("The Apple GPU path failed, so it ran on the processor.")
            return res


class HttpPhonon:
    name = "http"

    def __init__(self, base_url: str, api_key: Optional[str] = None):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    def _request(self, path: str, data: Optional[bytes] = None,
                 content_type: str = "", timeout: float = 30) -> Dict:
        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if content_type:
            headers["Content-Type"] = content_type
        req = urllib.request.Request(self.base_url + path, data=data, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read() or b"{}")
        except urllib.error.HTTPError as e:
            try:
                err = json.loads(e.read()).get("error", {})
            except (ValueError, AttributeError):
                err = {}
            hint = " (see --phonon-api-key)" if e.code == 401 else ""
            raise RuntimeError(f"HTTP {e.code} {err.get('code', '')}: "
                               f"{err.get('message', e.reason)}{hint}") from None
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise RuntimeError(f"cannot reach the Phonon server: {e}") from None

    def check(self, model: str) -> Tuple[bool, str]:
        try:
            self._request("/health")
            served = [str(m.get("id", "")) for m in self._request("/v1/models").get("data", [])]
        except RuntimeError as e:
            return False, str(e)
        wanted = {model.lower(), f"fermionresearch/{model.lower()}"}
        if any(s.lower() in wanted for s in served):
            return True, "ok"
        return False, f"the server is serving {', '.join(served) or 'nothing'}, not {model}"

    def transcribe(self, audio: Path, model: str) -> RunnerResult:
        with as_wav(audio) as path:
            body, content_type = multipart(
                [("model", model), ("response_format", "verbose_json"),
                 ("timestamp_granularities[]", "word"),
                 ("timestamp_granularities[]", "segment")], path)
            return from_http_json(self._request(
                "/v1/audio/transcriptions", body, content_type, _timeout(path)))


def multipart(fields: List[Tuple[str, str]], path: Path) -> Tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'
             .encode() for k, v in fields]
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
                 f'filename="audio{path.suffix}"\r\n'
                 "Content-Type: application/octet-stream\r\n\r\n".encode())
    parts += [path.read_bytes(), f"\r\n--{boundary}--\r\n".encode()]
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def resolve_phonon_transport(cfg: RunConfig, entry: Dict) -> str:
    if cfg.phonon_transport == "auto":
        if entry.get("cli_only"):
            return "cli"
        return "http" if cfg.phonon_url else "cli"
    if cfg.phonon_transport not in ("cli", "http"):
        raise ValueError(f"unknown Phonon transport: {cfg.phonon_transport}")
    return cfg.phonon_transport


def make_phonon_adapter(cfg: RunConfig, entry: Dict):
    if resolve_phonon_transport(cfg, entry) == "http":
        if entry.get("cli_only"):
            raise RuntimeError(f"fermion serve does not serve {entry['id']}; "
                               "use --phonon-transport cli")
        return HttpPhonon(cfg.phonon_url or DEFAULT_PHONON_URL, cfg.phonon_api_key)
    python = venv_python("phonon", cfg.phonon_python)
    if not python:
        raise RuntimeError("Phonon is not set up. Run: asr-bench setup phonon")
    return CliPhonon(python, cpu_only=machine_info.is_apple_silicon() and not cfg.use_mps)


class PhononEngine(RunnerEngine):
    name = "phonon"

    def __init__(self, adapter_factory=None, duration_fn=None):
        super().__init__(duration_fn=duration_fn)
        self._adapter_factory = adapter_factory or make_phonon_adapter

    def run(self, entry, pairs, cfg):
        adapter = self._adapter_factory(cfg, entry)

        def transcribe(audio, entry, cfg, rttm):
            res = adapter.transcribe(Path(audio), entry["id"])
            res.notes = [f"Transport: {adapter.name}."] + res.notes
            if getattr(res, "truncated", False):
                res.notes.append(f"Truncated: {Path(audio).name}.")
            return res

        self._transcribe = transcribe
        return super().run(entry, pairs, cfg)
