"""The audio.cpp side route: `<id>@audiocpp` runs a model through a
user-installed audiocpp_cli (0xShug0/audio.cpp) on a model file the user
downloaded. asr-bench never installs or bundles either. Its rows are separate,
because a compressed port can score differently. Words come back as
[{start_sample, end_sample, word}]; speaker turns are not read."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

from engines.base import RunConfig
from engines.runner import RunnerEngine, RunnerResult
from hf_runner import _segments_from_words
from runner_json import SAMPLE_RATE, ffmpeg_to_wav

FAMILIES = {
    "cohere-transcribe-2.0": "cohere_asr2",
    "cohere-transcribe-2.0-nano": "cohere_asr2",
    "parakeet-tdt-0.6b-v3": "parakeet_tdt",
    "vibevoice-asr": "vibevoice_asr",
    "nemotron-3.5-transcribe": "nemotron_transcribe",
}
BACKENDS = ("best", "cpu", "cuda", "vulkan", "metal")
_QUANT = re.compile(r"(?i)(?<![a-z0-9])(bf16|f16|f32|iq4_nl|q\d_[0k])(?![a-z0-9])")


def quant_of(model_file: str) -> str:
    found = _QUANT.findall(Path(model_file).name)
    return found[-1].lower() if found else "unknown"


def model_file(cfg: RunConfig, base_id: str) -> Optional[str]:
    """--audiocpp-model is ID=PATH, or a bare PATH used for every @audiocpp row."""
    files = cfg.audiocpp_models or {}
    return files.get(base_id) or files.get("")


def parse_model_args(values) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for value in values or []:
        key, sep, path = value.partition("=")
        if sep and key in FAMILIES:
            out[key] = path
        else:
            out[""] = value
    return out


def check(cfg: RunConfig, base_id: str) -> Tuple[bool, str]:
    if not cfg.audiocpp or not (Path(cfg.audiocpp).is_file() or shutil.which(cfg.audiocpp)):
        return False, "give the audio.cpp program with --audiocpp <path to audiocpp_cli>"
    path = model_file(cfg, base_id)
    if not path:
        return False, f"give its model file with --audiocpp-model {base_id}=<path>"
    if not Path(path).exists():
        return False, f"no such model file: {path}"
    return True, "ok"


def command(cfg: RunConfig, base_id: str, wav: str, out_dir: str) -> list:
    out = Path(out_dir)
    return [cfg.audiocpp, "--task", "asr", "--family", FAMILIES[base_id],
            "--model", model_file(cfg, base_id), "--backend", cfg.audiocpp_backend,
            "--audio", wav, "--language", "en",
            "--text-out", str(out / "text.txt"), "--words-out", str(out / "words.json")]


def read_output(out_dir: str) -> RunnerResult:
    out = Path(out_dir)
    if not (out / "text.txt").is_file():
        raise RuntimeError("audio.cpp wrote no transcript")
    words = []
    if (out / "words.json").is_file():
        words = [{"word": w["word"].strip(),
                  "start": w["start_sample"] / SAMPLE_RATE,
                  "end": w["end_sample"] / SAMPLE_RATE}
                 for w in json.loads((out / "words.json").read_text(encoding="utf-8"))]
    return RunnerResult.from_dict({
        "text": (out / "text.txt").read_text(encoding="utf-8").strip(),
        "words": words, "segments": _segments_from_words(words)})


def transcribe(audio: str, entry: Dict, cfg: RunConfig, rttm) -> RunnerResult:
    wav = ffmpeg_to_wav(audio, prefix="audiocpp_", engine_label="audio.cpp")
    try:
        with tempfile.TemporaryDirectory() as out:
            t0 = time.time()
            proc = subprocess.run(command(cfg, entry["base_id"], wav, out),
                                  capture_output=True, text=True, timeout=6 * 3600)
            # audio.cpp gives no decode-only time, so this includes loading the model.
            wall = time.time() - t0
            if proc.returncode != 0:
                raise RuntimeError(f"audiocpp_cli failed ({proc.returncode}): "
                                   f"{(proc.stderr or proc.stdout)[-500:]}")
            res = read_output(out)
            res.transcribe_sec = wall
            return res
    finally:
        os.remove(wav)


class AudioCppEngine(RunnerEngine):
    name = "audiocpp"

    def __init__(self, transcribe_fn=None, duration_fn=None):
        super().__init__(transcribe=transcribe_fn or transcribe, duration_fn=duration_fn)

    def failed_note(self) -> str:
        return "ALL CLIPS FAILED — check --audiocpp and the model file, and stderr above"
