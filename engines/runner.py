"""Engines that run a script in their own Python environment.

A runner script prints one JSON document:
  {"text", "segments": [{start,end,text,speaker?}], "words": [{word,start,end}],
   "transcribe_sec", "vram_peak_bytes", "language", "speakers", "der", "notes"}
Only "text" is required. An engine built on RunnerEngine supplies the script and
its command line; scoring, captions and speaker columns are shared here."""
from __future__ import annotations

import os
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import asr_setup
from engines.base import (
    Engine, ModelResult, ClipResult, Pair, RunConfig,
    load_reference_text, detect_reference_origin, normalize_for_wer,
    compute_word_metrics, compute_hallucination_signals, find_rttm,
    write_whisperx_vtt, write_words_sidecar, _model_label, _audio_duration_sec,
)
from runner_json import run_json_subprocess

ROOT = Path(__file__).resolve().parent.parent

# Which .venv-<family> each engine needs. Engines not listed run in this Python.
ENGINE_FAMILY = {
    "hf": "hf", "cohere": "hf", "vibevoice": "hf", "nemotron": "hf",
    "mlx-whisper": "wtm", "nemo": "nemo", "whisperx": "whisperx", "phonon": "phonon",
}


def venv_python(family: str, override: Optional[str] = None) -> Optional[str]:
    """The python of ./.venv-<family>, or the override. ASR_BENCH_IGNORE_LOCAL_VENV
    hides a checkout-local venv from unit tests (2199593)."""
    if override:
        return override
    if os.environ.get("ASR_BENCH_IGNORE_LOCAL_VENV"):
        return None
    root = asr_setup.venv_root(ROOT)
    for rel in (f".venv-{family}/Scripts/python.exe", f".venv-{family}/bin/python"):
        if (root / rel).is_file():
            return str(root / rel)
    return None


@dataclass
class RunnerResult:
    """Duck-typed (.segments/.words) so the shared caption writers take it."""
    segments: List[Dict] = field(default_factory=list)
    words: List[Dict] = field(default_factory=list)
    full_text: str = ""
    transcribe_sec: Optional[float] = None
    vram_peak_bytes: Optional[int] = None
    language: str = ""
    speakers: List[str] = field(default_factory=list)
    der: Optional[float] = None
    notes: List[str] = field(default_factory=list)
    truncated: bool = False

    @classmethod
    def from_dict(cls, d: Dict) -> "RunnerResult":
        # A runner that failed must not be scored as an empty transcript.
        if d.get("error") or "text" not in d:
            raise RuntimeError(f"runner returned no transcript: {d.get('error') or d}")
        return cls(segments=list(d.get("segments") or []),
                   words=list(d.get("words") or []),
                   full_text=d.get("text") or "",
                   transcribe_sec=d.get("transcribe_sec"),
                   vram_peak_bytes=d.get("vram_peak_bytes"),
                   language=d.get("language") or "",
                   speakers=list(d.get("speakers") or []),
                   der=d.get("der"),
                   notes=list(d.get("notes") or []))

    def text(self) -> str:
        # The transcript, not the captions: words that could not be timed are in
        # the first and not in the second.
        return self.full_text.strip() or " ".join(
            s.get("text", "").strip() for s in self.segments).strip()

    def has_timestamps(self) -> bool:
        return bool(self.segments)

    def speaker_segments(self) -> List[Tuple[float, float, str]]:
        return [(float(s["start"]), float(s["end"]), s["speaker"])
                for s in self.segments if s.get("speaker")]


class RunnerEngine(Engine):
    name = ""
    script = ""        # runner file name in the project root
    timeout = 7200.0

    def __init__(self, transcribe=None, duration_fn=None):
        # transcribe(audio, entry, cfg, rttm) -> RunnerResult; injected by tests.
        self._transcribe = transcribe
        self._duration_fn = duration_fn

    @property
    def family(self) -> str:
        return ENGINE_FAMILY[self.name]

    def override_python(self, cfg: RunConfig) -> Optional[str]:
        return getattr(cfg, f"{self.family}_python", None)

    def failed_note(self) -> str:
        return (f"ALL CLIPS FAILED — check `asr-bench setup {self.family}` "
                "and stderr above")

    def runner_args(self, audio: str, entry: Dict, cfg: RunConfig,
                    rttm: Optional[str]) -> List[str]:
        raise NotImplementedError

    def _subprocess_transcribe(self):
        python = venv_python(self.family, self.override_python(cfg=self._cfg))
        if not python:
            raise RuntimeError(f"{self.name} is not set up. Run: asr-bench setup {self.family}")
        exe = shutil.which(python) or python

        def transcribe(audio, entry, cfg, rttm):
            cmd = [exe, str(ROOT / self.script), *self.runner_args(audio, entry, cfg, rttm)]
            return RunnerResult.from_dict(run_json_subprocess(
                cmd, timeout=self.timeout, env=dict(os.environ),
                runner_name=Path(self.script).stem))
        return transcribe

    def run(self, entry: Dict, pairs: List[Pair], cfg: RunConfig) -> ModelResult:
        self._cfg = cfg
        transcribe = self._transcribe or self._subprocess_transcribe()
        duration_of = self._duration_fn or _audio_duration_sec
        print(f"\n[{entry['display']}] using {self.name}", flush=True)
        result_model = ModelResult(
            model_id=entry["id"], display=entry["display"], fw_name=entry.get("fw_name", ""),
            params=entry["params"], developer=entry["developer"], languages=entry["languages"],
            notes=entry["notes"], disk_bytes=None, load_sec=0.0,
            engine=self.name, vram_is_total=False)
        extra_notes: List[str] = []
        for clip_idx, pair in enumerate(pairs, start=1):
            print(f"  [{clip_idx}/{len(pairs)}] transcribing {pair.audio.name}...", flush=True)
            ref_text = load_reference_text(pair.reference)
            ref_origin, ref_label = detect_reference_origin(pair.reference)
            rttm = find_rttm(pair.audio)
            t0 = time.time()
            try:
                res = transcribe(str(pair.audio), entry, cfg, str(rttm) if rttm else None)
            except Exception as e:
                print(f"  ERROR {self.name} on {pair.audio.name}: {e}", file=sys.stderr)
                continue
            wall = time.time() - t0
            transcribe_sec = res.transcribe_sec if res.transcribe_sec is not None else wall
            hypothesis = res.text()
            ref_norm = normalize_for_wer(ref_text)
            hyp_norm = normalize_for_wer(hypothesis)
            metrics = compute_word_metrics(ref_norm, hyp_norm)
            label = _model_label(entry["id"].replace("@", "-"))
            vtt_path = None
            if res.has_timestamps():
                vtt_path = str(write_whisperx_vtt(pair.audio, label, res))
                if res.words:
                    write_words_sidecar(pair.audio, label, res)
            audio_sec = duration_of(str(pair.audio)) or (
                res.segments[-1]["end"] if res.segments else 0.0)
            rtfx = audio_sec / transcribe_sec if transcribe_sec > 0 else 0.0
            print(f"    {audio_sec:.1f}s in {transcribe_sec:.1f}s (RTFx {rtfx:.2f}, "
                  f"WER {metrics.wer*100:.1f}%)", flush=True)
            rep_cov, comp_ratio = compute_hallucination_signals(hypothesis, hyp_norm)
            extra_notes += [n for n in res.notes if n not in extra_notes]
            result_model.clips.append(ClipResult(
                audio=pair.audio.name, audio_sec=audio_sec, transcribe_sec=transcribe_sec,
                rtfx=rtfx, vram_peak_bytes=res.vram_peak_bytes, hypothesis=hypothesis,
                reference_normalized=ref_norm, hypothesis_normalized=hyp_norm,
                wer=metrics.wer, mer=metrics.mer, wil=metrics.wil, cer=metrics.cer,
                repeat_coverage=rep_cov, compression_ratio=comp_ratio,
                hits=metrics.hits, substitutions=metrics.substitutions,
                deletions=metrics.deletions, insertions=metrics.insertions,
                cue_count=len(res.segments), vtt_path=vtt_path,
                reference_origin=ref_origin, reference_label=ref_label,
                speaker_segments=res.speaker_segments(), num_speakers=len(res.speakers),
                der=res.der if res.der is not None else float("nan")))
        if extra_notes:
            result_model.notes = " ".join([result_model.notes, *extra_notes])
        if not result_model.clips:
            result_model.notes = self.failed_note()
        return result_model
