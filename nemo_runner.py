#!/usr/bin/env python
"""Standalone NeMo runner. Run under a torch-enabled (3.12) venv:

    python nemo_runner.py --audio a.wav --model nvidia/parakeet-tdt-0.6b-v2 --device cuda

Prints exactly ONE JSON document on stdout:
  {"text": "...", "segments":[{start,end,text}], "words":[{word,start,end}],
   "transcribe_sec": <float>, "vram_peak_bytes": <int|null>, "language": "en"}

Parakeet (ASRModel.transcribe(timestamps=True)) emits segments+words. Canary-Qwen
(SALM.generate, 40s non-overlapping chunks) emits text only (no timestamps).

All heavy imports (torch/nemo) are INSIDE functions so the torch-free helpers
(arg parsing, JSON shaping) import cleanly anywhere for testing.
"""
import argparse
import os
import sys
import wave
import time
from typing import List

from runner_json import (
    SAMPLE_RATE,
    coerce_timestamp as _num,
    emit_json_document,
    ffmpeg_to_wav,
    needs_wav_decode as _needs_decode,
    peak_vram_bytes as _peak_vram_bytes,
)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="NeMo transcribe -> JSON")
    ap.add_argument("--audio", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--language", default="en")
    ap.add_argument("--chunk-len-secs", type=float, default=40.0,
                    help="Canary-Qwen encoder window; non-overlapping chunk length.")
    ap.add_argument("--max-new-tokens", type=int, default=1024,
                    help="Per-chunk decode budget for SALM (example's 128 truncates).")
    return ap


_SAMPLE_RATE = SAMPLE_RATE


def _ffmpeg_to_wav(audio: str) -> str:
    """Decode to a temp 16 kHz mono WAV. See runner_json.ffmpeg_to_wav."""
    return ffmpeg_to_wav(audio, prefix="nemo_", engine_label="NeMo")


def _looks_like_salm(model: str) -> bool:
    """Canary-Qwen is a Speech-LLM (SALM); everything else we ship is an ASRModel."""
    return "canary-qwen" in model.lower()


def _segments_to_json(segments) -> List[dict]:
    """Normalize NeMo segment timestamps (dicts with 'segment' text, or objects)
    into [{'start','end','text'}]."""
    out: List[dict] = []
    for s in segments or []:
        if isinstance(s, dict):
            start = s.get("start"); end = s.get("end")
            text = s.get("segment") or s.get("text") or ""
        else:
            start = getattr(s, "start", None); end = getattr(s, "end", None)
            text = getattr(s, "segment", None) or getattr(s, "text", "") or ""
        out.append({"start": _num(start), "end": _num(end), "text": str(text).strip()})
    return out


def _words_to_json(words) -> List[dict]:
    out: List[dict] = []
    for w in words or []:
        if isinstance(w, dict):
            word = w.get("word"); start = w.get("start"); end = w.get("end")
        else:
            word = getattr(w, "word", None); start = getattr(w, "start", None)
            end = getattr(w, "end", None)
        out.append({"word": word, "start": _num(start), "end": _num(end)})
    return out


# Full attention runs out of memory on long recordings (v3's card: 24 minutes on
# an 80 GB card), so these switch to local attention above 20 minutes.
_LONG_AUDIO_MODELS = {"nvidia/parakeet-tdt-0.6b-v3", "nvidia/parakeet-unified-en-0.6b"}
_LONG_AUDIO_SECS = 20 * 60


def configure_long_audio(asr, model: str, seconds: float) -> None:
    if model not in _LONG_AUDIO_MODELS or seconds <= _LONG_AUDIO_SECS:
        return
    try:
        asr.change_attention_model(self_attention_model="rel_pos_local_attn",
                                   att_context_size=[256, 256])
    except Exception as e:
        print(f"WARNING: could not switch to local attention: {e}", file=sys.stderr)


def _wav_seconds(path: str) -> float:
    try:
        with wave.open(path, "rb") as f:
            return f.getnframes() / f.getframerate()
    except (OSError, EOFError, wave.Error):
        return 0.0


_MAY_LACK_TIMESTAMPS = {"nvidia/parakeet-unified-en-0.6b"}


def transcribe_asr(asr, audio: str, model: str):
    """(hypothesis, has timestamps). A model without them still gives its text."""
    try:
        return asr.transcribe([audio], timestamps=True)[0], True
    except Exception as e:
        if model not in _MAY_LACK_TIMESTAMPS:
            raise
        print(f"WARNING: no timestamps from this model: {e}", file=sys.stderr)
        hyp = asr.transcribe([audio])[0]
        return hyp, False


def run_nemo(audio: str, model: str, device: str, language: str = "en",
             chunk_len_secs: float = 40.0, max_new_tokens: int = 1024) -> dict:
    """Transcribe with NeMo. Branches: SALM (Canary-Qwen, chunked generate, text
    only) vs ASRModel (Parakeet, timestamps=True). Heavy imports are local."""
    # Windows load-order workaround: NeMo's import chain (sklearn -> pandas ->
    # pyarrow) segfaults (0xC0000005) if pyarrow's native libs load AFTER certain
    # other native deps pulled in earlier in the chain. Pre-importing pyarrow here
    # loads it cleanly first; NeMo's later `import pyarrow` becomes a no-op. Bare
    # `import pyarrow` is fine on its own -- only the in-chain ordering crashes.
    # Guarded so it's a harmless no-op where pyarrow isn't installed.
    try:
        import pyarrow  # noqa: F401
    except Exception:
        pass
    import torch
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # NeMo can't decode compressed containers (mp4/m4a) under torchaudio >=2.11;
    # normalize anything non-wav to a temp 16 kHz mono WAV and clean it up after.
    tmp_wav = _ffmpeg_to_wav(audio) if _needs_decode(audio) else None
    if tmp_wav:
        audio = tmp_wav
    try:
        if _looks_like_salm(model):
            from nemo.collections.speechlm2.models import SALM
            salm = SALM.from_pretrained(model)
            if device == "cuda" and torch.cuda.is_available():
                salm = salm.to("cuda").eval()
            from nemo.collections.asr.parts.preprocessing.segment import AudioSegment
            seg = AudioSegment.from_file(audio, target_sr=_SAMPLE_RATE)
            chunk = int(chunk_len_secs * _SAMPLE_RATE)
            samples = seg.samples
            t0 = time.time()
            parts: List[str] = []
            for i in range(0, len(samples), chunk):
                window = samples[i:i + chunk]
                # SALM.generate wants torch tensors, NOT numpy: audios float32
                # (B, T), audio_lens int64 (B,). The kwarg is `audio_lens` (not
                # `audio_lengths` -- that name silently falls into
                # **generation_kwargs, leaving audio_lens=None and tripping
                # perception's input validation).
                audios = torch.as_tensor(window, dtype=torch.float32,
                                         device=salm.device)[None, :]
                audio_lens = torch.tensor([audios.shape[1]], dtype=torch.int64,
                                          device=salm.device)
                ans = salm.generate(
                    prompts=[[{"role": "user",
                               "content": f"Transcribe the following: {salm.audio_locator_tag}"}]],
                    audios=audios, audio_lens=audio_lens,
                    max_new_tokens=max_new_tokens)
                parts.append(salm.tokenizer.ids_to_text(ans[0].cpu()).strip())
            transcribe_sec = time.time() - t0
            text = " ".join(p for p in parts if p).strip()
            return {"text": text, "segments": [], "words": [],
                    "transcribe_sec": transcribe_sec,
                    "vram_peak_bytes": _peak_vram_bytes(torch, device),
                    "language": language}

        import nemo.collections.asr as nemo_asr
        asr = nemo_asr.models.ASRModel.from_pretrained(model_name=model)
        if device == "cuda" and torch.cuda.is_available():
            asr = asr.to("cuda")
        configure_long_audio(asr, model, _wav_seconds(audio))
        t0 = time.time()
        hyp, timed = transcribe_asr(asr, audio, model)
        transcribe_sec = time.time() - t0
        ts = (getattr(hyp, "timestamp", {}) or {}) if timed else {}
        segments = _segments_to_json(ts.get("segment"))
        words = _words_to_json(ts.get("word"))
        text = (hyp if isinstance(hyp, str) else getattr(hyp, "text", "")) or " ".join(s["text"] for s in segments)
        return {"text": text.strip(), "segments": segments, "words": words,
                "transcribe_sec": transcribe_sec,
                "vram_peak_bytes": _peak_vram_bytes(torch, device),
                "language": language}
    finally:
        if tmp_wav and os.path.exists(tmp_wav):
            os.remove(tmp_wav)


def main() -> int:
    ns = build_arg_parser().parse_args()
    emit_json_document(lambda: run_nemo(
        audio=ns.audio, model=ns.model, device=ns.device, language=ns.language,
        chunk_len_secs=ns.chunk_len_secs, max_new_tokens=ns.max_new_tokens))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
