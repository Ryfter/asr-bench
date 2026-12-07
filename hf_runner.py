#!/usr/bin/env python
"""Standalone HF-transformers ASR runner. Run under a torch-enabled 3.12 venv:

    python hf_runner.py --audio a.wav --model facebook/wav2vec2-large-960h --device cuda

Prints exactly ONE JSON document on stdout:
  {"text": "...", "segments":[{start,end,text}], "words":[{word,start,end}],
   "transcribe_sec": <float>, "vram_peak_bytes": <int|null>, "language": "en"}

wav2vec2 / Conformer are CTC models; the transformers ASR pipeline with
return_timestamps="word" + chunk_length_s handles long audio and yields per-word
timestamps, from which we build segments. Heavy imports (torch/transformers) are
INSIDE run_hf so the helpers import cleanly anywhere for testing."""
import argparse
import os
import time
from typing import List, Optional

from runner_json import (
    SAMPLE_RATE as _SAMPLE_RATE,
    coerce_timestamp as _num,
    emit_json_document,
    ffmpeg_to_wav,
    needs_wav_decode as _needs_decode,
    peak_vram_bytes as _peak_vram_bytes,
)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="HF transformers ASR -> JSON")
    ap.add_argument("--audio", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--language", default="en")
    ap.add_argument("--chunk-len-secs", type=float, default=30.0,
                    help="pipeline chunk_length_s for long-form CTC inference.")
    ap.add_argument("--stride-len-secs", type=float, default=5.0,
                    help="pipeline stride_length_s overlap between chunks.")
    return ap


def _ffmpeg_to_wav(audio: str) -> str:
    """Decode to a temp 16 kHz mono WAV. See runner_json.ffmpeg_to_wav."""
    return ffmpeg_to_wav(audio, prefix="hf_", engine_label="the HF engine")


def _words_from_chunks(chunks) -> List[dict]:
    """Pipeline word chunks -> [{word,start,end}]. timestamp is a (start,end) tuple."""
    out: List[dict] = []
    for c in chunks or []:
        ts = c.get("timestamp") if isinstance(c, dict) else getattr(c, "timestamp", None)
        start, end = (ts or (None, None))[0], (ts or (None, None))[1]
        word = c.get("text") if isinstance(c, dict) else getattr(c, "text", "")
        out.append({"word": (word or "").strip(), "start": _num(start), "end": _num(end)})
    return out


def _segments_from_words(words, max_gap: float = 0.8, max_len: float = 12.0) -> List[dict]:
    """Group words into cue-sized segments: break on a > max_gap silence or when a
    segment would exceed max_len seconds. Keeps VTT cues readable."""
    segs: List[dict] = []
    cur: List[dict] = []
    for w in words or []:
        if cur:
            gap = w["start"] - cur[-1]["end"]
            span = w["end"] - cur[0]["start"]
            if gap > max_gap or span > max_len:
                segs.append(_flush(cur)); cur = []
        cur.append(w)
    if cur:
        segs.append(_flush(cur))
    return segs


def _flush(words: List[dict]) -> dict:
    return {"start": words[0]["start"], "end": words[-1]["end"],
            "text": " ".join(w["word"] for w in words if w["word"]).strip()}


def run_hf(audio: str, model: str, device: str, language: str = "en",
           chunk_len_secs: float = 30.0, stride_len_secs: float = 5.0) -> dict:
    import torch
    from transformers import pipeline
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    tmp_wav = _ffmpeg_to_wav(audio) if _needs_decode(audio) else None
    if tmp_wav:
        audio = tmp_wav
    try:
        asr = pipeline("automatic-speech-recognition", model=model,
                       device=0 if (device == "cuda" and torch.cuda.is_available()) else -1,
                       chunk_length_s=chunk_len_secs, stride_length_s=stride_len_secs)
        t0 = time.time()
        out = asr(audio, return_timestamps="word")
        transcribe_sec = time.time() - t0
        words = _words_from_chunks(out.get("chunks"))
        segments = _segments_from_words(words)
        text = (out.get("text") or " ".join(w["word"] for w in words)).strip()
        return {"text": text, "segments": segments, "words": words,
                "transcribe_sec": transcribe_sec,
                "vram_peak_bytes": _peak_vram_bytes(torch, device),
                "language": language}
    finally:
        if tmp_wav and os.path.exists(tmp_wav):
            os.remove(tmp_wav)


def main() -> int:
    ns = build_arg_parser().parse_args()
    emit_json_document(lambda: run_hf(
        audio=ns.audio, model=ns.model, device=ns.device, language=ns.language,
        chunk_len_secs=ns.chunk_len_secs, stride_len_secs=ns.stride_len_secs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
