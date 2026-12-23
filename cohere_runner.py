#!/usr/bin/env python
"""Standalone Cohere Transcribe 2.0 runner. Run under .venv-hf (transformers >= 5.27):

    python cohere_runner.py --audio a.wav --model CohereLabs/cohere-transcribe-2.0-nano

Prints exactly one JSON document on stdout. The processor splits audio longer
than 35 s at quiet points; the chunks are run a few at a time so a long lecture
does not need all of them in memory, and each chunk's word times are shifted by
the length of the chunks before it. Heavy imports stay inside run_cohere."""
import argparse
import os
import time

from hf_runner import _segments_from_words
from runner_json import (
    SAMPLE_RATE, emit_json_document, ffmpeg_to_wav, peak_vram_bytes,
    pick_device,
)

BATCH = 4  # chunks of up to 35 s per generate call
OLD_TRANSFORMERS = ("Cohere Transcribe 2.0 needs transformers 5.27 or newer. "
                    "Run: asr-bench setup hf")


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Cohere Transcribe 2.0 -> JSON")
    ap.add_argument("--audio", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--use-mps", action="store_true")
    ap.add_argument("--language", default="en")
    return ap


def read_wav(path: str):
    """16 kHz mono float32 samples from a 16-bit wav made by ffmpeg_to_wav."""
    import wave

    import numpy as np
    with wave.open(path, "rb") as f:
        raw = f.readframes(f.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype("float32") / 32768.0


def words_from_alignment(aligned, durations) -> list:
    """One aligned dict per chunk -> words on the whole recording's clock."""
    words, offset = [], 0.0
    for chunk, duration in zip(aligned, durations):
        for w in chunk.get("chunks") or []:
            start, end = w["timestamp"]
            words.append({"word": w["text"].strip(), "start": round(offset + start, 2),
                          "end": round(offset + end, 2)})
        offset += duration
    return words


def run_cohere(audio: str, model: str, device: str, language: str = "en",
               use_mps: bool = False) -> dict:
    import torch
    try:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        from transformers.models.cohere_asr_v2 import processing_cohere_asr_v2  # noqa: F401
    except ImportError as e:
        raise RuntimeError(f"{OLD_TRANSFORMERS} ({e})") from e
    device = pick_device(torch, device, use_mps)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    processor = AutoProcessor.from_pretrained(model)
    # The weights are bfloat16; the processor path gets float32.
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    net = AutoModelForSpeechSeq2Seq.from_pretrained(model, dtype=dtype).to(device).eval()
    # Always decode to 16 kHz mono here, so every input takes the same path.
    tmp_wav = ffmpeg_to_wav(audio, prefix="cohere_", engine_label="Cohere Transcribe")
    try:
        samples = read_wav(tmp_wav)
    finally:
        os.remove(tmp_wav)
    if not len(samples):
        return {"text": "", "segments": [], "words": [], "transcribe_sec": 0.0,
                "vram_peak_bytes": None, "language": language}

    t0 = time.time()
    inputs = processor.apply_transcription_request(
        samples, language=language, processor_kwargs={"sampling_rate": SAMPLE_RATE})
    inputs.pop("audio_chunk_index", None)
    rows = len(inputs["input_features"])
    hop = processor.feature_extractor.hop_length / processor.feature_extractor.sampling_rate
    texts, aligned, durations, notes = [], [], [], []
    for first in range(0, rows, BATCH):
        batch = {k: v[first:first + BATCH].to(device) for k, v in inputs.items()}
        batch["input_features"] = batch["input_features"].to(dtype)
        with torch.inference_mode():
            out = net.generate(**batch, max_new_tokens=512, return_alignment_logits=True)
        chunk_texts = processor.decode(out.sequences, skip_special_tokens=True)
        aligned += processor.align_word_timestamps(
            chunk_texts, out.alignment_logits, batch["attention_mask"], language=language)
        texts += chunk_texts
        durations += (batch["attention_mask"].sum(-1) * hop).tolist()
    errors = sorted({a["alignment_error"] for a in aligned if a.get("alignment_error")})
    if errors:
        notes.append("Some words could not be timed.")
    words = words_from_alignment(aligned, durations)
    return {"text": " ".join(t.strip() for t in texts if t.strip()),
            "segments": _segments_from_words(words), "words": words,
            "transcribe_sec": time.time() - t0,
            "vram_peak_bytes": peak_vram_bytes(torch, device),
            "language": language, "notes": notes + [f"Ran on {device}."]}


def main() -> int:
    ns = build_arg_parser().parse_args()
    emit_json_document(lambda: run_cohere(
        audio=ns.audio, model=ns.model, device=ns.device, language=ns.language,
        use_mps=ns.use_mps))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
