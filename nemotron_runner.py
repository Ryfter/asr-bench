#!/usr/bin/env python
"""Standalone Nemotron 3.5 Transcribe runner (NVIDIA, OpenMDW-1.1). UNTESTED:
the model is built for an 80 GB H100. Written from the transformers processor
and the model card. Prints exactly one JSON document on stdout."""
import argparse
import os
import time

from runner_json import (
    SAMPLE_RATE, emit_json_document, ffmpeg_to_wav, peak_vram_bytes, pick_device, read_wav,
)
from speaker_output import finish, label, segments_from_speaker_words

# The speaker-attributed prompt on NVIDIA's model card.
PROMPT = ("Transcribe this audio with punctuation and capitalization. Include all spoken "
          "words and verbal fillers. Write numbers in their standard written form. Put "
          "speaker tags <spk:0> <spk:1> <spk:2> <spk:3> on the transcription.")


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Nemotron 3.5 Transcribe -> JSON")
    ap.add_argument("--audio", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--use-mps", action="store_true")
    ap.add_argument("--rttm", default=None)
    return ap


def token_budget(seconds: float) -> int:
    """Never the library's default of 20 tokens. The card: a dense hour needs
    about 20,000."""
    return int(min(30000, max(1024, seconds * 8)))


def words_from_chunks(chunks) -> list:
    return [{"word": c["text"].strip(), "start": c["timestamp"][0], "end": c["timestamp"][1],
             "speaker": label(c.get("speaker"))} for c in chunks]


def run_nemotron(audio: str, model: str, device: str, use_mps: bool = False,
                 rttm=None) -> dict:
    import torch
    try:
        from transformers import AutoModelForMultimodalLM, AutoProcessor
        from transformers.models import nemotron3_5_transcribe  # noqa: F401
    except ImportError as e:
        raise RuntimeError("This model needs transformers 5.27 or newer. "
                           f"Run: asr-bench setup hf ({e})") from e

    device = pick_device(torch, device, use_mps)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    processor = AutoProcessor.from_pretrained(model)
    net = AutoModelForMultimodalLM.from_pretrained(model, dtype="auto", device_map=device).eval()
    tmp_wav = ffmpeg_to_wav(audio, prefix="nemotron_", engine_label="Nemotron")
    try:
        samples = read_wav(tmp_wav)
    finally:
        os.remove(tmp_wav)
    t0 = time.time()
    inputs = processor.apply_transcription_request(samples, prompt=PROMPT).to(
        net.device, dtype=net.dtype)
    with torch.inference_mode():
        out = net.generate(**inputs, return_word_timestamp_logits=True,
                           max_new_tokens=token_budget(len(samples) / SAMPLE_RATE))
    raw = processor.decode(out.sequences[:, inputs["input_ids"].shape[1]:],
                           skip_special_tokens=False)[0]
    turns = processor.extract_speaker_dict(raw)
    text = " ".join(t["Content"] for t in turns if t["Content"])
    words, segments, notes = [], [], []
    try:
        aligned = processor.align_word_timestamps(
            raw, out.word_timestamp_logits, inputs["input_features_mask"], out.speaker_logits)
        words = words_from_chunks(aligned["chunks"])
        segments = segments_from_speaker_words(words)
    except Exception as e:
        notes.append(f"Words could not be timed; text only ({type(e).__name__}).")
    result = {"text": text, "segments": segments, "words": words,
              "transcribe_sec": time.time() - t0, "language": "en",
              "vram_peak_bytes": peak_vram_bytes(torch, device),
              "notes": notes + [f"Ran on {device}."]}
    return finish(result, rttm)


def main() -> int:
    ns = build_arg_parser().parse_args()
    emit_json_document(lambda: run_nemotron(
        audio=ns.audio, model=ns.model, device=ns.device, use_mps=ns.use_mps, rttm=ns.rttm))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
