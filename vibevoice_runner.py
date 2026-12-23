#!/usr/bin/env python
"""Standalone VibeVoice-ASR runner (Microsoft, MIT). Run under .venv-hf:

    python vibevoice_runner.py --audio a.wav --model microsoft/VibeVoice-ASR-HF

Prints exactly one JSON document on stdout."""
import argparse
import os
import time

from runner_json import (
    emit_json_document, ffmpeg_to_wav, peak_vram_bytes, pick_device, read_wav,
)
from speaker_output import finish, segments_from_items

RATE = 24000  # the model's audio tokenizer


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="VibeVoice-ASR -> JSON")
    ap.add_argument("--audio", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--use-mps", action="store_true")
    ap.add_argument("--rttm", default=None)
    return ap


def result_from_parsed(parsed) -> dict:
    """The processor gives a list of items, or the raw text when parsing fails."""
    if isinstance(parsed, str):
        return {"text": parsed.strip(), "segments": [],
                "notes": ["Output could not be split into speakers; text only."]}
    segments = segments_from_items(parsed)
    return {"text": " ".join(s["text"] for s in segments), "segments": segments}


def run_vibevoice(audio: str, model: str, device: str, use_mps: bool = False,
                  rttm=None) -> dict:
    import torch
    try:
        from transformers import AutoProcessor, VibeVoiceAsrForConditionalGeneration
    except ImportError as e:
        raise RuntimeError("This model needs transformers 5.27 or newer. "
                           f"Run: asr-bench setup hf ({e})") from e

    device = pick_device(torch, device, use_mps)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    processor = AutoProcessor.from_pretrained(model)
    net = VibeVoiceAsrForConditionalGeneration.from_pretrained(
        model, dtype=torch.float32 if device == "cpu" else torch.bfloat16).to(device).eval()
    tmp_wav = ffmpeg_to_wav(audio, prefix="vibevoice_", engine_label="VibeVoice", rate=RATE)
    try:
        samples = read_wav(tmp_wav)
    finally:
        os.remove(tmp_wav)
    t0 = time.time()
    inputs = processor.apply_transcription_request(audio=samples).to(device, net.dtype)
    with torch.inference_mode():
        # The model encodes the audio a minute at a time (its own config).
        ids = net.generate(**inputs)
    ids = ids[:, inputs["input_ids"].shape[1]:]
    result = result_from_parsed(processor.decode(ids, return_format="parsed")[0])
    result.update(words=[], transcribe_sec=time.time() - t0, language="en",
                  vram_peak_bytes=peak_vram_bytes(torch, device))
    result.setdefault("notes", []).append(f"Ran on {device}.")
    return finish(result, rttm)


def main() -> int:
    ns = build_arg_parser().parse_args()
    emit_json_document(lambda: run_vibevoice(
        audio=ns.audio, model=ns.model, device=ns.device, use_mps=ns.use_mps, rttm=ns.rttm))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
