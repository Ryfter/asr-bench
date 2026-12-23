#!/usr/bin/env python
"""Standalone Whisper Turbo MLX runner (Apple silicon). Run under .venv-wtm:

    python wtm_runner.py --audio lecture.mp4

Uses Josef Albers's whisper-turbo-mlx. Prints one JSON document on stdout."""
import argparse
import os
import tempfile
import time
from typing import Any, Dict

from runner_json import emit_json_document


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Whisper Turbo MLX -> JSON")
    ap.add_argument("--audio", required=True)
    ap.add_argument("--model", default=None, help="unused: the package has one model")
    ap.add_argument("--device", default=None, help="unused: MLX runs on the Apple GPU")
    return ap


def _segment_to_dict(seg: Any) -> Dict[str, Any]:
    """(start, end, text), where the last segment of a window may have no end."""
    start = float(seg[0])
    text = str(seg[2] or "").strip()
    end = (float(seg[1]) if seg[1] is not None
           else start + max(len(text.split()) * 0.35, 0.5))
    return {"start": start, "end": end, "text": text}


def _segments(segs) -> list:
    """An open end is the next segment's start; only the very last is guessed."""
    out = [(s, _segment_to_dict(s)) for s in segs or []]
    for (raw, seg), (_, following) in zip(out, out[1:]):
        if raw[1] is None and following["start"] > seg["start"]:
            seg["end"] = following["start"]
    return [seg for _, seg in out if seg["text"]]


def run_wtm(audio: str) -> Dict[str, Any]:
    import json

    import mlx.core as mx
    from huggingface_hub import snapshot_download
    from whisper_turbo import Transcriber

    audio = os.path.abspath(audio)
    # The package's transcribe() downloads and loads inside one call. Done here
    # in the same steps so the timing is transcription only, as for other models.
    path = snapshot_download(repo_id="openai/whisper-large-v3-turbo",
                             allow_patterns=["config.json", "model.safetensors"])
    with open(f"{path}/config.json") as f:
        model = Transcriber(json.load(f))
    weights = [(k.replace("embed_positions.weight", "positional_embedding"),
                v.swapaxes(1, 2) if ("conv" in k and v.ndim == 3) else v)
               for k, v in mx.load(f"{path}/model.safetensors").items()]
    model.load_weights(weights, strict=False)
    model.eval()
    mx.eval(model)
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as scratch:
        os.chdir(scratch)  # the package writes mel_filters.npz where it is run
        try:
            t0 = time.time()
            _, segs = model(path_audio=audio, multilingual=False, quick=False, timestamps=True)
            elapsed = time.time() - t0
        finally:
            os.chdir(cwd)
    segments = _segments(segs)
    return {"text": " ".join(s["text"] for s in segments), "segments": segments,
            "words": [], "transcribe_sec": elapsed, "language": "en",
            "vram_peak_bytes": None}


def main() -> int:
    ns = build_arg_parser().parse_args()
    emit_json_document(lambda: run_wtm(ns.audio))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
