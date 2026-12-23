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


def run_wtm(audio: str) -> Dict[str, Any]:
    from whisper_turbo import transcribe

    audio = os.path.abspath(audio)
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as scratch:
        os.chdir(scratch)  # the package writes mel_filters.npz where it is run
        try:
            t0 = time.time()
            _, segs = transcribe(audio, timestamps=True)
            elapsed = time.time() - t0
        finally:
            os.chdir(cwd)
    segments = [d for d in (_segment_to_dict(s) for s in segs or []) if d["text"]]
    return {"text": " ".join(s["text"] for s in segments), "segments": segments,
            "words": [], "transcribe_sec": elapsed, "language": "en",
            "vram_peak_bytes": None}


def main() -> int:
    ns = build_arg_parser().parse_args()
    emit_json_document(lambda: run_wtm(ns.audio))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
