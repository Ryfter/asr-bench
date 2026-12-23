"""The "What this means for your computer" section. Torch-free.

REFERENCE holds measured speeds. It lives in this file, not a data file, so it
is installed with the package. A figure is compared only with a run of the same
compute type on the same class of hardware."""
from __future__ import annotations

from typing import List, Optional

FIFTY_MINUTES = 50 * 60
MIN_AUDIO_SECS = 120  # shorter than this, speed is mostly warm-up
_GIB = 2**30

_5090 = "measured 2026-06-07/08 on a 6.8-minute lecture"
_M4 = "measured 2026-12-23 on 3 minutes of synthetic speech"
_M4_CPU = f"{_M4}, on the processor"
REFERENCE = [
    # hardware class, model id, compute type, RTFx, peak GPU GiB or None, source
    ("RTX 5090", "large-v3-turbo", "float16", 129.0, None, f"{_5090}, batch 32"),
    ("RTX 5090", "distil-large-v3.5", "float16", 203.0, None, f"{_5090}, batch 16"),
    ("RTX 5090", "parakeet-tdt-0.6b-v2", "float16", 194.0, 8.3, f"{_5090}, batch 32"),
    ("RTX 5090", "canary-qwen-2.5b", "float16", 6.5, 9.8, f"{_5090}, batch 32"),
    ("RTX 5090", "wav2vec2-large-960h", "float16", 328.0, 1.6, f"{_5090}, batch 16"),
    ("RTX 5090", "wav2vec2-conformer-large", "float16", 208.0, 2.9, f"{_5090}, batch 16"),
    ("Apple M4", "cohere-transcribe-2.0", "int8", 22.0, None, _M4),
    ("Apple M4", "cohere-transcribe-2.0-nano", "int8", 56.0, None, _M4),
    ("Apple M4", "large-v3-turbo-mlx", "int8", 13.0, None, _M4),
    ("Apple M4", "parakeet-tdt-0.6b-v2", "int8", 29.0, None, _M4_CPU),
    ("Apple M4", "parakeet-tdt-0.6b-v3", "int8", 26.0, None, _M4_CPU),
    ("Apple M4", "parakeet-unified-en-0.6b", "int8", 25.0, None, _M4_CPU),
    ("Apple M4", "phonon-2.5", "int8", 54.0, None, _M4_CPU),
    ("Apple M4", "phonon-nano", "int8", 436.0, None, _M4),
]


def hardware_class(machine: dict) -> str:
    """The graphics card or Apple chip, else the processor."""
    name = machine.get("gpu") or machine.get("cpu") or "this computer"
    for prefix in ("NVIDIA GeForce ", "NVIDIA ", "GeForce "):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def _duration(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} seconds"
    if seconds < 90 * 60:
        return f"{seconds / 60:.0f} minutes"
    return f"{seconds / 3600:.1f} hours"


# faster-whisper speed depends on batch size; its stored figures used 16 or more.
_BATCHED = {"large-v3-turbo", "distil-large-v3.5"}


def _stored(hardware: str, model_id: str, compute_type: str, batch_size: int):
    if model_id in _BATCHED and batch_size < 16:
        return None
    for row in REFERENCE:
        # exact class: "RTX 4090 Laptop GPU" is not an "RTX 4090"
        if row[0] == hardware and row[1] == model_id and row[2] == compute_type:
            return row
    return None


def _normal(result, hardware: str, compute_type: str, batch_size: int) -> str:
    row = _stored(hardware, result.model_id, compute_type, batch_size)
    if row is None:
        return "nothing to compare with yet"
    if result.total_audio_sec < MIN_AUDIO_SECS:
        return "too little audio to compare"
    speed, expected = result.aggregate_rtfx, row[3]
    if speed < expected / 2:
        return (f"**slow**: {speed:.0f}x here, {expected:.0f}x {row[5]}. "
                "Check the setup (a GPU model may be running on the processor)")
    text = f"yes ({speed:.0f}x; {expected:.0f}x {row[5]})"
    peak = result.peak_vram_bytes
    if peak and row[4] and not result.vram_is_total:
        text += f"; {peak / _GIB:.1f} GiB of GPU memory, {row[4]} recorded"
    return text


def _rating(wer: float) -> str:
    if wer < 0.05:
        return "very good"
    if wer < 0.10:
        return "usable with light correction"
    return "needs heavy correction"


def judgement_markdown(results: List, machine: dict, gold: bool, compute_type: str,
                       batch_size: int = 1) -> str:
    done = [r for r in results if r.clips and r.engine != "nim"]
    if not done:
        return ""
    hardware = hardware_class(machine)
    most_clips = max(len(r.clips) for r in done)
    complete = [r for r in done if len(r.clips) == most_clips]
    out = ["## What this means for your computer", "", f"This computer: **{hardware}**.", ""]
    if gold:
        out.append("Ratings are against your hand-corrected reference.")
    else:
        out.append("The reference is not hand-corrected, so these numbers only compare "
                   "the models with each other. No model is rated good or bad.")
    header = "| Model | A 50-minute recording takes | Is this normal? | Accuracy rank |"
    rule = "|---|---|---|---|"
    if gold:
        header += " Rating |"
        rule += "---|"
    out += ["", header, rule]
    ranked = sorted(done, key=lambda r: r.avg_wer)
    for rank, r in enumerate(ranked, start=1):
        speed = r.aggregate_rtfx
        takes = _duration(FIFTY_MINUTES / speed) if speed > 0 else "unknown"
        row = (f"| {r.display.replace('|', '/')} | {takes} | "
               f"{_normal(r, hardware, compute_type, batch_size)} | {rank} |")
        if gold:
            row += f" {_rating(r.avg_wer)} |"
        out.append(row)
    out.append("")
    best = min(complete, key=lambda r: r.avg_wer)
    fastest = max(complete, key=lambda r: r.aggregate_rtfx)
    out.append(f"- **Most accurate:** {best.display}")
    out.append(f"- **Fastest:** {fastest.display}")
    lightest = _lightest(complete)
    if lightest:
        out.append(f"- **Lightest on GPU memory:** {lightest}")
    if len(complete) < len(done):
        out.append("- Models that did not finish every clip are not recommended.")
    return "\n".join(out) + "\n"


def _lightest(results: List) -> Optional[str]:
    measured = [r for r in results if r.peak_vram_bytes and not r.vram_is_total]
    if len(measured) < 2:  # nothing to choose between
        return None
    return min(measured, key=lambda r: r.peak_vram_bytes).display
