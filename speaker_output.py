"""Turn speaker-labelled model output into the runner JSON. Torch-free."""
from typing import List, Optional

from hf_runner import _segments_from_words


def label(speaker) -> Optional[str]:
    return None if speaker is None else f"SPEAKER_{int(speaker):02d}"


def segments_from_items(items) -> List[dict]:
    """[{Start, End, Speaker, Content}] -> segments. Non-speech items carry no
    speaker and are described in brackets, so they are left out."""
    out = []
    for item in items:
        text = str(item.get("Content") or "").strip()
        speaker = item.get("Speaker")
        if not text or (speaker is None and text.startswith("[")):
            continue
        seg = {"start": float(item.get("Start") or 0.0),
               "end": float(item.get("End") or 0.0), "text": text}
        if speaker is not None:
            seg["speaker"] = label(speaker)
        out.append(seg)
    return out


def segments_from_speaker_words(words) -> List[dict]:
    """[{word,start,end,speaker}] -> cue-sized segments that never mix speakers."""
    out: List[dict] = []
    run: List[dict] = []

    def flush():
        for seg in _segments_from_words(run):
            if run[0].get("speaker"):
                seg["speaker"] = run[0]["speaker"]
            out.append(seg)

    for w in words:
        if run and w.get("speaker") != run[0].get("speaker"):
            flush()
            run = []
        run.append(w)
    if run:
        flush()
    return out


def finish(result: dict, rttm: Optional[str]) -> dict:
    """Add the speaker list, and DER when there is a reference to score against."""
    segments = result.get("segments") or []
    result["speakers"] = sorted({s["speaker"] for s in segments if s.get("speaker")})
    hyp = [(s["start"], s["end"], s["speaker"]) for s in segments if s.get("speaker")]
    if rttm and hyp:
        try:
            from whisperx_runner import compute_der_from_rttm
            result["der"] = compute_der_from_rttm(hyp, rttm)
        except ImportError:
            result.setdefault("notes", []).append(
                "No DER: pyannote.metrics is missing (run asr-bench setup hf).")
    return result
