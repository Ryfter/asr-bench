import math

import pytest

from engines.base import Pair, RunConfig
from engines.runner import ENGINE_FAMILY, RunnerEngine, RunnerResult


class Fake(RunnerEngine):
    name = "cohere"


ENTRY = {"id": "cohere-transcribe-2.0", "display": "C", "params": "2B",
         "developer": "Cohere", "languages": "en", "notes": "n."}
CFG = RunConfig(device="cpu", compute_type="int8")


def _pair(tmp_path, ref="hello world"):
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"")
    (tmp_path / "a.txt").write_text(ref, encoding="utf-8")
    return Pair(audio, tmp_path / "a.txt")


def _run(tmp_path, payload):
    def transcribe(audio, entry, cfg, rttm):
        return RunnerResult.from_dict(payload)
    return Fake(transcribe=transcribe, duration_fn=lambda p: 10.0).run(
        ENTRY, [_pair(tmp_path)], CFG)


def test_scores_and_writes_vtt_and_words(tmp_path):
    r = _run(tmp_path, {"text": "hello world", "transcribe_sec": 2.0,
                        "segments": [{"start": 0, "end": 1, "text": "hello world"}],
                        "words": [{"word": "hello", "start": 0, "end": 0.5}],
                        "notes": ["Ran on cpu."]})
    clip = r.clips[0]
    assert clip.wer == 0 and clip.rtfx == 5.0 and clip.cue_count == 1
    assert (tmp_path / "a_Captions_CohereTranscribe2.0.vtt").is_file()
    assert (tmp_path / "a_Words_CohereTranscribe2.0.json").is_file()
    assert r.notes == "n. Ran on cpu."
    assert math.isnan(clip.der)


def test_silent_clip_writes_no_vtt(tmp_path):
    r = _run(tmp_path, {"text": ""})
    assert r.clips[0].vtt_path is None
    assert not list(tmp_path.glob("*.vtt"))


@pytest.mark.parametrize("payload", [{}, {"error": "boom"}])
def test_missing_text_key_fails_the_clip(tmp_path, payload):
    r = _run(tmp_path, payload)
    assert r.clips == []
    assert "asr-bench setup hf" in r.notes


def test_speakers_and_der_reach_clip_result(tmp_path):
    r = _run(tmp_path, {"text": "hello", "speakers": ["SPEAKER_00"], "der": 0.25,
                        "segments": [{"start": 0, "end": 1, "text": "hello",
                                      "speaker": "SPEAKER_00"}]})
    clip = r.clips[0]
    assert clip.der == 0.25 and clip.num_speakers == 1
    assert clip.speaker_segments == [(0.0, 1.0, "SPEAKER_00")]


def test_cohere_and_hf_share_an_environment():
    assert ENGINE_FAMILY["cohere"] == ENGINE_FAMILY["hf"] == "hf"


def test_untimed_words_are_still_scored(tmp_path):
    r = _run(tmp_path, {"text": "hello world",
                        "segments": [{"start": 0, "end": 1, "text": "hello"}]})
    assert r.clips[0].wer == 0
