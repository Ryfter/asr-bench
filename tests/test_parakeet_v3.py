import pytest

import asr_bench
import nemo_runner

V3 = "nvidia/parakeet-tdt-0.6b-v3"


class Asr:
    def __init__(self, fail_timestamps=False):
        self.attention = None
        self.fail = fail_timestamps

    def change_attention_model(self, **kwargs):
        self.attention = kwargs

    def transcribe(self, paths, timestamps=False):
        if timestamps and self.fail:
            raise ValueError("no timestamps")
        return ["plain text"]


def test_long_audio_switches_attention():
    asr = Asr()
    nemo_runner.configure_long_audio(asr, V3, 50 * 60)
    assert asr.attention["self_attention_model"] == "rel_pos_local_attn"


@pytest.mark.parametrize("model,secs", [(V3, 600), ("nvidia/parakeet-tdt-0.6b-v2", 3000)])
def test_short_audio_or_other_model_does_not(model, secs):
    asr = Asr()
    nemo_runner.configure_long_audio(asr, model, secs)
    assert asr.attention is None


def test_timestamp_failure_falls_back_to_text():
    unified = "nvidia/parakeet-unified-en-0.6b"
    asr = Asr(fail_timestamps=True)
    assert nemo_runner.transcribe_asr(asr, "a.wav", unified) == ("plain text", False)
    with pytest.raises(ValueError):
        nemo_runner.transcribe_asr(asr, "a.wav", V3)


@pytest.mark.parametrize("model_id", ["parakeet-tdt-0.6b-v3", "parakeet-unified-en-0.6b"])
def test_registry_entries(model_id):
    entry = asr_bench.resolve_model_entry(model_id)
    assert entry["engine"] == "nemo" and entry["nemo_model"] == f"nvidia/{model_id}"
