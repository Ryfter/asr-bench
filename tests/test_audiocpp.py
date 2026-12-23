import json
from pathlib import Path

import pytest

import asr_bench
from engines import audiocpp

FIXTURE = Path(__file__).parent / "fixtures_audiocpp_words.json"  # real output, synthetic speech


def _cfg(**kw):
    return asr_bench.RunConfig(device="cpu", compute_type="int8", **kw)


def test_resolve_only_listed_ids():
    entry = asr_bench.resolve_model_entry("cohere-transcribe-2.0-nano@audiocpp")
    assert entry["engine"] == "audiocpp" and "needs" not in entry
    with pytest.raises(ValueError):
        asr_bench.resolve_model_entry("small@audiocpp")


def test_command_line():
    cfg = _cfg(audiocpp="cli", audiocpp_models={"": "m-q8_0.gguf"}, audiocpp_backend="metal")
    cmd = audiocpp.command(cfg, "parakeet-tdt-0.6b-v3", "a.wav", "out")
    assert cmd[:9] == ["cli", "--task", "asr", "--family", "parakeet_tdt",
                       "--model", "m-q8_0.gguf", "--backend", "metal"]
    assert "--words-out" in cmd


def test_real_output_becomes_timed_words(tmp_path):
    (tmp_path / "text.txt").write_text("Welcome back, everyone. Today,\n", encoding="utf-8")
    (tmp_path / "words.json").write_text(FIXTURE.read_text(), encoding="utf-8")
    res = audiocpp.read_output(str(tmp_path))
    assert res.words[0] == {"word": "Welcome", "start": 0.0, "end": 0.4}
    assert res.segments and json.dumps(res.words)


def test_no_transcript_file_is_a_failure(tmp_path):
    with pytest.raises(RuntimeError):
        audiocpp.read_output(str(tmp_path))


def test_quant_and_model_args():
    assert audiocpp.quant_of("/x/cohere-transcribe-2.0-nano-q8_0.gguf") == "q8_0"
    assert audiocpp.quant_of("model-bf16.gguf") == "bf16"
    files = audiocpp.parse_model_args(["parakeet-tdt-0.6b-v3=a.gguf", "b.gguf"])
    assert files == {"parakeet-tdt-0.6b-v3": "a.gguf", "": "b.gguf"}


def test_missing_program_or_model_is_explained(tmp_path):
    ok, why = audiocpp.check(_cfg(), "vibevoice-asr")
    assert not ok and "--audiocpp " in why
    exe = tmp_path / "cli"
    exe.write_text("")
    ok, why = audiocpp.check(_cfg(audiocpp=str(exe)), "vibevoice-asr")
    assert not ok and "--audiocpp-model vibevoice-asr=" in why


def test_never_in_the_default_selection():
    assert not any(m.endswith("@audiocpp") for m in asr_bench.MODELS)
