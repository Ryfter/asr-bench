import asr_bench
import fit
import nemotron_runner
import speaker_output
import vibevoice_runner
from machine_info import MachineInfo

GIB = 2**30


def _pc(vram):
    return MachineInfo(os="Windows 11", cpu="c", ram_bytes=64 * GIB, gpu="g",
                       vram_bytes=vram * GIB, apple_silicon=False,
                       disk_free_bytes=500 * GIB, label=None, nvml=True)


def test_parsed_items_become_speaker_segments():
    res = vibevoice_runner.result_from_parsed([
        {"Start": 0, "End": 2, "Speaker": 0, "Content": "hello"},
        {"Start": 2, "End": 3, "Content": "[Music]"},
        {"Start": 3, "End": 4, "Speaker": 1, "Content": "world"}])
    assert res["text"] == "hello world"
    assert [s["speaker"] for s in res["segments"]] == ["SPEAKER_00", "SPEAKER_01"]


def test_unparsed_output_is_text_only():
    res = vibevoice_runner.result_from_parsed(" just words ")
    assert res["text"] == "just words" and res["segments"] == [] and res["notes"]


def test_cues_never_mix_speakers():
    words = nemotron_runner.words_from_chunks([
        {"text": "one", "timestamp": (0.0, 0.5), "speaker": 0},
        {"text": "two", "timestamp": (0.6, 1.0), "speaker": 1}])
    segs = speaker_output.segments_from_speaker_words(words)
    assert [(s["speaker"], s["text"]) for s in segs] == [
        ("SPEAKER_00", "one"), ("SPEAKER_01", "two")]
    assert speaker_output.finish({"segments": segs}, None)["speakers"] == [
        "SPEAKER_00", "SPEAKER_01"]


def test_token_budget_is_never_the_default():
    assert nemotron_runner.token_budget(5) == 1024
    assert nemotron_runner.token_budget(3600) >= 20000


def test_nemotron_is_not_selected_by_default_or_on_small_cards():
    entry = asr_bench.MODELS["nemotron-3.5-transcribe"]
    assert fit.evaluate(entry, _pc(32), "cuda").status == "wont_fit"
    assert fit.evaluate(entry, _pc(96), "cuda").status == "untested"


def test_vibevoice_wont_fit_8gb():
    assert fit.evaluate(asr_bench.MODELS["vibevoice-asr"], _pc(8), "cuda").status == "wont_fit"
