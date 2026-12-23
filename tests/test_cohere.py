from types import SimpleNamespace

import pytest

import asr_bench
import asr_setup
import cohere_runner
import fit
from engines.cohere import CohereEngine
from machine_info import MachineInfo
from runner_json import pick_device

GIB = 2**30
IDS = ["cohere-transcribe-2.0", "cohere-transcribe-2.0-nano"]


def test_runner_args():
    entry = asr_bench.resolve_model_entry(IDS[1])
    cfg = asr_bench.RunConfig(device="cpu", compute_type="int8", use_mps=True)
    args = CohereEngine().runner_args("a.wav", entry, cfg, None)
    assert args[args.index("--model") + 1] == "CohereLabs/cohere-transcribe-2.0-nano"
    assert "--use-mps" in args
    cfg.use_mps = False
    assert "--use-mps" not in CohereEngine().runner_args("a.wav", entry, cfg, None)


@pytest.mark.parametrize("model_id", IDS)
def test_registry_entries(model_id):
    entry = asr_bench.resolve_model_entry(model_id)
    assert entry["engine"] == "cohere"
    assert entry["needs"]["measured"] in (None, "Apple M4")


def test_word_times_move_to_the_recording_clock():
    aligned = [{"chunks": [{"text": "one", "timestamp": (1.0, 2.0)}]},
               {"chunks": [{"text": "two", "timestamp": (0.5, 1.0)}]}]
    words = cohere_runner.words_from_alignment(aligned, [30.0, 20.0])
    assert [(w["word"], w["start"]) for w in words] == [("one", 1.0), ("two", 30.5)]


def test_old_transformers_message_names_setup():
    assert "asr-bench setup hf" in cohere_runner.OLD_TRANSFORMERS


@pytest.mark.parametrize("device,cuda,mps,use_mps,expected", [
    ("cuda", True, False, False, "cuda"),
    ("cpu", False, True, False, "cpu"),
    ("cpu", False, True, True, "mps"),
    ("cuda", False, False, True, "cpu"),
])
def test_pick_device_matrix(device, cuda, mps, use_mps, expected):
    torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: cuda),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)))
    assert pick_device(torch, device, use_mps) == expected


def test_apple_silicon_judges_cohere_on_shared_memory():
    mac = MachineInfo(os="macOS 15", cpu="Apple M4", ram_bytes=24 * GIB, gpu="Apple M4",
                      vram_bytes=None, apple_silicon=True, disk_free_bytes=100 * GIB,
                      label=None, nvml=False)
    verdict = fit.evaluate(asr_bench.MODELS[IDS[0]], mac, "cpu")
    assert verdict.status == "fits" and "GPU memory" in verdict.reason


def test_setup_hf_requires_5_27():
    assert "transformers>=5.27" in asr_setup._PACKAGES["hf"]


def test_explicit_cpu_on_a_mac_judges_on_ram():
    mac = MachineInfo(os="macOS 15", cpu="Apple M4", ram_bytes=24 * GIB, gpu="Apple M4",
                      vram_bytes=None, apple_silicon=True, disk_free_bytes=100 * GIB,
                      label=None, nvml=False, cpu_only=True)
    assert "RAM" in fit.evaluate(asr_bench.MODELS[IDS[0]], mac, "cpu").reason


def test_untested_model_still_needs_disk_space():
    small = MachineInfo(os="Linux", cpu="c", ram_bytes=64 * GIB, gpu="g", vram_bytes=80 * GIB,
                        apple_silicon=False, disk_free_bytes=1 * GIB, label=None, nvml=True)
    entry = {"untested": "needs an H100", "needs": {"download_gib": 63}}
    assert fit.evaluate(entry, small, "cuda").status == "wont_fit"


def test_untested_model_too_big_for_the_computer_is_skipped():
    pc = MachineInfo(os="Linux", cpu="c", ram_bytes=64 * GIB, gpu="g", vram_bytes=32 * GIB,
                     apple_silicon=False, disk_free_bytes=500 * GIB, label=None, nvml=True)
    needs = {"gpu_gib": 80, "ram_gib": 64, "download_gib": 63, "cpu_ok": False, "measured": None}
    entry = {"engine": "nemotron", "untested": "needs an H100", "needs": needs}
    assert fit.evaluate(entry, pc, "cuda").status == "wont_fit"
    entry["needs"] = dict(needs, gpu_gib=16)
    assert fit.evaluate(entry, pc, "cuda").status == "untested"
