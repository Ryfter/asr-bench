"""Found by the final review of the computer-check branch."""
import sys

import asr_bench
import fit
import machine_info
import run_record
from machine_info import MachineInfo

GIB = 2**30


def card_without_nvml():
    return MachineInfo(os="Windows 11", cpu="i9", ram_bytes=64 * GIB, gpu="RTX 4090",
                       vram_bytes=24 * GIB, apple_silicon=False,
                       disk_free_bytes=500 * GIB, nvml=False)


def test_force_is_only_suggested_where_it_works():
    wont = {"model_id": "canary-qwen-2.5b", "verdict": "wont_fit"}
    might = {"model_id": "parakeet-tdt-0.6b-v2", "verdict": "might_fit"}
    assert fit.skip_hint(wont, explicit=True) == " (--force runs it anyway)"
    assert fit.skip_hint(wont, explicit=False) == (
        " (--models canary-qwen-2.5b --force runs it anyway)")
    assert fit.skip_hint(might, explicit=False) == (
        " (--models parakeet-tdt-0.6b-v2 tries it)")
    assert fit.skip_hint({"model_id": "x", "verdict": "not_set_up"}, explicit=False) == ""


def test_disabled_gpu_is_not_reported_as_missing():
    v = fit.evaluate(asr_bench.resolve_model_entry("canary-qwen-2.5b"),
                     card_without_nvml(), "cpu")
    assert v.status == "wont_fit" and "not enabled" in v.reason


def test_hint_covers_installed_packages_and_checkouts():
    assert 'pip install "asr-bench[gpu]"' in fit.GPU_HINT
    assert 'pip install -e ".[gpu]"' in fit.GPU_HINT


def test_a_run_says_the_gpu_is_not_enabled(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(machine_info, "detect_machine",
                        lambda path, label=None: card_without_nvml())
    monkeypatch.setattr(asr_bench, "_HAS_NVML", False)
    monkeypatch.setattr(sys, "argv", ["asr_bench.py", "--corpus", str(tmp_path)])
    asr_bench.main()  # empty corpus: stops after model selection
    assert fit.GPU_HINT in capsys.readouterr().err


def test_relative_local_model_paths_are_hidden(tmp_path, monkeypatch):
    (tmp_path / "private" / "m").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    for name in ("private/m", "models/someone/m"):
        doc = {"schema_version": 1, "run": {},
               "models": [{"model_id": f"hf:{name}", "display": f"HF ({name})"}]}
        out = run_record.shareable_copy(doc, {})
        assert out["models"][0]["model_id"] == "hf:local-model", name
        assert out["models"][0]["display"] == "hf:local-model", name
