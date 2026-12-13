import faster_whisper.utils

import asr_bench
import fit
from machine_info import MachineInfo

GIB = 2**30


def pc(vram=8, ram=16, disk=200):
    return MachineInfo(os="Windows 11", cpu="x", ram_bytes=ram * GIB if ram else None,
                       gpu="RTX" if vram else None,
                       vram_bytes=vram * GIB if vram else None,
                       apple_silicon=False, disk_free_bytes=disk * GIB, nvml=True)


def mac(ram=8, disk=200):
    return MachineInfo(os="macOS 27", cpu="Apple M4", ram_bytes=ram * GIB, gpu="Apple M4",
                       vram_bytes=None, apple_silicon=True, disk_free_bytes=disk * GIB)


def entry(model_id):
    return asr_bench.resolve_model_entry(model_id)


def test_every_local_entry_has_needs():
    keys = {"gpu_gib", "ram_gib", "download_gib", "cpu_ok", "measured", "repos"}
    for mid, e in asr_bench.MODELS.items():
        if e["engine"] != "nim":
            assert keys <= set(e["needs"]), mid


def test_faster_whisper_repos_match_library():
    for mid, e in asr_bench.MODELS.items():
        if e["engine"] == "faster-whisper":
            assert e["needs"]["repos"] == [faster_whisper.utils._MODELS[e["fw_name"]]], mid


def test_parakeet_on_8gib_is_might_fit():
    v = fit.evaluate(entry("parakeet-tdt-0.6b-v2"), pc(), "cuda")
    assert v.status == "might_fit" and v.basis == "measured"
    assert "RTX 5090" in v.reason


def test_canary_on_8gib_is_wont_fit():
    v = fit.evaluate(entry("canary-qwen-2.5b"), pc(), "cuda")
    assert v.status == "wont_fit"
    assert "needs about 9.8 GiB" in v.reason and "you have 8.0" in v.reason


def test_turbo_on_8gib_fits():
    v = fit.evaluate(entry("large-v3-turbo"), pc(), "cuda")
    assert v.status == "fits" and v.basis == "estimate"


def test_mac_faster_whisper_judged_by_ram():
    v = fit.evaluate(entry("large-v3"), mac(ram=8), "cpu")
    assert v.status == "wont_fit"
    assert "RAM" in v.reason and "processor" in v.reason


def test_cpu_only_model_without_cpu_support_is_wont_fit():
    v = fit.evaluate(entry("canary-qwen-2.5b"), pc(ram=64), "cpu")
    assert v.status == "wont_fit" and "graphics card" in v.reason


def test_unknown_memory_is_unknown_not_wont_fit():
    assert fit.evaluate(entry("large-v3"), pc(vram=None), "cuda").status == "unknown"
    assert fit.evaluate(entry("large-v3"), pc(ram=None), "cpu").status == "unknown"


def test_low_disk_ignored_when_cached():
    assert fit.evaluate(entry("large-v3"), pc(vram=24, disk=1), "cuda").status == "wont_fit"
    assert fit.evaluate(entry("large-v3"), pc(vram=24, disk=1), "cuda", cached=True).status == "fits"


def test_unsupported_system_is_wont_fit():
    e = entry("small")
    e["needs"] = dict(e["needs"], systems=["linux"])
    assert fit.evaluate(e, pc(), "cuda").status == "wont_fit"


def test_untested_and_no_needs():
    assert fit.evaluate({"untested": "needs an H100"}, pc(), "cuda").status == "untested"
    assert fit.evaluate(entry("nim:x"), pc(), "cuda").status == "unknown"
    assert fit.evaluate(entry("hf:org/model"), pc(), "cuda").status == "unknown"


def test_whisperx_adds_to_base():
    need = entry("large-v3-turbo+whisperx")["needs"]
    assert need["gpu_gib"] == 5.5 and need["ram_gib"] == 10
    assert asr_bench.MODELS["large-v3-turbo"]["needs"]["gpu_gib"] == 2.5


def test_weights_cached_reads_hub_layout(tmp_path):
    e = entry("small")
    assert not fit.weights_cached(e, tmp_path)
    snap = tmp_path / "models--Systran--faster-whisper-small" / "snapshots" / "abc"
    snap.mkdir(parents=True)
    assert not fit.weights_cached(e, tmp_path)
    (snap / "model.bin").write_text("x")
    assert fit.weights_cached(e, tmp_path)
    assert not fit.weights_cached(entry("nim:x"), tmp_path)
