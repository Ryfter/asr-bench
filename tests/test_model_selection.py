import sys

import pytest

import asr_bench
import fit
import machine_info
from machine_info import MachineInfo

GIB = 2**30


def laptop(ram=16, vram=8):
    return MachineInfo(os="Windows 11", cpu="i7", ram_bytes=ram * GIB if ram else None,
                       gpu="RTX 2070", vram_bytes=vram * GIB if vram else None,
                       apple_silicon=False, disk_free_bytes=200 * GIB, nvml=True)


def select(requested, *, m=None, device="cuda", pythons=None, force=False):
    return fit.select_models(requested, asr_bench.MODELS, m or laptop(), device,
                             pythons or {}, force, asr_bench.resolve_model_entry)


def reasons(skipped):
    return {s["model_id"]: s["verdict"] for s in skipped}


def test_default_keeps_only_fitting_and_set_up():
    run, skipped = select(None)
    assert run == ["small", "medium", "large-v3", "large-v3-turbo", "distil-large-v3.5"]
    got = reasons(skipped)
    assert got["canary-qwen-2.5b"] == "wont_fit"
    assert got["parakeet-tdt-0.6b-v2"] == "might_fit"
    assert got["wav2vec2-large-960h"] == "not_set_up"
    assert "canary-nim" not in got


def test_default_includes_set_up_engines():
    run, _ = select(None, pythons={"hf": "/x/python"})
    assert "wav2vec2-large-960h" in run


def test_default_does_not_drop_everything_when_memory_is_unreadable():
    run, _ = select(None, m=laptop(vram=None), device="cuda")
    assert "large-v3-turbo" in run


def test_explicit_wont_fit_is_skipped_unless_forced():
    py = {"nemo": "/x/python"}
    run, skipped = select(["canary-qwen-2.5b"], pythons=py)
    assert run == [] and "needs about 9.8 GiB" in skipped[0]["reason"]
    run, skipped = select(["canary-qwen-2.5b"], pythons=py, force=True)
    assert run == ["canary-qwen-2.5b"] and skipped == []


def test_explicit_might_fit_and_adhoc_run():
    run, _ = select(["parakeet-tdt-0.6b-v2", "nim:foo"], pythons={"nemo": "/x/python"})
    assert run == ["parakeet-tdt-0.6b-v2", "nim:foo"]


def test_not_set_up_stays_skipped_even_with_force():
    run, skipped = select(["canary-qwen-2.5b"], force=True)
    assert run == [] and skipped[0]["verdict"] == "not_set_up"
    assert "asr-bench setup nemo" in skipped[0]["reason"]


class FakeEngine:
    ran = []

    def run(self, entry, pairs, cfg):
        print(f"ENGINE {entry['id']}")
        FakeEngine.ran.append(entry["id"])
        return asr_bench.ModelResult(
            model_id=entry["id"], display=entry["display"], fw_name="x", params="1",
            developer="d", languages="en", notes="", disk_bytes=None, load_sec=0.0)


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    d = tmp_path / "corpus"
    d.mkdir()
    (d / "a.wav").write_bytes(b"0" * 100)
    (d / "a.txt").write_text("hello", encoding="utf-8")
    FakeEngine.ran = []
    monkeypatch.setattr(asr_bench, "ENGINES", {k: FakeEngine for k in asr_bench.ENGINES})
    monkeypatch.setattr(machine_info, "detect_machine",
                        lambda path, label=None: laptop(ram=4, vram=1))
    monkeypatch.setattr(fit, "weights_cached", lambda entry, cache_dir=None: False)
    return d


def run_main(monkeypatch, corpus, tmp_path, *extra):
    out = tmp_path / "r.md"
    monkeypatch.setattr(sys, "argv", ["asr_bench.py", "--corpus", str(corpus),
                                      "--device", "cuda", "--batch-size", "1",
                                      "--output", str(out), *extra])
    return asr_bench.main(), out


def test_nothing_fits_returns_2_with_reasons(monkeypatch, corpus, tmp_path, capsys):
    rc, out = run_main(monkeypatch, corpus, tmp_path, "--models", "large-v3")
    assert rc == 2 and not out.exists() and FakeEngine.ran == []
    assert "needs about 4.9 GiB" in capsys.readouterr().err


def test_force_runs_and_download_size_comes_first(monkeypatch, corpus, tmp_path, capsys):
    rc, out = run_main(monkeypatch, corpus, tmp_path, "--models", "large-v3", "--force")
    assert rc == 0 and FakeEngine.ran == ["large-v3"]
    text = capsys.readouterr().out
    assert text.index("Weights to download: 3.1 GiB") < text.index("ENGINE large-v3")
