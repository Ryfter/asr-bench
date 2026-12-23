"""The small problems left after the computer-check review."""
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import asr_bench
import asr_compare
import asr_setup
import fit
import run_record
from tests.test_model_selection import FakeEngine, corpus, run_main  # noqa: F401

ROOT = Path(__file__).resolve().parent.parent
DIGEST = "0123456789abcdef"


# ---- comparing full results with shareable ones ------------------------------
def _doc(stem, clips, **run):
    return {"schema_version": 1, "_source_label": stem, "run": run,
            "models": [{"model_id": "m", "display": "m", "aggregates": {}, "clips": clips}]}


def test_missing_test_audio_record_is_not_reported_as_none():
    old = _doc("old", [], corpus="test-corpus")
    shared = _doc("shared", [], audio_fingerprint="abc")
    warnings = asr_compare.compare_runs([old, shared], mode="delta")["warnings"]
    assert any("can't be checked" in w for w in warnings)
    assert not any("None" in w for w in warnings)


def test_shareable_clips_line_up_with_full_results():
    full = _doc("full", [{"audio": "a.wav", "audio_id": "clip-01234567", "wer": 0.1}])
    shared = _doc("shared", [{"audio": "clip-01234567", "wer": 0.2}])
    for docs in ([full, shared], [shared, full]):
        model = asr_compare.compare_runs(docs, mode="delta", per_clip=True)["models"][0]
        assert model["clip_order"] == ["a.wav"]
        assert None not in model["clips"]["a.wav"]["values"]["wer"]


def test_unmatchable_clips_are_explained():
    old = _doc("old", [{"audio": "a.wav", "wer": 0.1}])
    shared = _doc("shared", [{"audio": "clip-01234567", "wer": 0.2}])
    report = asr_compare.compare_runs([old, shared], mode="delta", per_clip=True)
    assert any("can't be matched" in w for w in report["warnings"])


def test_results_give_every_clip_an_audio_id():
    doc = {"models": [{"clips": [{"audio": "a.wav"}, {"audio": "same.wav"}]}]}
    run_record.add_audio_ids(doc, {"/x/a.wav": DIGEST, "/x/same.wav": "1" * 16,
                                   "/y/same.wav": "2" * 16})
    clips = doc["models"][0]["clips"]
    assert clips[0]["audio_id"] == "clip-01234567"
    assert "audio_id" not in clips[1]  # two recordings share the name: say nothing


# ---- audio hashing -----------------------------------------------------------
def test_same_name_in_two_folders_counts_twice(tmp_path):
    pairs = []
    for folder, data in (("one", b"AA"), ("two", b"BB")):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "a.wav").write_bytes(data)
        pairs.append(asr_bench.Pair(tmp_path / folder / "a.wav", tmp_path / "a.txt"))
    assert len(run_record.audio_digests(pairs)) == 2


def test_recording_moved_during_the_run_still_saves_results(monkeypatch, corpus, tmp_path):  # noqa: F811
    class Mover(FakeEngine):
        def run(self, entry, pairs, cfg):
            pairs[0].audio.rename(tmp_path / "moved.wav")
            return super().run(entry, pairs, cfg)

    monkeypatch.setattr(asr_bench, "ENGINES", {k: Mover for k in asr_bench.ENGINES})
    rc, out = run_main(monkeypatch, corpus, tmp_path, "--models", "small")
    assert rc == 0
    saved = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert saved["run"]["audio_fingerprint"]


def test_unreadable_recording_gives_no_fingerprint(tmp_path, capsys):
    pairs = [asr_bench.Pair(tmp_path / "gone.wav", tmp_path / "gone.txt")]
    assert run_record.audio_digests(pairs) == {}
    assert "gone.wav" in capsys.readouterr().err


# ---- check honours custom environments ---------------------------------------
def test_check_accepts_engine_python_paths(capsys):
    assert fit.check_main(["--hf-python", sys.executable], asr_bench.MODELS) == 0
    out = capsys.readouterr().out
    wav2vec = next(x for x in out.splitlines() if x.startswith("Wav2Vec2 Large 960h "))
    assert "not set up" not in wav2vec


def test_check_rejects_a_python_that_is_not_there(capsys):
    assert fit.check_main(["--nemo-python", "/no/such/python"], asr_bench.MODELS) == 2
    assert "--nemo-python" in capsys.readouterr().err


# ---- no needless warning for models without requirements ----------------------
def test_nim_model_runs_without_a_requirements_warning(monkeypatch, corpus, tmp_path, capsys):  # noqa: F811
    rc, _ = run_main(monkeypatch, corpus, tmp_path, "--models", "nim:foo")
    assert rc == 0
    assert "no requirements recorded" not in capsys.readouterr().err


# ---- labelling one computer once ---------------------------------------------
def _machine_doc(label, gpu="RTX 5090"):
    return _doc(label or "plain", [], machine={"label": label, "gpu": gpu})


def test_a_label_on_only_one_run_is_still_the_same_computer():
    assert not asr_compare._machines_differ([_machine_doc("desk"), _machine_doc(None)])
    assert asr_compare._machines_differ([_machine_doc("desk"), _machine_doc("lab")])
    assert asr_compare._machines_differ([_machine_doc(None), _machine_doc(None, "RTX 2070")])


# ---- Windows without Python 3.12 ---------------------------------------------
def test_py_launcher_without_312_is_explained(monkeypatch):
    monkeypatch.setattr(asr_setup.sys, "version_info", (3, 14, 0))
    monkeypatch.setattr(asr_setup.shutil, "which", lambda name: "C:/Windows/py.exe")
    monkeypatch.setattr(asr_setup.subprocess, "run",
                        lambda *a, **k: SimpleNamespace(returncode=103))
    with pytest.raises(RuntimeError, match="3.12"):
        asr_setup.find_python312("Windows")


@pytest.mark.parametrize("family", ["whisperx", "nemo", "hf"])  # have a .ps1
def test_setup_wrappers_start_without_python_312(family):
    text = (ROOT / f"setup_{family}_venv.ps1").read_text(encoding="utf-8")
    assert not re.search(r'py -3\.12 "', text)


# ---- installed package --------------------------------------------------------
def test_installed_package_keeps_environments_out_of_site_packages():
    checkout = Path("/work/asr-bench")
    installed = Path("/usr/lib/python3.12/site-packages")
    assert asr_setup.venv_root(checkout) == checkout
    assert asr_setup.venv_root(installed) == Path.home() / ".asr-bench"


@pytest.mark.parametrize("module, name", [
    ("engines.nemo", "nemo"), ("engines.hf", "hf"), ("engines.whisperx", "whisperx")])
def test_engines_look_where_setup_builds(module, name, tmp_path, monkeypatch):
    import importlib
    python = tmp_path / f".venv-{name}" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    monkeypatch.delenv("ASR_BENCH_IGNORE_LOCAL_VENV")
    monkeypatch.setattr(asr_setup, "venv_root", lambda folder=None: tmp_path)
    find = getattr(importlib.import_module(module), f"_default_{name}_python")
    assert find() == str(python)
