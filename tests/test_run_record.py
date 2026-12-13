import json
from pathlib import Path
from types import SimpleNamespace

import asr_bench
import run_record
from tests.test_results_json import _doc_args, _doc_cfg, _wx_result_with_nan


def _pairs(folder, names, contents):
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for name, data in zip(names, contents):
        (folder / name).write_bytes(data)
        out.append(asr_bench.Pair(folder / name, folder / (name + ".txt")))
    return out


def test_fingerprint_ignores_names_and_folders_but_not_bytes(tmp_path):
    a = run_record.audio_digests(_pairs(tmp_path / "one", ["a.wav", "b.wav"], [b"AA", b"BB"]))
    b = run_record.audio_digests(_pairs(tmp_path / "two", ["z.wav", "y.wav"], [b"AA", b"BB"]))
    c = run_record.audio_digests(_pairs(tmp_path / "three", ["a.wav", "b.wav"], [b"AA", b"BC"]))
    assert {Path(p).name for p in a} == {"a.wav", "b.wav"}
    assert run_record.audio_fingerprint(a) == run_record.audio_fingerprint(b)
    assert run_record.audio_fingerprint(a) != run_record.audio_fingerprint(c)


def test_faster_whisper_runtime_records_compute_type():
    info = run_record.runtime_info("faster-whisper", "float16", None)
    assert info["name"] == "faster-whisper" and info["compression"] == "float16"
    assert info["version"]


def test_venv_runtime_asks_that_python(monkeypatch):
    seen = []

    def fake_run(cmd, **kwargs):
        seen.append(cmd)
        return SimpleNamespace(returncode=0, stdout="5.10.2\n")

    monkeypatch.setattr(run_record.subprocess, "run", fake_run)
    info = run_record.runtime_info("hf", "float16", "/venv/python")
    assert info == {"name": "hf", "version": "5.10.2", "compression": None}
    assert seen[0][0] == "/venv/python" and "transformers" in seen[0][-1]


def test_missing_venv_python_gives_no_version():
    info = run_record.runtime_info("nemo", "float16", "/no/such/python")
    assert info["version"] is None


def _build(**extra):
    return asr_bench.build_results_document(
        [_wx_result_with_nan()], corpus=Path("/corpus"), cfg=_doc_cfg(), args=_doc_args(),
        gold_label="**proxy**", pairs=[], report_path=Path("r.md"),
        generated_at="2026-12-13T00:00:00-07:00", **extra)


def test_document_carries_machine_skipped_fingerprint_and_runtime():
    doc = _build(machine={"label": "box"}, skipped=[{"model_id": "x", "verdict": "wont_fit"}],
                 fingerprint="abc",
                 runtimes={"large-v3-turbo+whisperx": {"name": "whisperx", "version": "3",
                                                       "compression": "float16"}})
    assert doc["schema_version"] == 1
    assert doc["run"]["machine"] == {"label": "box"}
    assert doc["run"]["skipped"][0]["model_id"] == "x"
    assert doc["run"]["audio_fingerprint"] == "abc"
    assert doc["models"][0]["runtime"]["version"] == "3"
    json.dumps(doc)


def test_document_still_builds_without_them():
    doc = _build()
    assert doc["run"]["machine"] is None and doc["run"]["skipped"] == []
    assert doc["models"][0]["runtime"] is None
