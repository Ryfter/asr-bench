import json
import sys

import pytest
import asr_bench
import asr_compare
import asr_compare as _ac


def _doc(stem="run", *, models=None, corpus="test-corpus", config=None,
         schema_version=1):
    """Build a minimal schema_version-1 sidecar dict (already labeled)."""
    doc = {
        "schema_version": schema_version,
        "run": {
            "corpus": corpus,
            "config": config or {"device": "cuda", "compute_type": "float16",
                                 "beam_size": 5, "vad_filter": True, "batch_size": 1},
        },
        "models": models if models is not None else [],
        "_source_label": stem,
    }
    return doc


def _model(model_id="m", display=None, *, wer=0.10, mer=0.09, wil=0.12,
           cer=0.05, rtfx=60.0, hall=None, clips=None):
    agg = {"avg_wer": wer, "avg_mer": mer, "avg_wil": wil,
           "avg_cer": cer, "aggregate_rtfx": rtfx, "peak_vram_bytes": None}
    if hall is not None:  # additive field — only present on post-hallucination sidecars
        agg["hallucination_rate"] = hall
    return {
        "model_id": model_id,
        "display": display or model_id,
        "aggregates": agg,
        "clips": clips if clips is not None else [],
    }


def test_load_valid_v1(tmp_path):
    p = tmp_path / "20260606-120000.json"
    p.write_text(json.dumps(_doc()), encoding="utf-8")
    doc = asr_compare.load_results_json(p)
    assert doc is not None
    assert doc["schema_version"] == 1
    assert doc["_source_label"] == "20260606-120000"


def test_load_wrong_schema_version_returns_none(tmp_path, capsys):
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(_doc(schema_version=2)), encoding="utf-8")
    assert asr_compare.load_results_json(p) is None
    assert "schema_version" in capsys.readouterr().err


def test_load_missing_file_returns_none(tmp_path, capsys):
    assert asr_compare.load_results_json(tmp_path / "nope.json") is None
    assert "skipping" in capsys.readouterr().err


def test_load_non_dict_json_returns_none(tmp_path, capsys):
    p = tmp_path / "weird.json"
    p.write_text("[]", encoding="utf-8")   # valid JSON, but not a dict
    assert asr_compare.load_results_json(p) is None
    assert "skipping" in capsys.readouterr().err


# C1 — hallucination_rate surfaced in compare (gated on presence, like DER)
def test_delta_includes_hallucination_when_present():
    a = _doc("a", models=[_model("big", "Big", hall=0.20)])
    b = _doc("b", models=[_model("big", "Big", hall=0.05)])
    rep = asr_compare.compare_runs([a, b], mode="delta")
    assert "hall" in rep["metrics"]
    row = [m for m in rep["models"] if m["model_id"] == "big"][0]
    assert row["values"]["hall"] == [0.20, 0.05]
    md = asr_compare.render_comparison_markdown(rep)
    assert "Halluc%" in md
    assert "20.0 → 5.0" in md           # rendered x100
    assert "✓" in md                    # 0.20→0.05 is an improvement (lower better)


def test_matrix_includes_hallucination_when_present():
    a = _doc("a", models=[_model("big", "Big", hall=0.20)])
    b = _doc("b", models=[_model("big", "Big", hall=0.10)])
    c = _doc("c", models=[_model("big", "Big", hall=0.30)])
    rep = asr_compare.compare_runs([a, b, c], mode="matrix")
    assert "hall" in rep["metrics"]
    assert "Halluc%" in asr_compare.render_comparison_markdown(rep)


def test_hallucination_absent_when_no_sidecar_has_it():
    a = _doc("a", models=[_model("big", "Big")])
    b = _doc("b", models=[_model("big", "Big")])
    rep = asr_compare.compare_runs([a, b], mode="delta")
    assert "hall" not in rep["metrics"]
    assert "Halluc%" not in asr_compare.render_comparison_markdown(rep)


def test_join_shared_model_collects_both_values():
    a = _doc("a", models=[_model("big", "Big", wer=0.10, rtfx=60.0)])
    b = _doc("b", models=[_model("big", "Big", wer=0.08, rtfx=70.0)])
    rep = asr_compare.compare_runs([a, b], mode="delta")
    row = [m for m in rep["models"] if m["model_id"] == "big"][0]
    assert row["values"]["wer"] == [0.10, 0.08]
    assert row["values"]["rtfx"] == [60.0, 70.0]
    assert row["present_in"] == [0, 1]
    assert row["status"] == "both"


def test_model_only_in_baseline_is_removed():
    a = _doc("a", models=[_model("old", "Old"), _model("keep", "Keep")])
    b = _doc("b", models=[_model("keep", "Keep")])
    rep = asr_compare.compare_runs([a, b], mode="delta")
    old = [m for m in rep["models"] if m["model_id"] == "old"][0]
    assert old["status"] == "removed"
    assert old["values"]["wer"] == [0.10, None]


def test_model_only_in_candidate_is_added():
    a = _doc("a", models=[_model("keep", "Keep")])
    b = _doc("b", models=[_model("keep", "Keep"), _model("new", "New")])
    rep = asr_compare.compare_runs([a, b], mode="delta")
    new = [m for m in rep["models"] if m["model_id"] == "new"][0]
    assert new["status"] == "added"
    assert new["values"]["wer"] == [None, 0.10]


def test_der_metric_absent_when_no_clip_der():
    a = _doc("a", models=[_model("m")])
    b = _doc("b", models=[_model("m")])
    rep = asr_compare.compare_runs([a, b], mode="delta")
    assert "der" not in rep["metrics"]


def test_der_metric_present_and_averaged_from_clips():
    clips = [{"audio": "x.mp4", "der": 0.10, "num_speakers": 2},
             {"audio": "y.mp4", "der": 0.20, "num_speakers": 2}]
    a = _doc("a", models=[_model("m", clips=clips)])
    b = _doc("b", models=[_model("m", clips=[{"audio": "x.mp4", "der": None,
                                              "num_speakers": None}])])
    rep = asr_compare.compare_runs([a, b], mode="matrix")
    assert "der" in rep["metrics"]
    row = rep["models"][0]
    assert row["values"]["der"][0] == 0.15      # (0.10 + 0.20) / 2
    assert row["values"]["der"][1] is None      # all-null clips -> None


def test_model_union_preserves_first_seen_order():
    a = _doc("a", models=[_model("z"), _model("a")])
    b = _doc("b", models=[_model("a"), _model("q")])
    rep = asr_compare.compare_runs([a, b], mode="matrix")
    assert [m["model_id"] for m in rep["models"]] == ["z", "a", "q"]


def test_deltas_candidate_minus_baseline():
    a = _doc("a", models=[_model("m", wer=0.10, rtfx=60.0)])
    b = _doc("b", models=[_model("m", wer=0.08, rtfx=70.0)])
    rep = asr_compare.compare_runs([a, b], mode="delta")
    d = rep["models"][0]["deltas"]
    assert round(d["wer"], 4) == -0.02
    assert round(d["rtfx"], 4) == 10.0


def test_delta_none_when_value_missing():
    a = _doc("a", models=[_model("m", wer=0.10)])
    b = _doc("b", models=[_model("other", wer=0.08)])
    rep = asr_compare.compare_runs([a, b], mode="delta")
    m = [x for x in rep["models"] if x["model_id"] == "m"][0]
    assert m["deltas"]["wer"] is None


def test_warning_on_corpus_mismatch():
    a = _doc("a", corpus="corpus-A", models=[_model("m")])
    b = _doc("b", corpus="corpus-B", models=[_model("m")])
    rep = asr_compare.compare_runs([a, b], mode="delta")
    assert any("corpus differs" in w for w in rep["warnings"])


def test_warning_on_beam_size_mismatch():
    a = _doc("a", models=[_model("m")],
             config={"device": "cuda", "compute_type": "float16",
                     "beam_size": 5, "vad_filter": True, "batch_size": 1})
    b = _doc("b", models=[_model("m")],
             config={"device": "cuda", "compute_type": "float16",
                     "beam_size": 1, "vad_filter": True, "batch_size": 1})
    rep = asr_compare.compare_runs([a, b], mode="delta")
    assert any("beam_size differs" in w for w in rep["warnings"])


def test_no_warnings_when_runs_match():
    a = _doc("a", models=[_model("m")])
    b = _doc("b", models=[_model("m")])
    rep = asr_compare.compare_runs([a, b], mode="delta")
    assert rep["warnings"] == []


def test_compare_runs_delta_requires_two_docs():
    a = _doc("a", models=[_model("m")])
    with pytest.raises(ValueError):
        asr_compare.compare_runs([a], mode="delta")


def test_fmt_pct_and_rtfx_and_none():
    assert asr_compare._fmt("wer", 0.089) == "8.9"
    assert asr_compare._fmt("rtfx", 64.8) == "64.8"
    assert asr_compare._fmt("wer", None) == "—"


def test_delta_mark_direction():
    assert asr_compare._delta_mark("wer", -0.02) == "✓"
    assert asr_compare._delta_mark("wer", 0.02) == "✗"
    assert asr_compare._delta_mark("rtfx", 10.0) == "✓"
    assert asr_compare._delta_mark("rtfx", -10.0) == "✗"
    assert asr_compare._delta_mark("wer", 0.0) == ""


def test_render_delta_has_models_metrics_and_marks():
    a = _doc("runA", models=[_model("big", "Big Model", wer=0.10, rtfx=60.0)])
    b = _doc("runB", models=[_model("big", "Big Model", wer=0.08, rtfx=70.0)])
    rep = asr_compare.compare_runs([a, b], mode="delta")
    md = asr_compare.render_comparison_markdown(rep)
    assert "# ASR Run Comparison" in md
    assert "Big Model" in md
    assert "WER%" in md and "RTFx" in md
    assert "✓" in md
    assert "8.0" in md


def test_render_matrix_has_one_column_per_run():
    a = _doc("runA", models=[_model("m", "M", wer=0.10)])
    b = _doc("runB", models=[_model("m", "M", wer=0.09)])
    c = _doc("runC", models=[_model("m", "M", wer=0.08)])
    rep = asr_compare.compare_runs([a, b, c], mode="matrix")
    md = asr_compare.render_comparison_markdown(rep)
    assert "`runA`" in md and "`runB`" in md and "`runC`" in md
    assert "10.0" in md and "9.0" in md and "8.0" in md


def test_render_warnings_as_blockquotes():
    a = _doc("a", corpus="A", models=[_model("m")])
    b = _doc("b", corpus="B", models=[_model("m")])
    md = asr_compare.render_comparison_markdown(
        asr_compare.compare_runs([a, b], mode="delta"))
    assert "> ⚠️" in md
    assert "corpus differs" in md


def test_render_added_removed_show_dash():
    a = _doc("a", models=[_model("old", "Old", wer=0.10)])
    b = _doc("b", models=[_model("new", "New", wer=0.08)])
    md = asr_compare.render_comparison_markdown(
        asr_compare.compare_runs([a, b], mode="delta"))
    assert "removed" in md and "added" in md
    assert "—" in md


def test_per_clip_joins_by_audio_basename():
    ca = [{"audio": "wk1.mp4", "wer": 0.10, "der": None, "num_speakers": None}]
    cb = [{"audio": "wk1.mp4", "wer": 0.08, "der": None, "num_speakers": None}]
    a = _doc("a", models=[_model("m", "M", clips=ca)])
    b = _doc("b", models=[_model("m", "M", clips=cb)])
    rep = asr_compare.compare_runs([a, b], mode="delta", per_clip=True)
    assert rep["per_clip"] is True
    mrow = rep["models"][0]
    assert mrow["clip_order"] == ["wk1.mp4"]
    clip = mrow["clips"]["wk1.mp4"]
    assert clip["values"]["wer"] == [0.10, 0.08]
    assert round(clip["deltas"]["wer"], 4) == -0.02


def test_per_clip_render_has_clip_section():
    ca = [{"audio": "wk1.mp4", "wer": 0.10, "der": None, "num_speakers": None}]
    cb = [{"audio": "wk1.mp4", "wer": 0.08, "der": None, "num_speakers": None}]
    a = _doc("a", models=[_model("m", "Model M", clips=ca)])
    b = _doc("b", models=[_model("m", "Model M", clips=cb)])
    rep = asr_compare.compare_runs([a, b], mode="delta", per_clip=True)
    md = asr_compare.render_comparison_markdown(rep)
    assert "Per-clip: Model M" in md
    assert "wk1.mp4" in md


def test_per_clip_default_off():
    a = _doc("a", models=[_model("m")])
    b = _doc("b", models=[_model("m")])
    rep = asr_compare.compare_runs([a, b], mode="delta")
    assert rep["per_clip"] is False
    assert "clips" not in rep["models"][0]


def test_per_clip_duplicate_basename_warns(capsys):
    clips = [{"audio": "a/wk1.mp4", "wer": 0.10, "der": None, "num_speakers": None},
             {"audio": "b/wk1.mp4", "wer": 0.20, "der": None, "num_speakers": None}]
    a = _doc("a", models=[_model("m", "M", clips=clips)])
    b = _doc("b", models=[_model("m", "M", clips=[{"audio": "wk1.mp4", "wer": 0.08,
                                                  "der": None, "num_speakers": None}])])
    asr_compare.compare_runs([a, b], mode="delta", per_clip=True)
    assert "duplicate clip basename" in capsys.readouterr().err


def _write(tmp_path, name, doc):
    p = tmp_path / name
    p.write_text(json.dumps(doc), encoding="utf-8")
    return p


def test_compare_main_two_files_prints_table(tmp_path, capsys):
    a = _write(tmp_path, "a.json", _doc("a", models=[_model("m", "M", wer=0.10)]))
    b = _write(tmp_path, "b.json", _doc("b", models=[_model("m", "M", wer=0.08)]))
    rc = asr_compare.compare_main([str(a), str(b)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "ASR Run Comparison" in out and "M" in out


def test_compare_main_one_file_errors(tmp_path, capsys):
    a = _write(tmp_path, "a.json", _doc("a", models=[_model("m")]))
    rc = asr_compare.compare_main([str(a)])
    assert rc != 0
    assert "at least 2" in capsys.readouterr().err


def test_compare_main_output_writes_file(tmp_path):
    a = _write(tmp_path, "a.json", _doc("a", models=[_model("m", "M")]))
    b = _write(tmp_path, "b.json", _doc("b", models=[_model("m", "M")]))
    out = tmp_path / "cmp.md"
    rc = asr_compare.compare_main([str(a), str(b), "--output", str(out)])
    assert rc == 0
    assert "ASR Run Comparison" in out.read_text(encoding="utf-8")


def test_compare_main_delta_force_with_three_files_errors(tmp_path, capsys):
    files = [str(_write(tmp_path, f"{n}.json", _doc(n, models=[_model("m")])))
             for n in ("a", "b", "c")]
    rc = asr_compare.compare_main(files + ["--delta"])
    assert rc != 0
    assert "--delta requires exactly 2" in capsys.readouterr().err


def test_compare_main_three_files_default_matrix(tmp_path, capsys):
    files = [str(_write(tmp_path, f"{n}.json",
                        _doc(n, models=[_model("m", "M", wer=0.10)])))
             for n in ("a", "b", "c")]
    asr_compare.compare_main(files)
    out = capsys.readouterr().out
    assert "| Model | Metric |" in out


def test_compare_main_matrix_force_with_two_files(tmp_path, capsys):
    a = _write(tmp_path, "a.json", _doc("a", models=[_model("m", "M")]))
    b = _write(tmp_path, "b.json", _doc("b", models=[_model("m", "M")]))
    asr_compare.compare_main([str(a), str(b), "--matrix"])
    assert "| Model | Metric |" in capsys.readouterr().out


def test_compare_main_last_n_selects_recent(tmp_path, capsys):
    rdir = tmp_path / "results"
    rdir.mkdir()
    for n in ("20260601-000000", "20260602-000000", "20260603-000000"):
        _write(rdir, f"{n}.json", _doc(n, models=[_model("m", "M")]))
    rc = asr_compare.compare_main(["--last", "2", "--results-dir", str(rdir)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "20260602-000000" in out and "20260603-000000" in out
    assert "20260601-000000" not in out


def test_compare_main_directory_arg_globs_json(tmp_path, capsys):
    d = tmp_path / "runs"
    d.mkdir()
    _write(d, "a.json", _doc("a", models=[_model("m", "M")]))
    _write(d, "b.json", _doc("b", models=[_model("m", "M")]))
    rc = asr_compare.compare_main([str(d)])
    assert rc == 0
    assert "ASR Run Comparison" in capsys.readouterr().out


def test_compare_main_last_zero_errors(tmp_path, capsys):
    rc = asr_compare.compare_main(["--last", "0", "--results-dir", str(tmp_path)])
    assert rc != 0
    assert "--last" in capsys.readouterr().err


def test_compare_main_last_missing_dir_warns(tmp_path, capsys):
    rc = asr_compare.compare_main(["--last", "2",
                                   "--results-dir", str(tmp_path / "nope")])
    err = capsys.readouterr().err
    assert rc != 0
    assert "not found" in err  # warns the dir is missing before the <2 error


def test_compare_main_output_message_on_stderr(tmp_path, capsys):
    a = _write(tmp_path, "a.json", _doc("a", models=[_model("m", "M")]))
    b = _write(tmp_path, "b.json", _doc("b", models=[_model("m", "M")]))
    out = tmp_path / "cmp.md"
    asr_compare.compare_main([str(a), str(b), "--output", str(out)])
    cap = capsys.readouterr()
    assert "Wrote comparison" in cap.err
    assert "Wrote comparison" not in cap.out


def test_dispatch_routes_compare_to_compare_main(monkeypatch):
    captured = {}

    def fake_compare_main(argv):
        captured["argv"] = argv
        return 0

    monkeypatch.setattr(_ac, "compare_main", fake_compare_main)
    monkeypatch.setattr(sys, "argv", ["asr_bench.py", "compare", "x.json", "y.json"])
    rc = asr_bench.main()
    assert rc == 0
    assert captured["argv"] == ["x.json", "y.json"]


def test_compare_surfaces_cer_metric():
    a = _doc("a", models=[_model("m", "M", wer=0.10, cer=0.05)])
    b = _doc("b", models=[_model("m", "M", wer=0.08, cer=0.04)])
    rep = asr_compare.compare_runs([a, b], mode="delta")
    assert "cer" in rep["metrics"]
    md = asr_compare.render_comparison_markdown(rep)
    assert "CER%" in md


def _unescaped_columns(line: str) -> int:
    import re
    return len(re.split(r"(?<!\\)\|", line))


def test_compare_escapes_pipes_in_model_and_clip_names():
    """cf18f77 escaped asr_bench tables only. compare still split on '|'."""
    report = {
        "mode": "delta",
        "runs": [{"label": "old", "corpus": "c"}, {"label": "new", "corpus": "c"}],
        "metrics": ["wer"],
        "warnings": [],
        "per_clip": True,
        "models": [{
            "display": "Mod|One",
            "status": "both",
            "values": {"wer": [0.10, 0.20]},
            "deltas": {"wer": 0.10},
            "clip_order": ["lec|a.mp4"],
            "clips": {
                "lec|a.mp4": {
                    "values": {"wer": [0.10, 0.20], "der": [None, None]},
                    "deltas": {"wer": 0.10},
                },
            },
        }],
    }
    md = asr_compare.render_comparison_markdown(report)
    data_rows = [line for line in md.splitlines() if "Mod\\" in line or "lec\\" in line]
    assert data_rows
    for line in data_rows:
        assert "\\|" in line
        assert _unescaped_columns(line) == _unescaped_columns(
            "| Model | Status | WER% |" if line.startswith("| Mod") else "| Clip | WER% | DER% |"
        )


def test_compare_cer_absent_renders_dash_for_old_sidecar():
    old_model = {"model_id": "m", "display": "M",
                 "aggregates": {"avg_wer": 0.10, "avg_mer": 0.09, "avg_wil": 0.12,
                                "aggregate_rtfx": 60.0, "peak_vram_bytes": None},
                 "clips": []}
    a = _doc("a", models=[old_model])
    b = _doc("b", models=[old_model])
    rep = asr_compare.compare_runs([a, b], mode="delta")
    row = rep["models"][0]
    assert row["values"]["cer"] == [None, None]


# ---- one column per machine -------------------------------------------------
def _machine_doc(stem, label=None, *, gpu="RTX 5090", fingerprint="f" * 64,
                 device="cuda", corpus="test-corpus", models=None, skipped=None):
    doc = _doc(stem, corpus=corpus, models=[_model("m")] if models is None else models,
               config={"device": device, "compute_type": "float16" if device == "cuda" else "int8",
                       "beam_size": 5, "vad_filter": True,
                       "batch_size": 32 if device == "cuda" else 1})
    doc["run"].update(machine={"label": label, "gpu": gpu, "cpu": "cpu"},
                      audio_fingerprint=fingerprint, skipped=skipped or [])
    return doc


def _labels(docs):
    return [r["label"] for r in _ac.compare_runs(docs, mode="matrix")["runs"]]


def test_column_is_named_for_the_machine():
    assert _labels([_machine_doc("a", "desktop"), _machine_doc("b", gpu="RTX 2070")]) == [
        "desktop", "RTX 2070"]
    assert _labels([_machine_doc("a", gpu=None), _machine_doc("b", "x")]) == ["cpu", "x"]
    assert _labels([_machine_doc("a"), _machine_doc("b")]) == ["RTX 5090 (a)", "RTX 5090 (b)"]


def test_two_machines_default_to_matrix(tmp_path, capsys):
    def write(name, doc):
        doc.pop("_source_label")
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(doc), encoding="utf-8")
        return str(p)

    assert _ac.compare_main([write("a", _machine_doc("a", "desktop")),
                             write("b", _machine_doc("b", "mac"))]) == 0
    assert "| Model | Metric |" in capsys.readouterr().out
    assert _ac.compare_main([write("c", _machine_doc("c", "desktop")),
                             write("d", _machine_doc("d", "desktop"))]) == 0
    assert "| Model | Status |" in capsys.readouterr().out


def test_expected_config_differences_between_machines_are_not_warnings():
    a = _machine_doc("a", "desktop", corpus="C:/x")
    b = _machine_doc("b", "mac", device="cpu", corpus="/Users/y")
    assert _ac.compare_runs([a, b], mode="matrix")["warnings"] == []


def test_different_audio_warns():
    a = _machine_doc("a", "desktop")
    b = _machine_doc("b", "mac", fingerprint="0" * 64)
    warnings = _ac.compare_runs([a, b], mode="matrix")["warnings"]
    assert any("test audio differs" in w for w in warnings)


def test_skipped_models_say_why_and_keep_their_row():
    skip = lambda mid, verdict: {"model_id": mid, "display": mid.upper(),
                                 "verdict": verdict, "reason": "r"}
    a = _machine_doc("a", "desktop", skipped=[skip("gone", "not_set_up")])
    b = _machine_doc("b", "laptop", models=[], skipped=[
        skip("m", "wont_fit"), skip("gone", "might_fit")])
    md = _ac.render_comparison_markdown(_ac.compare_runs([a, b], mode="matrix"))
    assert "| m | WER% | 10.0 | won't fit |" in md
    assert "| GONE | WER% | not set up | might fit, not run |" in md
    delta = _ac.render_comparison_markdown(_ac.compare_runs([a, b], mode="delta"))
    assert "10.0 → won't fit" in delta


def test_header_without_corpus_shows_the_audio_id():
    a = _machine_doc("a", "desktop", fingerprint="abcdef0123456789")
    del a["run"]["corpus"]
    md = _ac.render_comparison_markdown(
        _ac.compare_runs([a, _machine_doc("b", "mac")], mode="matrix"))
    assert "- `desktop` — audio `abcdef01`" in md


def test_old_and_new_results_compare():
    old = _doc("old", corpus="one", models=[_model("m")])
    new = _machine_doc("new", "desktop", corpus="two")
    report = _ac.compare_runs([old, new], mode="delta")
    assert [r["label"] for r in report["runs"]] == ["old", "desktop"]
    assert any("corpus differs" in w for w in report["warnings"])
    assert "m" in _ac.render_comparison_markdown(report)
