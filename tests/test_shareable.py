import json
import sys


import asr_compare
import run_record

S = "SECRET"


def _document():
    clip = {"audio": f"{S}-lecture.mp4", "audio_sec": 60.0, "transcribe_sec": 2.0, "rtfx": 30.0,
            "wer": 0.1, "hypothesis": S, "reference_normalized": S, "hypothesis_normalized": S,
            "speaker_segments": [{"start": 0, "end": 1, "speaker": S}], "vtt_path": f"/{S}/a.vtt",
            "reference_label": S, "new_field": S}

    def model(mid):
        return {"model_id": mid, "display": f"HF ({mid[3:]})", "engine": "hf",
                "notes": f"failed to load /{S}/x", "fw_name": S, "new_field": S,
                "aggregates": {"avg_wer": 0.1}, "runtime": None, "clips": [clip]}

    return {"schema_version": 1, "generated_at": "now", "report_markdown": f"/{S}/r.md",
            "command": f"python asr_bench.py --corpus /{S}", "new_field": S,
            "run": {"corpus": f"/{S}/corpus", "device": "cpu", "new_field": S,
                    "machine": {"label": "box"}, "audio_fingerprint": "abc",
                    "skipped": [{"model_id": f"nemo:/Users/{S}/m.nemo",
                                 "display": f"NeMo (/Users/{S}/m.nemo)",
                                 "verdict": "wont_fit", "reason": "needs a graphics card"}],
                    "config": {"device": "cpu", "nemo_python": f"/{S}/python",
                               "hf_python": f"/{S}/python"}},
            "fusion": {"outputs": [f"/{S}/f.vtt"]},
            "models": [model(f"hf:/Users/{S}/model"), model(f"hf:~/{S}"),
                       model(f"hf:C:\\{S}\\m"), model(f"hf:..\\{S}")]}


def test_nothing_private_survives(tmp_path):
    out = run_record.shareable_copy(_document(), {f"{S}-lecture.mp4": "0123456789abcdef"})
    assert S not in json.dumps(out)
    assert out["models"][0]["model_id"] == "hf:local-model"
    assert out["models"][0]["clips"][0]["audio"] == "clip-01234567"
    assert out["run"]["audio_fingerprint"] == "abc"
    path = tmp_path / "r.shareable.json"
    path.write_text(json.dumps(out), encoding="utf-8")
    assert asr_compare.load_results_json(path) is not None


def test_hub_ids_are_kept():
    doc = _document()
    doc["models"][0].update(model_id="hf:org/name", display="HF (org/name)")
    out = run_record.shareable_copy(doc, {})
    assert out["models"][0]["model_id"] == "hf:org/name"
    assert out["models"][0]["display"] == "HF (org/name)"


def test_shareable_needs_json(monkeypatch, tmp_path, capsys):
    import asr_bench
    monkeypatch.setattr(sys, "argv", ["asr_bench.py", "--corpus", str(tmp_path),
                                      "--shareable", "--no-json"])
    assert asr_bench.main() == 2
    assert "--shareable" in capsys.readouterr().err
