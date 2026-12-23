import judge
from engines.base import ClipResult, ModelResult

GIB = 2**30
PC = {"gpu": "NVIDIA GeForce RTX 5090", "cpu": "c"}


def _model(model_id, wer=0.04, audio=600.0, secs=5.0, clips=1, vram=None):
    m = ModelResult(model_id=model_id, display=model_id, fw_name="", params="", developer="",
                    languages="", notes="", disk_bytes=None, load_sec=0.0, engine="nemo")
    for _ in range(clips):
        m.clips.append(ClipResult(
            audio="a", audio_sec=audio, transcribe_sec=secs, rtfx=audio / secs,
            vram_peak_bytes=vram, hypothesis="", reference_normalized="",
            hypothesis_normalized="", wer=wer))
    return m


def _md(results, gold=False, machine=PC, compute="float16"):
    return judge.judgement_markdown(results, machine, gold, compute)


def test_hardware_class():
    assert judge.hardware_class(PC) == "RTX 5090"
    assert judge.hardware_class({"gpu": None, "cpu": "Some CPU"}) == "Some CPU"


def test_fifty_minute_time():
    assert "| 25 seconds |" in _md([_model("x")])  # 120x


def test_under_half_speed_warns():
    assert "**slow**" in _md([_model("parakeet-tdt-0.6b-v2", secs=60.0)])
    assert "**slow**" not in _md([_model("parakeet-tdt-0.6b-v2", secs=4.0)])


def test_no_comparison_without_a_matching_figure():
    assert "nothing to compare with yet" in _md([_model("x")])
    assert "nothing to compare with yet" in _md([_model("parakeet-tdt-0.6b-v2")], compute="int8")
    laptop = {"gpu": "NVIDIA GeForce RTX 5090 Laptop GPU"}
    assert "nothing to compare with yet" in _md([_model("parakeet-tdt-0.6b-v2")], machine=laptop)
    assert "too little audio" in _md([_model("parakeet-tdt-0.6b-v2", audio=30.0)])


def test_proxy_gets_no_rating():
    text = _md([_model("x")])
    assert "very good" not in text and "only compare" in text


def test_gold_thresholds():
    text = _md([_model("a", 0.04), _model("b", 0.08), _model("c", 0.2)], gold=True)
    for words in ("very good", "usable with light correction", "needs heavy correction"):
        assert words in text


def test_incomplete_model_is_not_recommended():
    text = _md([_model("whole", wer=0.1, clips=2), _model("partial", wer=0.01, clips=1)])
    assert "**Most accurate:** whole" in text


def test_lightest_omitted_without_gpu_memory():
    assert "Lightest" not in _md([_model("a"), _model("b")])
    text = _md([_model("a", vram=2 * GIB), _model("b", vram=GIB)])
    assert "**Lightest on GPU memory:** b" in text


def test_no_results_no_section():
    assert _md([]) == ""
