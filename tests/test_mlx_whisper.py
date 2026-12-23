import asr_bench
import asr_setup
import fit
import wtm_runner
from engines.mlx_whisper import MlxWhisperEngine
from machine_info import MachineInfo

GIB = 2**30


def _machine(apple):
    return MachineInfo(os="Windows 11", cpu="c", ram_bytes=64 * GIB, gpu="g",
                       vram_bytes=32 * GIB, apple_silicon=apple,
                       disk_free_bytes=100 * GIB, label=None, nvml=True)


def test_runner_args():
    cfg = asr_bench.RunConfig(device="cpu", compute_type="int8")
    assert MlxWhisperEngine().runner_args("a.mp4", {}, cfg, None) == ["--audio", "a.mp4"]


def test_wont_fit_off_apple_silicon():
    v = fit.evaluate(asr_bench.MODELS["large-v3-turbo-mlx"], _machine(False), "cuda")
    assert v.status == "wont_fit" and "Apple silicon" in v.reason


def test_setup_wtm_has_no_torch():
    steps = asr_setup.setup_steps("wtm", "Darwin", "cu128", asr_setup.venv_root(), ["python3.12"])
    flat = " ".join(" ".join(s) for s in steps)
    assert "whisper-turbo-mlx" in flat and "torch" not in flat


def test_setup_wtm_refuses_windows(monkeypatch, capsys):
    monkeypatch.setattr(asr_setup.platform, "system", lambda: "Windows")
    assert asr_setup.setup_main(["wtm"]) == 2
    assert "Apple silicon" in capsys.readouterr().err


def test_segment_to_dict_tuple():
    d = wtm_runner._segment_to_dict((0.0, 4.96, " hello there "))
    assert d == {"start": 0.0, "end": 4.96, "text": "hello there"}


def test_segment_to_dict_open_end():
    d = wtm_runner._segment_to_dict((10.0, None, "tail"))
    assert d["start"] == 10.0 and d["end"] > 10.0


def test_open_end_takes_the_next_start():
    segs = wtm_runner._segments([(0.0, None, "a b"), (20.0, 25.0, "c"), (30.0, None, "d")])
    assert segs[0]["end"] == 20.0 and segs[2]["end"] > 30.0
