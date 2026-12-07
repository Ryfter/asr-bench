"""Checkout-local engine venvs must not leak into unit tests.

2199593 added a one-off patch after a real ./.venv-whisperx made
test_make_adapter_errors_when_neither pass. The autouse fixture in conftest.py
sets ASR_BENCH_IGNORE_LOCAL_VENV so every _default_*_python lookup stays hermetic
unless a test opts back in.
"""
import engines.whisperx


def test_ignore_local_venv_hides_a_checkout_venv(tmp_path, monkeypatch):
    monkeypatch.setattr(engines.whisperx, "__file__", str(tmp_path / "engines" / "whisperx.py"))
    venv = tmp_path / ".venv-whisperx" / "bin"
    venv.mkdir(parents=True)
    (venv / "python").write_text("", encoding="utf-8")

    # autouse fixture set the env var: the venv on disk must be invisible.
    assert engines.whisperx._default_whisperx_python() is None

    monkeypatch.delenv("ASR_BENCH_IGNORE_LOCAL_VENV", raising=False)
    found = engines.whisperx._default_whisperx_python()
    assert found is not None and found.endswith("python")
