import sys
from pathlib import Path

import pytest

# Make the repo-root asr_bench.py importable regardless of pytest's CWD.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def ignore_checkout_local_venvs(monkeypatch):
    """A developer's .venv-whisperx / .venv-nemo / .venv-hf must not satisfy
    adapter auto-detect. 2199593 had to special-case one test after a live
    install made it pass by spawning the real venv. Opt back in with
    monkeypatch.delenv("ASR_BENCH_IGNORE_LOCAL_VENV")."""
    monkeypatch.setenv("ASR_BENCH_IGNORE_LOCAL_VENV", "1")
