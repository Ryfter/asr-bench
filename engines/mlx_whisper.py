"""Whisper Large V3 Turbo on the Apple GPU, through wtm_runner.py in .venv-wtm."""
from __future__ import annotations

from engines.runner import RunnerEngine


class MlxWhisperEngine(RunnerEngine):
    name = "mlx-whisper"
    script = "wtm_runner.py"

    def runner_args(self, audio, entry, cfg, rttm):
        return ["--audio", audio]
