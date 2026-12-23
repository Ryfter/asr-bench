"""Cohere Transcribe 2.0 and Nano, through cohere_runner.py in .venv-hf."""
from __future__ import annotations

from engines.runner import RunnerEngine


class CohereEngine(RunnerEngine):
    name = "cohere"
    script = "cohere_runner.py"

    def runner_args(self, audio, entry, cfg, rttm):
        args = ["--audio", audio, "--model", entry["hf_model"],
                "--device", cfg.device, "--language", "en"]
        if cfg.use_mps:
            args.append("--use-mps")
        return args
