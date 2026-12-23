"""Models that label speakers: VibeVoice-ASR (Microsoft) and Nemotron 3.5
Transcribe (NVIDIA). Speaker captions and DER are shared with the other runners."""
from __future__ import annotations

from engines.runner import RunnerEngine


class _SpeakerEngine(RunnerEngine):
    def runner_args(self, audio, entry, cfg, rttm):
        args = ["--audio", audio, "--model", entry["hf_model"], "--device", cfg.device]
        if cfg.use_mps:
            args.append("--use-mps")
        if rttm:
            args += ["--rttm", rttm]
        return args


class VibeVoiceEngine(_SpeakerEngine):
    name = "vibevoice"
    script = "vibevoice_runner.py"
    timeout = 6 * 3600.0


class NemotronEngine(_SpeakerEngine):
    name = "nemotron"
    script = "nemotron_runner.py"
    timeout = 6 * 3600.0
