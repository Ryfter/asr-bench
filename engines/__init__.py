"""asr-bench engine families. Import side effect: assembles the ENGINES registry.

Kept torch-free at module scope -- heavy imports (torch/transformers/nemo/whisperx)
live inside each engine's run()/adapter, never here. asr_bench re-exports ENGINES
and the engine classes so the public surface stays byte-stable across the split."""

ENGINES: dict = {}

from engines.faster_whisper import FasterWhisperEngine  # noqa: E402
ENGINES["faster-whisper"] = FasterWhisperEngine

from engines.nim import NimEngine  # noqa: E402
ENGINES["nim"] = NimEngine

from engines.whisperx import WhisperXEngine  # noqa: E402
ENGINES["whisperx"] = WhisperXEngine

from engines.nemo import NeMoEngine  # noqa: E402
ENGINES["nemo"] = NeMoEngine

from engines.hf import HFTransformersEngine  # noqa: E402
ENGINES["hf"] = HFTransformersEngine

from engines.cohere import CohereEngine  # noqa: E402
ENGINES["cohere"] = CohereEngine

from engines.mlx_whisper import MlxWhisperEngine  # noqa: E402
ENGINES["mlx-whisper"] = MlxWhisperEngine

from engines.phonon import PhononEngine  # noqa: E402
ENGINES["phonon"] = PhononEngine

from engines.speakers import NemotronEngine, VibeVoiceEngine  # noqa: E402
ENGINES["vibevoice"] = VibeVoiceEngine
ENGINES["nemotron"] = NemotronEngine

from engines.audiocpp import AudioCppEngine  # noqa: E402
ENGINES["audiocpp"] = AudioCppEngine
