# Remaining Models and Judging Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Finish steps 2 to 7 of the hardware-aware design: Parakeet v3 and unified, MLX Whisper, Phonon, Cohere Transcribe 2.0 and Nano, VibeVoice-ASR, the audio.cpp route, Nemotron, and the "What this means for your computer" section.

**Architecture:** New engines that run a script in a separate environment share one base, `engines/runner.py`, so each adds only its command line and its runner. Parakeet is two registry entries on the NeMo engine. Judging is a torch-free module fed by a JSON file of measured speeds.

**Tech Stack:** Python standard library, pytest, ruff. Heavy packages only inside the `.venv-*` environments.

**Spec:** `docs/superpowers/specs/2026-12-12-hardware-aware-models-design.md`. Phonon (step 3) follows `2026-12-13-phonon-2.5-engine.md` unchanged.

**Order:** A, B (Cohere, asked for first), C (Parakeet), D (MLX), E (Phonon), F (VibeVoice, Nemotron), G (audio.cpp), H (judging), I (docs and validation). Branch `feat/all-models` off `main`.

## Global Constraints

- Core stays free of torch with no new core dependencies; `schema_version` stays 1; new JSON fields are additive; a run without a new model produces the same output as before, apart from the new judging section.
- No host or user name in results. No API key or server URL in shareable output.
- Cohere and VibeVoice need `transformers>=5.27` and Python 3.11+. They share `.venv-hf`.
- Ids: `cohere-transcribe-2.0`, `cohere-transcribe-2.0-nano`, `parakeet-tdt-0.6b-v3`, `parakeet-unified-en-0.6b`, `large-v3-turbo-mlx`, `phonon-2.5`, `phonon-nano`, `vibevoice-asr`, `nemotron-3.5-transcribe`, and `<id>@audiocpp`.
- A model nobody has run says so (`untested` or basis `estimate`). `needs["measured"]` is set only from a real run.
- Every task ends green: `.venv/bin/python -m pytest -q` (baseline 409 passed, 2 skipped) and `.venv/bin/ruff check` (or `uvx ruff check`).
- Stage named paths only.

## Review Focus

1. **Old `.venv-hf`** (transformers 5.10) asked for Cohere: the error names `asr-bench setup hf`, not a bare ImportError (Task B).
2. **Empty transcript** (silent clip): scored, no empty caption file (Task A).
3. **Runner prints no JSON or an error:** that clip fails; it is never scored as 100% WER (Task A).
4. **A 50-minute lecture on Parakeet v3:** local attention is switched on rather than running out of memory (Task C).
5. **A model the computer cannot run** (MLX on Windows, Nemotron on 24 GB): skipped with a reason, other models still run (Tasks D, F).

---

### Task A: Shared runner engine

**Files:** Create `engines/runner.py`; test `tests/test_runner_engine.py`.

**Produces:**
- `@dataclass RunnerResult(segments, words, full_text, transcribe_sec, vram_peak_bytes, language, speakers: List[str], der: Optional[float], notes: List[str])` with `from_dict(d)`, `text()`, `has_timestamps()`, `speaker_segments()`. A dict with no `text` key or with `error` raises `RuntimeError`.
- `class RunnerEngine(Engine)`: `__init__(self, transcribe=None, duration_fn=None)`; subclasses set `name`, `family`, `script`; override `runner_args(audio: str, entry, cfg, rttm: Optional[str]) -> List[str]`. `run` follows `HFTransformersEngine.run`, plus speaker fields and DER as `WhisperXEngine.run` sets them, and `vtt` only when segments exist.
- `venv_python(family: str, override: Optional[str]) -> Optional[str]` (override, else `.venv-<family>` under `asr_setup.venv_root`, ignored under `ASR_BENCH_IGNORE_LOCAL_VENV`).
- `ENGINE_FAMILY: Dict[str, str]` = engine name to venv family (`hf`, `cohere`, `vibevoice`, `nemotron` → `hf`; `mlx-whisper` → `wtm`; `nemo`, `whisperx`, `phonon` → themselves).

- [ ] Write failing tests: `test_scores_and_writes_vtt_and_words`, `test_silent_clip_writes_no_vtt`, `test_missing_text_key_fails_the_clip`, `test_all_failed_note_names_setup`, `test_speakers_and_der_reach_clip_result`.
- [ ] Implement; suite and ruff green; commit `feat: shared runner engine`.

### Task B: Cohere Transcribe 2.0 and Nano

**Files:** Create `engines/cohere.py`, `cohere_runner.py`; modify `engines/__init__.py`, `engines/base.py` (`RunConfig.use_mps: bool = False`), `asr_bench.py`, `fit.py`, `asr_setup.py`, `run_record.py`, `pyproject.toml`; test `tests/test_cohere.py`, `tests/test_engine_contract.py`.

**Produces:**
- `MODELS` entries, engine `cohere`, `hf_model` `CohereLabs/<id>`, params `2B` / `450M`, 14 languages, Apache 2.0. needs: 2.0 `gpu_gib 6, ram_gib 8, download_gib 4.1`; Nano `gpu_gib 2, ram_gib 4, download_gib 0.9`; `cpu_ok True`, `measured None`.
- `cohere_runner.run_cohere(audio, model, device, language="en") -> dict`: `apply_transcription_request(audio, language=)`, `generate(..., return_alignment_logits=True)`, `decode(..., audio_chunk_index=)`, `align_word_timestamps`. Read the installed transformers source for exact return shapes. Long audio is split by the processor; process chunks in small batches so a 50-minute clip does not exhaust memory. Captions from `hf_runner._segments_from_words`.
- `runner_json.pick_device(torch, device, use_mps) -> str`: `cuda`, `mps` or `cpu`.
- `fit.MPS_ENGINES = {"cohere", "vibevoice", "mlx-whisper"}` are judged on shared GPU memory on Apple silicon.
- `asr_setup` family `hf` installs `transformers>=5.27`, `soundfile`, `librosa`, `accelerate`, `sentencepiece`.
- `main()` sets `use_mps` when `--device` was `auto` on Apple silicon; `--hf-python` serves this engine.

- [ ] Write failing tests: `test_runner_args`, `test_registry_entries`, `test_old_transformers_message_names_setup`, `test_pick_device_matrix`, `test_apple_silicon_judges_cohere_on_shared_memory`, `test_setup_hf_requires_5_27`; extend the contract test's expected engine keys.
- [ ] Implement; green.
- [ ] Mac run of both models on a short clip (declare a quiet job first). Record RTFx and memory; set `measured="Apple M4"` only if it ran on the GPU path.
- [ ] Commit `feat(cohere): Transcribe 2.0 and Nano`.

### Task C: Parakeet v3 and unified

**Files:** Modify `asr_bench.py`, `nemo_runner.py`; test `tests/test_parakeet_v3.py`.

**Produces:** two `engine="nemo"` entries. v3: CC-BY-4.0, 25 languages, `download_gib 2.4`. unified: NVIDIA Open Model License, `en`, `download_gib 2.3`. Both `gpu_gib 8.3, ram_gib 8, cpu_ok True, measured None`. `nemo_runner.configure_long_audio(asr, model, seconds)` calls `change_attention_model("rel_pos_local_attn", [256, 256])` for `parakeet-tdt-0.6b-v3` above 20 minutes. If `transcribe(timestamps=True)` raises for a model, retry without and return text only.

- [ ] Failing tests with a fake asr object: `test_long_audio_switches_attention`, `test_short_audio_does_not`, `test_timestamp_failure_falls_back_to_text`, `test_registry_entries`.
- [ ] Implement; green; Mac run if `asr-bench setup nemo` succeeds; commit `feat(nemo): Parakeet v3 and unified`.

### Task D: MLX Whisper Turbo

**Files:** Create `engines/mlx_whisper.py`, `wtm_runner.py` (from `feat/mlx-wtm-consensus`; consensus voting is not in the design and stays there); modify registry, `fit.py`, `asr_setup.py`; test `tests/test_mlx_whisper.py`.

**Produces:** `large-v3-turbo-mlx`, engine `mlx-whisper`, `needs` with `"apple_silicon": True`, `gpu_gib 2.5, ram_gib 6, download_gib 1.6`; setup family `wtm` (packages `whisper-turbo-mlx`, no torch steps, macOS only, else exit 2). `fit.evaluate` returns `wont_fit` "runs only on Apple silicon".

- [ ] Failing tests: `test_runner_args`, `test_wont_fit_off_apple_silicon`, `test_setup_wtm_has_no_torch`, `test_setup_wtm_refuses_windows`, plus the branch's `_segment_to_dict` tests.
- [ ] Implement; green; Mac run; commit `feat(mlx): Whisper Turbo on Apple silicon`.

### Task E: Phonon-2.5 and Phonon-Nano

- [ ] Execute Tasks 1 to 5 of `2026-12-13-phonon-2.5-engine.md`, with `ENGINE_FAMILY["phonon"] = "phonon"`. The 50-minute and RTX 5090 runs stay open.

### Task F: VibeVoice-ASR and Nemotron

**Files:** Create `engines/speakers.py` (both engine classes), `vibevoice_runner.py`, `nemotron_runner.py`; modify registry, `asr_setup.py` docs; test `tests/test_speaker_models.py`.

**Produces:**
- `vibevoice-asr`: `hf_model microsoft/VibeVoice-ASR-HF`, MIT, `gpu_gib 18, ram_gib 24, download_gib 16.2, cpu_ok False, measured None`. `apply_transcription_request(audio=)`, `decode(..., return_format="parsed")` → items `{Start, End, Speaker, Content}` → segments with `speaker="SPEAKER_%02d"`. A parse failure returns text only with a note.
- `nemotron-3.5-transcribe`: `untested="built for an 80 GB H100; feedback wanted"`, `AutoModelForMultimodalLM`, needs transformers from git (the error says so). Speaker tags `<spk:N>` become speakers; no timestamps, so no captions.
- DER when an `.rttm` sidecar exists and `pyannote.metrics` is installed in `.venv-hf` (reuse the `whisperx_runner` helper); otherwise a note.

- [ ] Failing tests: `test_parsed_items_become_speaker_segments`, `test_unparsed_output_is_text_only`, `test_spk_tags_split`, `test_nemotron_is_untested_and_not_selected_by_default`, `test_vibevoice_wont_fit_8gb`.
- [ ] Implement; green; commit `feat: VibeVoice-ASR and Nemotron (untested)`.

### Task G: audio.cpp side route

- [ ] Throwaway Mac test first: download the prebuilt arm64 release into the scratchpad, transcribe one clip with a small supported model, record the exact arguments and the JSON written by `--segments-out` and `--words-out`. The parser's test fixtures come from that output.

**Files:** Create `engines/audiocpp.py`; modify `asr_bench.py` (`resolve_model_entry`, `--audiocpp`, `--audiocpp-model [ID=]PATH` repeatable, `--audiocpp-backend`); test `tests/test_audiocpp.py`.

**Produces:** `<id>@audiocpp` for ids in `{cohere-transcribe-2.0, cohere-transcribe-2.0-nano, parakeet-tdt-0.6b-v3, vibevoice-asr, nemotron-3.5-transcribe}`; display suffix `(audio.cpp <quant>)`, quant read from the model file name; a separate results row. Missing CLI or model path skips that row with the flag to set. Never installed or bundled, never selected without `--models`.

- [ ] Failing tests: `test_resolve_only_listed_ids`, `test_command_line`, `test_parse_real_output_fixture`, `test_missing_cli_skips_with_hint`, `test_not_in_default_selection`.
- [ ] Implement; green; commit `feat: optional audio.cpp route`.

### Task H: Judging the numbers

**Files:** Create `judge.py`, `reference_speeds.json`; modify `asr_bench.py`, `pyproject.toml` (py-module and package data that survives `pip install`: keep the data in `judge.py` if a JSON data file would not be installed); test `tests/test_judge.py`.

**Produces:** `judge.hardware_class(machine_record) -> str`; `judge.judgement_markdown(results, machine_record, gold: bool) -> str` with heading `## What this means for your computer`: time for a 50-minute recording; speed and memory against the stored figure for that class (under half the speed warns of a likely setup problem; none stored says "nothing to compare with yet"); ranking; absolute rating only when gold (under 5% very good, under 10% usable with light correction, else heavy); proxy says the numbers only compare models; most accurate, fastest, lightest among models that completed every clip, lightest omitted without GPU memory. Store seeded from the 5090 figures in `AGENTS.md` and from this Mac's runs. The HTML report does not carry this section (recorded in `AGENTS.md`).

- [ ] Failing tests: `test_fifty_minute_time`, `test_under_half_speed_warns`, `test_no_reference_says_so`, `test_proxy_gets_no_rating`, `test_gold_thresholds`, `test_incomplete_model_not_recommended`, `test_lightest_omitted_without_vram`.
- [ ] Implement; green; commit `feat: judge the numbers in the report`.

### Task I: Docs, validation, pull request

- [ ] `AGENTS.md`, `README.md`: model rows, workflows, credits (Cohere, NVIDIA, Microsoft, Fermion, audio.cpp), and a table of what was run on what.
- [ ] One Mac run of every model that works here, on one clip.
- [ ] Fresh whole-branch review; fix findings; push; open a pull request. Do not merge.

## Corrections after review (these override the tasks above)

**All new models**
- Every `MODELS` entry has `needs` with `repos`, including Nemotron (`download_gib 63`, `gpu_gib 80`, `ram_gib 64`, `cpu_ok False`). Repos: `CohereLabs/<id>`, `nvidia/<id>`, `microsoft/VibeVoice-ASR-HF`, `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`, `mlx-community/whisper-large-v3-turbo` (check what `whisper-turbo-mlx` downloads).
- `fit.evaluate` checks free disk before returning `untested`.
- An explicit `--device cpu` on a Mac is honoured by `fit`: `MachineInfo.cpu_only: bool = False`, set by `main()` and `check`; when set, no engine is judged on the Apple GPU.
- A run on the Apple GPU records `runtime.device = "mps"` (or `"mlx"`) per model in the results JSON.
- `measured` stays `None` for Mac runs: peak GPU memory is not read there.
- Every Mac model run is a declared quiet job, with `quiet.py check` between models.
- Test fixtures and published numbers use synthetic speech (`say`) only. No lecture or meeting file names, text or output in the repo.
- Every new `*_runner.py` uses `emit_json_document`, decodes input through `ffmpeg_to_wav`, is listed in `pyproject.toml`, and is covered by `tests/test_runner_contract.py`.

**C:** `configure_long_audio` matches the full ids `nvidia/parakeet-tdt-0.6b-v3` and `nvidia/parakeet-unified-en-0.6b` above 20 minutes, and carries on with a warning if the model refuses.

**D:** `--wtm-python` and `RunConfig.wtm_python`. `setup_steps` gets a `wtm` branch with no torch step.

**F**
- The installed transformers 5.27.1 already has Nemotron; no git install. It has `align_word_timestamps`, so read the processor and write captions when it returns words. Set `max_new_tokens` from the audio length (never the default 20) and use the speaker prompt the model card gives.
- VibeVoice passes `acoustic_tokenizer_chunk_size` so memory does not grow with the recording.
- `asr-bench setup hf` also installs `pyannote.metrics`.
- The report's speaker-label note says "speaker labels are model output" rather than naming pyannote.

**G:** audio.cpp v0.9.9, `macos-arm64-metal` archive, run from the scratchpad and never installed; record its SHA-256. Nano is included because audio.cpp lists it with Cohere 2.0. `--audiocpp-backend` is `best|cpu|cuda|vulkan|metal`, default `best`. Its ledger is a note in `AGENTS.md`: same id, separate row, no shared scoring differences.

**H:** hardware class is the GPU name (NVIDIA) or chip name (Apple), else the CPU name. The 50-minute time and the comparison use `aggregate_rtfx`. Each stored figure records compute type, batch size and source; it is compared only when the compute type matches, otherwise "nothing to compare with yet". Seeds: the 2026-06-07/08 RTX 5090 rows in `AGENTS.md` (float16, batch 32 or 16).

**I:** credit each work by creator, title, link, date (where the page gives one) and how this differs, including 0xShug0's audio.cpp and `whisper-turbo-mlx`. Check repo visibility before the push and verify with `git rev-list --count '@{u}..HEAD'`.

**Second review**
- An `untested` model that would be "won't fit" on this computer is skipped (`--force` runs it). This is Review Focus 5.
- `<id>@audiocpp` entries carry no `needs`, `repos` or `untested`: audio.cpp takes a model file the user already has, so nothing is judged or downloaded. It is a plain `Engine`, not a `RunnerEngine`.
- Setup hints use `ENGINE_FAMILY`; `.venv-wtm/` and `.venv-phonon/` are git-ignored.
- `RunnerEngine` is another copy of the clip loop in the HF, NeMo and WhisperX engines, which are left as they are; `AGENTS.md` records that a change to scoring goes to all of them.
- Commits end `Co-Authored-By: Claude Sonnet 5.6 <noreply@anthropic.com>`.

**E:** the Phonon plan's stale test baseline and commit trailer are replaced by this plan's; its engine may keep its own run loop because of the two transports.
