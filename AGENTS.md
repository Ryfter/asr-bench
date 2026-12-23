# asr-bench — Agent Instructions

Claude Code, Codex, Gemini/agy and other agents read this file natively. It is the single agent guide for this repo; there is no `CLAUDE.md` (a `CLAUDE.md` would stop Claude Code from reading this file). Future sessions: read this first.

## Project purpose

Independent benchmarking tool for local speech recognition models. CLI; markdown, JSON and offline-HTML output. Built for educators and accessibility teams who need to pick an ASR engine for their actual content — not whatever was on a public leaderboard last year.

**Split from canvas-toolchain on 2026-05-30** because the audience is broader than Canvas LMS users. canvas-toolchain's `compare_transcripts` workflow is the production consumer; asr-bench is the engine-comparison tool that informs which model to plug in.

## Repository

- **Code:** https://github.com/Ryfter/asr-bench (public)
- **Owner:** Ryfter (Kevin Rank)
- **License:** MIT

## Status — v0.4 (NeMo) and v0.5 (community models) are merged to main

| Model ID | Params | Disk | Run via |
|---|---|---|---|
| `small` | 244M | ~470MB | faster-whisper |
| `medium` | 769M | ~1.5GB | faster-whisper |
| `large-v3` | 1550M | ~3.1GB | faster-whisper |
| `large-v3-turbo` | 809M | ~1.6GB | faster-whisper |
| `distil-large-v3.5` | 756M | model cache (~n/a) | faster-whisper |
| `<size>+whisperx` | same | same | WhisperX (align + diarize) |
| `parakeet-tdt-0.6b-v2` | 600M | model cache (~n/a) | NeMo (subprocess venv) |
| `canary-qwen-2.5b` | 2.5B | model cache (~n/a) | NeMo (subprocess venv) |
| `wav2vec2-large-960h` | 315M | model cache (~n/a) | HF transformers (subprocess venv) |
| `wav2vec2-conformer-large` | 600M | model cache (~n/a) | HF transformers (subprocess venv) |
| `hf:<model>` | n/a | model cache (~n/a) | HF transformers (ad-hoc) |

NeMo rows are **live-validated on the RTX 5090 (2026-06-07)**, merged to main. **Canary-Qwen is WER-only — no VTT** (no native timestamps; text-only row like NIM's `n/a`). The v0.5 community rows (`distil-large-v3.5`, the two `wav2vec2*` HF models) are **live-validated on the RTX 5090 (2026-06-08)** and merged to main (see the decision log). **distil-large-v3.5 matched Whisper Turbo's WER (6.8% vs 6.7%) at 1.5× the speed and 60% the VRAM** — the standout; the wav2vec2/Conformer CTC models score higher WER (no LM) but are very fast.

### What works in v0.1
- Multi-model benchmark with one report-per-run
- Metrics: WER%, RTFx, wall clock, peak VRAM, disk size, params
- Three corpus layouts (flat name-matched, Panopto export shape, manifest.json)
- Per-clip + per-model + headline tables in the report
- VTT outputs as `<base>_Captions_<Model>.vtt` next to the source audio
- Auto-detect Panopto/ASR-generated captions; report labels reference origin
- **VAD filter** (Silero) on by default — prevents Whisper-Large 1-second-cue lockup
- **GPU-aware `batch_size auto`** — probes free VRAM via NVML, recommends a fit
- **Streaming `[N/M] xx.x% progress`** lines per clip so the user can see it's alive
- **Cue-density anomaly detection** — flags any (model, clip) whose cue count is ≥ 1.5× the median of other models on the same clip
- Reports under `./report/`, gitignored

### What's new in v0.2
- **MER% and WIL%** — Match Error Rate and Word Information Lost (Morris, Maier & Green 2004) alongside WER%; bounded [0,1], information-theoretic, better reflect information communicated on lecture content
- **Per-clip S/D/I counts** — substitution, deletion, and insertion counts per clip via `jiwer.process_words`
- **`--show-alignment`** — prints per-clip alignment diffs to stdout for manual inspection
- **Fusion stage (`--fuse`)** — post-benchmark pass that parses each model's VTT + the Panopto reference into timed cues, windows them (default 25 s / 5 s overlap), and feeds each window to a pluggable LLM; produces:
  - **verbatim profile** → `<base>_Captions_Fused.vtt` (accessibility captions; also usable as a scoring reference)
  - **kb profile** → `<base>_KB_Fused.jsonl` + `.md` (RAG knowledge base, overlapping time-tagged chunks)
  - `--profile verbatim|kb|both` (default `both`)
- **Pluggable LLM backend (`--llm`)** — `ollama:<model>` (default `ollama:qwen2.5`, local/offline), `cli:<command>` (shell out to an authenticated frontier CLI like `claude`/`gemini` — uses existing subscription, no API key), `fake` (tests/dry-runs)
- **`--init-context [PATH]`** — writes a guided `context.md` template (schedule, names, jargon, mishearings, style, glossary) to fill in; pass result via `--context` (+ optional `--glossary`)
- **Drift guard** — per-window WER(fused vs base model) flags potential hallucination or omission
- **`--rescore-against-fused`** — re-scores every model against the verbatim fused VTT as reference; emits a second table explicitly labeled "fused verbatim consensus (agreement-biased)"

### What's new in v0.3 (all merged to main — 209 tests pass, 2 skipped)
- **`<size>+whisperx` model IDs** — e.g. `large-v3-turbo+whisperx`; pairs any Whisper size with WhisperX word alignment + pyannote speaker diarization
- **Two execution paths, auto-selected** — in-process when `torch` is importable in the running interpreter; otherwise a subprocess to a Python ≤ 3.13 venv (`--whisperx-python`, auto-detects `./.venv-whisperx`). Rationale: torch has no Python 3.14 wheels and asr-bench's core runs on 3.14.
- **`whisperx_runner.py`** — standalone script: transcribe → align → diarize (pyannote) → DER; runs in the WhisperX venv, communicates via JSON
- **Speaker-labeled VTT** — cues prefixed `SPEAKER_00: text`; `<base>_Words_<Model>.json` word-timestamp sidecar
- **DER (Diarization Error Rate)** — computed via pyannote.metrics; gated on a `<base>.rttm` ground-truth sidecar next to the audio. Report shows DER% + Speakers columns only when diarization data is present.
- **Auth** — diarization needs a free HuggingFace token (`--hf-token` or `HF_TOKEN`/`HUGGINGFACE_TOKEN` env) + accepting the gated `pyannote/speaker-diarization-community-1` model (pyannote-audio 4.x default; self-contained — bundles segmentation + embedding). Missing token warns and falls back to alignment-only; `--no-diarize` skips diarization entirely. `--diarize-model` overrides (e.g. `pyannote/speaker-diarization-3.1` on a pyannote 3.x install).
- **New CLI flags** — `--diarize`/`--no-diarize`, `--hf-token`, `--min-speakers`, `--max-speakers`, `--whisperx-python`
- **JSON results sidecar** — every run writes `results/<timestamp>.json` (or `<output>.json`) mirroring the full run (config, per-model/per-clip metrics, transcripts, speaker/DER) for cross-run aggregation. `schema_version: 1`. NaN→null; `hf_token`/`nim_api_key` redacted. `--no-json` opts out. Consumed by the `compare` subcommand (below).
- **`compare` subcommand** — `python asr_bench.py compare a.json b.json` reads 2+
  `results/*.json` sidecars and renders a delta (2 files) or matrix (3+) markdown
  comparison of per-model WER/MER/WIL/RTFx/DER, with corpus/config mismatch
  warnings and optional `--per-clip` detail. Standalone `asr_compare.py`; bench CLI
  unchanged (first-positional `compare` keyword pre-dispatch).
- **CER% + median latency** — per-clip Character Error Rate (jiwer) alongside
  WER/MER/WIL in every report table and in `compare`; per-model `median_rtfx`
  (a robust counterpart to the totals-based aggregate RTFx) shown as "RTFx (med)",
  plus `median_sec_per_audio_min` in the sidecar. JSON sidecar fields are additive
  — `schema_version` stays 1.
- **Hallucination-rate detection** — reference-free per-clip signals
  (`repeat_coverage` = repeated-4-gram fraction; `compression_ratio` = gzip ratio,
  Whisper's own signal) flag looping/fabricated output in a dedicated "⚠️
  Hallucination signals" report section (works without a reference and in
  single-model runs, unlike cue-density); per-model `hallucination_rate`; additive
  sidecar fields (`schema_version` stays 1).

All v0.3 work is **merged to main and pushed**. WhisperX + diarization was live-validated on the RTX 5090 (2026-06-05, DER 13.8% @ 2-speaker hint) before merge. Post-v0.3 extensions also on main: the `compare` subcommand, CER% + median latency metrics, and reference-free hallucination-rate detection (see decision log).

### What's new in v0.3.5 (all merged to main — 229 tests pass, 2 skipped)
- **`pip install` packaging** — `pyproject.toml` (setuptools) makes asr-bench installable with an **`asr-bench` console command** (`asr-bench`, `asr-bench compare`, `asr-bench prepare-gold`). Flat `py-modules` layout, so `python asr_bench.py` and `import asr_bench` are byte-for-byte unchanged. Core deps stay minimal + torch-free (`faster-whisper`, `jiwer`); GPU and NIM deps are opt-in extras (`pip install asr-bench[gpu]`, `[nim]`). WhisperX is deliberately **not** an extra (no Py 3.14 wheels — separate venv). `__version__` + `--version`.
- **`prepare-gold` subcommand** — `asr-bench prepare-gold [paths] [--corpus DIR] [--overwrite] [--dry-run]` converts VTT/SRT caption files into the plain `.txt` references the scorer reads (timing stripped, cues joined). Reuses `load_reference_text` + `detect_reference_origin`. Excludes asr-bench's own `_Captions_*.vtt` outputs (no circular references). **Proxy preservation:** because `load_reference_text` strips the `[Auto-generated transcript]` header, proxy sources get that marker re-prepended to the `.txt` so they stay detectable as non-gold (scoring still strips it).
- **`compare` surfaces `hallucination_rate`** — new **`Halluc%`** metric (lower-is-better) in the delta/matrix views, gated on presence like DER (pre-hallucination sidecars don't grow an all-`—` column). Additive; `schema_version` stays 1.
- **Median compute-latency column** — the headline table now shows **`s/aud-min (med)`** (median processing seconds per minute of audio) next to `RTFx (med)` — the human-intuitive complement that already lived in the sidecar (`median_sec_per_audio_min`) but had no report consumer.
- **Markdown pipe-escaping** — `_md_escape` escapes `|` (and flattens newlines) in free-text table cells (model display, notes, clip filenames) so a literal `|` no longer splits a row into phantom columns.

### What's new in v0.4 (NeMo / Canary-Qwen) — **merged to main**
> **Live-validated on the RTX 5090 (2026-06-07).** Both models run end-to-end through the full asr_bench pipeline. Validated version triple: **Python 3.12 · torch 2.11.0+cu128 · nemo_toolkit 2.7.3**. Measured peak VRAM: **Parakeet ~8.3 GB, Canary-Qwen ~9.8 GB**. First-real-run results on a 6.8-min lecture (proxy reference): Parakeet WER 6.2% / RTFx 201.8× / VTT written; Canary-Qwen WER 7.2% / RTFx 5.57× / WER-only (no VTT); alongside Whisper Large V3 Turbo WER 6.7% / RTFx 111×. Three runner bugs the live run forced are fixed (pyarrow pre-import segfault, SALM tensor/`audio_lens` API, ffmpeg decode for mp4 — see decision log).

- **NeMo is the 4th `Engine` family.** Two registered models: `parakeet-tdt-0.6b-v2` (Parakeet TDT 0.6B v2 — native word/segment timestamps → full VTT + `_Words_*.json`) and `canary-qwen-2.5b` (Canary-Qwen 2.5B — best-in-class English WER, **WER-only / no VTT**, text-only row like NIM's `n/a`). Plus `nemo:<model>` ad-hoc IDs (mirrors `nim:<name>`).
- **Subprocess into a dedicated Python 3.12 `.venv-nemo`** (torch has no 3.14 wheels) via a new standalone `nemo_runner.py` — pure-JSON stdout, dual `stdout`→`stderr` redirect mirroring `whisperx_runner.py`. Provisioned by `setup_nemo_venv.ps1` (cu128 torch FIRST, then `nemo_toolkit[asr]`, verify CUDA). NeMo gets its **OWN** venv (not shared with `.venv-whisperx`) because of aggressive pins (numpy>=2.0, transformers, lightning).
- **Transcription-only** — no diarization/DER (NeMo diarization is a separate model family, out of scope for v0.4).
- **Both venv installers are optional & independent** — a Whisper/NIM run never needs `.venv-nemo`; a NeMo model with no venv is **skipped (warning), not a crash** (graceful pre-flight in `main()`, the same way NIM is handled). Other engines in the same run still execute.
- **Additive only** — no new `ClipResult`/`ModelResult` fields, so **`schema_version` stays 1**; `render_markdown` + the JSON sidecar are byte-stable. Core stays torch-free.
- **New CLI flag `--nemo-python`** (path to the venv python; auto-detects `./.venv-nemo`). `nemo_python` is in the sidecar config (non-secret).
- **Canary-Qwen long-form handling** — needs 40 s non-overlapping chunked inference (no native long-form) with a raised `max_new_tokens` per chunk; this is part of the live-validation surface still to be exercised.

See [`SPEC.md`](./SPEC.md) for the v0.4 (NVIDIA NeMo / Canary-Qwen) and v0.5 (community models) roadmap.

### HTML report and `--smoke` (PR #10)
- **`asr_html_report.py`** writes a self-contained offline `<report>.html` beside every markdown report (`--no-html` skips it): winner card, local-vs-cloud cost calculator, headline table. It is written **after** the markdown and JSON and a failure only warns.
- **Winner and calculator cover local hardware only.** Hosted NIM runs (`--nim-api-key` / `--nim-ssl`) are listed in the headline table only; a model that completed fewer clips than the others cannot win.
- **Two implementations of the cost formulas** (the Python helpers and the page's JavaScript). `tests/test_html_report.py` runs the page script under `node` and compares them; change both together.
- **`--smoke`** = first clip, `small,large-v3-turbo`; an explicit `--models` or `--limit` wins.

### Computer check and comparable results (step 1 of the 2026-12-12 design)
Plan: `docs/superpowers/plans/2026-12-12-computer-check-and-comparable-results.md`.
- **`asr-bench check`** — fits / might fit / won't fit per model, downloads nothing. Requirements live in each `MODELS` entry (`needs`); a new local model must have one.
- **A run without `--models`** uses every model that fits and is set up; `--force` overrides "won't fit"; the download size is printed first.
- **`asr-bench setup whisperx|nemo|hf`** — the only copy of the install steps (`asr_setup.py`); the `setup_*.ps1` files are wrappers.
- **Results** record the machine (no host or user name), an audio fingerprint, runtime versions and skipped models. `--machine-label` names the computer, `--shareable` writes a copy without transcripts or paths, and `compare` shows one column per computer.
- **Validated:** on the Mac (Apple M4, 2026-12-13) `check`, a faster-whisper run, `--shareable` and `compare`. **Not validated:** anything on Windows or CUDA, `asr-bench setup` on any real machine, and the requirement figures marked "estimate". To try on the 5090, 4090 and 2070:
  - `pip install -e ".[gpu]"`
  - `asr-bench check --machine-label "2070 laptop"`
  - `./setup_nemo_venv.ps1` (and `_hf`, `_whisperx`)
  - `asr-bench --corpus <same recordings on every computer> --machine-label "2070 laptop" --shareable`
  - `asr-bench compare <the results files>`

### Phonon-2.5 and Phonon-Nano, and the rest of the 2026-12-12 design — **built on `feat/all-models`**
Plans: `docs/superpowers/plans/2026-12-23-remaining-models-and-judging.md` and `2026-12-13-phonon-2.5-engine.md`.
- **Engines:** `engines/runner.py` is the shared base for models that run a script in their own venv (Cohere, MLX Whisper, VibeVoice, Nemotron, Phonon, audio.cpp). The HF, NeMo and WhisperX engines keep their own copy of the clip loop: **a change to scoring or captions goes to all of them.**
- **Environments:** `hf` (also Cohere, VibeVoice, Nemotron; transformers 5.27+), `nemo` (torch pinned to 2.11), `wtm`, `phonon`.
- **Judging** (`judge.py`): the report section and the stored speeds. The HTML report has its own winner card and does not carry this section (deliberate).
- **audio.cpp** (`<id>@audiocpp`): same model id, separate row, user-supplied program and model file, speaker turns not read.
- **Run on the Mac (Apple M4, 2026-12-23), synthetic speech only:** Cohere 2.0 and Nano, Parakeet v2/v3/unified, MLX Whisper, Phonon-2.5 (processor; both transports) and Nano, audio.cpp v0.9.9 with Cohere Nano q8_0. VibeVoice-ASR: WER 0.0, but RTFx 0.12 on the M4 GPU (32 s took 278 s), so it is not practical there. **Not run:** anything on Windows or CUDA, Nemotron, DER on a speaker model, a long recording on any new model.
- **Found while running:** Phonon-2.5 fails in Fermion's Apple GPU decoder (`[stack] All arrays must have the same shape`, 0.2.20 and 0.2.22), worth reporting upstream; nemo_toolkit 3.1 does not import on torch 2.16.
- **To try on the 5090, 4090 and 2070:** `asr-bench setup hf|nemo|phonon` (re-run `setup hf` on an old `.venv-hf`), then `asr-bench check`, then a run with the new ids.

### v0.6 (Phonon-2) — superseded
Spec: `docs/superpowers/specs/2026-10-04-v0.6-phonon-engine-design.md` (revised 2026-10-25); implementation plan not yet written, awaiting spec review.
- **Credit:** Phonon is the speech recognition engine from **Fermion Research** — <https://github.com/fermionresearch/phonon> (Apache-2.0). The Phonon-2 weights (<https://huggingface.co/FermionResearch/Phonon-2>, CC-BY-4.0) are a derivative of NVIDIA's `parakeet-tdt-0.6b-v3`. asr-bench only calls a Phonon server/CLI; it bundles none of its code or weights.
- **Scope:** **Phonon-2 only** (`phonon-2`, new `phonon` engine family, `engines/phonon.py`). Phonon-1 / Big / Micro are out of scope.
- **Two transports, one engine** (`--phonon-transport auto|http|cli`): `http` = a running `phonon serve` (OpenAI-compatible `/v1/audio/transcriptions`; the CUDA container on the RTX 5090 box or native MLX/CPU `fermion serve`); `cli` = `fermion transcribe phonon-2 <file> --json`, native or via `docker run` (`--phonon-cmd`). New flags: `--phonon-transport`, `--phonon-url`, `--phonon-api-key` (redacted from the sidecar), `--phonon-cmd`.
- **32 MB request cap (http only):** the server rejects bodies over 32 MB (~16 min of 16 kHz mono WAV; FLAC only reaches ~30 min, not enough for ~50-min lectures), so the http transport **splits long clips into ~10-min pieces** cut at low-energy points and stitches with time offsets. `cli` takes a file path: no cap, no splitting.
- **Additive only:** `schema_version` stays 1; core stays torch-free with no new dependencies.
- **Live gate (pending):** Docker Desktop + GPU on the RTX 5090 box; compare against the 2026-06-08 snapshot clip. Docker there also unblocks the live NIM validation.
- **Superseded in part (2026-12-12):** the model is now Phonon-2.5 plus Phonon-Nano, inside a wider design: `docs/superpowers/specs/2026-12-12-hardware-aware-models-design.md` (approved 2026-12-12, asr-bench-d003).
- **Re-check the plan before building (2026-12-12):** PRs #3–#10 changed code it builds on: engines take `adapter_factory` / `duration_fn`, runners share `runner_json.py`, clips are matched by recording (`clip_rows`), table rows go through `md_row`, and CI runs `pytest` and `ruff`.

## Reference benchmark — sample lecture corpus

The first real run on 2026-05-30 used 12 lectures, 614 minutes of audio, from a single-speaker university lecture course (two sections, three weeks each, ~50 min per lecture). Default settings, batch_size=1 (before the auto-batching landed):

| Model | Overall WER% | RTFx | Total time | Peak VRAM |
|---|---|---|---|---|
| Whisper Small | 10.7 | 43.5× | 14 min | 372 MB |
| Whisper Medium | 11.8 | 29.1× | 21 min | 269 MB |
| Whisper Large V3 | 14.2 ⚠️ | 14.7× | 42 min | 1.2 GB |
| **Whisper Large V3 Turbo** | **8.9** ✅ | **64.8×** ✅ | **9.5 min** ✅ | 168 MB |

Report: `report/20260530-190913.md` (local only — gitignored).

**Key findings:**
- **Large V3 Turbo wins on both axes** (lowest WER + fastest) on this single-speaker lecture content. Unusual — typically Large V3 has the accuracy edge.
- **Medium > Small on WER** (Medium more literal where Panopto's editorial cleanup makes the proxy reference diverge — same pattern as the canvas-toolchain `compare_transcripts` runs)
- **Large V3 had a 1-second-cue decoder lockup ~25 min into one 54-min lecture** — fell into 1-cue-per-second for 33 min, inflating its WER from ~12% to 14.2%. Fixed by `vad_filter=True` (now default).

### All-engine comparison snapshot (2026-06-08, single 6.8-min lecture)

One run, all four live engine families on the same clip (`ITM310 003 - Spring 2026 Week 16 - Friday`, proxy Panopto reference — read WER as **relative divergence between engines**, not absolute accuracy). RTX 5090, float16, batch 32, VAD on. Report: `report/20260608-020836.md` (local only — gitignored).

| Engine | WER% | MER% | WIL% | CER% | RTFx | Peak VRAM | Outputs |
|---|---|---|---|---|---|---|---|
| **Parakeet TDT 0.6B v2** (NeMo) | **6.2** | 6.1 | 7.9 | **4.0** | **194×** | 8.3 GB | VTT + words |
| Whisper Large V3 Turbo (faster-whisper) | 6.7 | 6.7 | 8.2 | 4.4 | 129× | **241 MB** | VTT |
| Canary-Qwen 2.5B (NeMo) | 7.2 | 7.2 | 8.9 | 4.6 | 6.5× | 9.8 GB | WER-only |
| Whisper Large V3 Turbo **+ WhisperX** | 8.4 | 8.3 | 10.2 | 5.9 | 5.9× | n/a | VTT + word align + 2-spk diarize |
| `canary-nim` (NIM / Riva gRPC) | — | — | — | — | — | — | **not run — no server reachable on this box** |

**Notes:**
- **Parakeet wins both axes** on this clip (lowest WER + fastest), edging Whisper Turbo; Turbo stays the VRAM featherweight (241 MB vs Parakeet's 8.3 GB).
- **WhisperX scores ~1.7 pts worse WER than the plain Turbo it wraps** — its own VAD/segmentation + wav2vec2 re-alignment diverge more from the proxy reference, and it trades ~22× throughput for word-level timestamps + pyannote diarization (detected 2 speakers; no DER — clip has no `.rttm` ground truth). Expected: WhisperX's value is alignment/diarization, not raw WER.
- **NIM still unvalidated** — container-only, and this box has no container runtime (no Docker/WSL distro). Pending live gate tracked in `memory/validate-live-nim.md`; both transports (local gRPC preferred / remote NVCF fallback) are implemented but neither is live-run.

#### v0.5 additions — same clip, live-validated 2026-06-08 (batch 16)

Run on the same lecture; Whisper Large V3 Turbo reproduced at WER 6.7% (RTFx 133×), confirming cross-run consistency. Report: `report/20260608-035736.md` (local only — gitignored).

| Engine | WER% | MER% | WIL% | CER% | RTFx | Peak VRAM | Outputs |
|---|---|---|---|---|---|---|---|
| **Distil-Whisper Large V3.5** (faster-whisper) | **6.8** | 6.8 | 8.2 | 4.3 | 203× | **456 MB** | VTT + words |
| Wav2Vec2-Conformer Large RoPE (HF) | 14.5 | 14.2 | 23.1 | 5.9 | 208× | 2.9 GB | VTT + words |
| Wav2Vec2 Large 960h (HF) | 19.4 | 19.1 | 30.7 | 8.3 | **328×** | 1.6 GB | VTT + words |

- **distil-large-v3.5 is the v0.5 win** — Whisper-Turbo accuracy (6.8 vs 6.7), but 203× vs 133× RTFx and 456 MB vs 748 MB, through the *existing* faster-whisper engine (no extra venv).
- **wav2vec2/Conformer CTC score higher WER on lecture content** (19.4% / 14.5%) — vanilla CTC with no language model substitutes heavily on domain vocabulary (169 / 124 substitutions). Honest, expected: they're the fastest engines but accuracy-light. Conformer-RoPE clearly beats plain wav2vec2.
- **No `run_hf` live bugs** — the runner worked first try; the NeMo-mirrored patterns (pure-JSON stdout + dual redirect, ffmpeg decode, torch-free helpers) held.

## Locally-discovered setup notes (reference machine)

These need to be true on any machine that runs asr-bench against GPU. Document equivalents for new machines.

- **GPU**: NVIDIA RTX 5090, 34 GB VRAM
- **Python**: 3.14.0 on PATH as `python` (has `faster_whisper`); 3.12.10 on PATH as `python3` (does NOT have faster_whisper). asr-bench's auto-detection picks the right one, but be aware.
- **ffmpeg**: at `C:\Users\krank\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-8.1.1-full_build\bin\ffmpeg.exe`. Not on bash's PATH; on PowerShell PATH. Not strictly needed for the bench itself (faster-whisper handles decoding internally via pyav).
- **CUDA runtime libs**: from pip wheels (`nvidia-cublas-cu12`, `nvidia-cudnn-cu12`). asr-bench's `_add_nvidia_dll_directories()` auto-adds them to PATH at startup — both via `os.environ['PATH']` (universal) and `os.add_dll_directory()` (belt-and-suspenders for native loaders).
- **NVML DLL**: at `C:\Windows\System32\nvml.dll` (modern install). The deprecated `nvidia-ml-py3` package looks at `C:\Program Files\NVIDIA Corporation\NVSMI\` which is the old layout — use `nvidia-ml-py` (no `3`) instead.
- **nvidia-riva-client** (for NIM engine): `pip install nvidia-riva-client`. Lazy-imported — only required when a `nim`-engine model (e.g. `canary-nim`, `nim:<name>`) is requested. Whisper-only runs don't need it.

### WhisperX setup notes (reference machine)

- **Python 3.12 venv** — WhisperX and PyTorch have no Python 3.14 wheels. Use `./setup_whisperx_venv.ps1` (creates `.venv-whisperx`, installs CUDA torch + whisperx, verifies CUDA). asr-bench auto-detects this path; `--whisperx-python` overrides.
- **CUDA wheels — install torch FIRST** — live-validated 2026-06-05: a bare `pip install whisperx` pulls the **CPU-only** torch wheel on Windows (`torch.cuda.is_available()` == False, silent CPU fallback). Install `torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128` BEFORE whisperx (cu128 = Blackwell/RTX 5090/sm_120). The setup script does this. Always verify `cuda True` in the venv.
- **HuggingFace token** — diarization uses the gated `pyannote/speaker-diarization-community-1` model (pyannote-audio 4.x default; self-contained, bundles segmentation + embedding — accept just this one repo). Loading the old `3.1` id under pyannote 4.x pulls community-1 assets anyway. Accept terms at huggingface.co/pyannote/speaker-diarization-community-1, set `HF_TOKEN` (or `--hf-token`). Token passed to the subprocess via env, not argv. Override with `--diarize-model` for pyannote 3.x.
- **Missing token behavior** — pre-flight check in `main()` warns and falls back to alignment-only (no diarization, no DER). Does not hard-fail.
- **RTTM sidecars** — to get DER scoring, drop `<base>.rttm` next to the audio file. The `find_rttm` helper locates it by stem match.
- **Speaker hints for long audio** — pyannote over-clusters on long noisy recordings (an 82-min 2-speaker Zoom call estimated as 12 speakers, DER 27.4%). Pass `--min-speakers`/`--max-speakers` when the count is known — constraining to 2 gave 2 speakers, DER 13.8%.
- **Live validation (2026-06-05)** — full path exercised on RTX 5090 (torch 2.8.0+cu128, whisperx 3.8.6, pyannote-audio 4.0.4): transcribe+align (82 min → 763 segs / 11,274 words), diarization (community-1), DER end-to-end (13.8% @ 2-speaker hint). Runner fixes the live run required: pure-JSON stdout (lib chatter → stderr), `use_auth_token`→`token` kwarg, community-1 default + `--diarize-model`.

### NeMo setup notes (reference machine)

- **Dedicated Python 3.12 venv** — NeMo + PyTorch have no Python 3.14 wheels, so NeMo runs as a subprocess into `.venv-nemo`. Provision with `./setup_nemo_venv.ps1` (creates `.venv-nemo`, installs cu128 torch FIRST, then `nemo_toolkit[asr]`, verifies CUDA). asr-bench auto-detects this path; `--nemo-python` overrides.
- **Its OWN venv — not shared with `.venv-whisperx`** — NeMo's pins are aggressive (numpy>=2.0, transformers, lightning) and conflict with the WhisperX environment. Keep the two venvs separate.
- **CUDA wheels — install torch FIRST** — same trap as WhisperX: a bare `pip install nemo_toolkit[asr]` can pull a CPU-only torch on Windows. The setup script installs `torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128` (cu128 = Blackwell/RTX 5090/sm_120) before NeMo. Always verify `cuda True` in the venv.
- **Optional & independent** — Whisper/NIM runs never need `.venv-nemo`. If a NeMo model is requested without a venv, the pre-flight in `main()` warns and skips just those models; other engines still run.
- **Canary-Qwen long-form** — no native long-form decode; the runner chunks at 40 s (non-overlapping) with a raised `max_new_tokens` per chunk. Parakeet has native word/segment timestamps and needs no chunking.
- **mp4/non-wav input needs ffmpeg** — NeMo/lhotse decode via `torchaudio.io`, which was **removed in torchaudio ≥ 2.11**; `Recording.from_file` raises `ModuleNotFoundError: torchaudio.io` on an mp4. `nemo_runner.py` therefore decodes any non-wav input to a temp 16 kHz mono WAV via the **ffmpeg CLI** up front (mirrors WhisperX's self-contained decode). ffmpeg must be on PATH (it is on the reference box; inherited by the subprocess). A `.wav` passes through untouched.
- **Validated version triple + VRAM (2026-06-07, RTX 5090)** — **Python 3.12 · torch 2.11.0+cu128 · nemo_toolkit 2.7.3**. Peak VRAM: **Parakeet ~8.3 GB, Canary-Qwen ~9.8 GB**. First-run results (6.8-min lecture, proxy ref): Parakeet WER 6.2% / RTFx 201.8×; Canary-Qwen WER 7.2% / RTFx 5.57×.
- **Live-validation fixes** — three bugs the first real run forced, all in `nemo_runner.py` (helper tests unaffected): (1) **pyarrow pre-import** — `import nemo.collections.asr` segfaults (0xC0000005) on Windows because NeMo's chain (sklearn→pandas→pyarrow) loads pyarrow's native libs after a conflicting native dep; pre-importing pyarrow at the top of `run_nemo` loads it cleanly first. (2) **SALM (Canary) `generate()`** — `audios` must be a torch.Tensor float32 (B, T) and the kwarg is `audio_lens` (int64 tensor), not `audio_lengths` (which silently fell into `**generation_kwargs`). (3) **ffmpeg decode** (above).

### HF-transformers setup notes (reference machine) — v0.5, LIVE-VALIDATED 2026-06-08

- **Dedicated Python 3.12 venv** — wav2vec2 / Conformer need PyTorch + transformers, which have no Python 3.14 wheels, so the HF engine runs as a subprocess into `.venv-hf`. Provision with `./setup_hf_venv.ps1` (creates `.venv-hf`, installs cu128 torch FIRST, then `transformers>=4.40` + `soundfile`, verifies CUDA). asr-bench auto-detects this path; `--hf-python` overrides.
- **Its OWN venv — not shared with `.venv-nemo` / `.venv-whisperx`** — keep the three venvs separate to avoid dependency-pin collisions.
- **CUDA wheels — install torch FIRST** — same trap as WhisperX/NeMo: a bare `pip install torch` on Windows can pull a CPU-only wheel (`torch.cuda.is_available()` False, silent CPU fallback). The setup script installs `torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128` (cu128 = Blackwell/RTX 5090/sm_120) first and verifies `cuda True` (exits 1 if it got the CPU wheel). `-CudaIndex cpu`/`cu124` override.
- **Optional & independent** — Whisper/NIM/NeMo runs never need `.venv-hf`. If an HF model is requested without a venv, the pre-flight in `main()` warns and skips just those models; other engines still run.
- **mp4/non-wav input needs ffmpeg** — `hf_runner.py` decodes any non-wav input to a temp 16 kHz mono WAV via the ffmpeg CLI up front (torchaudio.io was removed in torchaudio ≥ 2.11), mirroring the NeMo/WhisperX self-contained decode. A `.wav` passes through untouched.
- **CTC word timestamps** — the transformers ASR pipeline with `return_timestamps="word"` + `chunk_length_s` handles long-form CTC; `hf_runner.py` builds readable VTT cues from the per-word timestamps (full VTT + `_Words_*.json`).
- **Validated version triple + VRAM (2026-06-08, RTX 5090)** — **Python 3.12 · torch 2.11.0+cu128 · transformers 5.10.2**. Peak VRAM: **wav2vec2-large-960h ~1.6 GB, wav2vec2-conformer-large ~2.9 GB** (distil-large-v3.5 runs in-core via faster-whisper, ~456 MB). First-run results (6.8-min lecture, proxy ref): distil-large-v3.5 WER 6.8% / RTFx 203×; wav2vec2-large-960h WER 19.4% / RTFx 328×; wav2vec2-conformer-large WER 14.5% / RTFx 208×.
- **Live-validation result — ZERO runner bugs.** Unlike NeMo (4 live fixes) and WhisperX (3), the `run_hf` path worked on the first real run: both models smoke-tested and the full mp4 integration run completed clean. The NeMo-mirrored patterns paid off — pure-JSON stdout + dual stdout→stderr redirect absorbed the transformers/HF-hub progress chatter, ffmpeg front-decode handled the mp4, and `return_timestamps="word"` produced usable word timestamps. The `setup_hf_venv.ps1` script is pure ASCII (the PowerShell-5.1 em-dash encoding lesson from NeMo, applied pre-emptively). transformers resolved to 5.x (5.10.2) — the pipeline `return_timestamps="word"` API held.

## Common workflows

### Install as a package (optional — `asr-bench` console command)
```powershell
cd D:\dev\asr-bench
pip install -e .              # editable; core (CPU) deps only
pip install -e ".[gpu]"       # + NVML VRAM tracking + CUDA wheels
pip install -e ".[nim]"       # + nvidia-riva-client for NIM runs
asr-bench --version
asr-bench --models small --include "Week 16"   # same as `python asr_bench.py ...`
```
The flat `py-modules` layout means `python asr_bench.py` keeps working identically — packaging is additive. WhisperX is **not** a pip extra (no Py 3.14 wheels — use `.venv-whisperx`).

### Run the full benchmark (default models, current defaults)
```powershell
cd D:\dev\asr-bench
python asr_bench.py
```
Defaults:
- `--corpus ./test-corpus`
- `--models` omitted: every model that fits this computer and is set up (`asr-bench check`)
- `--device auto` (CUDA if available)
- `--batch-size auto` (probes VRAM, picks a fit)
- `--vad-filter` (on)
- `--beam-size 5`

### Smoke run on a subset
```powershell
python asr_bench.py --models small,medium --include "Week 16 - Friday" --limit 2
```

### Force CPU
```powershell
python asr_bench.py --device cpu
```

### Disable VAD (for diagnosing pathological model behavior)
```powershell
python asr_bench.py --no-vad-filter
```

### Benchmark a NIM against Whisper (two transports — local preferred)
The NIM engine reaches a server two ways. **Local self-hosted is the preferred,
default path** (stays within the "local engines only" rule — local inference
behind a gRPC port). The remote/hosted path is a permitted fallback for users
without a local container runtime, gated behind explicit flags so it is never the
default.

```powershell
# Local (preferred): self-hosted container over gRPC
python asr_bench.py --models large-v3-turbo,canary-nim --nim-url localhost:50051

# Remote (fallback): NVIDIA hosted NVCF endpoint — needs an NGC API key
python asr_bench.py --models large-v3-turbo,canary-nim `
  --nim-url <host>:443 --nim-api-key <NGC key> --nim-ssl
```
NIM rows report WER/RTFx/wall-clock normally; VRAM is shown as total-used (`*`) and disk as `n/a` (see the report's "Engines in this run" note). Ad-hoc unregistered NIM models: `--models nim:<riva-model-name>`. Both transports are implemented; neither is live-validated yet (see `memory/validate-live-nim.md`).

### Run WhisperX (word alignment + speaker diarization)
```powershell
python asr_bench.py --models large-v3-turbo+whisperx --diarize --hf-token hf_...
```
Auto-detects `.venv-whisperx`; runs as subprocess if torch not importable in current interpreter. Produces speaker-labeled VTT and a `_Words_<Model>.json` word-timestamp sidecar. DER column appears if a `<base>.rttm` sidecar is present.

### WhisperX alignment-only (no auth required)
```powershell
python asr_bench.py --models large-v3-turbo+whisperx --no-diarize
```
Word timestamps and VTT without speaker labels; no HF token needed.

### WhisperX with a custom Python path
```powershell
python asr_bench.py --models large-v3-turbo+whisperx --whisperx-python C:\venvs\wx312\Scripts\python.exe
```

### WhisperX with speaker count hints
```powershell
python asr_bench.py --models large-v3-turbo+whisperx --diarize --min-speakers 2 --max-speakers 4 --hf-token hf_...
```

### Run NeMo (Parakeet / Canary-Qwen)
```powershell
# one-time: provision the venv (Python 3.12 + cu128 torch + nemo_toolkit[asr])
./setup_nemo_venv.ps1
# benchmark NeMo models against Whisper
python asr_bench.py --models large-v3-turbo,parakeet-tdt-0.6b-v2,canary-qwen-2.5b --device cuda
# ad-hoc NeMo model not in the registry
python asr_bench.py --models nemo:nvidia/canary-1b-flash
```
Without `.venv-nemo`, NeMo models are skipped with a warning (other engines still run); override the venv path with `--nemo-python`. Parakeet emits a full VTT + `_Words_*.json`; Canary-Qwen is WER-only (no VTT). Live-validated on the RTX 5090 (2026-06-07).

### Generate a context file template for fusion
```powershell
python asr_bench.py --init-context context.md
```
Fill in the generated `context.md` (course schedule, speaker names, domain jargon, common mishearings, style preferences, glossary). Pass it to a fusion run via `--context`.

### Run a full fusion pass (local Ollama)
```powershell
python asr_bench.py --models small,medium,large-v3-turbo --fuse --profile both --llm ollama:qwen2.5 --context context.md
```
Produces `_Captions_Fused.vtt` (verbatim, ADA/WCAG-eligible) and `_KB_Fused.jsonl` + `.md` (RAG knowledge base) next to each audio file. Requires Ollama running locally with the `qwen2.5` model pulled.

### Run fusion with a frontier CLI backend
```powershell
python asr_bench.py --models large-v3-turbo --fuse --profile verbatim --llm cli:claude --context context.md
```
`cli:claude` shells out to the `claude` CLI using your existing subscription — no API key needed. Substitute `cli:gemini` etc. for other authenticated CLIs.

### Re-score all models against the fused verbatim reference
```powershell
python asr_bench.py --models small,medium,large-v3-turbo --fuse --rescore-against-fused --context context.md
```
Emits a second metrics table labeled "fused verbatim consensus (agreement-biased)" — useful for tracking improvement after fusion, but note the reference was built from the same models being scored.

### Dry-run fusion without a live LLM
```powershell
python asr_bench.py --models small,medium --fuse --llm fake --limit 1
```
Uses `FakeLLMBackend` — no Ollama required. Good for verifying corpus layout and pipeline wiring before a real run.

### Watch live output from another shell
```powershell
Get-Content -Wait $(Get-ChildItem report\*.md | Sort LastWriteTime -Desc | Select -First 1).FullName
```
(After a fresh run starts and the report stub exists.)

### Compare runs across the JSON sidecars
```powershell
python asr_bench.py compare results/<old>.json results/<new>.json          # delta
python asr_bench.py compare --last 3                                        # 3 newest (matrix if ≥3 exist)
python asr_bench.py compare results/a.json results/b.json --per-clip        # + per-clip
```
Reads `schema_version 1` sidecars. 2 files → delta view; 3+ → matrix; `--delta`/`--matrix` force. When any run has `hallucination_rate` in its sidecar, a `Halluc%` column appears (lower is better).

### Convert captions into `.txt` references (prepare-gold)
```powershell
python asr_bench.py prepare-gold --corpus ./test-corpus    # *.vtt/*.srt -> *.txt
python asr_bench.py prepare-gold lecture.vtt --overwrite    # one file, replace existing
python asr_bench.py prepare-gold ./corpus --dry-run         # preview, write nothing
```
Strips timing/cue numbers and joins cues into the plain `.txt` the scorer reads. Skips asr-bench's own `_Captions_*.vtt` outputs. Proxy/ASR-generated sources keep an auto-gen marker so they stay flagged as non-gold — proofread and delete that header line to promote a file to gold.

## Development workflow

- **Main script** — `asr_bench.py` is the core. The `engines/` package split landed (v0.5 Phase 0): `engines/base.py` holds the shared types + writers (`ClipResult`, `ModelResult`, `RunConfig`, `Pair`, `Engine`, `render_markdown`, `write_whisperx_vtt`, …), each engine family is its own module (`engines/faster_whisper.py`, `nim.py`, `whisperx.py`, `nemo.py`, `hf.py`), and `engines/__init__.py` assembles the `ENGINES` registry; `asr_bench` re-exports all relocated names so `import asr_bench` / `python asr_bench.py` stay byte-stable. `whisperx_runner.py`, `nemo_runner.py`, and `hf_runner.py` are the standalone subprocess runners (each must run inside a Python ≤ 3.13 venv). PyInstaller binaries remain deferred.
- **Add a new engine family**: implement the `Engine` ABC (`run(entry, pairs, cfg) -> ModelResult`) in a new `engines/<name>.py` importing shared types `from engines.base import (...)`, register the class in `engines/__init__.py` (`ENGINES["<name>"] = ...`), re-export from `asr_bench.py`, and give its models `"engine": "<name>"` in `MODELS`. `FasterWhisperEngine`, `NimEngine`, `WhisperXEngine`, `NeMoEngine`, and `HFTransformersEngine` are the five reference implementations.
- **Add a new Whisper variant**: extend the `MODELS` dict (`"engine": "faster-whisper"`) with a `needs` block (see `asr-bench check`) + add an entry to `_MODEL_VRAM_COST` for batch sizing.
- **Add a new WhisperX variant**: extend `MODELS` with `"engine": "whisperx"` and ensure the base model name (before `+whisperx`) maps to a valid faster-whisper model key.
- **Add a new HF-transformers variant**: extend `MODELS` with `"engine": "hf"` + an `"hf_model"` key (the HuggingFace repo id), or use a `hf:<model>` ad-hoc id. Needs `.venv-hf`.
- **Tests**: pytest suite under `tests/`. Run `python -m pytest`. 487 pass, 2 skipped (pyannote not installed in core venv — WhisperX diarization tests are subprocess-gated). The NeMo engine is unit-tested via fake adapters and **live-validated on the RTX 5090 (2026-06-07)**. The HF engine is unit-tested via fake adapters; its `run_hf` (transformers pipeline, CUDA) is **live-validated on the RTX 5090 (2026-06-08)**.
- **Linting**: `ruff check` (`[tool.ruff.lint]` in `pyproject.toml` selects F and E9). Do not add a second linter. Fix undefined names; do not silence F821.
- **Parallel implementations rule (standing, Kevin 2026-10-25):** when a change touches one of several parallel implementations (e.g. the Phonon `http` and `cli` transports), apply it to the others in the same commit **or record why it diverges**. The trace is the *Transport parity ledger* in the v0.6 Phonon spec (update it in the same commit as `engines/phonon.py`); a parametrized transport contract test enforces the "Same" rows. Filed with Grimdex as a promotion candidate (`universal/promotions/asr-bench.md`).

## Enforced invariants

Checked by `tests/test_repo_invariants.py`. Do not leave these as prose only.

- `setup_*.ps1` stays pure ASCII. PowerShell 5.1 reads a no-BOM file as Windows-1252; a UTF-8 em dash is parsed as a quote (e9013d3).
- Every `*_runner.py` is listed in `pyproject.toml` `py-modules`.

## Hard rules

- **No bundled audio in the repo.** `test-corpus/*` is gitignored. Distributing sample audio creates licensing headaches.
- **WER labels reflect the reference.** Output explicitly labels gold vs proxy in the headline. Never silently pass off proxy WER as accuracy.
- **VAD on by default**, but always toggleable via `--no-vad-filter`.
- **Local ASR engines only** (through v0.4). No cloud ASR API comparisons until at least v0.5. The fusion LLM backend (`--llm cli:...`) may call a frontier model CLI, but that is post-processing of local transcription output, not a cloud ASR engine comparison.
- **CLI only.** No GUI. Audience is technical users + faculty IT staff.

## Related projects

- **canvas-toolchain** (https://github.com/Ryfter/canvas-toolchain) — sibling project. Its `compare_transcripts` workflow is the production consumer of whichever engine asr-bench surfaces as the winner. The TranscriptionEngine swap-in pattern in canvas-toolchain mirrors asr-bench's `MODELS` registry — keeping the contract compatible would let asr-bench-recommended engines drop straight into the canvas-toolchain workflow.

## Decision log

- **2026-05-30** — Split from canvas-toolchain as its own private repo. Audience broader than Canvas LMS. *(The repo is now public.)*
- **2026-05-30** — v0.1 ships Whisper-only via faster-whisper. WhisperX deferred (pyannote auth complexity), Canary-Qwen deferred (NeMo's heavy install needs its own venv discipline). Better narrow + working than broad + broken.
- **2026-05-30** — CLI + markdown only. No GUI. *(Output formats extended 2026-12-12, asr-bench-d001; "no GUI" stands.)*
- **2026-05-30** — VAD filter on by default after observing the Whisper-Large 1-second-cue decoder lock on Week 14 Wednesday.
- **2026-05-30** — Batch size defaults to `auto` (NVML-probed) for non-CPU runs. Improves GPU utilization 50% → 80%+.
- **2026-05-31** — Added NVIDIA NIM ASR (Riva gRPC) as the second engine family, ahead of its v0.3 roadmap slot. Implemented and *statically* verified against `nvidia-riva-client` 2.26.0, but **not yet run against a live NIM** (see the ship-as-is entry below). Stays within the "local engines only" rule: a self-hosted NIM is local inference behind a gRPC port, not a cloud ASR API. The `--nim-url` flag *permits* a hosted endpoint, but defaults are local. Introduced the `Engine` contract (`FasterWhisperEngine` + `NimEngine`) in-file; deferred the `engines/` package split until WhisperX/NeMo land.
- **2026-05-31** — Shipped the NIM engine **as-is, without a live-NIM test run**. asr-bench's core purpose is benchmarking local Whisper variants; NIM and other extra engines are nice-to-have, not critical. Live validation was deferred because the reference box has no container runtime (no Docker, no WSL distro) and NIM is **container-only** (NVIDIA ships it as an `nvcr.io` image, not a native binary). Tested: audio decode, `main()`→engine dispatch, mixed-engine report rendering, graceful failure. Untested: the **local self-hosted Docker path**; the **remote/hosted (`--nim-api-key`/`--nim-ssl`) path is implemented but not fully tested**. Intent remains local self-hosted NIM. Pending live validation tracked in `memory/validate-live-nim.md`.
- **2026-06-01** — Adopted MER (Match Error Rate) and WIL (Word Information Lost) from Morris, Maier & Green 2004 as primary information-quality metrics alongside WER. Both are bounded [0, 1] and information-theoretic; on lecture content they better reflect how much meaning was communicated vs lost, compared to raw WER which weights all errors equally.
- **2026-06-01** — Fusion implemented as a **post-processing pass**, NOT a new Engine. It consumes multiple engines' VTT outputs (+ the Panopto reference cues) rather than running transcription itself. Keeping it outside the Engine ABC avoids conflating transcription benchmarking with post-processing quality.
- **2026-06-01** — Two fusion profiles — **verbatim** (captions + scoring reference) and **kb** (RAG knowledge base) — share one chunked/timing-anchored, overlapping-window pipeline, differing only in prompt and output format. One pass per window; `--profile both` runs both prompts in the same pass rather than re-chunking.
- **2026-06-01** — LLM backend is pluggable, **local-first default** (`ollama:qwen2.5` — offline, no API key). The `cli:<command>` backend shells out to an authenticated frontier CLI (e.g. `claude`, `gemini`) and uses an existing subscription rather than requiring an API key — consistent with the local-first ethos (billing stays with the user's existing account, not asr-bench's infrastructure).
- **2026-06-01** — Only the **verbatim profile is ADA/WCAG caption-eligible**. The kb profile deliberately rephrases and condenses for retrieval quality; it is explicitly NOT compliant captions and is labeled as such in the report.
- **2026-06-01** — The `--rescore-against-fused` reference is **agreement-biased** and labeled as such. The fused verbatim VTT is built from the same model outputs being scored — it measures consensus, not ground truth. Useful for tracking post-fusion improvement, but the caveat is printed in the report header so it is never mistaken for an independent gold reference.
- **2026-06-04** — Added WhisperX as the third engine family (`WhisperXEngine` + `whisperx_runner.py`). Design doc: `docs/superpowers/specs/2026-06-04-whisperx-diarization-design.md`. Key decisions: (1) `<size>+whisperx` model IDs pair any Whisper size with the WhisperX pipeline so users see a direct comparison in the same report; (2) in-process vs subprocess auto-detection solves the torch/Python 3.14 incompatibility without forcing users to manage two Python versions manually; (3) `WhisperXAdapter` factory encapsulates mode selection, keeping `WhisperXEngine` and `whisperx_runner.py` testable independently.
- **2026-06-04** — DER scoring gated on an RTTM sidecar (`<base>.rttm` next to the audio). Rationale: ground-truth speaker boundaries are labor-intensive; not every run has them. Diarization still runs (speaker labels in VTT) when no RTTM is present — only DER% and Speakers columns are suppressed. This keeps the default behavior useful without requiring annotation work.
- **2026-06-04** — Diarization auth uses a missing-token-warns-and-falls-back strategy rather than a hard fail. Rationale: the core value of a `+whisperx` run (word timestamps, better alignment) is available without a HF token. Forcing auth for alignment-only would be hostile UX. Token is passed to the subprocess via `HF_TOKEN` env var, not argv (avoids token appearing in `ps` output).
- **2026-06-04** — `engines/` package split deferred again. `whisperx_runner.py` is the only file broken out (forced by the venv boundary). The full split waits for a fourth engine family (NeMo/Canary-Qwen) where the weight of three Engine subclasses in one file becomes unwieldy.
- **2026-06-05** — JSON results sidecar always emitted (no flag friction; aggregation needs the data to reliably exist) to `results/<ts>.json` or a `--output` sibling. Full mirror including transcripts (cheap text, expensive to regenerate). NaN→null with an `allow_nan=False` write guard so output is always valid JSON. Secrets (hf_token, nim_api_key) omitted from `run.config`. `compare` subcommand deferred to its own spec; schema is compare-ready via `schema_version`.
- **2026-06-05** — **Live-validated WhisperX end-to-end** (Task 13) on the RTX 5090; merged after. Three fixes the real run forced: (1) the runner now emits **pure JSON on stdout** — whisperx/torch/pyannote write progress + logging there, which broke `SubprocessWhisperX`'s `json.loads(stdout)`; main() redirects both `sys.stdout` and OS fd 1 to stderr during processing. (2) **pyannote-audio 4.x kwarg** `use_auth_token` → `token` (try-new-fall-back-to-old). (3) **Default diarization model is now `pyannote/speaker-diarization-community-1`**, not 3.1 — pyannote 4.x unified on this one self-contained gated repo (loading the 3.1 id under 4.x pulls community-1 assets anyway); `--diarize-model` overrides for 3.x. Also: a bare `pip install whisperx` pulls **CPU-only torch** on Windows — the setup script now installs the cu128 build first. And pyannote **over-clusters on long audio** (82-min 2-speaker call → 12 speakers / DER 27.4%); `--min/max-speakers 2` → 2 speakers / DER 13.8%.
- **2026-06-06** — Shipped the **`compare` subcommand** (merged to main `6417f42`). Reads 2+ `results/*.json` sidecars (schema_version 1) and renders a markdown **delta** (2 files: baseline→candidate, signed Δ with ✓/✗ by metric direction) or **matrix** (3+: one column per run), auto by count with `--delta`/`--matrix` overrides. Joins per-model headline metrics on `model_id`; per-model DER averaged from per-clip `der`; corpus/config drift surfaced as ⚠️ warnings (not hard errors — comparing across corpora is suspect but sometimes intentional). `--last N`, `--per-clip`, `--output` round it out. Implemented as a **first-positional `compare` keyword pre-dispatch** (3 lines at top of `main()`) into a standalone, pure, torch-free **`asr_compare.py`** — the bench CLI is byte-for-byte unchanged and a plain run never imports the module. Robustness: warn-and-skip on unreadable / non-object / wrong-schema sidecars. 175 tests pass. Spec/plan under `docs/superpowers/`.
- **2026-06-06** — Shipped CER (char-level, via jiwer on the same normalized text as WER, added to WordMetrics so all three engines get it from one call) and a robust median speed pair (`median_rtfx`, `median_sec_per_audio_min`) beside the totals-based `aggregate_rtfx`. Sidecar fields additive within schema_version 1; CER also surfaced in `compare`. Report columns: "CER%" (per-clip and per-model tables), "RTFx (med)" (headline table).
- **2026-06-07** — NIM transport policy made explicit (no code change — confirming intent): the NIM engine supports **two transports, with local self-hosted as the preferred default and remote hosted NVCF as a flag-gated fallback**. Local (`--nim-url localhost:<port>`) keeps within the "local engines only" rule (local inference behind a gRPC port); remote (`--nim-url <host>:443 --nim-api-key <NGC key> --nim-ssl`) exists only for users without a local container runtime and is never the default. Both have been implemented since 2026-05-31 but neither is live-validated; validation stays pending (`memory/validate-live-nim.md`), local-first when a Docker Desktop + NGC setup is ready.
- **2026-06-07** — `AGENTS.md` (Codex handoff) is kept as a **faithful mirror of this file** — same body, differing only in the tool-name intro + a cross-agent sync note. Rationale: a stale handoff (AGENTS.md had drifted to v0.1) is worse than none; mirroring guarantees Codex/Gemini/Claude all start from identical project state. **Any substantive change here (status, decisions, workflows) must be propagated to `AGENTS.md`, and vice-versa.** Reference PDFs and the local `.claude/` tooling dir are gitignored (copyright / local-only).
- **2026-06-07 (v0.3.5)** — Shipped a polish batch on `feat/v0.3.5` (merged to main). Five items: **(C2)** headline `s/aud-min (med)` column — the sidecar already computed `median_sec_per_audio_min` but no report consumed it; it's the human-intuitive complement to RTFx for faculty ("0.9s to process a minute of audio" vs "64× realtime"). **(C3)** `_md_escape` for free-text table cells — a literal `|` in a filename/model name silently split rows into phantom columns; pipes are escaped and newlines flattened. **(C1)** `Halluc%` in `compare` — gated on presence like DER so old sidecars don't grow an all-`—` column; additive, `schema_version` stays 1. **(B1)** `pyproject.toml` packaging with an `asr-bench` console entry point — chose a **flat `py-modules` layout** (not a package dir) so `python asr_bench.py` and `import asr_bench` are unchanged and the existing test suite/tooling keeps working; core deps stay torch-free with GPU/NIM as opt-in extras, WhisperX excluded (no 3.14 wheels). **(B2)** `prepare-gold` subcommand converts VTT/SRT → plain `.txt` references (user-chosen shape: a format converter, not a model-bootstrapped draft). Key correctness call: since `load_reference_text` strips the `[Auto-generated transcript]` header, a naive convert would **launder a proxy caption into apparent gold** — so proxy sources keep that marker re-prepended (still strips at scoring, still flags as proxy). Excludes asr-bench's own `_Captions_*.vtt` outputs to prevent circular references. 229 tests pass.
- **2026-06-08 (v0.4 — code-complete on `feat/v0.4-nemo`, NOT shipped/merged, live validation pending)** — Added **NVIDIA NeMo** as the fourth `Engine` family (`NeMoEngine` + standalone `nemo_runner.py`). Spec: `docs/superpowers/specs/2026-06-08-v0.4-nemo-engine-design.md`; plan: `docs/superpowers/plans/2026-06-08-v0.4-nemo-engine.md`. Six locked decisions: **(1)** register **both** `parakeet-tdt-0.6b-v2` and `canary-qwen-2.5b` (the user wants a direct Parakeet-vs-Canary comparison in one report, not just the headline Canary). **(2)** **Canary-Qwen is WER-only (no VTT)** — it has no native timestamps and asr-bench is a *benchmark*, so a text-only row (like NIM's `n/a` for VTT) is the honest shape; faking timestamps would mislead. Parakeet has native word/segment timestamps → full VTT + `_Words_*.json`. **(3)** NeMo gets its **own dedicated `.venv-nemo`** (Python 3.12, not shared with `.venv-whisperx`) because NeMo's pins (numpy>=2.0, transformers, lightning) are aggressive and conflict; run as a subprocess (torch has no 3.14 wheels) via `nemo_runner.py` with pure-JSON stdout + dual `stdout`→`stderr` redirect, mirroring `whisperx_runner.py`. **(4)** **Transcription-only** — no diarization/DER (NeMo diarization is a separate model family, out of scope for v0.4). **(5)** Both venv installers (`setup_nemo_venv.ps1`, `setup_whisperx_venv.ps1`) are **optional & independent** — a Whisper/NIM run never needs `.venv-nemo`; a NeMo model with no venv is **skipped with a warning, not a crash** (graceful pre-flight in `main()`). **(6)** Support both **registered IDs and `nemo:<model>` ad-hoc IDs** (mirrors `nim:<name>`). New CLI flag `--nemo-python` (auto-detects `./.venv-nemo`); `nemo_python` added to the sidecar config (non-secret). Additive only — **`schema_version` stays 1**, `render_markdown` + JSON sidecar byte-stable, core stays torch-free. **NeMo was added in-file; the `engines/` package split + PyInstaller binaries remain deferred** to separate later work. Status: implemented + unit-tested, then **live-validated on the RTX 5090 (2026-06-07)** — see the 2026-06-07 entry below.

- **2026-06-07 (v0.4 — LIVE-VALIDATED on RTX 5090, ready to merge)** — Ran the full setup + benchmark on the reference box. Validated version triple: **Python 3.12 · torch 2.11.0+cu128 · nemo_toolkit 2.7.3**. Peak VRAM: **Parakeet ~8.3 GB, Canary-Qwen ~9.8 GB**. First-real-run results on a 6.8-min lecture (proxy reference): **Parakeet WER 6.2% / RTFx 201.8× / VTT written** (won this lecture on both WER and speed), **Canary-Qwen WER 7.2% / RTFx 5.57× / WER-only (no VTT)**, both alongside Whisper Large V3 Turbo (WER 6.7% / RTFx 111×) in one report + JSON sidecar. **Four bugs the live run forced (none caught by unit tests — exactly why the live gate exists):** **(a)** `setup_nemo_venv.ps1` / `setup_whisperx_venv.ps1` were UTF-8-no-BOM with em-dashes; under Windows PowerShell 5.1 (Windows-1252) the em-dash's `0x94` byte decodes as a curly quote that PS treats as a string delimiter → cascading parse errors. Fixed by making both scripts pure ASCII (`e9013d3`). **(b)** `import nemo.collections.asr` **segfaults (0xC0000005)** on Windows: NeMo's chain (sklearn→pandas→pyarrow) loads pyarrow's native libs *after* a conflicting native dep. Bare `import pyarrow` is fine; only the in-chain order crashes. Fixed by pre-importing pyarrow at the top of `run_nemo` (guarded; keeps the module import torch-free *and* pyarrow-free so core-venv helper tests still pass) (`cbcbc38`). **(c)** SALM (Canary) `generate()` was called with a numpy array + `audio_lengths=` kwarg; the documented contract is a **torch.Tensor float32 (B, T)** + **`audio_lens`** (int64 tensor) — the wrong kwarg silently fell into `**generation_kwargs`, leaving `audio_lens=None` and tripping perception's input validation (`cbcbc38`). **(d)** NeMo/lhotse decode audio via **`torchaudio.io`, removed in torchaudio ≥ 2.11** → can't open mp4; `nemo_runner` now decodes any non-wav input to a temp 16 kHz mono WAV via the ffmpeg CLI up front, mirroring WhisperX's self-contained decode (`9696e8d`). 263 tests pass, 2 skipped. All four fixes committed on `feat/v0.4-nemo`; merge to main is now unblocked.

- **2026-06-08 (v0.5 — LIVE-VALIDATED on RTX 5090, ready to merge)** — Added community/open models in one spec across two phases (plus a Phase 0 refactor). Spec/plan under `docs/superpowers/`. Four locked decisions: **(1)** both phases ship under **one v0.5 spec** (distil is a trivial registry add; the HF engine is the real work — keeping them together gives faculty a single "community models" comparison in one report). **(2)** the **`engines/` package split is Phase 0** (finally done after being deferred through v0.4): shared types/writers moved to `engines/base.py`, each engine family is its own module, `engines/__init__.py` assembles `ENGINES`, and `asr_bench` re-exports everything so the public surface (`import asr_bench`, `python asr_bench.py`) stays byte-stable. The fifth engine family (HF) was the forcing function. **(3)** the HF engine gets its **own dedicated `.venv-hf`** (Python 3.12; torch has no 3.14 wheels) — not shared with `.venv-nemo`/`.venv-whisperx` to avoid pin collisions — and runs as a subprocess via standalone `hf_runner.py` with pure-JSON stdout + dual stdout→stderr redirect, mirroring `nemo_runner.py`. cu128-torch-first, ffmpeg up-front decode for non-wav, graceful pre-flight skip when no venv. **(4)** the **model shortlist is `distil-large-v3.5` + `wav2vec2-large-960h` + `wav2vec2-conformer-large`** (criteria: locally runnable, Python wrapper, timed segments output). distil runs through the **existing faster-whisper engine** (CT2 id `distil-large-v3.5` → `distil-whisper/distil-large-v3.5-ct2`, probe-confirmed loadable); the two wav2vec2/Conformer models run through the new **`HFTransformersEngine`** (transformers ASR pipeline, `return_timestamps="word"` → full VTT + `_Words_*.json`), plus `hf:<model>` ad-hoc ids. New CLI flag `--hf-python` (auto-detects `./.venv-hf`); `hf_python` added to the sidecar config (non-secret). Additive only — **`schema_version` stays 1**, `render_markdown` + JSON sidecar byte-stable, core stays torch-free (heavy imports live only inside `run_hf` / the adapter). 287 tests pass, 2 skipped. **Live-validated on the RTX 5090 (2026-06-08):** Python 3.12 · torch 2.11.0+cu128 · transformers 5.10.2; both HF models smoke-tested + a full 4-engine integration run on the 6.8-min lecture completed clean — **distil-large-v3.5 WER 6.8% / RTFx 203× / 456 MB** (matches Turbo's 6.7% at 1.5× speed, 60% VRAM — the win), wav2vec2-large-960h WER 19.4% / RTFx 328× / 1.6 GB, wav2vec2-conformer-large WER 14.5% / RTFx 208× / 2.9 GB. **ZERO `run_hf` live bugs** (vs 4 for NeMo, 3 for WhisperX) — the NeMo-mirrored runner patterns held first try. Ready to merge.

- **2026-06-08 (post-v0.5 — deferred-items planning, NO code change)** — Recorded the analysis for the two remaining open items so it is not re-derived. **(1) Live-NIM validation** — unchanged activation sequence (full detail in `memory/validate-live-nim.md`): free **NGC** account → generate API key (`ngc.nvidia.com` → *Setup* → *Generate API Key*) → **local (preferred):** `docker login nvcr.io` (user `$oauthtoken`, password = the NGC key) → pull/run the Canary NIM image mapping gRPC (`-p 50051:50051 --gpus all`) → `python asr_bench.py --models large-v3-turbo,canary-nim --nim-url localhost:50051`; **remote (fallback):** reuse the same key as `--nim-api-key` with `--nim-url <host>:443 --nim-ssl` (no container). Success = a real `Canary (NIM)` WER/RTFx row, **not** `ALL CLIPS FAILED` / `LOAD FAILED`; then sanity-check the VTT cues + the `*` total-VRAM figure and delete the memory. All code paths have been implemented since 2026-05-31; the gate is purely a reachable server (the reference box has no container runtime). User leaning toward the local Docker Desktop route at work. **(2) PyInstaller binaries** — recorded the key scoping constraint: a PyInstaller bundle freezes **one** interpreter + its installed packages, so a frozen `asr-bench.exe` can only contain the **core faster-whisper engine** (`small`/`medium`/`large-v3`/`large-v3-turbo`/`distil-large-v3.5`) plus `compare` / `prepare-gold` / reporting. The WhisperX, NeMo, and HF engines run in **separate Python 3.12 venvs as subprocesses** (torch has no 3.14 wheels) and **cannot be bundled** — a frozen exe would still shell out to the `setup_*.ps1`-provisioned venvs + runner scripts sitting beside it. **Open decision (unmade, no spec/plan started): (A)** build a core-only binary (value = zero-Python-setup Whisper-variant benchmarking for non-technical faculty IT) **vs (B)** leave deferred (`pip install -e .` + the `asr-bench` console script already serves technical users, and a binary can't ship the GPU engines anyway). Honest lean is **B is defensible**; **A** only earns its keep if zero-setup distribution to non-Python users becomes a goal.

- **2026-10-25 (v0.6 — Phonon-2 engine, DESIGN ONLY, no code)** — Spec: `docs/superpowers/specs/2026-10-04-v0.6-phonon-engine-design.md`. Decisions: **(1)** add **Phonon-2 only** (Fermion Research; the user wants only that model). **(2)** **Both transports** (`http` server + `cli`), chosen over HTTP-only after finding the server's 32 MB request cap: `http` splits long clips client-side (~10-min pieces, cut at quiet points, timestamps re-offset); `cli` has no cap and reloads the model per clip (so its RTFx includes model load — flagged in the report). **(3)** Docker on the RTX 5090 box is acceptable for the CUDA image. **(4)** A **Transport parity ledger** + contract test records every http/cli difference (10 rows, 5 deliberate divergences) — the first use of the new parallel-implementations rule (Development workflow). **(5)** Corrected an early spec error: FLAC does not fit a ~50-min lecture under the 32 MB cap. Branched off `main`, independent of the unmerged `feat/mlx-wtm-consensus`. Not yet reviewed/approved by the user; no plan written.
- **2026-12-12 (PR #10)** — A static offline HTML report is written beside every markdown report by default (asr-bench-d001). Still CLI only: the page has no server and runs no benchmarks.
- **2026-12-13** — A run without `--models` now uses every model that fits the computer and is set up, instead of a fixed list, and a model that does not fit is skipped unless `--force` (asr-bench-d003). The install steps live only in `asr_setup.py`; an installed (not checkout) package builds its environments in `~/.asr-bench`.
- **2026-12-12** — `AGENTS.md` is the single agent guide (grimdex-d057). The former `CLAUDE.md` is kept as `oldclaude.mdold`, a frozen copy that agents do not load; this supersedes the 2026-06-07 mirror rule. The repo is public.
- **2026-12-23** — Built the rest of the hardware-aware design (Parakeet v3 and unified, MLX Whisper, Phonon, Cohere 2.0 and Nano, VibeVoice, Nemotron, the audio.cpp route, judging). Cohere went first at Kevin's request. Ran on an Apple M4 only.
