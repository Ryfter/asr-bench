# Computer Check and Comparable Results Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** asr-bench says which models fit this computer before downloading anything, and writes results that can be compared across computers.

**Architecture:** Four new flat modules (`machine_info`, `fit`, `asr_setup`, `run_record`), all standard library plus what core already has. Model requirements live in the `MODELS` registry. `asr_bench.main` calls the new modules; results fields are additive.

**Tech Stack:** Python 3.9+, pytest, ruff (F, E9).

**Spec:** `docs/superpowers/specs/2026-12-12-hardware-aware-models-design.md`, step 1 of "Order of work" only. No new models in this plan.

## Global Constraints

- Core stays free of torch and gains **no new dependencies**.
- Results files stay `schema_version` 1; new fields are additive.
- A results file records **no host name or user name**.
- The check downloads nothing and installs nothing. A run never installs anything.
- "Might fit" band: 20%. Apple silicon: 70% of RAM counts as GPU memory. All sizes are GiB.
- `*.ps1` stays pure ASCII. Every new top-level module is added to `pyproject.toml` `py-modules`.
- Tests never touch real hardware, the network or a real venv (`tests/conftest.py`).
- Branch `feat/hardware-check`, cut from `feat/v0.6-phonon`. Stage named paths only (`dist/` is untracked and not ours). Commit messages end with `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`.
- Test command: `.venv/bin/python -m pytest -p no:cacheprovider`. Lint: `ruff check --exclude dist`.

## Review Focus

1. NVIDIA card present, `nvidia-ml-py` not installed: the card is still found, and the check says how to enable it (Tasks 1, 4).
2. A probe fails or prints junk (`nvidia-smi` says `[N/A]`, `sysctl` missing): that field is unknown, and nothing is blocked because of it (Tasks 1, 2).
3. No requested model fits: exit code 2 with every reason, not an empty report (Task 5).
4. `--shareable` with an ad-hoc local model path, or a failure note containing a path: no path appears (Task 7).
5. An old results file compared with a new one: it works, and falls back to the corpus-path warning (Task 8).

---

### Task 1: Machine record

**Files:**
- Create: `machine_info.py`, `tests/test_machine_info.py`
- Modify: `pyproject.toml` (`py-modules`)

**Interfaces:**
- Produces:
  - `@dataclass MachineInfo(os: str, cpu: Optional[str], ram_bytes: Optional[int], gpu: Optional[str], vram_bytes: Optional[int], apple_silicon: bool, disk_free_bytes: Optional[int], label: Optional[str] = None, nvml: bool = False)`
  - `detect_machine(disk_path: Path, label: Optional[str] = None) -> MachineInfo`
  - `gpu_budget_bytes(m: MachineInfo) -> Optional[int]`: apple silicon `int(0.7 * ram_bytes)`, else `vram_bytes`
  - `machine_record(m) -> dict` with exactly the keys `label, os, cpu, ram_bytes, gpu, vram_bytes, apple_silicon`
  - `describe(m) -> str`, one line, e.g. `RTX 2070, 8.0 GiB GPU memory, 16 GiB RAM, Windows 11`

- [ ] **Step 1: Write failing tests**, patching `platform`, `subprocess.run` and `engines.base` probes:
  - `test_apple_budget_is_70_percent_of_ram`: 24 GiB RAM, apple → `int(0.7 * 24 * 2**30)`
  - `test_nvidia_smi_used_when_nvml_missing`: `nvidia-smi` prints `NVIDIA GeForce RTX 2070, 8192\n` → `vram_bytes == 8 * 2**30`, `nvml is False`
  - `test_junk_and_missing_tools_give_none`: `nvidia-smi` prints `[N/A], [N/A]`, `sysctl` raises `FileNotFoundError` → affected fields `None`, no exception
  - `test_record_has_no_host_or_user`: the key set equals the list above; `socket.gethostname()` and `getpass.getuser()` values appear nowhere in `json.dumps(record)`
- [ ] **Step 2: Run** `... pytest tests/test_machine_info.py` → FAIL (no module).
- [ ] **Step 3: Implement.** GPU: `engines.base.gpu_name()` / `gpu_total_and_free_bytes()` first, then `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits` (MiB, first line). CPU and RAM: macOS `sysctl -n machdep.cpu.brand_string` / `hw.memsize`; Linux `/proc/cpuinfo` and `os.sysconf`; Windows registry `ProcessorNameString` and `GlobalMemoryStatusEx` via `ctypes`. `os` is system plus release, never `platform.node()`.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat: record the machine asr-bench runs on`.

### Task 2: Requirements and fit verdicts

**Files:**
- Create: `fit.py`, `tests/test_fit.py`
- Modify: `asr_bench.py` (`MODELS`, `resolve_model_entry`), `pyproject.toml`

**Interfaces:**
- Consumes: `MachineInfo`, `gpu_budget_bytes`.
- Produces:
  - Registry key `needs`: `{"gpu_gib": float, "ram_gib": float, "download_gib": float, "cpu_ok": bool, "measured": str | None, "repos": [str]}`. `measured` names the machine behind `gpu_gib`; `None` means estimate. Optional on an entry: `untested: str` (the reason) and `needs["systems"]` (`windows | linux | darwin`; absent means all, which is every entry today).
  - `@dataclass Verdict(status: str, reason: str, basis: str)`; `status` in `fits | might_fit | wont_fit | untested | unknown`; `basis` in `measured | estimate | ""`
  - `evaluate(entry: dict, m: MachineInfo, device: str, cached: bool = False) -> Verdict`
  - `weights_cached(entry, cache_dir: Optional[Path] = None) -> bool`: every repo has `models--org--name/snapshots/` with content; cache dir from `HF_HUB_CACHE`, else `HF_HOME/hub`, else `~/.cache/huggingface/hub`

Values (`measured` is `"RTX 5090"` where marked \*, else `None`):

| id | gpu_gib | ram_gib | download_gib | cpu_ok | repo |
|---|---|---|---|---|---|
| small | 1.0 | 2 | 0.5 | yes | Systran/faster-whisper-small |
| medium | 2.3 | 5 | 1.5 | yes | Systran/faster-whisper-medium |
| large-v3 | 4.9 | 10 | 3.1 | yes | Systran/faster-whisper-large-v3 |
| large-v3-turbo | 2.5 | 6 | 1.6 | yes | mobiuslabsgmbh/faster-whisper-large-v3-turbo |
| distil-large-v3.5 | 2.5 | 6 | 1.5 | yes | distil-whisper/distil-large-v3.5-ct2 |
| wav2vec2-large-960h | 1.6\* | 4 | 1.3 | yes | its `hf_model` |
| wav2vec2-conformer-large | 2.9\* | 6 | 2.4 | yes | its `hf_model` |
| parakeet-tdt-0.6b-v2 | 8.3\* | 8 | 2.5 | yes | its `nemo_model` |
| canary-qwen-2.5b | 9.8\* | 16 | 5.0 | no | its `nemo_model` |

`<size>+whisperx` takes the base entry and adds 3.0 to `gpu_gib`, 4 to `ram_gib`, 0.4 to `download_gib`. `canary-nim` and ad-hoc ids have no `needs` → `unknown`.

Verdict rules, in order:
1. `untested` set → `untested`.
2. No `needs` → `unknown`; this system not in `needs["systems"]` → `wont_fit`.
3. Not cached, and free disk < `download_gib` → `wont_fit`.
4. `device == "cpu"` (or Apple silicon with engine faster-whisper, which has no Mac GPU support): if not `cpu_ok` → `wont_fit`; else compare `ram_gib` with RAM, basis `estimate`, reason says it runs on the processor.
5. Otherwise compare `gpu_gib` with `gpu_budget_bytes`.

Comparison of need against have: `need <= 0.8*have` → fits; `need > 1.2*have` → wont_fit; in between → fits if measured and `need <= have`, else might_fit. `have` unknown → `unknown`. Reason on a miss: `needs about X GiB of GPU memory, you have Y`.

*Call:* a measurement taken on another card can put a model in "might fit", not only an estimate, because peak memory varies with clip length (Parakeet 8.3 on an 8 GiB card).

- [ ] **Step 1: Write failing tests:**
  - `test_every_local_entry_has_needs`: all `MODELS` with `engine != "nim"`
  - `test_faster_whisper_repos_match_library`: `repos == [faster_whisper.utils._MODELS[fw_name]]`
  - `test_parakeet_on_8gib_is_might_fit`; `test_canary_on_8gib_is_wont_fit` (9.8 > 9.6, reason contains `needs about 9.8 GiB` and `you have 8.0`); `test_turbo_on_8gib_fits`
  - `test_mac_faster_whisper_judged_by_ram`: large-v3 on 8 GiB apple → `wont_fit`, reason mentions processor or RAM
  - `test_unknown_memory_is_unknown_not_wont_fit`
  - `test_low_disk_ignored_when_cached`; `test_unsupported_system_is_wont_fit`
  - `test_whisperx_adds_to_base`: turbo+whisperx `gpu_gib == 5.5`
  - `test_weights_cached_reads_hub_layout` (tmp_path)
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** full suite → PASS.
- [ ] **Step 5: Commit** `feat: model requirements and fit verdicts`.

### Task 3: One setup command

**Files:**
- Create: `asr_setup.py`, `tests/test_setup.py`
- Modify: `asr_bench.py` (dispatch `setup`), `setup_{whisperx,nemo,hf}_venv.ps1`, `tests/test_runner_contract.py` (the cuda-guard test), `pyproject.toml`, `README.md`

**Interfaces:**
- Produces:
  - `FAMILIES = ("whisperx", "nemo", "hf")`
  - `find_python312(system: str) -> List[str]`: `sys.executable` if running 3.12, else `["py", "-3.12"]` on Windows, `["python3.12"]` elsewhere; raises `RuntimeError` naming 3.12 if not found
  - `venv_python(root: Path, family: str, system: str) -> Path`
  - `setup_steps(family: str, system: str, cuda_index: str, root: Path, python: List[str]) -> List[List[str]]`
  - `setup_main(argv: List[str]) -> int`: `asr-bench setup <family> [--cuda-index cu128]`; stops at the first failing step and returns 1

Steps per family: create `.venv-<family>`; upgrade pip; install torch, torchvision, torchaudio (Windows/Linux: `--index-url https://download.pytorch.org/whl/<index>`, omitted for Windows `cpu`; macOS: no index); install `whisperx` | `nemo_toolkit[asr]` | `transformers>=4.40 soundfile`; when not macOS and index is not `cpu`, run `import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)`; print installed versions.

`asr_setup.py` imports only the standard library, so each `.ps1` becomes: `param([string]$CudaIndex = "cu128")`, `py -3.12 asr_setup.py <family> --cuda-index $CudaIndex`, `exit $LASTEXITCODE`, keeping its header comment and next-step hints.

- [ ] **Step 1: Write failing tests:** torch is installed before the family package (all three); Windows cu128 has the index URL and ends with the cuda check before the version print; macOS has neither; a failing step stops later ones (patched `subprocess.run`). Replace the old contract test with `test_setup_scripts_delegate_to_asr_setup`: each `.ps1` contains `asr_setup.py <family>` and `exit $LASTEXITCODE`, and `setup_steps(family, "Windows", "cu128", ...)` contains `torch.cuda.is_available()`.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat: asr-bench setup, one installer for every system`.

### Task 4: `asr-bench check`

**Files:**
- Modify: `fit.py`, `asr_bench.py` (dispatch), `README.md`
- Test: `tests/test_check_command.py`

**Interfaces:**
- Produces:
  - `is_set_up(engine: str, pythons: Dict[str, Optional[str]]) -> bool` where keys are engine names: faster-whisper True; nemo/hf need `pythons[engine]` or the `_default_*_python()` venv; whisperx also True when torch is importable
  - `check_lines(models: dict, m: MachineInfo, device: str) -> List[str]`
  - `check_main(argv) -> int`: `asr-bench check [--device auto|cuda|cpu] [--machine-label NAME]`; always 0

First line `describe(m)`. One line per non-nim registry model: display, `fits` / `might fit` / `won't fit` / `untested`, basis, then `download 1.6 GiB` or `downloaded`, or the reason when not `fits`. Add `not set up: asr-bench setup <family>` where needed. `auto` device: `cuda` when `engines.base._HAS_NVML` and a device exists (same rule as a run), else `cpu`. When `m.vram_bytes` and not `m.nvml`, print `NVIDIA GPU found but not enabled: pip install -e ".[gpu]"`.

- [ ] **Step 1: Write failing tests** with a fake 2070 machine: canary line contains `won't fit` and the reason; nemo lines contain `asr-bench setup nemo`; the NVML hint appears when `nvml=False`; `urllib.request.urlopen` and `subprocess.run` patched to raise are never hit by `check_lines`.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat: asr-bench check`.

### Task 5: Runs respect the verdicts

**Files:**
- Modify: `fit.py`, `asr_bench.py` (`main`: replace the NeMo/HF preflight blocks at about lines 1761-1785), `tests/conftest.py`, `README.md`
- Test: `tests/test_model_selection.py`

**Interfaces:**
- Produces:
  - `select_models(requested: Optional[List[str]], models: dict, m, device, pythons, force: bool) -> Tuple[List[str], List[dict]]`; skipped items are `{"model_id", "display", "verdict", "reason"}` with verdict `wont_fit | might_fit | untested | not_set_up`
  - `--force`, `--machine-label`
  - `conftest` autouse fixture: `machine_info.detect_machine` returns a roomy machine (64 GiB RAM, 32 GiB VRAM, free disk 500 GiB); `asr_bench` calls it as `machine_info.detect_machine(...)`

Rules: without `--models` (`requested is None`), candidates are all non-nim registry ids; keep those that are `fits` and set up. With `--models`, skip `wont_fit` unless `force`; `might_fit`, `untested` and `unknown` run, with a warning. A model not set up is skipped even with `--force`. The NeMo and HF warnings keep their current wording and now name `asr-bench setup <family>`. `--smoke` still sets `small,large-v3-turbo`. After selection and before the first engine, print `Weights to download: X GiB (names)` when any selected model is not cached.

- [ ] **Step 1: Write failing tests:** default keeps only fitting and set-up ids; explicit canary on 8 GiB is skipped with its reason and kept with `force`; not set up stays skipped with `force`; `main` with only a too-large model returns 2, prints the reason and writes no report; the download line is printed before the fake engine runs.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** full suite → PASS.
- [ ] **Step 5: Commit** `feat: skip models that do not fit, with --force`.

### Task 6: Machine, audio and runtime in results

**Files:**
- Create: `run_record.py`, `tests/test_run_record.py`
- Modify: `asr_bench.py` (`build_results_document`, `main`), `pyproject.toml`, `tests/test_results_json.py`

**Interfaces:**
- Produces:
  - `audio_digests(pairs) -> Dict[str, str]`: audio file name → sha256 of its bytes, read in 1 MiB chunks
  - `audio_fingerprint(digests) -> str`: sha256 of the sorted digests, so names and folders do not matter
  - `runtime_info(engine: str, compute_type: str, python: Optional[str]) -> dict` → `{"name", "version", "compression"}`. Versions from `importlib.metadata` (faster-whisper) or by running the venv python for `transformers` / `nemo_toolkit` / `whisperx`; any failure → `version: None`. `compression` is `compute_type` for faster-whisper and whisperx, else `None`.
  - `build_results_document(..., machine: Optional[dict] = None, skipped: Optional[list] = None, fingerprint: Optional[str] = None, runtimes: Optional[Dict[str, dict]] = None)` adds `run.machine`, `run.skipped`, `run.audio_fingerprint`, `models[].runtime`

- [ ] **Step 1: Write failing tests:** the same two files renamed and moved give the same fingerprint, a changed byte does not; a missing venv python gives `version None`; the document carries all four fields with `schema_version == 1`; called without them it still builds.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement** (fingerprint only when `--json`). **Step 4: Run** full suite → PASS.
- [ ] **Step 5: Commit** `feat: results record machine, audio and runtime`.

### Task 7: `--shareable`

**Files:**
- Modify: `run_record.py`, `asr_bench.py`, `README.md`
- Test: `tests/test_shareable.py`

**Interfaces:**
- Produces: `shareable_copy(document: dict, digests: Dict[str, str]) -> dict`; `--shareable` writes `<results stem>.shareable.json` beside the results file (error with exit 2 if combined with `--no-json`).

Build it from an **allowlist**, never by deleting keys:
- top: `schema_version, generated_at, run, models`
- run: `device, compute_type, reference_quality, clips_count, total_audio_sec, vram_tracking, audio_fingerprint, machine, skipped`, and `config` limited to `device, compute_type, beam_size, vad_filter, batch_size`
- model: `model_id, display, engine, params, developer, disk_bytes, load_sec, vram_is_total, aggregates, runtime, clips`
- clip: `audio` replaced by `clip-<first 8 of its digest>`, plus `audio_sec, transcribe_sec, rtfx, vram_peak_bytes, wer, mer, wil, cer, hits, substitutions, deletions, insertions, cue_count, num_speakers, der, repeat_coverage, compression_ratio, hallucination_suspect`

A `model_id` of the form `<prefix>:<name>` whose name starts with `/`, `~`, `.` or a drive letter, or contains `\`, becomes `<prefix>:local-model` (also in `display` and `skipped`).

- [ ] **Step 1: Write failing test** with a document whose corpus, report path, command, notes, clip names, transcripts, speaker segments, `vtt_path`, config python paths and an `hf:/Users/someone/model` id all contain the marker `SECRET`: `"SECRET" not in json.dumps(shareable_copy(...))`, and the copy still loads with `asr_compare.load_results_json`.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat: --shareable results without transcripts or paths`.

### Task 8: One column per machine

**Files:**
- Modify: `asr_compare.py`, `README.md`
- Test: `tests/test_compare.py`

**Interfaces:**
- Consumes: `run.machine`, `run.skipped`, `run.audio_fingerprint`.

Behavior:
- Column label: machine `label`, else `gpu`, else `cpu`, else the file stem; duplicates get ` (stem)`.
- Without `--delta`, two files from different machine records use the matrix view.
- When machines differ, no `device`, `compute_type` or `batch_size` warnings.
- Both fingerprints present: warn `test audio differs` only when unequal, and never warn about the corpus path. Either missing: today's corpus warning.
- A model in a run's `skipped` shows `won't fit` / `might fit, not run` / `untested` / `not set up` instead of `—`. A model skipped in every run still gets a row.
- Per-clip keys use the clip name as today (shareable names match across machines).
- A document with no `corpus` renders its header as `audio <first 8 of fingerprint>`.

- [ ] **Step 1: Write failing tests**, one per bullet, plus `test_old_and_new_results_compare` (one document without any of the new fields).
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** full suite and `ruff check --exclude dist` → PASS.
- [ ] **Step 5: Commit** `feat: compare shows one column per machine`.

### Task 9: Real run on the Mac and hand-over

**Files:** Modify `AGENTS.md` (status, workflows, test count), `docs/superpowers/specs/2026-12-12-hardware-aware-models-design.md` (status; the "might fit" call).

- [ ] **Step 1:** `.venv/bin/python asr_bench.py check --machine-label "Mac M4"` → names the M4 and 24 GiB; nothing is downloaded.
- [ ] **Step 2:** Make a short clip with `say` and its `.txt` in the scratchpad; run with `--models small --shareable`; then `compare` the result with a copy given another machine label → two columns. Confirm the shareable file holds no path or transcript.
- [ ] **Step 3:** Record in `AGENTS.md` what was and was not validated: Windows, CUDA and the `setup` command on real hardware are still untested. List the commands for the 5090, 4090 and 2070.
- [ ] **Step 4: Commit** `docs: computer check and comparable results`, push the branch, open a pull request.
