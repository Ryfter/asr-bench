# New models and hardware-aware recommendations (design)

**Status:** approved by Kevin 2026-12-12 (asr-bench-d003). Step 1 of "Order of work" is built (not yet tried on Windows or CUDA); the rest is not.
**Supersedes:** the model choice in `2026-10-04-v0.6-phonon-engine-design.md` (Phonon-2). Its transport design still applies, with the changes in "Phonon" below.

## Intent

Help **an individual** find out which speech recognition model to run on **their own computer**. It should say what will run before anything large is downloaded, measure on their audio, tell them whether the numbers are good for that hardware, and recommend.

Kevin will demonstrate the range on four machines:

| Machine | Memory that matters |
|---|---|
| Desktop, RTX 5090 | 32 GB VRAM |
| Work desktop, RTX 4090 | 24 GB VRAM |
| Mac, Apple M4 | 24 GB shared |
| Older laptop, RTX 2070 | 8 GB VRAM |

## Goals

1. A check of the computer that marks each model **fits**, **might fit** or **won't fit**, with the reason, and downloads nothing.
2. Add the latest models (list below).
3. After a run, say whether the results are good for this hardware, and recommend.
4. Results from different machines can be compared side by side.

## Non-goals

- A graphical app or a no-Python installer. The command line stays.
- Depending on `audio.cpp` or any other application. asr-bench stands alone.
- Cloud-only models (for example Voxtral Transcribe 3, for which no open weights were found).
- Granite Speech, Qwen3-ASR and live-microphone streaming. Possible later.

## Anti-goals

- Recommending a model that then fails to run on that computer.
- Presenting an estimate, or an untested model, as measured.
- A shared results file that leaks a name, a file path or lecture speech.

## Approaches

| Approach | Gain | Cost |
|---|---|---|
| A. Each model through its maker's own Python package | Closest to the makers' results | Several heavy installs; the largest models do not fit smaller machines |
| B. `audio.cpp` for everything | One install, one engine | Missing some wanted models; young project; asr-bench would depend on it |
| C. Mix: `audio.cpp` for the large models | Large models on small machines | `audio.cpp` becomes required for headline features |

Claude recommended C. **Kevin chose a stand-alone tool with `audio.cpp` as a side use:** A is the core, and `audio.cpp` is an optional extra route that nothing depends on.

## Models to add

"Untested" means the report and the check say so, and ask for feedback.

| Model | How it runs (core) | Notes |
|---|---|---|
| [Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | Existing NeMo engine | CC-BY-4.0, 25 European languages |
| [Parakeet unified en 0.6B](https://huggingface.co/nvidia/parakeet-unified-en-0.6b) | Existing NeMo engine | NVIDIA Open Model License; timestamps not stated |
| [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) and [Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | New transformers runner | Apache 2.0; needs transformers 5.27+, Python 3.11+ |
| [Phonon-2.5](https://huggingface.co/FermionResearch/Phonon-2.5) | Fermion's package | CC-BY-4.0; Apple GPU on Mac, CPU elsewhere |
| [Phonon-Nano](https://huggingface.co/FermionResearch/Phonon-Nano) | Fermion's package | Fermion Community License (limits large organizations, accepted by Kevin). Mac only unless the Phonon SDK is granted |
| [VibeVoice-ASR](https://huggingface.co/microsoft/VibeVoice-ASR) | New runner | MIT, about 9B parameters, speakers and timestamps, up to 60 minutes |
| [Nemotron 3.5 Transcribe](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B) | New runner | **Untested: built for an 80 GB H100.** Feedback from anyone who can run it is wanted |
| Whisper Large V3 Turbo, MLX | Engine from `feat/mlx-wtm-consensus` | Claude's addition: the current Whisper engine uses only the CPU on a Mac |

### Phonon

The 2026-10-04 design stays (two transports, client-side splitting, parity ledger) with these changes: the model is Phonon-2.5, plus Phonon-Nano; there is no assumption of a CUDA container on the 5090, because 2.5 runs on the CPU there; and the server's size limit, response format and port must be re-checked against the current package before building. Both use a `.venv-phonon` of their own.

### audio.cpp side route

- [audio.cpp](https://github.com/0xShug0/audio.cpp) (Apache-2.0) is installed by the user. asr-bench never installs or bundles it.
- Enabled by `--audiocpp <path to audiocpp_cli>` and a model file the user downloaded. A model is selected as `<id>@audiocpp`.
- Only for models in this design that audio.cpp lists: VibeVoice-ASR, Nemotron 3.5 Transcribe, Cohere 2.0, Parakeet v3. It lists Phonon-2 but not 2.5 or Nano.
- Its results are a **separate row**, labeled with the runtime and compression level, because a compressed port can score differently.
- Its Nemotron claim (under 7 GB VRAM with CPU offload) is unverified. It is likely the only way to try Nemotron on these four machines.

## The computer check

`asr-bench check` reads the operating system, processor, RAM, GPU, VRAM and free disk. It prints one line per model:

```
Whisper Large V3 Turbo   fits        measured        download 1.6 GB
VibeVoice-ASR            won't fit   estimate        needs about 18 GB of GPU memory, you have 8
Nemotron 3.5 Transcribe  untested    needs an H100   feedback wanted
```

- Each model's needs live in one place, the `MODELS` registry: minimum GPU memory, RAM, disk, supported systems, and whether each figure is **measured** (with the machine) or an **estimate**.
- "Might fit" covers figures within 20% of what the computer has: estimates, and also a measurement that is just over, because peak memory varies with clip length. *(Claude's call.)*
- On Apple silicon, 70% of RAM counts as GPU memory until measured otherwise. *(Claude's call.)*
- A run without `--models` uses the models that fit **and are already set up**. It never installs anything by itself, and prints the total size before downloading any weights. *(Claude's call.)*
- A model that won't fit is skipped with its reason. `--force` runs it anyway. *(Claude's call.)*
- Setup is one Python command, `asr-bench setup <family>`, for Windows, Mac and Linux. The existing `.ps1` scripts call it, so there is one source. *(Claude's call.)*

## Judging the numbers

After a run the report adds a "What this means for your computer" section.

- **Speed in plain terms:** how long a 50-minute recording would take.
- **Is this normal?** Compare each model's speed and memory with a stored measurement from the same class of hardware, kept in a file in the repo. Under half the expected speed warns of a likely setup problem, such as a GPU model running on the CPU. With no stored measurement, say "nothing to compare with yet".
- **Accuracy:** rank the models against each other on this audio. Give an absolute rating only with a hand-corrected reference: under 5% WER very good, under 10% usable with light correction, otherwise needs heavy correction. With a proxy reference, say the numbers only compare models. *(Thresholds are Claude's call.)*
- **Recommendation:** most accurate, fastest and lightest, among models that completed every clip. Lightest is omitted where GPU memory is not measured, as on the Mac.

The store starts with the 5090 measurements already recorded in `AGENTS.md`. Runs on the four machines fill in the rest and replace estimates.

## Speaker labels

Models that label speakers (VibeVoice-ASR, Nemotron) reuse the speaker captions and the DER scoring that WhisperX already has. *(Claude's call.)*

## Comparing machines

- Each results file records the machine: operating system, processor, RAM, GPU, VRAM, and each model's runtime version and compression level. It records **no host name or user name**. `--machine-label "2070 laptop"` names it.
- It records the models that were skipped, with reasons, so the grid can say "won't fit" instead of leaving a blank.
- It records a fingerprint of the test audio. `compare` warns when fingerprints differ, not when folder paths do.
- `compare` shows one column per machine.
- `--shareable` writes a copy without transcripts or file paths, for showing others. *(Claude's call.)*
- **Shared test recording:** one talk Kevin records, or one licensed for sharing, with a hand-corrected reference. It is copied to each machine and never committed. Lectures can still be tested privately.

## Constraints

- Core stays free of torch; each heavy family keeps its own environment.
- Results files stay `schema_version` 1; new fields are additive.
- Changes to parallel implementations are mirrored or recorded (the parity ledger rule).
- CI (`pytest`, `ruff`) stays green. Tests use fake runners, so a model is **live-validated** only after a real run on named hardware.

## Order of work

Each step gets its own plan and can ship alone.

1. **Machine record, requirements, `check`, comparable results.** No new models, so all four machines can be measured right away.
2. Parakeet v3 and unified; MLX Whisper from the existing branch.
3. Phonon-2.5 and Phonon-Nano.
4. Cohere Transcribe 2.0 and Nano.
5. VibeVoice-ASR, then the `audio.cpp` side route, starting with a throwaway test on the Mac.
6. Nemotron 3.5 Transcribe, untested.
7. "Judging the numbers", using the measurements collected since step 1.

## Unknowns to settle before building the step that needs them

| Step | Unknown |
|---|---|
| 3 | Whether Phonon-2.5 keeps the old server limits and response format; whether Nano needs the SDK on Windows |
| 4 | Whether Cohere's weights require accepting terms; real memory use on 8 GB |
| 5 | Whether VibeVoice runs natively on Windows without NVIDIA's container, or on a Mac at all; its real memory use; audio.cpp's output format |
| 6 | Whether any route runs Nemotron on 32 GB or less |

If a native route cannot work on a machine, the check says so. It does not quietly switch to `audio.cpp`.

## Left to the builder

Module layout, which environments the new runners share, exact column layout, the hardware classes used for "Is this normal?", and how runtime versions are read.
