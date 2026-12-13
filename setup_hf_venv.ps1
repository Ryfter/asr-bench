# Creates the HF-transformers venv that asr-bench auto-detects (./.venv-hf).
# wav2vec2 / Conformer need PyTorch + transformers, which have no Python 3.14
# wheels -- so this venv uses 3.12. Kept separate from .venv-nemo / .venv-whisperx
# to avoid dependency-pin collisions.
#
# The install steps are in asr_setup.py (same as: asr-bench setup hf).
#
# Usage:  ./setup_hf_venv.ps1                 # default CUDA build (cu128)
#         ./setup_hf_venv.ps1 -CudaIndex cpu  # CPU-only torch (no GPU bench)
#         ./setup_hf_venv.ps1 -CudaIndex cu124 # older CUDA toolkit
#
# Why -CudaIndex: a bare `pip install torch` on Windows pulls the CPU-only wheel,
# so torch.cuda.is_available() comes back False and every run silently falls back
# to CPU. We install the CUDA build from PyTorch's own index FIRST. cu128 has
# Blackwell (RTX 50xx / sm_120) support; use cu124 for older toolkits, or cpu.
param(
    [string]$CudaIndex = "cu128"
)

py -3.12 "$PSScriptRoot\asr_setup.py" hf --cuda-index $CudaIndex
if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host "Next: python asr_bench.py --models large-v3-turbo,wav2vec2-large-960h --limit 1"
}
exit $LASTEXITCODE
