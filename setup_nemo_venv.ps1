# Creates the NeMo venv that asr-bench auto-detects (./.venv-nemo).
# NVIDIA NeMo needs PyTorch, which has no Python 3.14 wheels -- so this venv uses
# 3.12. NeMo also has aggressive dependency pins (numpy>=2.0, transformers,
# lightning) that can collide with WhisperX/pyannote, so it gets its OWN venv --
# do NOT share with .venv-whisperx.
#
# The install steps are in asr_setup.py (same as: asr-bench setup nemo).
#
# Usage:  ./setup_nemo_venv.ps1                 # default CUDA build (cu128)
#         ./setup_nemo_venv.ps1 -CudaIndex cpu  # CPU-only torch (no GPU bench)
#         ./setup_nemo_venv.ps1 -CudaIndex cu124 # older CUDA toolkit
#
# Why -CudaIndex: a bare `pip install nemo_toolkit[asr]` pulls PyTorch from PyPI,
# which on Windows is the CPU-ONLY wheel -- torch.cuda.is_available() comes back
# False and every run silently falls back to CPU. We install the CUDA build from
# PyTorch's own index FIRST so NeMo then sees torch already satisfied. cu128 has
# Blackwell (RTX 50xx / sm_120) support; use cu124 for older toolkits, or cpu to
# skip CUDA.
param(
    [string]$CudaIndex = "cu128"
)

py -3.12 "$PSScriptRoot\asr_setup.py" nemo --cuda-index $CudaIndex
if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host "Next: python asr_bench.py --models large-v3-turbo,parakeet-tdt-0.6b-v2 --limit 1"
}
exit $LASTEXITCODE
