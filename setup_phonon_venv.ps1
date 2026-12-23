# Creates the Phonon venv that asr-bench auto-detects (./.venv-phonon).
# The install steps are in asr_setup.py (same as: asr-bench setup phonon).
# Phonon runs on the processor on Windows, so there is no CUDA option.

py -3 "$PSScriptRoot\asr_setup.py" phonon
exit $LASTEXITCODE
