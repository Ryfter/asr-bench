"""Invariants that used to be prose in the handoff and then drifted.

e9013d3: PowerShell 5.1 reads a no-BOM file as Windows-1252, so a UTF-8 em
dash in setup_*.ps1 is parsed as a quote.
Runner scripts added in 040dc18 and bac6b62 have to stay in pyproject py-modules
or `pip install` cannot find them.
"""
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_ps1_scripts_are_pure_ascii():
    bad = []
    for path in sorted(ROOT.glob("*.ps1")):
        if any(byte >= 128 for byte in path.read_bytes()):
            bad.append(path.name)
    assert not bad, (
        f"{bad} contain bytes >= 128. PowerShell 5.1 reads a no-BOM file as "
        "Windows-1252; a UTF-8 em dash is parsed as a quote (e9013d3). "
        "Keep setup_*.ps1 pure ASCII."
    )


def test_runners_are_packaged():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    mods = set(data["tool"]["setuptools"]["py-modules"])
    missing = [path.name for path in sorted(ROOT.glob("*_runner.py")) if path.stem not in mods]
    assert not missing, (
        f"{missing} is not listed in pyproject.toml [tool.setuptools] py-modules. "
        "Add the module or `pip install` will not ship the runner (040dc18, bac6b62)."
    )
