"""Markdown table cells shared by the benchmark report and `compare`.

`_md_escape` landed in asr_bench for the headline table (cf18f77) and was not
applied to cue-density, hallucination, fused-rescore, or asr_compare rows.
A literal `|` in a clip or model name split those rows into extra columns.
"""
from __future__ import annotations

from typing import Iterable


def md_escape(text: object) -> str:
    """Escape a table cell. A literal `|` splits the row; a newline ends it."""
    return str(text).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def md_row(cells: Iterable[object]) -> str:
    """One Markdown table row. Every cell is escaped, including numeric ones."""
    return "| " + " | ".join(md_escape(cell) for cell in cells) + " |"
