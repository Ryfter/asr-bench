"""Self-contained offline HTML benchmark report with a local-vs-cloud cost calculator.

No CDN dependencies — safe to open via file://. Consumed from asr_bench.main() when
--html is enabled (default on); pure-Python unit tests import the helpers directly."""

from __future__ import annotations

import html
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Collection, Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from engines.base import ModelResult

# Editable reference defaults surfaced in the HTML UI (not live quotes).
DEFAULT_AUDIO_MIN_PER_MONTH = 600.0
DEFAULT_CLOUD_USD_PER_AUDIO_MIN = 0.024
DEFAULT_SYSTEM_GPU_WATTS = 300.0
DEFAULT_USD_PER_KWH = 0.15


def pick_hardware_winner(results: List["ModelResult"]) -> Optional["ModelResult"]:
    """Best accuracy on this run, then speed (median RTFx), then lower peak VRAM.

    Only models that completed the most clips compete: a model that failed the
    hard clip would otherwise win on the easy ones."""
    most_clips = max((len(r.clips) for r in results), default=0)
    candidates = [
        r for r in results
        if r.clips and len(r.clips) == most_clips and not (isinstance(r.avg_wer, float) and math.isnan(r.avg_wer))
    ]
    if not candidates:
        return None

    def sort_key(r: "ModelResult") -> tuple:
        vram = r.peak_vram_bytes if r.peak_vram_bytes is not None else 10**15
        return (r.avg_wer, -r.median_rtfx, vram)

    return min(candidates, key=sort_key)


def monthly_local_wall_minutes(audio_min_per_month: float, aggregate_rtfx: float) -> float:
    """Wall-clock minutes to process *audio_min_per_month* of audio at aggregate RTFx."""
    if audio_min_per_month <= 0:
        return 0.0
    if aggregate_rtfx <= 0:
        return float("inf")
    return audio_min_per_month / aggregate_rtfx


def monthly_local_electricity_usd(
    audio_min_per_month: float,
    aggregate_rtfx: float,
    watts: float,
    usd_per_kwh: float,
) -> float:
    wall_min = monthly_local_wall_minutes(audio_min_per_month, aggregate_rtfx)
    if not math.isfinite(wall_min):
        return float("inf")
    kwh = (watts / 1000.0) * (wall_min / 60.0)
    return kwh * usd_per_kwh


def monthly_cloud_usd(audio_min_per_month: float, cloud_usd_per_audio_min: float) -> float:
    return max(0.0, audio_min_per_month) * max(0.0, cloud_usd_per_audio_min)


def monthly_savings_usd(cloud: float, local_electricity: float) -> float:
    if not math.isfinite(cloud) or not math.isfinite(local_electricity):
        return float("nan")
    return cloud - local_electricity


def model_rows_for_calculator(results: List["ModelResult"]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for r in results:
        if not r.clips:
            continue
        rtfx = r.aggregate_rtfx
        rows.append({
            "model_id": r.model_id,
            "display": r.display,
            "aggregate_rtfx": rtfx,
            "median_rtfx": r.median_rtfx,
            "avg_wer": r.avg_wer,
        })
    return rows


def render_html_report(
    results: List["ModelResult"],
    *,
    corpus_path: Path,
    gold_label: str,
    device: str,
    compute_type: str,
    markdown_report_path: Optional[Path] = None,
    generated_at: Optional[str] = None,
    hosted_model_ids: Collection[str] = (),
) -> str:
    """Return a complete HTML document string.

    *hosted_model_ids* ran on someone else's hardware, so they are listed in the
    headline table but left out of the winner card and the local-cost calculator."""
    from asr_bench import _fmt_pct, _vram_cell

    if generated_at is None:
        generated_at = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")

    local_results = [r for r in results if r.model_id not in hosted_model_ids]
    winner = pick_hardware_winner(local_results)
    calc_models = model_rows_for_calculator(local_results)
    # "<" is escaped so no model name can close the surrounding <script> element.
    models_json = json.dumps(calc_models, ensure_ascii=False).replace("<", "\\u003c")

    fullest = max(results, key=lambda r: len(r.clips), default=None)
    clip_count = len(fullest.clips) if fullest else 0
    total_audio_min = (fullest.total_audio_sec / 60.0) if fullest else 0.0

    def esc(s: object) -> str:
        return html.escape(str(s), quote=True)

    winner_block = ""
    if winner is not None:
        winner_block = f"""
        <section class="card winner" id="hardware-winner">
          <h2>My Local Stack / Hardware Winner</h2>
          <p class="lead"><strong>{esc(winner.display)}</strong> (<code>{esc(winner.model_id)}</code>)</p>
          <dl class="metrics-grid">
            <div><dt>Overall WER%</dt><dd>{esc(_fmt_pct(winner.avg_wer))}</dd></div>
            <div><dt>CER%</dt><dd>{esc(_fmt_pct(winner.avg_cer))}</dd></div>
            <div><dt>MER%</dt><dd>{esc(_fmt_pct(winner.avg_mer))}</dd></div>
            <div><dt>WIL%</dt><dd>{esc(_fmt_pct(winner.avg_wil))}</dd></div>
            <div><dt>RTFx (aggregate)</dt><dd>{esc(f"{winner.aggregate_rtfx:.2f}×")}</dd></div>
            <div><dt>RTFx (median)</dt><dd>{esc(f"{winner.median_rtfx:.2f}×")}</dd></div>
            <div><dt>Wall clock (this run)</dt><dd>{esc(f"{winner.total_transcribe_sec:.1f}s")}</dd></div>
            <div><dt>Peak VRAM</dt><dd>{esc(_vram_cell(winner.peak_vram_bytes, winner.vram_is_total))}</dd></div>
          </dl>
          <p class="hint">Winner = lowest WER on this corpus, then higher median RTFx, then lower peak VRAM.
          Compare engines on your own audio — proxy references measure relative divergence, not absolute accuracy.</p>
        </section>
        """

    headline_rows = []
    for r in results:
        if not r.clips:
            continue
        headline_rows.append(
            "<tr>"
            f"<td>{esc(r.display)}</td>"
            f"<td>{esc(_fmt_pct(r.avg_wer))}</td>"
            f"<td>{esc(_fmt_pct(r.avg_cer))}</td>"
            f"<td>{esc(_fmt_pct(r.avg_mer))}</td>"
            f"<td>{esc(_fmt_pct(r.avg_wil))}</td>"
            f"<td>{esc(f'{r.aggregate_rtfx:.2f}×')}</td>"
            f"<td>{esc(f'{r.median_rtfx:.2f}×')}</td>"
            f"<td>{esc(f'{r.total_transcribe_sec:.1f}s')}</td>"
            f"<td>{esc(_vram_cell(r.peak_vram_bytes, r.vram_is_total))}</td>"
            "</tr>"
        )

    # gold_label is written for markdown; render its **bold** spans as <strong>.
    gold_html = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", esc(gold_label))

    hosted_note = ""
    if len(local_results) < len(results):
        hosted_note = ('<p class="hint">Hosted endpoints are not listed here: '
                       "they do not run on your hardware.</p>")

    md_note = ""
    if markdown_report_path is not None:
        md_note = f"<p>Markdown companion: <code>{esc(markdown_report_path)}</code></p>"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ASR Benchmark Report</title>
  <style>
    :root {{
      --bg: #0f1419;
      --panel: #1a2332;
      --text: #e7ecf3;
      --muted: #9aa8b8;
      --accent: #3d9eff;
      --win: #3dd68c;
      --border: #2a3544;
    }}
  body {{
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      margin: 0;
      line-height: 1.5;
    }}
    main {{ max-width: 1100px; margin: 0 auto; padding: 1.5rem 1.25rem 3rem; }}
    h1 {{ font-size: 1.6rem; margin-bottom: 0.25rem; }}
    h2 {{ font-size: 1.15rem; margin-top: 0; }}
    .meta {{ color: var(--muted); font-size: 0.92rem; margin-bottom: 1.25rem; }}
    .card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 1.1rem 1.25rem;
      margin-bottom: 1.25rem;
    }}
    .winner {{ border-color: var(--win); }}
    .lead {{ font-size: 1.05rem; margin: 0.35rem 0 0.75rem; }}
    .hint {{ color: var(--muted); font-size: 0.88rem; margin: 0.75rem 0 0; }}
    .metrics-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(140px, 1fr));
      gap: 0.65rem 1rem;
      margin: 0;
    }}
    .metrics-grid div {{ margin: 0; }}
    .metrics-grid dt {{ font-size: 0.78rem; color: var(--muted); margin: 0; }}
    .metrics-grid dd {{ font-size: 1rem; font-weight: 600; margin: 0.15rem 0 0; }}
    label {{ display: block; font-size: 0.85rem; color: var(--muted); margin-bottom: 0.25rem; }}
    input[type="number"] {{
      width: 100%;
      box-sizing: border-box;
      background: var(--bg);
      border: 1px solid var(--border);
      color: var(--text);
      border-radius: 6px;
      padding: 0.45rem 0.5rem;
      font-size: 1rem;
    }}
    .assumptions {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
      gap: 0.75rem 1rem;
      margin-bottom: 1rem;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.88rem;
    }}
    th, td {{
      border-bottom: 1px solid var(--border);
      padding: 0.45rem 0.5rem;
      text-align: left;
    }}
    th {{ color: var(--muted); font-weight: 600; }}
    td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    .savings-pos {{ color: var(--win); }}
    .assumption-note {{ font-size: 0.85rem; color: var(--muted); margin-top: 0.5rem; }}
    code {{ font-size: 0.88em; }}
  </style>
</head>
<body>
<main>
  <h1>ASR Benchmark Results</h1>
  <div class="meta">
    <p><strong>Generated:</strong> {esc(generated_at)}</p>
    <p><strong>Corpus:</strong> <code>{esc(corpus_path)}</code></p>
    <p><strong>Reference quality:</strong> {gold_html}</p>
    <p><strong>Device / compute:</strong> {esc(device)} / {esc(compute_type)}</p>
    <p><strong>Clips in this run:</strong> {clip_count} ({total_audio_min:.1f} min audio total)</p>
    {md_note}
  </div>

  {winner_block}

  <section class="card" id="cost-calculator">
    <h2>Monthly Local vs Cloud Cost Calculator</h2>
    <p class="hint">Uses <strong>this run's measured aggregate RTFx</strong> per model. Cloud rate, wattage, and $/kWh are
    editable <em>reference assumptions</em> — not live vendor quotes. Hardware purchase cost is not included.</p>
    {hosted_note}
    <div class="assumptions">
      <div>
        <label for="audioMinMonth">Audio minutes / month</label>
        <input type="number" id="audioMinMonth" min="0" step="10" value="{DEFAULT_AUDIO_MIN_PER_MONTH}">
      </div>
      <div>
        <label for="cloudPerMin">Cloud ASR ($ / audio minute)</label>
        <input type="number" id="cloudPerMin" min="0" step="0.001" value="{DEFAULT_CLOUD_USD_PER_AUDIO_MIN}">
      </div>
      <div>
        <label for="watts">System + GPU power (watts)</label>
        <input type="number" id="watts" min="0" step="10" value="{DEFAULT_SYSTEM_GPU_WATTS}">
      </div>
      <div>
        <label for="kwhPrice">Electricity ($ / kWh)</label>
        <input type="number" id="kwhPrice" min="0" step="0.01" value="{DEFAULT_USD_PER_KWH}">
      </div>
    </div>
    <div style="overflow-x:auto">
      <table id="costTable">
        <thead>
          <tr>
            <th>Model</th>
            <th class="num">RTFx</th>
            <th class="num">Local wall min/mo</th>
            <th class="num">Local elec $/mo</th>
            <th class="num">Cloud $/mo</th>
            <th class="num">Savings $/mo</th>
            <th class="num">Savings $/yr</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
    <p class="assumption-note" id="calcSummary"></p>
  </section>

  <section class="card">
    <h2>Headline (this run)</h2>
    <div style="overflow-x:auto">
    <table>
      <thead>
        <tr>
          <th>Model</th><th>WER%</th><th>CER%</th><th>MER%</th><th>WIL%</th>
          <th>RTFx</th><th>RTFx (med)</th><th>Wall</th><th>Peak VRAM</th>
        </tr>
      </thead>
      <tbody>
        {"".join(headline_rows) if headline_rows else "<tr><td colspan='9'>No results</td></tr>"}
      </tbody>
    </table>
    </div>
  </section>
</main>
<script>
(function() {{
  const MODELS = {models_json};

  function esc(s) {{
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }}

  function fmtUsd(n) {{
    if (!Number.isFinite(n)) return "—";
    return "$" + n.toFixed(2);
  }}
  function fmtNum(n, digits) {{
    if (!Number.isFinite(n)) return "—";
    return n.toFixed(digits);
  }}

  function recalc() {{
    const audioMin = parseFloat(document.getElementById("audioMinMonth").value) || 0;
    const cloudPerMin = parseFloat(document.getElementById("cloudPerMin").value) || 0;
    const watts = parseFloat(document.getElementById("watts").value) || 0;
    const kwhPrice = parseFloat(document.getElementById("kwhPrice").value) || 0;
    const cloudMo = audioMin * cloudPerMin;
    const tbody = document.querySelector("#costTable tbody");
    tbody.innerHTML = "";
    let bestSavings = -Infinity;
    let bestName = "";
    MODELS.forEach(function(m) {{
      const rtfx = m.aggregate_rtfx;
      const wallMin = rtfx > 0 ? audioMin / rtfx : Infinity;
      const kwh = (watts / 1000) * (wallMin / 60);
      const elec = kwh * kwhPrice;
      const savings = cloudMo - elec;
      if (Number.isFinite(savings) && savings > bestSavings) {{
        bestSavings = savings;
        bestName = m.display;
      }}
      const tr = document.createElement("tr");
      const saveClass = savings > 0 ? "savings-pos" : "";
      tr.innerHTML =
        "<td>" + esc(m.display) + "</td>" +
        '<td class="num">' + fmtNum(rtfx, 2) + "×</td>" +
        '<td class="num">' + fmtNum(wallMin, 1) + "</td>" +
        '<td class="num">' + fmtUsd(elec) + "</td>" +
        '<td class="num">' + fmtUsd(cloudMo) + "</td>" +
        '<td class="num ' + saveClass + '">' + fmtUsd(savings) + "</td>" +
        '<td class="num ' + saveClass + '">' + fmtUsd(savings * 12) + "</td>";
      tbody.appendChild(tr);
    }});
    const summary = document.getElementById("calcSummary");
    if (bestName && bestSavings <= 0) {{
      summary.textContent = "At these assumptions, cloud is cheaper than (or equal to) local electricity for every model.";
    }} else if (bestName) {{
      summary.textContent = "At these assumptions, " + bestName + " shows the largest monthly savings vs cloud (" +
        fmtUsd(bestSavings) + "/mo, " + fmtUsd(bestSavings * 12) + "/yr) — electricity only.";
    }} else {{
      summary.textContent = "";
    }}
  }}

  ["audioMinMonth", "cloudPerMin", "watts", "kwhPrice"].forEach(function(id) {{
    document.getElementById(id).addEventListener("input", recalc);
  }});
  recalc();
}})();
</script>
</body>
</html>
"""


def write_html_report(html: str, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path
