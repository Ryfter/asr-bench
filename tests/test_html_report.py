import json
import shutil
import subprocess
from pathlib import Path

import pytest

import asr_bench
import asr_html_report


def _whisper_result(wer: float = 0.08, rtfx: float = 80.0, model_id: str = "large-v3-turbo"):
    clip = asr_bench.ClipResult(
        audio="lecture.mp4", audio_sec=120.0, transcribe_sec=120.0 / rtfx, rtfx=rtfx,
        vram_peak_bytes=200 * 1024**2, hypothesis="hi", reference_normalized="hi",
        hypothesis_normalized="hi", wer=wer, cue_count=10,
        reference_origin="unknown", reference_label="user-provided reference",
        mer=wer, wil=wer + 0.01, cer=wer * 0.5,
        hits=90, substitutions=5, deletions=3, insertions=2,
    )
    return asr_bench.ModelResult(
        model_id=model_id,
        display=f"Display {model_id}",
        fw_name=model_id, params="809M", developer="OpenAI",
        languages="en", notes="", disk_bytes=1600 * 1024**2, load_sec=1.0,
        engine="faster-whisper", clips=[clip],
    )


def test_pick_hardware_winner_prefers_lower_wer():
    fast = _whisper_result(wer=0.10, rtfx=200.0, model_id="small")
    accurate = _whisper_result(wer=0.06, rtfx=60.0, model_id="large-v3-turbo")
    assert asr_html_report.pick_hardware_winner([fast, accurate]).model_id == "large-v3-turbo"


def test_monthly_cost_math_matches_rtfx():
    # 600 min audio at 100× RTFx => 6 min wall => 300W => 0.03 kWh => $0.0045 @ $0.15/kWh
    wall = asr_html_report.monthly_local_wall_minutes(600.0, 100.0)
    assert abs(wall - 6.0) < 1e-9
    elec = asr_html_report.monthly_local_electricity_usd(600.0, 100.0, 300.0, 0.15)
    assert abs(elec - 0.0045) < 1e-6
    cloud = asr_html_report.monthly_cloud_usd(600.0, 0.024)
    assert abs(cloud - 14.4) < 1e-9
    assert abs(asr_html_report.monthly_savings_usd(cloud, elec) - (14.4 - 0.0045)) < 1e-6


def test_render_html_is_self_contained_and_has_calculator():
    html = asr_html_report.render_html_report(
        [_whisper_result(), _whisper_result(wer=0.12, model_id="small")],
        corpus_path=Path("/tmp/corpus"),
        gold_label="**proxy**",
        device="cuda",
        compute_type="float16",
    )
    assert "<!DOCTYPE html>" in html
    assert "Hardware Winner" in html
    assert "Monthly Local vs Cloud Cost Calculator" in html
    assert "large-v3-turbo" in html
    assert "cdn.jsdelivr" not in html.lower()
    assert "https://" not in html
    assert "aggregate_rtfx" in html
    assert "recalc" in html


def test_write_html_report_round_trip(tmp_path):
    dest = tmp_path / "out.html"
    doc = asr_html_report.render_html_report(
        [_whisper_result()],
        corpus_path=tmp_path,
        gold_label="proxy",
        device="cpu",
        compute_type="int8",
    )
    asr_html_report.write_html_report(doc, dest)
    text = dest.read_text(encoding="utf-8")
    assert text == doc
    assert "audioMinMonth" in text



def _render(results, **kw):
    kw.setdefault("corpus_path", Path("/tmp/corpus"))
    kw.setdefault("gold_label", "proxy")
    kw.setdefault("device", "cpu")
    kw.setdefault("compute_type", "int8")
    return asr_html_report.render_html_report(results, **kw)


def test_winner_ignores_models_that_dropped_clips():
    """A model that failed the hard clip must not win on the easy ones."""
    complete = _whisper_result(wer=0.10, model_id="small")
    complete.clips = complete.clips * 2
    partial = _whisper_result(wer=0.02, model_id="large-v3-turbo")
    assert asr_html_report.pick_hardware_winner([partial, complete]).model_id == "small"


def test_clip_totals_do_not_depend_on_first_model():
    failed = _whisper_result(model_id="small")
    failed.clips = []
    assert "Clips in this run:</strong> 1 (2.0 min" in _render([failed, _whisper_result()])


def test_gold_label_markdown_is_not_shown_literally():
    doc = _render([_whisper_result()], gold_label="**proxy** (auto-detected)")
    assert "**" not in doc.split("Reference quality:")[1].split("</p>")[0]
    assert "<strong>proxy</strong> (auto-detected)" in doc


def test_hostile_model_name_cannot_break_out_of_script_or_markup():
    r = _whisper_result()
    r.display = "</script><img src=x onerror=alert(1)>"
    doc = _render([r])
    assert "<img src=x" not in doc
    assert doc.count("</script>") == 1


def test_hosted_models_are_not_priced_as_local():
    local = _whisper_result(wer=0.10, model_id="small")
    hosted = _whisper_result(wer=0.01, model_id="canary-nim")
    doc = _render([local, hosted], hosted_model_ids={"canary-nim"})
    winner = doc.split('id="hardware-winner"')[1].split("</section>")[0]
    assert "small" in winner and "canary-nim" not in winner
    assert [m["model_id"] for m in _embedded_models(doc)] == ["small"]
    assert "Display canary-nim" in doc  # still listed in the headline table


def _embedded_models(doc):
    return json.loads(doc.split("const MODELS = ")[1].split(";\n")[0])


# The page does its own arithmetic in JavaScript; the Python helpers are a second
# implementation of the same formulas. Run the real script so they cannot drift.
_DOM_STUB = """
const made = {};
function el(id) {
  return made[id] || (made[id] = {value: INPUTS[id], textContent: "", innerHTML: "",
    rows: [], addEventListener() {}, appendChild(r) { this.rows.push(r.innerHTML); }});
}
global.document = {getElementById: el, querySelector: el,
                   createElement: () => ({innerHTML: "", className: ""})};
"""


def _run_page_script(doc, **inputs):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    values = {"audioMinMonth": 600, "cloudPerMin": 0.024, "watts": 300, "kwhPrice": 0.15}
    values.update(inputs)
    script = doc.split("<script>")[1].split("</script>")[0]
    program = (
        f"const INPUTS = {json.dumps(values)};\n{_DOM_STUB}\n{script}\n"
        'console.log(JSON.stringify({rows: el("#costTable tbody").rows,'
        ' summary: el("calcSummary").textContent}));'
    )
    out = subprocess.run([node, "-e", program], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def test_page_script_matches_python_cost_math():
    out = _run_page_script(_render([_whisper_result(rtfx=2.0)]))
    elec = asr_html_report.monthly_local_electricity_usd(600, 2.0, 300, 0.15)
    savings = asr_html_report.monthly_savings_usd(
        asr_html_report.monthly_cloud_usd(600, 0.024), elec)
    assert f"${elec:.2f}" in out["rows"][0]
    assert f"${savings:.2f}" in out["rows"][0]
    assert "largest monthly savings" in out["summary"]


def test_page_script_says_so_when_cloud_is_cheaper():
    out = _run_page_script(_render([_whisper_result()]), cloudPerMin=0)
    assert "largest monthly savings" not in out["summary"]
    assert "cloud is cheaper" in out["summary"].lower()
