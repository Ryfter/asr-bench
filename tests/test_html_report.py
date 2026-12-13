from pathlib import Path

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

