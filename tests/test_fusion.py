import asr_bench


def _payload():
    return asr_bench.WindowPayload(
        start=0.0, end=25.0,
        sources={
            "large-v3-turbo": "i think AI is great",
            "Panopto": "I think I is great",
        },
        prev_fused="Welcome back everyone.",
    )


def test_verbatim_prompt_forbids_rephrasing():
    p = asr_bench.build_fusion_prompt(_payload(), "verbatim", context="I teach 9-11am.", glossary="AI not I")
    low = p.lower()
    assert "verbatim" in low or "do not rephrase" in low or "actually" in low
    assert "AI not I" in p              # glossary injected
    assert "I teach 9-11am." in p       # context injected
    assert "large-v3-turbo" in p        # sources injected
    assert "Welcome back everyone." in p  # carryover context


def test_kb_prompt_allows_rewriting():
    p = asr_bench.build_fusion_prompt(_payload(), "kb", context="", glossary="")
    low = p.lower()
    assert "rewrite" in low or "clarity" in low or "readable" in low


def test_prompts_differ_by_profile():
    a = asr_bench.build_fusion_prompt(_payload(), "verbatim", "", "")
    b = asr_bench.build_fusion_prompt(_payload(), "kb", "", "")
    assert a != b


# ---- fuse_clip orchestrator tests -------------------------------------------

def _sources():
    turbo = [asr_bench.Cue(0, 10, "the AI model learns"), asr_bench.Cue(10, 20, "we meet nine to eleven"), asr_bench.Cue(20, 30, "no class tonight")]
    panopto = [asr_bench.Cue(0, 10, "the I model learns"), asr_bench.Cue(10, 20, "we meet 9 to 11"), asr_bench.Cue(20, 30, "no class tonight")]
    return {"large-v3-turbo": turbo, "Panopto": panopto}


def test_fuse_clip_verbatim_produces_cues():
    backend = asr_bench.FakeLLMBackend(lambda prompt: "FUSEDTEXT")
    res = asr_bench.fuse_clip(
        duration=30.0, base_label="large-v3-turbo", sources=_sources(),
        profiles=["verbatim"], backend=backend, context="", glossary="",
        window=25.0, overlap=5.0, drift_threshold=2.0,
    )
    assert res.verbatim_cues, "expected verbatim cues"
    assert all(c.text == "FUSEDTEXT" for c in res.verbatim_cues)
    for a, b in zip(res.verbatim_cues, res.verbatim_cues[1:]):
        assert b.start >= a.end - 1e-6


def test_fuse_clip_kb_chunks_retain_overlap_spans():
    backend = asr_bench.FakeLLMBackend(lambda prompt: "kb chunk")
    res = asr_bench.fuse_clip(
        duration=60.0, base_label="large-v3-turbo", sources=_sources(),
        profiles=["kb"], backend=backend, context="", glossary="",
        window=25.0, overlap=5.0, drift_threshold=2.0,
    )
    assert len(res.kb_chunks) >= 2
    assert res.kb_chunks[0]["text"] == "kb chunk"
    assert "start" in res.kb_chunks[0] and "end" in res.kb_chunks[0]


def test_drift_guard_flags_divergent_window():
    backend = asr_bench.FakeLLMBackend(lambda prompt: "zzz qqq xyz")
    res = asr_bench.fuse_clip(
        duration=10.0, base_label="large-v3-turbo", sources=_sources(),
        profiles=["verbatim"], backend=backend, context="", glossary="",
        window=25.0, overlap=5.0, drift_threshold=0.5,
    )
    assert res.flags, "expected a drift flag"


def test_write_fused_vtt(tmp_path):
    audio = tmp_path / "Lecture_default.mp4"
    audio.write_bytes(b"x")
    cues = [asr_bench.Cue(0.0, 5.0, "hello"), asr_bench.Cue(5.0, 10.0, "world")]
    out = asr_bench.write_fused_vtt(audio, cues)
    assert out.name == "Lecture_Captions_Fused.vtt"
    body = out.read_text(encoding="utf-8")
    assert "WEBVTT" in body and "hello" in body


def test_write_kb_jsonl(tmp_path):
    import json
    audio = tmp_path / "Lecture_default.mp4"
    audio.write_bytes(b"x")
    chunks = [{"start": 0.0, "end": 25.0, "text": "a"}, {"start": 20.0, "end": 45.0, "text": "b"}]
    out = asr_bench.write_kb_jsonl(audio, chunks)
    assert out.name == "Lecture_KB_Fused.jsonl"
    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert rows[1]["text"] == "b"


def test_write_kb_md(tmp_path):
    audio = tmp_path / "Lecture_default.mp4"
    audio.write_bytes(b"x")
    chunks = [{"start": 0.0, "end": 25.0, "text": "first chunk"}]
    out = asr_bench.write_kb_md(audio, chunks)
    assert out.name == "Lecture_KB_Fused.md"
    body = out.read_text(encoding="utf-8")
    assert "Knowledge base" in body and "first chunk" in body


def test_rescore_against_reference_recomputes_metrics():
    c1 = asr_bench.ClipResult(
        audio="L.mp4", audio_sec=10, transcribe_sec=1, rtfx=10, vram_peak_bytes=None,
        hypothesis="the cat sat", reference_normalized="x", hypothesis_normalized="the cat sat",
        wer=0.9,
    )
    m1 = asr_bench.ModelResult(
        model_id="a", display="A", fw_name="a", params="1", developer="d", languages="en",
        notes="", disk_bytes=None, load_sec=0, clips=[c1],
    )
    ref_cues_by_clip = {"L.mp4": [asr_bench.Cue(0, 10, "the cat sat")]}
    c1.cer = 0.99
    rescored = asr_bench.rescore_against_reference([m1], ref_cues_by_clip)
    assert abs(rescored[0].clips[0].wer) < 1e-9   # perfect match -> 0 WER
    assert abs(rescored[0].clips[0].cer) < 1e-9   # 968a201 added cer; rescore left it stale


def test_rescore_does_not_mutate_original():
    c1 = asr_bench.ClipResult(
        audio="L.mp4", audio_sec=10, transcribe_sec=1, rtfx=10, vram_peak_bytes=None,
        hypothesis="the cat sat", reference_normalized="x", hypothesis_normalized="the cat sat",
        wer=0.9,
    )
    m1 = asr_bench.ModelResult(
        model_id="a", display="A", fw_name="a", params="1", developer="d", languages="en",
        notes="", disk_bytes=None, load_sec=0, clips=[c1],
    )
    asr_bench.rescore_against_reference([m1], {"L.mp4": [asr_bench.Cue(0, 10, "the cat sat")]})
    assert m1.clips[0].wer == 0.9   # original untouched


def test_rescore_unmatched_clip_is_nan():
    import math
    c1 = asr_bench.ClipResult(
        audio="L.mp4", audio_sec=10, transcribe_sec=1, rtfx=10, vram_peak_bytes=None,
        hypothesis="x", reference_normalized="", hypothesis_normalized="x", wer=0.5,
    )
    m1 = asr_bench.ModelResult(
        model_id="a", display="A", fw_name="a", params="1", developer="d", languages="en",
        notes="", disk_bytes=None, load_sec=0, clips=[c1],
    )
    c1.cer = 0.5
    rescored = asr_bench.rescore_against_reference([m1], {})  # no ref for L.mp4
    assert math.isnan(rescored[0].clips[0].wer)
    assert math.isnan(rescored[0].clips[0].cer)


def test_render_fused_rescore_table_labeled_biased():
    c1 = asr_bench.ClipResult(
        audio="L.mp4", audio_sec=10, transcribe_sec=1, rtfx=10, vram_peak_bytes=None,
        hypothesis="hi", reference_normalized="hi", hypothesis_normalized="hi",
        wer=0.0, mer=0.0, wil=0.0,
    )
    m1 = asr_bench.ModelResult(
        model_id="a", display="A", fw_name="a", params="1", developer="d", languages="en",
        notes="", disk_bytes=None, load_sec=0, clips=[c1],
    )
    m1.display = "Mod|A"
    md = asr_bench.render_fused_rescore_table([m1])
    assert "fused verbatim consensus" in md.lower()
    assert "biased" in md.lower()
    row = next(line for line in md.splitlines() if "Mod\\" in line)
    assert "Mod\\|A" in row
    import re
    split = re.compile(r"(?<!\\)\|")
    assert len(split.split(row)) == len(split.split("| Model | WER% | MER% | WIL% |"))


def test_verbatim_windows_do_not_duplicate_cue_text():
    import re
    # Backend echoes the large-v3-turbo source block it is given for each window.
    def echo_turbo(prompt):
        m = re.search(r"### large-v3-turbo\n(.+?)(?:\n###|\n\n## Output)", prompt, re.S)
        return m.group(1).strip() if m else ""
    turbo = [asr_bench.Cue(0, 10, "alpha"), asr_bench.Cue(10, 20, "bravo"),
             asr_bench.Cue(20, 30, "charlie"), asr_bench.Cue(30, 40, "delta")]
    res = asr_bench.fuse_clip(
        duration=40.0, base_label="large-v3-turbo",
        sources={"large-v3-turbo": turbo}, profiles=["verbatim"],
        backend=asr_bench.FakeLLMBackend(echo_turbo), context="", glossary="",
        window=20.0, overlap=5.0, drift_threshold=10.0,
    )
    joined = " ".join(c.text for c in res.verbatim_cues)
    for w in ["alpha", "bravo", "charlie", "delta"]:
        assert joined.count(w) == 1, (w, joined)   # each word appears exactly once
    # verbatim cues must tile without overlap
    for a, b in zip(res.verbatim_cues, res.verbatim_cues[1:]):
        assert b.start >= a.end - 1e-6


def test_run_fusion_stage_end_to_end(tmp_path, monkeypatch):
    audio = tmp_path / "Lecture_default.mp4"
    audio.write_bytes(b"x")
    vtt = tmp_path / "Lecture_Captions_LargeV3Turbo.vtt"
    vtt.write_text("WEBVTT\n\n1\n00:00:00.000 --> 00:00:10.000\nthe AI model\n", encoding="utf-8")

    clip = asr_bench.ClipResult(
        audio="Lecture_default.mp4", audio_sec=10.0, transcribe_sec=1.0, rtfx=10.0,
        vram_peak_bytes=None, hypothesis="the AI model", reference_normalized="",
        hypothesis_normalized="the ai model", wer=0.0, vtt_path=str(vtt),
    )
    mr = asr_bench.ModelResult(
        model_id="large-v3-turbo", display="Whisper Large V3 Turbo", fw_name="large-v3-turbo",
        params="809M", developer="OpenAI", languages="99", notes="", disk_bytes=None,
        load_sec=0.0, clips=[clip],
    )
    pair = asr_bench.Pair(audio=audio, reference=vtt)

    backend = asr_bench.FakeLLMBackend(lambda prompt: "the AI model")
    fusion_md, rescored = asr_bench.run_fusion_stage(
        results=[mr], pairs=[pair], backend=backend,
        profiles=["verbatim", "kb"], base_label="large-v3-turbo",
        context="", glossary="", window=25.0, overlap=5.0, drift_threshold=2.0,
        rescore=True,
    )
    assert (tmp_path / "Lecture_Captions_Fused.vtt").exists()
    assert (tmp_path / "Lecture_KB_Fused.jsonl").exists()
    assert "Fusion" in fusion_md
    assert rescored is not None


def test_fusion_never_mixes_captions_from_different_clips(tmp_path, monkeypatch):
    """A model that failed a.mp4 must not feed its b.mp4 captions into a.mp4."""
    def clip(name, vtt):
        path = tmp_path / vtt
        path.write_text(f"WEBVTT\n\n00:00:00.000 --> 00:00:02.000\n{vtt}\n", encoding="utf-8")
        return asr_bench.ClipResult(
            audio=name, audio_sec=2.0, transcribe_sec=1.0, rtfx=2.0, vram_peak_bytes=None,
            hypothesis="x", reference_normalized="x", hypothesis_normalized="x",
            wer=0.0, cue_count=1, vtt_path=str(path))

    def model(model_id, clips):
        return asr_bench.ModelResult(
            model_id=model_id, display=model_id, fw_name=model_id, params="1", developer="d",
            languages="en", notes="", disk_bytes=None, load_sec=0, clips=clips)

    seen = []

    def fake_fuse(**kwargs):
        seen.append({k: v[0].text for k, v in kwargs["sources"].items()})
        return asr_bench.FusionResult(verbatim_cues=[], kb_chunks=[], flags=[])

    monkeypatch.setattr(asr_bench, "fuse_clip", fake_fuse)
    pairs = [asr_bench.Pair(tmp_path / n, tmp_path / "missing.txt") for n in ("a.mp4", "b.mp4")]
    results = [model("partial", [clip("b.mp4", "partial-b.vtt")]),
               model("full", [clip("a.mp4", "full-a.vtt"), clip("b.mp4", "full-b.vtt")])]
    asr_bench.run_fusion_stage(
        results=results, pairs=pairs, backend=asr_bench.FakeLLMBackend(), profiles=["verbatim"],
        base_label="full", context="", glossary="", window=25, overlap=5,
        drift_threshold=0.4, rescore=False)
    assert seen == [{"full": "full-a.vtt"},
                    {"partial": "partial-b.vtt", "full": "full-b.vtt"}]
