"""Tests for canonical structured acoustic voice_spec, voice design APIs, and roster/dossier integration."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from elvenreader_server import voice_spec
from elvenreader_server.app import CONFIG_KEY, VOICES_KEY, make_app
from elvenreader_server.audio import wav_bytes
from elvenreader_server.config import ServerConfig
from elvenreader_server.dramatize import ANALYZER_KEY, DRAMA_STORE_KEY, ROSTER_SCHEMA, describe_cast
from elvenreader_server.engines.registry import FAKE_ENGINE
from elvenreader_server.voices import VoiceStore

TOKEN = "testtoken"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
BOOK_ID = "0123456789abcdef"


def make_cfg(tmp_path) -> ServerConfig:
    cfg = ServerConfig(
        token=TOKEN, default_engine="fake", voice_design_engine="fake",
        preload=False, trim_silence=False, level_speech=False, sentence_pause_ms=0,
        synth_timeout_s=20, load_timeout_s=30, idle_after_s=0.5, design_pause_s=0.5,
        book_file_sync_s=0, llm_url="http://127.0.0.1:9/v1",
    )
    cfg.data_dir = str(tmp_path)
    cfg.models_dir = str(tmp_path / "models")
    return cfg


def test_normalize_spec_defaults_and_contradiction_guards():
    d = voice_spec.normalize_spec({})
    assert d == {
        "gender": "female", "vocal_age": "adult",
        "pitch": "normal", "texture": "normal", "pace": "normal",
        "intonation": "normal", "refinedness": "normal",
        "tone": [], "disposition": [], "habit": [], "accent": "",
    }

    # Legacy aliases normalize cleanly
    legacy = voice_spec.normalize_spec({
        "gender": "Male", "age": "middle-aged", "accent": "british accent",
        "tone": ["warm", "rich", "warm", "bright", "nasal"],  # dedup + max 3
    })
    assert legacy["gender"] == "male" and legacy["vocal_age"] == "middle_aged"
    assert legacy["accent"] == "British" and legacy["tone"] == ["warm", "rich", "bright"]

    # Child guard drops booming/deep_chested/creaky and clamps very_low -> low
    child = voice_spec.normalize_spec({
        "gender": "female", "vocal_age": "child", "pitch": "very_low",
        "tone": ["deep_chested", "booming", "creaky", "bright"],
    })
    assert child["pitch"] == "low" and child["tone"] == ["bright"]

    # Intra-group & cross-field conflicts
    conflicted = voice_spec.normalize_spec({
        "gender": "male", "vocal_age": "elder",
        "texture": "smooth", "pace": "rapid", "intonation": "monotone", "refinedness": "aristocratic",
        "tone": ["soft_spoken", "booming", "creaky", "rich"],
        "disposition": ["cold", "cheerful", "gruff", "haughty"],
        "habit": ["clipped", "drawling", "singsong", "halting"],
    })
    assert conflicted["tone"] == ["soft_spoken", "rich"]
    assert conflicted["disposition"] == ["cold", "haughty"]
    assert conflicted["habit"] == ["clipped", "halting"]

    # Age stepping
    older, old_a, new_a = voice_spec.step_age({"gender": "male", "vocal_age": "young_adult"}, 1)
    assert (old_a, new_a, older["vocal_age"]) == ("young adult", "adult", "adult")
    with pytest.raises(ValueError):
        voice_spec.step_age({"gender": "female", "vocal_age": "child"}, -1)


def test_render_prompt_concise_acoustic_and_matches_viewer_js():
    assert voice_spec.render_prompt({}) == "An adult woman's voice."
    assert "normal" not in voice_spec.render_prompt({}).lower()

    noble = voice_spec.normalize_spec({
        "gender": "female", "vocal_age": "young_adult",
        "pitch": "low", "texture": "smooth", "pace": "measured",
        "intonation": "restrained", "refinedness": "aristocratic",
        "tone": ["rich"], "disposition": ["cold", "haughty"], "accent": "British",
    })
    prompt = voice_spec.render_prompt(noble)
    assert prompt == (
        "A smooth, rich young woman's voice, low pitch, British accent, measured pace, "
        "restrained delivery, aristocratic manner, cold and haughty tone."
    )
    assert 10 <= len(prompt.split()) <= 25
    assert "normal" not in prompt.lower()

    # Cross-check viewer.html's renderVoicePrompt() matches Python render_prompt() identically.
    node = shutil.which("node")
    if node:
        html = (Path(__file__).resolve().parent.parent / "elvenreader_server" / "web" / "viewer.html").read_text(encoding="utf-8")
        m = re.search(r"(function mapLegacyAgeToVocalAge[\s\S]*?function createVoiceSpecEditor)", html)
        assert m is not None
        js_funcs = m.group(1).rsplit("function createVoiceSpecEditor", 1)[0]
        cases = [
            {},
            noble,
            {"gender": "male", "vocal_age": "elder", "pitch": "very_low", "texture": "raspy",
             "tone": ["deep_chested", "booming"], "refinedness": "rough", "disposition": ["gruff"], "accent": "Scottish"},
            {"gender": "female", "vocal_age": "child", "pitch": "high", "tone": ["bright"],
             "disposition": ["cheerful", "playful"], "habit": ["singsong"]},
        ]
        script = (
            js_funcs + "\n"
            f"const schema = {json.dumps(voice_spec.schema_public())};\n"
            f"const cases = {json.dumps(cases)};\n"
            "console.log(JSON.stringify(cases.map(c => renderVoicePrompt(c, schema))));\n"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
            tf.write(script)
            tp = tf.name
        try:
            r = subprocess.run([node, tp], capture_output=True, text=True, check=True)
        finally:
            Path(tp).unlink(missing_ok=True)
        js_out = json.loads(r.stdout)
        assert js_out == [voice_spec.render_prompt(c) for c in cases]


async def test_voice_spec_schema_and_design_endpoints(aiohttp_client, tmp_path):
    VoiceStore(tmp_path / "voices").add("Narrator", wav_bytes(b"\x10\x00" * 2400, 24000), "Hello.", voice_id="nar")
    app = make_app(make_cfg(tmp_path), specs={"fake": FAKE_ENGINE})
    client = await aiohttp_client(app)

    # GET /api/voice-spec
    r = await client.get("/api/voice-spec", headers=AUTH)
    assert r.status == 200
    schema = await r.json()
    assert len(schema["scales"]) == 5 and len(schema["vocal_ages"]) == 6 and len(schema["chip_groups"]) == 3

    # POST /api/voices/design with voice_spec
    spec_in = {"gender": "male", "vocal_age": "elder", "pitch": "low", "tone": ["warm"], "accent": "British"}
    r = await client.post("/api/voices/design", json={"name": "Old Sage", "voice_spec": spec_in}, headers=AUTH)
    assert r.status == 201
    created = await r.json()
    expected_spec = voice_spec.normalize_spec(spec_in)
    expected_desc = voice_spec.render_prompt(expected_spec)
    assert created["voice_spec"] == expected_spec and created["description"] == expected_desc

    # Persisted on disk and preserved by duplicate()
    stored = app[VOICES_KEY].get(created["id"])
    assert stored is not None and stored.voice_spec == expected_spec
    dup = await (await client.post(f"/api/voices/{created['id']}/duplicate", json={"name": "Sage Copy"}, headers=AUTH)).json()
    assert dup["voice_spec"] == expected_spec

    # POST /api/voices/{id}/design with voice_spec + select candidate
    spec2 = {"gender": "female", "vocal_age": "teen", "pitch": "high", "disposition": ["cheerful"]}
    r2 = await client.post(f"/api/voices/{created['id']}/design", json={"voice_spec": spec2, "count": 2}, headers=AUTH)
    assert r2.status == 200
    cand_res = await r2.json()
    assert cand_res["voice_spec"] == voice_spec.normalize_spec(spec2)
    assert cand_res["description"] == voice_spec.render_prompt(spec2)
    cand_id = cand_res["candidates"][0]["id"]
    kept = await (await client.post(f"/api/voices/{created['id']}/design/{cand_id}", headers=AUTH)).json()
    assert kept["voice_spec"] == voice_spec.normalize_spec(spec2)
    assert kept["description"] == voice_spec.render_prompt(spec2)

    # Stepping age on a voice with voice_spec steps vocal_age cleanly
    r3 = await client.post(f"/api/voices/{created['id']}/design", json={"age": 1, "count": 1}, headers=AUTH)
    assert r3.status == 200
    stepped = await r3.json()
    assert stepped["age_from"] == "teen" and stepped["age_to"] == "young adult"
    assert stepped["voice_spec"]["vocal_age"] == "young_adult"

    # Legacy free-text description still works for backwards compatibility
    r4 = await client.post("/api/voices/design", json={"name": "Legacy", "description": "warm female adult"}, headers=AUTH)
    assert r4.status == 201 and (await r4.json())["voice_spec"] is None


async def test_describe_cast_and_voice_from_dossier_use_structured_voice_spec(aiohttp_client, tmp_path, monkeypatch):
    assert "voice_spec" in ROSTER_SCHEMA["properties"]["characters"]["items"]["required"]

    VoiceStore(tmp_path / "voices").add("Narrator", wav_bytes(b"\x10\x00" * 2400, 24000), "Hello.", voice_id="nar")
    app = make_app(make_cfg(tmp_path), specs={"fake": FAKE_ENGINE})
    store = app[DRAMA_STORE_KEY]
    book = {
        "title": "Test Tale", "author": "Author", "language": "en",
        "chapters": [{"title": "Ch 1", "paragraphs": ["“Hello!” Anna said.", "“Indeed!” Anna added."],
                      "quotes": [["c0p0q0", 0, 0, 8], ["c0p1q0", 1, 0, 9]]}],
    }
    script = {
        "status": "done", "progress": 1.0, "detail": "", "model": "",
        "characters": {"anna": {"name": "Anna", "aliases": [], "gender": "unknown", "age": "unknown"}},
        "lines": {"c0p0q0": {"speaker": "anna"}, "c0p1q0": {"speaker": "anna"}},
        "corrections": {}, "chunks_done": [], "narration": [],
    }
    store.save_book(BOOK_ID, book)
    store.save_script(BOOK_ID, script)

    class FakeLlm:
        cfg = app[CONFIG_KEY]

        async def complete(self, session, system, user, schema, **kw):
            if "characters" in (schema.get("properties") or {}):
                return {"characters": [{
                    "name": "Anna",
                    "appearance": "petite girl with silver hair and a blue cloak",
                    "gender": "female", "age": "young adult", "accent": "British", "temperament": "calm, refined",
                    "voice_spec": {
                        "gender": "female", "vocal_age": "young_adult",
                        "pitch": "normal", "texture": "smooth", "pace": "measured",
                        "intonation": "restrained", "refinedness": "refined",
                        "tone": ["warm"], "disposition": ["calm"], "habit": [], "accent": "British",
                    },
                }]}
            return {
                "gender": "female", "vocal_age": "young_adult",
                "pitch": "high", "texture": "silky", "pace": "normal",
                "intonation": "expressive", "refinedness": "aristocratic",
                "tone": ["bright"], "disposition": ["playful"], "habit": [], "accent": "French",
            }

    await describe_cast(FakeLlm(), None, book, script)
    anna = script["characters"]["anna"]
    assert anna["voice_spec"]["accent"] == "British"
    assert anna["description"] == voice_spec.render_prompt(anna["voice_spec"])
    assert "silver" not in anna["description"].lower() and "cloak" not in anna["description"].lower()
    store.save_script(BOOK_ID, script)

    # Test voice-from-dossier endpoint with LLM producing structured voice_spec
    monkeypatch.setattr(app[ANALYZER_KEY].llm, "complete", FakeLlm().complete)
    client = await aiohttp_client(app)
    r = await client.post(f"/api/books/{BOOK_ID}/characters/anna/voice-from-dossier", json={}, headers=AUTH)
    assert r.status == 200
    pub = await r.json()
    c_pub = next(c for c in pub["characters"] if c["id"] == "anna")
    assert c_pub["voice_spec"]["accent"] == "French"
    assert c_pub["description"] == voice_spec.render_prompt(c_pub["voice_spec"])
    v = app[VOICES_KEY].get(c_pub["voice"])
    assert v is not None and v.voice_spec == c_pub["voice_spec"]


def test_character_description_profile_fallback_never_leaks_appearance():
    from elvenreader_server.dramatize import character_description

    c = {
        "name": "Albedo",
        "gender": "female",
        "age": "young adult",
        "profile": {
            "gender": "female",
            "apparent_age": "young adult",
            "appearance": "Tall raven-haired woman with golden eyes, jet-black wings, and a white silk gown.",
            "speech_style": "refined, warm, aristocratic",
            "notes": "British accent; calm and gentle with allies",
        },
    }
    desc = character_description(c)
    assert desc == voice_spec.render_prompt(voice_spec.spec_from_profile(c))
    for visual in ("raven-haired", "golden eyes", "wings", "white silk gown", "tall"):
        assert visual not in desc.lower()
    assert "young woman" in desc.lower() and "british" in desc.lower()

