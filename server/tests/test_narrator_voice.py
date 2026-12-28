"""Tests for MC-gender narrator selection, remote OmniVoice pre-voicing, and direct base TTS playback."""
from __future__ import annotations

import dataclasses
import json
import zipfile

import aiohttp
from aiohttp import web
import pytest

from elvenreader_server import bookfile, narrator_voice
from elvenreader_server.app import CACHE_KEY, CONFIG_KEY, make_app
from elvenreader_server.audio import OPUS_CONTENT_TYPE, wav_bytes
from elvenreader_server.config import ServerConfig
from elvenreader_server.dramatize import DRAMA_STORE_KEY, ScriptStore
from elvenreader_server.engines.registry import FAKE_ENGINE
from elvenreader_server.voices import VoiceStore

TOKEN = "testtoken"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
BOOK_ID = "abcdef0123456789"
Q, E = "\u201c", "\u201d"
PARAS = [
    "Morning came to the castle.",
    f"{Q}Good morning,{E} Anna said.",
    "The bells rang out across the town.",
]
QUOTES = [["c0p1q0", 1, 0, len(f"{Q}Good morning,{E}")]]
BOOK = {
    "title": "Chronicles of Test, Vol. 1",
    "author": "Author",
    "language": "en",
    "chapters": [{"title": "Chapter 1", "paragraphs": PARAS, "quotes": QUOTES}],
}


def make_cfg(tmp_path, **kw) -> ServerConfig:
    kw.setdefault("idle_after_s", 0.5)
    kw.setdefault("design_pause_s", 0.5)
    kw.setdefault("llm_url", "http://127.0.0.1:9/v1")
    kw.setdefault("level_speech", False)
    kw.setdefault("trim_silence", False)
    cfg = ServerConfig(
        token=TOKEN, default_engine="fake", preload=False,
        sentence_pause_ms=0, synth_timeout_s=20, load_timeout_s=30,
        book_file_sync_s=0, **kw,
    )
    cfg.data_dir = str(tmp_path)
    cfg.models_dir = str(tmp_path / "models")
    return cfg


def add_narrator_voices(root) -> VoiceStore:
    store = VoiceStore(root / "voices")
    store.add("The Storyteller", wav_bytes(b"\x10\x00" * 2400, 24000), "Storyteller ref.", voice_id="story")
    store.add("Narrator Myne", wav_bytes(b"\x20\x00" * 2400, 24000), "Myne ref.", voice_id="myne")
    store.add("Fallback", wav_bytes(b"\x30\x00" * 2400, 24000), "Fallback ref.", voice_id="fallback")
    store.add("Anna", wav_bytes(b"\x40\x00" * 2400, 24000), "Anna ref.", voice_id="ch-anna", source="character")
    return store


def test_choose_base_narrator_first_person_and_third_person_and_fallback(tmp_path):
    store = add_narrator_voices(tmp_path)
    cfg = make_cfg(tmp_path, default_voice="fallback")

    # 1. First-person female dominant narrator (even with a short male side-POV) -> Narrator Myne
    book_fp = {"chapters": [{"paragraphs": ["p"] * 10, "quotes": []}]}
    script_fp = {
        "characters": {
            "myne": {"name": "Myne", "gender": "female", "role": "main"},
            "ferd": {"name": "Ferdinand", "gender": "male", "role": "supporting"},
        },
        "lines": {},
        "narration": [[0, 0, "myne"], [0, 8, "ferd"]],
    }
    res = narrator_voice.choose_base_narrator(script_fp, store, cfg, book_fp)
    assert res == {"voice": "myne", "gender": "female", "mc": "myne"}

    # 2. Third-person male main protagonist (most lines among role=="main") -> The Storyteller
    script_3p = {
        "characters": {
            "side_f": {"name": "Side Girl", "gender": "female", "role": "supporting"},
            "hero": {"name": "Kirito", "gender": "male", "role": "main"},
            "heroine": {"name": "Asuna", "gender": "female", "role": "main"},
        },
        "lines": {
            "q1": {"speaker": "side_f"}, "q2": {"speaker": "side_f"}, "q3": {"speaker": "side_f"},
            "q4": {"speaker": "hero"}, "q5": {"speaker": "hero"},
            "q6": {"speaker": "heroine"},
        },
        "narration": [],
    }
    res2 = narrator_voice.choose_base_narrator(script_3p, store, cfg)
    assert res2 == {"voice": "story", "gender": "male", "mc": "hero"}

    # 3. Unknown gender falls back to cfg.default_voice
    script_unk = {
        "characters": {"x": {"name": "Slime", "gender": "unknown", "role": "main"}},
        "lines": {"q1": {"speaker": "x"}},
        "narration": [],
    }
    res3 = narrator_voice.choose_base_narrator(script_unk, store, cfg)
    assert res3 == {"voice": "fallback", "gender": "unknown", "mc": None}

    # 4. Explicit config ID overrides take precedence over name matching
    cfg_override = make_cfg(tmp_path, default_voice="fallback", narrator_voice_male="fallback")
    res4 = narrator_voice.choose_base_narrator(script_3p, store, cfg_override)
    assert res4 == {"voice": "fallback", "gender": "male", "mc": "hero"}

    # 5. Short author afterword (<20% of paragraphs) in a third-person novel does not override main protagonist
    book_afterword = {"chapters": [{"paragraphs": ["p"] * 100, "quotes": []}]}
    script_afterword = {
        "characters": {
            "author": {"name": "Male Author", "gender": "male", "role": "extra"},
            "heroine": {"name": "Monica", "gender": "female", "role": "main"},
        },
        "lines": {"q1": {"speaker": "heroine"}, "q2": {"speaker": "heroine"}},
        "narration": [[0, 96, "author"]],  # only 4% of paragraphs (afterword)
    }
    res5 = narrator_voice.choose_base_narrator(script_afterword, store, cfg, book_afterword)
    assert res5 == {"voice": "myne", "gender": "female", "mc": "heroine"}


async def test_omnivoice_base_clips_survive_sync_and_serve_without_live_engine(aiohttp_client, tmp_path, monkeypatch):
    from elvenreader_server import app as app_module

    add_narrator_voices(tmp_path)
    broken = dataclasses.replace(FAKE_ENGINE, id="broken", label="Broken", defaults={"fail_load": True})
    specs = {"fake": FAKE_ENGINE, "broken": broken}

    async def fake_encode_audio(pcm: bytes, rate: int, fmt: str) -> tuple[bytes, str]:
        if fmt == "opus":
            return b"OggS-VX-" + pcm, OPUS_CONTENT_TYPE
        return b"ID3-MP3-" + pcm, "audio/mpeg"

    monkeypatch.setattr(app_module, "encode_audio", fake_encode_audio)
    monkeypatch.setattr(bookfile, "encode_opus", lambda pcm, rate: b"OggS-OM-" + pcm)
    monkeypatch.setattr(bookfile, "decode_opus", lambda data, rate: data[len(b"OggS-OM-"):])

    app = make_app(make_cfg(tmp_path, default_voice="story"), specs=specs)
    store = app[DRAMA_STORE_KEY]
    store.save_book(BOOK_ID, BOOK)
    script = {
        "status": "done", "progress": 1.0, "detail": "", "model": "",
        "characters": {"anna": {"name": "Anna", "gender": "female", "role": "main", "voice": "ch-anna"}},
        "lines": {"c0p1q0": {"speaker": "anna", "delivery": "warm"}},
        "corrections": {}, "chunks_done": [], "narration": [],
        "base_narrator": {"voice": "myne", "gender": "female", "mc": "anna"},
    }
    store.save_script(BOOK_ID, script)
    client = await aiohttp_client(app)

    # Pre-store OmniVoice .base.opus clips for ALL speakable segments (including plain third-person narration).
    segs = bookfile.segments(BOOK, ScriptStore.public(script))
    myne_voice = app[app_module.VOICES_KEY].get("myne")
    entries = app_module.pronunciations_for(app, BOOK_ID)
    batch = []
    for idx, seg in enumerate(segs):
        content = narrator_voice.base_content_hash(seg["text"], entries, myne_voice.fingerprint, "English")
        batch.append({
            "seg": seg,
            "rate": 24000,
            "duration": 1.5,
            "data": b"OggS-OM-" + bytes([idx + 1]) * 400,
            "key": f"om-key-{idx}",
            "content": content,
        })
    bookfile.store_base_clips(app, BOOK_ID, batch, myne_voice, "omnivoice")

    # Also synthesize a characterized clip for c0p1q0 and plain narration c0p0n0 with default engine ("fake").
    resp_q = await client.post("/api/tts", json={
        "text": segs[1]["text"], "book": BOOK_ID, "language": "English",
        "voice": "ch-anna", "delivery": "warm", "format": "opus", "sentence_pause_ms": 0,
    }, headers=AUTH)
    char_q_bytes = await resp_q.read()
    assert resp_q.status == 200 and char_q_bytes.startswith(b"OggS-VX-")

    resp_n = await client.post("/api/tts", json={
        "text": segs[0]["text"], "book": BOOK_ID, "language": "English",
        "voice": "myne", "format": "opus", "sentence_pause_ms": 0,
    }, headers=AUTH)
    assert resp_n.status == 200

    # Normal bookfile.sync() must preserve ALL OmniVoice .base.opus clips without clobbering characterized clips.
    r = bookfile.sync(app, BOOK_ID)
    assert r["voiced"] == len(segs) and r["voiced_base"] == len(segs) and r["voiced_characterized"] == 2
    path = tmp_path / "books" / BOOK_ID / "book.elvenbook"
    with zipfile.ZipFile(path) as z:
        index = json.loads(z.read("audio/index.json"))
        for seg in segs:
            assert f"{seg['id']}:base" in index
            assert index[f"{seg['id']}:base"]["engine"] == "omnivoice"
        assert z.read(index["c0p1q0"]["entry"]) == char_q_bytes

    # Switch live engine to broken (fails to load): variant="base" STILL serves stored .base.opus directly!
    app[CONFIG_KEY].default_engine = "broken"
    resp_b = await client.post("/api/tts", json={
        "text": segs[1]["text"], "book": BOOK_ID, "language": "English",
        "voice": "myne", "format": "opus", "sentence_pause_ms": 0,
        "variant": "base", "segment": segs[1]["id"],
    }, headers=AUTH)
    body_b = await resp_b.read()
    assert resp_b.status == 200
    assert resp_b.headers["X-Cache"] == "file" and resp_b.headers["X-Engine"] == "omnivoice"
    assert resp_b.headers["X-Encoding"] == "opus" and body_b == batch[1]["data"]
    assert app[CACHE_KEY].peek(batch[1]["key"]) is None  # never polluted PCM cache

    # Fallback format (mp3) on variant="base" also works from stored .base.opus without live engine.
    resp_mp3 = await client.post("/api/tts", json={
        "text": segs[0]["text"], "book": BOOK_ID, "language": "English",
        "voice": "myne", "format": "mp3", "sentence_pause_ms": 0,
        "variant": "base", "segment": segs[0]["id"],
    }, headers=AUTH)
    assert resp_mp3.status == 200 and resp_mp3.headers["X-Cache"] == "file"
    assert resp_mp3.headers["Content-Type"] == "audio/mpeg"
    assert (await resp_mp3.read()).startswith(b"ID3-MP3-")


async def test_voice_book_narrator_retries_and_resumes_cleanly(aiohttp_server, tmp_path, monkeypatch):
    add_narrator_voices(tmp_path)
    monkeypatch.setattr(narrator_voice, "REMOTE_RETRY_FIRST_S", 0.01)
    monkeypatch.setattr(narrator_voice, "REMOTE_RETRY_MAX_S", 0.05)
    monkeypatch.setattr(bookfile, "encode_opus", lambda pcm, rate: b"OggS-64K-" + pcm[:64])

    calls: list[dict] = []
    batch_rejects = 0
    flaky = {"attempts": 0}

    async def fake_speech(request: web.Request) -> web.Response:
        nonlocal batch_rejects
        body = await request.json()
        if isinstance(body.get("input"), list):
            batch_rejects += 1
            return web.Response(status=422, text='{"detail":"input must be a string"}')
        flaky["attempts"] += 1
        if flaky["attempts"] == 1:
            return web.Response(status=429, text="busy")
        if flaky["attempts"] == 2:
            return web.Response(status=503, text="loading")
        calls.append({"model": body["model"], "input": body["input"], "owner": request.headers.get("X-Queue-Owner"),
                      "has_ref": bool(body.get("ref_audio")), "ref_text": body.get("ref_text")})
        return web.Response(body=wav_bytes(b"\x12\x00" * 1200, 24000), content_type="audio/wav")

    remote_app = web.Application()
    remote_app.router.add_post("/v1/audio/speech", fake_speech)
    remote = await aiohttp_server(remote_app)

    cfg = make_cfg(
        tmp_path,
        default_voice="story",
        tts_remote_url=f"http://127.0.0.1:{remote.port}/v1",
        tts_remote_model="omnivoice",
        llm_remote_owner="testowner",
    )
    app = make_app(cfg, specs={"fake": FAKE_ENGINE})
    store = app[DRAMA_STORE_KEY]
    store.save_book(BOOK_ID, BOOK)
    store.save_script(BOOK_ID, {
        "status": "done", "progress": 1.0, "detail": "", "model": "",
        "characters": {"anna": {"name": "Anna", "gender": "female", "role": "main", "voice": "ch-anna"}},
        "lines": {"c0p1q0": {"speaker": "anna", "delivery": "warm"}},
        "corrections": {}, "chunks_done": [], "narration": [],
    })

    # First run: yield after 2 segments (simulating a newly queued LLM book).
    async with aiohttp.ClientSession() as session:
        res1 = await narrator_voice.voice_book_narrator(
            app, session, BOOK_ID,
            should_yield=lambda: len(calls) >= 2,
            batch_size=1,
        )
    assert res1["yielded"] is True and res1["voiced"] == 2 and res1["segments"] == 4 and not res1["complete"]
    assert all(c["model"] == "omnivoice" and c["owner"] == "testowner" and c["has_ref"] for c in calls)
    assert store.script(BOOK_ID)["base_narrator"]["voice"] == "myne"  # female MC -> Narrator Myne

    # Second run: resumes and voices ONLY the remaining 2 segments (total 4, not 6!).
    async with aiohttp.ClientSession() as session:
        res2 = await narrator_voice.voice_book_narrator(app, session, BOOK_ID, batch_size=2)
    assert res2["complete"] is True and res2["voiced"] == 4 and res2["added"] == 2 and len(calls) == 4
    s = store.script(BOOK_ID)
    assert s["narrator_voiced"]["complete"] is True and s["narrator_voiced"]["voice"] == "myne"

    # Third run: already complete -> 0 remote calls.
    async with aiohttp.ClientSession() as session:
        res3 = await narrator_voice.voice_book_narrator(app, session, BOOK_ID)
    assert res3["complete"] is True and res3["added"] == 0 and len(calls) == 4
    assert batch_rejects == 2  # fell back cleanly from HTTP 422 on each run that had missing clips


async def test_voice_book_narrator_batched_reassembly_retry_and_yield(aiohttp_server, tmp_path, monkeypatch):
    import base64

    add_narrator_voices(tmp_path)
    monkeypatch.setattr(narrator_voice, "REMOTE_RETRY_FIRST_S", 0.01)
    monkeypatch.setattr(narrator_voice, "REMOTE_RETRY_MAX_S", 0.05)
    # Preserve the full PCM inside fake opus so we can assert exact multi-piece concatenation & ordering.
    monkeypatch.setattr(bookfile, "encode_opus", lambda pcm, rate: b"OggS-B-" + pcm)

    long_para = " ".join(f"Sentence number {i} is long enough to force splitting." for i in range(12))
    assert len(long_para) > 350  # forces split_for_synthesis into >=2 pieces
    batch_book = {
        "title": "Batched Tale, Vol. 1",
        "author": "Author",
        "language": "en",
        "chapters": [{"title": "Ch 1", "paragraphs": [
            "First short paragraph.",
            long_para,
            "Third short paragraph.",
            "Fourth short paragraph.",
        ], "quotes": []}],
    }

    batch_calls: list[list[str]] = []
    attempts = {"n": 0}
    failures: list[str] = []

    async def fake_batch_speech(request: web.Request) -> web.Response:
        body = await request.json()
        assert body["model"] == "omnivoice-batch"
        assert request.headers.get("X-Queue-Owner") == "batchowner"
        assert isinstance(body["input"], list) and body.get("ref_audio")
        attempts["n"] += 1
        if attempts["n"] == 1:
            return web.Response(status=429, text="queue full")
        if attempts["n"] == 2:
            return web.Response(status=503, text="starting")
        texts = body["input"]
        batch_calls.append(texts)
        audio_b64 = []
        for idx, t in enumerate(texts):
            # Tag each piece's PCM deterministically by its first 8 chars so reassembly order is verifiable.
            tag = t.encode("utf-8")[:8].ljust(8, b"_")
            audio_b64.append(base64.b64encode(wav_bytes(tag * 4, 24000)).decode("ascii"))
        return web.json_response({"audio": audio_b64, "sample_rate": 24000})

    remote_app = web.Application()
    remote_app.router.add_post("/v1/audio/speech", fake_batch_speech)
    remote = await aiohttp_server(remote_app)

    cfg = make_cfg(
        tmp_path,
        default_voice="story",
        tts_remote_url=f"http://127.0.0.1:{remote.port}/v1",
        tts_remote_model="omnivoice-batch",
        llm_remote_owner="batchowner",
    )
    app = make_app(cfg, specs={"fake": FAKE_ENGINE})
    store = app[DRAMA_STORE_KEY]
    store.save_book(BOOK_ID, batch_book)
    store.save_script(BOOK_ID, {
        "status": "done", "progress": 1.0, "detail": "", "model": "",
        "characters": {"hero": {"name": "Hero", "gender": "male", "role": "main"}},
        "lines": {}, "corrections": {}, "chunks_done": [], "narration": [],
    })

    # First run with remote_batch_size=3: batch 1 holds seg 0 (1 piece) + seg 1 (2+ pieces), then yields before batch 2!
    async with aiohttp.ClientSession() as session:
        res1 = await narrator_voice.voice_book_narrator(
            app, session, BOOK_ID,
            should_yield=lambda: len(batch_calls) >= 1,
            on_failure=failures.append,
            batch_size=1,
            remote_batch_size=3,
        )
    assert res1["yielded"] is True and not res1["complete"] and res1["voiced"] >= 1
    assert len(failures) == 2  # saw both 429 and 503 retries
    batches_after_run1 = len(batch_calls)
    assert batches_after_run1 == 1

    # Second run finishes remaining segments without re-requesting already-committed segments.
    async with aiohttp.ClientSession() as session:
        res2 = await narrator_voice.voice_book_narrator(
            app, session, BOOK_ID,
            batch_size=2,
            remote_batch_size=3,
        )
    assert res2["complete"] is True and res2["voiced"] == 4
    assert len(batch_calls) > batches_after_run1

    # Verify all 4 segments stored in .elvenbook, including multi-piece reassembled segment c0p1n0!
    eb_path = tmp_path / "books" / BOOK_ID / "book.elvenbook"
    with zipfile.ZipFile(eb_path) as z:
        index = json.loads(z.read("audio/index.json"))
        assert set(index) == {"c0p0n0:base", "c0p1n0:base", "c0p2n0:base", "c0p3n0:base"}
        for k, entry in index.items():
            assert entry["engine"] == "omnivoice-batch" and entry["bitrate"] == "64k" and entry["voice"] == "story"
        # Multi-piece long_para was reassembled in exact piece order:
        from elvenreader_server.text import MAX_CHUNK_CHARS, split_for_synthesis

        expected_pieces = split_for_synthesis(long_para, MAX_CHUNK_CHARS)
        assert len(expected_pieces) >= 2
        expected_pcm = b"".join(p.encode("utf-8")[:8].ljust(8, b"_") * 4 for p in expected_pieces)
        assert z.read(index["c0p1n0:base"]["entry"]) == b"OggS-B-" + expected_pcm


async def test_per_book_narrator_voice_persists_and_preserves_prevoiced_base_clips(aiohttp_client, tmp_path, monkeypatch):
    from elvenreader_server import app as app_module

    add_narrator_voices(tmp_path)

    async def fake_encode_audio(pcm: bytes, rate: int, fmt: str) -> tuple[bytes, str]:
        return b"OggS-VX-" + pcm, OPUS_CONTENT_TYPE

    monkeypatch.setattr(app_module, "encode_audio", fake_encode_audio)
    monkeypatch.setattr(bookfile, "encode_opus", lambda pcm, rate: b"OggS-VX-" + pcm)

    app = make_app(make_cfg(tmp_path, default_voice="fallback"), specs={"fake": FAKE_ENGINE})
    store = app[DRAMA_STORE_KEY]
    store.save_book(BOOK_ID, BOOK)
    script = {
        "status": "done", "progress": 1.0, "detail": "", "model": "",
        "characters": {"anna": {"name": "Anna", "gender": "female", "role": "main", "voice": "ch-anna"}},
        "lines": {"c0p1q0": {"speaker": "anna", "delivery": "warm"}},
        "corrections": {}, "chunks_done": [], "narration": [],
        "base_narrator": {"voice": "myne", "gender": "female", "mc": "anna"},
    }
    store.save_script(BOOK_ID, script)
    client = await aiohttp_client(app)

    # Pre-store omnivoice-batch .base.opus clips in "myne" voice for every speakable segment.
    segs = bookfile.segments(BOOK, ScriptStore.public(script))
    myne_voice = app[app_module.VOICES_KEY].get("myne")
    entries = app_module.pronunciations_for(app, BOOK_ID)
    prevoiced = []
    for idx, seg in enumerate(segs):
        content = narrator_voice.base_content_hash(seg["text"], entries, myne_voice.fingerprint, "English")
        prevoiced.append({
            "seg": seg, "rate": 24000, "duration": 1.2,
            "data": b"OggS-PREVOICED-" + bytes([idx + 1]) * 128,
            "key": f"pre-key-{idx}", "content": content,
        })
    bookfile.store_base_clips(app, BOOK_ID, prevoiced, myne_voice, "omnivoice-batch")

    # Read-only user cannot PATCH /api/books/{id}/narrator-voice (403).
    reader = await (await client.post("/api/users", json={"name": "Reader"}, headers=AUTH)).json()
    reader_auth = {"Authorization": f"Bearer {reader['token']}"}
    assert (await client.patch(f"/api/books/{BOOK_ID}/narrator-voice", json={"voice": "story"}, headers=reader_auth)).status == 403

    # Validation: character voice and unknown voice rejected (400).
    assert (await client.patch(f"/api/books/{BOOK_ID}/narrator-voice", json={"voice": "ch-anna"}, headers=AUTH)).status == 400
    assert (await client.patch(f"/api/books/{BOOK_ID}/narrator-voice", json={"voice": "ghost"}, headers=AUTH)).status == 400

    # Owner sets per-book narrator_voice to "story": persists on script, leaves base_narrator & global default_voice intact!
    r = await client.patch(f"/api/books/{BOOK_ID}/narrator-voice", json={"voice": "story"}, headers=AUTH)
    assert r.status == 200
    pub = await r.json()
    assert pub["narrator_voice"] == "story" and pub["base_narrator_voice"] == "myne"
    reloaded = await (await client.get(f"/api/books/{BOOK_ID}/script", headers=AUTH)).json()
    assert reloaded["narrator_voice"] == "story" and reloaded["base_narrator_voice"] == "myne"
    assert app[CONFIG_KEY].default_voice == "fallback"  # global default untouched

    # Synthesize speech in the new narrator voice ("story") and run bookfile.sync():
    # pre-voiced .base.opus clips in "myne" must NOT be overwritten or dropped!
    resp_new = await client.post("/api/tts", json={
        "text": segs[0]["text"], "book": BOOK_ID, "language": "English",
        "voice": "story", "format": "opus", "sentence_pause_ms": 0,
        "variant": "base", "segment": segs[0]["id"],
    }, headers=AUTH)
    story_bytes = await resp_new.read()
    assert resp_new.status == 200 and resp_new.headers["X-Cache"] == "miss" and story_bytes != prevoiced[0]["data"]

    bookfile.sync(app, BOOK_ID)
    path = tmp_path / "books" / BOOK_ID / "book.elvenbook"
    with zipfile.ZipFile(path) as z:
        index = json.loads(z.read("audio/index.json"))
        for idx, seg in enumerate(segs):
            slot = index[f"{seg['id']}:base"]
            assert slot["engine"] == "omnivoice-batch" and slot["voice"] == "myne"
            assert z.read(slot["entry"]) == prevoiced[idx]["data"]
        assert {"voices/myne.json", "voices/myne.wav", "voices/story.json", "voices/story.wav"} <= set(z.namelist())

    # Stored pre-voiced "myne" clip still serves byte-exact via variant="base" (e.g. 30s fallback).
    resp_pre = await client.post("/api/tts", json={
        "text": segs[0]["text"], "book": BOOK_ID, "language": "English",
        "voice": "myne", "format": "opus", "sentence_pause_ms": 0,
        "variant": "base", "segment": segs[0]["id"],
    }, headers=AUTH)
    assert resp_pre.status == 200 and resp_pre.headers["X-Cache"] == "file"
    assert await resp_pre.read() == prevoiced[0]["data"]

    # Clearing narrator_voice with null resets cleanly to "".
    r_clr = await client.patch(f"/api/books/{BOOK_ID}/narrator-voice", json={"voice": None}, headers=AUTH)
    assert r_clr.status == 200 and (await r_clr.json())["narrator_voice"] == ""


async def test_patch_base_narrator_sets_user_flag_queues_and_replaces_base_clips(aiohttp_client, aiohttp_server, tmp_path, monkeypatch):
    import base64

    add_narrator_voices(tmp_path)
    monkeypatch.setattr(bookfile, "encode_opus", lambda pcm, rate: b"OggS-NEW-" + pcm[:32])

    async def fake_batch_speech(request: web.Request) -> web.Response:
        body = await request.json()
        texts = body["input"]
        audio_b64 = [base64.b64encode(wav_bytes(b"\x33\x00" * 600, 24000)).decode("ascii") for _ in texts]
        return web.json_response({"audio": audio_b64, "sample_rate": 24000})

    remote_app = web.Application()
    remote_app.router.add_post("/v1/audio/speech", fake_batch_speech)
    remote = await aiohttp_server(remote_app)

    cfg = make_cfg(
        tmp_path, default_voice="fallback",
        tts_remote_url=f"http://127.0.0.1:{remote.port}/v1",
        tts_remote_model="omnivoice-batch",
    )
    app = make_app(cfg, specs={"fake": FAKE_ENGINE})
    store = app[DRAMA_STORE_KEY]
    store.save_book(BOOK_ID, BOOK)
    script = {
        "status": "done", "progress": 1.0, "detail": "", "model": "",
        "characters": {"anna": {"name": "Anna", "gender": "female", "role": "main", "voice": "ch-anna"}},
        "lines": {"c0p1q0": {"speaker": "anna", "delivery": "warm"}},
        "corrections": {}, "chunks_done": [], "narration": [],
        "base_narrator": {"voice": "myne", "gender": "female", "mc": "anna"},
        "narrator_voiced": {"voice": "myne", "engine": "omnivoice-batch", "segments": 4, "voiced": 4, "complete": True},
    }
    store.save_script(BOOK_ID, script)

    # Pre-store old "myne" .base.opus clips so we can verify replacement.
    from elvenreader_server import app as app_module

    segs = bookfile.segments(BOOK, ScriptStore.public(script))
    myne_voice = app[app_module.VOICES_KEY].get("myne")
    entries = app_module.pronunciations_for(app, BOOK_ID)
    old_batch = [{
        "seg": seg, "rate": 24000, "duration": 1.0,
        "data": b"OggS-OLD-" + bytes([i + 1]) * 32,
        "key": f"old-key-{i}",
        "content": narrator_voice.base_content_hash(seg["text"], entries, myne_voice.fingerprint, "English"),
    } for i, seg in enumerate(segs)]
    bookfile.store_base_clips(app, BOOK_ID, old_batch, myne_voice, "omnivoice-batch")

    client = await aiohttp_client(app)

    # Read-only user gets 403.
    reader = await (await client.post("/api/users", json={"name": "Reader"}, headers=AUTH)).json()
    reader_auth = {"Authorization": f"Bearer {reader['token']}"}
    assert (await client.patch(f"/api/books/{BOOK_ID}/base-narrator", json={"voice": "story"}, headers=reader_auth)).status == 403

    # Owner changes base narrator to "story" in Book Settings:
    r = await client.patch(f"/api/books/{BOOK_ID}/base-narrator", json={"voice": "story"}, headers=AUTH)
    assert r.status == 200
    pub = await r.json()
    assert pub["base_narrator_voice"] == "story" and pub["base_narrator_user"] is True
    assert pub["narrator_voiced"] is False  # marked incomplete for re-voicing

    # ensure_base_narrator() preserves the user's explicit choice (does not revert to female MC "myne").
    kept_choice = narrator_voice.ensure_base_narrator(app, BOOK_ID, save=True)
    assert kept_choice["voice"] == "story" and kept_choice["user"] is True

    # Verify the book is queued in /api/queue for narrator re-voicing (or already actively being voiced!).
    q = await (await client.get("/api/queue", headers=AUTH)).json()
    queued_ids = [b["id"] for b in q.get("narrator_queued") or []]
    cur_id = (q.get("narrator_voicing") or {}).get("id")
    assert BOOK_ID in queued_ids or cur_id == BOOK_ID or store.script(BOOK_ID)["narrator_voiced"].get("complete")

    # Run voice_book_narrator() to replace old "myne" .base.opus clips with "story".
    async with aiohttp.ClientSession() as session:
        res = await narrator_voice.voice_book_narrator(app, session, BOOK_ID)
    assert res["complete"] is True and res["voiced"] == len(segs)

    eb_path = tmp_path / "books" / BOOK_ID / "book.elvenbook"
    with zipfile.ZipFile(eb_path) as z:
        index = json.loads(z.read("audio/index.json"))
        for seg in segs:
            slot = index[f"{seg['id']}:base"]
            assert slot["voice"] == "story" and slot["engine"] == "omnivoice-batch"
            assert z.read(slot["entry"]).startswith(b"OggS-NEW-")


async def test_narrator_queue_reorder_persistence_and_preemption(aiohttp_client, tmp_path):
    from elvenreader_server.dramatize import ANALYZER_KEY, Analyzer, LocalLlm

    add_narrator_voices(tmp_path)
    # Point tts_remote_url at an unreachable local port so Analyzer keeps narrator_queued visible without
    # completing instantaneously, while we also test explicit preemption & text-analysis priority.
    cfg = make_cfg(tmp_path, default_voice="story", tts_remote_url="http://127.0.0.1:9/v1")
    app = make_app(cfg, specs={"fake": FAKE_ENGINE})
    store = app[DRAMA_STORE_KEY]
    for idx, bid in enumerate(("b1", "b2", "b3")):
        store.save_book(bid, {**BOOK, "title": f"Book {idx + 1}"})
        store.save_script(bid, {
            "status": "done", "progress": 1.0, "detail": "", "model": "",
            "characters": {"hero": {"name": "Hero", "gender": "male", "role": "main"}},
            "lines": {}, "corrections": {}, "chunks_done": [], "narration": [],
            "base_narrator": {"voice": "story", "gender": "male", "mc": "hero"},
            "updated": 1000 + idx,
        })
    # Keep a text-analysis book queued so narrator backfill stays paused while we test reorder APIs!
    store.save_book("b_llm", {**BOOK, "title": "Queued Analysis"})
    store.save_script("b_llm", {
        "status": "queued", "progress": 0.0, "detail": "", "model": "",
        "characters": {}, "lines": {}, "corrections": {}, "chunks_done": [], "narration": [],
    })
    analyzer = app[ANALYZER_KEY]
    analyzer.queue.items.append("b_llm")

    client = await aiohttp_client(app)

    # Non-admin user cannot PUT /api/queue/narrator (403).
    reader = await (await client.post("/api/users", json={"name": "Reader"}, headers=AUTH)).json()
    reader_auth = {"Authorization": f"Bearer {reader['token']}"}
    assert (await client.put("/api/queue/narrator", json={"order": ["b1", "b2", "b3"]}, headers=reader_auth)).status == 403

    # PUT /api/queue/narrator sets custom order and persists to narrator-queue.json.
    r = await client.put("/api/queue/narrator", json={"order": ["b1", "b3", "b2"]}, headers=AUTH)
    assert r.status == 200
    q = await r.json()
    assert [b["id"] for b in q["narrator_queued"]] == ["b1", "b3", "b2"]
    saved = json.loads((tmp_path / "narrator-queue.json").read_text(encoding="utf-8"))
    assert saved["order"] == ["b1", "b3", "b2"]

    # POST /api/queue/narrator/{book}/now moves book to front; /bottom moves to end.
    q_now = await (await client.post("/api/queue/narrator/b2/now", headers=AUTH)).json()
    assert [b["id"] for b in q_now["narrator_queued"]] == ["b2", "b1", "b3"]
    q_bot = await (await client.post("/api/queue/narrator/b2/bottom", headers=AUTH)).json()
    assert [b["id"] for b in q_bot["narrator_queued"]] == ["b1", "b3", "b2"]
    assert (await client.post("/api/queue/narrator/nope/now", headers=AUTH)).status == 404
    assert (await client.post("/api/queue/narrator/nope/bottom", headers=AUTH)).status == 404
    assert (await client.put("/api/queue/narrator", json={"order": "bad"}, headers=AUTH)).status == 400

    # Persistence across Analyzer reload: fresh Analyzer loads exact saved order.
    fresh_analyzer = Analyzer(app, store, LocalLlm(cfg))
    assert fresh_analyzer._narrator_pending_books() == ["b1", "b3", "b2"]

    # Preemption: if b1 is currently running as narrator_current, narrator_now("b3") flags preempt & puts b3 first;
    # narrator_bottom("b1") also flags preempt & puts b1 last.
    fresh_analyzer.narrator_current = {"id": "b1", "kind": "narrator_voice"}
    assert fresh_analyzer.narrator_now("b3") is True
    assert fresh_analyzer._narrator_preempt is True
    assert fresh_analyzer._narrator_pending_books()[0] == "b3"
    fresh_analyzer._narrator_preempt = False
    fresh_analyzer.narrator_current = {"id": "b3", "kind": "narrator_voice"}
    assert fresh_analyzer.narrator_bottom("b3") is True
    assert fresh_analyzer._narrator_preempt is True
    assert fresh_analyzer._narrator_pending_books()[-1] == "b3"


async def test_narrator_audio_starts_once_a_new_books_voices_are_made(aiohttp_client, tmp_path, monkeypatch):
    """Casting goes on in the background after an analysis: the analyzer, idle by then, has to look again."""
    import asyncio

    from elvenreader_server import dramatize

    add_narrator_voices(tmp_path)
    app = make_app(make_cfg(tmp_path, default_voice="story", tts_remote_url="http://127.0.0.1:9/v1"), specs={"fake": FAKE_ENGINE})
    store = app[DRAMA_STORE_KEY]
    voiced = asyncio.Event()

    async def cast_voices(*a, **kw):
        return {"created": []}

    async def voice_book_narrator(app, session, book_id, **kw):
        s = store.script(book_id)
        s["narrator_voiced"] = {"complete": True, "voice": s["base_narrator"]["voice"]}
        store.save_script(book_id, s)
        voiced.set()
        return {"complete": True}

    monkeypatch.setattr(dramatize, "cast_voices", cast_voices)
    monkeypatch.setattr(narrator_voice, "voice_book_narrator", voice_book_narrator)
    await aiohttp_client(app)
    store.save_book(BOOK_ID, BOOK)
    store.save_script(BOOK_ID, {
        "status": "casting", "progress": 1.0, "detail": "", "model": "",
        "characters": {"hero": {"name": "Hero", "gender": "male", "role": "main"}},
        "lines": {}, "corrections": {}, "chunks_done": [], "narration": [],
    })
    await asyncio.sleep(0.3)
    assert not voiced.is_set()

    await dramatize.run_cast(app, BOOK_ID, "fake", background=True)
    await asyncio.wait_for(voiced.wait(), 5)


async def test_voice_book_narrator_batch_handles_zero_frame_wav_item(aiohttp_server, tmp_path, monkeypatch, caplog):
    import base64
    import logging

    # Verify parse_wav_pcm16 still rejects 0-frame WAV by default and rejects corrupt bytes even with allow_empty=True.
    empty_wav = wav_bytes(b"", 24000)
    with pytest.raises(ValueError):
        narrator_voice.parse_wav_pcm16(empty_wav)
    assert narrator_voice.parse_wav_pcm16(empty_wav, allow_empty=True) == (24000, b"")
    with pytest.raises(Exception):
        narrator_voice.parse_wav_pcm16(b"not a wav at all", allow_empty=True)

    add_narrator_voices(tmp_path)
    monkeypatch.setattr(narrator_voice, "REMOTE_RETRY_FIRST_S", 0.01)
    monkeypatch.setattr(narrator_voice, "REMOTE_RETRY_MAX_S", 0.05)
    monkeypatch.setattr(bookfile, "encode_opus", lambda pcm, rate: b"OggS-Z-" + pcm)

    # 64-paragraph book where paragraph 17 returns a valid 0-frame WAV header from OmniVoice.
    paras = [f"Paragraph {i} spoken cleanly." for i in range(64)]
    paras[17] = "§17"
    book_64 = {
        "title": "Overlord Test, Vol. 1",
        "author": "Author",
        "language": "en",
        "chapters": [{"title": "Chapter 1", "paragraphs": paras, "quotes": []}],
    }

    batch_calls = 0
    failures: list[str] = []

    async def fake_batch_speech(request: web.Request) -> web.Response:
        nonlocal batch_calls
        batch_calls += 1
        body = await request.json()
        texts = body["input"]
        audio_b64 = []
        for t in texts:
            if t == "§17":
                audio_b64.append(base64.b64encode(wav_bytes(b"", 24000)).decode("ascii"))
            else:
                tag = t.encode("utf-8")[:12].ljust(12, b"_")
                audio_b64.append(base64.b64encode(wav_bytes(tag * 4, 24000)).decode("ascii"))
        return web.json_response({"audio": audio_b64, "sample_rate": 24000})

    remote_app = web.Application()
    remote_app.router.add_post("/v1/audio/speech", fake_batch_speech)
    remote = await aiohttp_server(remote_app)

    cfg = make_cfg(
        tmp_path,
        default_voice="story",
        tts_remote_url=f"http://127.0.0.1:{remote.port}/v1",
        tts_remote_model="omnivoice-batch",
    )
    app = make_app(cfg, specs={"fake": FAKE_ENGINE})
    store = app[DRAMA_STORE_KEY]
    store.save_book(BOOK_ID, book_64)
    store.save_script(BOOK_ID, {
        "status": "done", "progress": 1.0, "detail": "", "model": "",
        "characters": {"hero": {"name": "Hero", "gender": "male", "role": "main"}},
        "lines": {}, "corrections": {}, "chunks_done": [], "narration": [],
    })

    with caplog.at_level(logging.WARNING, logger="elvenreader.narrator"):
        async with aiohttp.ClientSession() as session:
            res = await narrator_voice.voice_book_narrator(
                app, session, BOOK_ID, on_failure=failures.append, remote_batch_size=64,
            )

    assert batch_calls == 1 and failures == []
    assert res["complete"] is True and res["voiced"] == 64 and res["segments"] == 64 and res["added"] == 64
    assert any(BOOK_ID in rec.message and "c0p17n0" in rec.message for rec in caplog.records)

    eb_path = tmp_path / "books" / BOOK_ID / "book.elvenbook"
    with zipfile.ZipFile(eb_path) as z:
        index = json.loads(z.read("audio/index.json"))
        assert len(index) == 64
        # Empty segment stored as 100 ms silent placeholder (2400 zero samples = 4800 zero bytes at 24 kHz).
        slot17 = index["c0p17n0:base"]
        assert slot17["duration"] == pytest.approx(0.1)
        assert z.read(slot17["entry"]) == b"OggS-Z-" + (b"\x00\x00" * 2400)
        # Other items preserved exact audio.
        expected0 = "Paragraph 0 spoken cleanly.".encode("utf-8")[:12].ljust(12, b"_") * 4
        assert z.read(index["c0p0n0:base"]["entry"]) == b"OggS-Z-" + expected0
        expected63 = "Paragraph 63 spoken cleanly.".encode("utf-8")[:12].ljust(12, b"_") * 4
        assert z.read(index["c0p63n0:base"]["entry"]) == b"OggS-Z-" + expected63

    # Second run sees all 64 slots present and makes 0 remote calls (never loops).
    async with aiohttp.ClientSession() as session:
        res2 = await narrator_voice.voice_book_narrator(app, session, BOOK_ID, remote_batch_size=64)
    assert res2["complete"] is True and res2["added"] == 0 and batch_calls == 1


async def test_narrator_queue_defaults_to_series_order_and_respects_manual_order(aiohttp_client, tmp_path):
    from elvenreader_server.dramatize import ANALYZER_KEY

    add_narrator_voices(tmp_path)
    cfg = make_cfg(tmp_path, default_voice="story", tts_remote_url="http://127.0.0.1:9/v1")
    app = make_app(cfg, specs={"fake": FAKE_ENGINE})
    store = app[DRAMA_STORE_KEY]

    # Pause narrator backfill with a queued analysis book so we inspect exact queue ordering cleanly.
    store.save_book("b_llm", {**BOOK, "title": "Queued Analysis"})
    store.save_script("b_llm", {
        "status": "queued", "progress": 0.0, "detail": "", "model": "",
        "characters": {}, "lines": {}, "corrections": {}, "chunks_done": [], "narration": [],
    })
    analyzer = app[ANALYZER_KEY]
    analyzer.queue.items.append("b_llm")

    # Add done books with deliberately scrambled updated timestamps and titles.
    books_meta = [
        ("solo_z", "Zebra Novel", 9000),
        ("sw45", "Silent Witch, Vol. 4.5", 8000),
        ("sw10", "Silent Witch, Vol. 10", 7000),
        ("sw2", "Silent Witch, Vol. 2", 6000),
        ("bw21", "Bookworm: Part 2 Volume 1", 5000),
        ("bw12", "Bookworm: Part 1 Volume 2", 4000),
        ("sw1", "Silent Witch, Vol. 1", 3000),
        ("solo_a", "Alpha Novel", 2000),
    ]
    for bid, title, upd in books_meta:
        store.save_book(bid, {**BOOK, "title": title})
        store.save_script(bid, {
            "status": "done", "progress": 1.0, "detail": "", "model": "",
            "characters": {"hero": {"name": "Hero", "gender": "male", "role": "main"}},
            "lines": {}, "corrections": {}, "chunks_done": [], "narration": [],
            "base_narrator": {"voice": "story", "gender": "male", "mc": "hero"},
            "updated": upd,
        })

    # Default narrator queue (no narrator-queue.json) sorts strictly by series + numerical volume, then standalones.
    assert analyzer._narrator_pending_books() == [
        "bw12", "bw21",
        "sw1", "sw2", "sw45", "sw10",
        "solo_a", "solo_z",
    ]

    # Manual reorder via PUT /api/queue/narrator is preserved, and any newly added books append in series order.
    client = await aiohttp_client(app)
    r = await client.put("/api/queue/narrator", json={"order": ["solo_z", "bw21"]}, headers=AUTH)
    assert r.status == 200
    assert [b["id"] for b in (await r.json())["narrator_queued"]][:2] == ["solo_z", "bw21"]

    for bid, title in (("ov3", "Overlord, Vol. 3"), ("ov1", "Overlord, Vol. 1")):
        store.save_book(bid, {**BOOK, "title": title})
        store.save_script(bid, {
            "status": "done", "progress": 1.0, "detail": "", "model": "",
            "characters": {"hero": {"name": "Hero", "gender": "male", "role": "main"}},
            "lines": {}, "corrections": {}, "chunks_done": [], "narration": [],
            "base_narrator": {"voice": "story", "gender": "male", "mc": "hero"},
        })
    pending_after = analyzer._narrator_pending_books()
    assert pending_after[:2] == ["solo_z", "bw21"]
    assert pending_after[-2:] == ["ov1", "ov3"]


async def test_voice_book_narrator_length_bucketing_and_pipelining(aiohttp_server, tmp_path, monkeypatch):
    import asyncio
    import base64

    add_narrator_voices(tmp_path)
    monkeypatch.setattr(bookfile, "encode_opus", lambda pcm, rate: b"OggS-P-" + pcm[:32])

    # Interleave very short and much longer paragraphs so length-bucketing must reorder within the window.
    paragraphs = [
        "Long paragraph zero " + ("alpha beta gamma " * 10),
        "Short one.",
        "Long paragraph two " + ("delta epsilon zeta " * 10),
        "Short three.",
        "Long paragraph four " + ("eta theta iota " * 10),
        "Short five.",
        "Long paragraph six " + ("kappa lambda mu " * 10),
        "Short seven.",
    ]
    piped_book = {
        "title": "Pipelined Book",
        "author": "Author",
        "language": "en",
        "chapters": [{"title": "Ch 1", "paragraphs": paragraphs, "quotes": []}],
    }

    batch_calls: list[list[str]] = []
    active = 0
    peak_active = 0

    async def fake_batch_speech(request: web.Request) -> web.Response:
        nonlocal active, peak_active
        body = await request.json()
        texts = body["input"]
        batch_calls.append(texts)
        active += 1
        peak_active = max(peak_active, active)
        try:
            await asyncio.sleep(0.04)
            audio_b64 = [base64.b64encode(wav_bytes(b"\x11\x00" * 400, 24000)).decode("ascii") for _ in texts]
            return web.json_response({"audio": audio_b64, "sample_rate": 24000})
        finally:
            active -= 1

    remote_app = web.Application()
    remote_app.router.add_post("/v1/audio/speech", fake_batch_speech)
    remote = await aiohttp_server(remote_app)

    cfg = make_cfg(
        tmp_path,
        default_voice="story",
        tts_remote_url=f"http://127.0.0.1:{remote.port}/v1",
        tts_remote_model="omnivoice-batch",
    )
    app = make_app(cfg, specs={"fake": FAKE_ENGINE})
    store = app[DRAMA_STORE_KEY]
    store.save_book(BOOK_ID, piped_book)
    store.save_script(BOOK_ID, {
        "status": "done", "progress": 1.0, "detail": "", "model": "",
        "characters": {"hero": {"name": "Hero", "gender": "male", "role": "main"}},
        "lines": {}, "corrections": {}, "chunks_done": [], "narration": [],
    })

    async with aiohttp.ClientSession() as session:
        res = await narrator_voice.voice_book_narrator(
            app, session, BOOK_ID,
            batch_size=2,
            remote_batch_size=2,
            max_in_flight=2,
        )
    assert res["complete"] is True and res["voiced"] == len(paragraphs)
    assert len(batch_calls) == 4
    # Batches 0 and 1 must contain all 4 short lines; batches 2 and 3 must contain the 4 long lines.
    assert all(len(t) < 20 for t in batch_calls[0] + batch_calls[1])
    assert all(len(t) > 100 for t in batch_calls[2] + batch_calls[3])
    # Pipelining ran batches concurrently after batch 0 probed cleanly.
    assert peak_active >= 2



