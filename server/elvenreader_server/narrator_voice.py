"""Automatic narrator-only voice selection (by MC gender) and remote pre-voicing (OmniVoice).

Every analysed book gets a deterministic `base_narrator` choice based on its protagonist's gender
(male -> The Storyteller, female -> Narrator Myne, unknown -> site default_voice). Between LLM
analyses, finished books are pre-voiced end-to-end in that single narrator voice via an
OpenAI-compatible `/v1/audio/speech` endpoint (e.g. OmniVoice behind llama-swap-queue) and stored as
64 kbit/s mono `.base.opus` clips inside `book.elvenbook`.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import logging
import subprocess
import time
import wave
from typing import Callable

import aiohttp
import numpy as np
from aiohttp import ClientError, web

from .audio import OPUS_BITRATE, normalize, pcm_duration_s, tighten
from .cache import cache_key
from .config import ServerConfig
from .pronunciation import apply as apply_pronunciations
from .sounds import render as render_sounds
from .text import MAX_CHUNK_CHARS, MAX_TEXT_CHARS, clean_text, is_speakable, split_for_synthesis

logger = logging.getLogger("elvenreader.narrator")

MALE_VOICE_NAME = "the storyteller"
FEMALE_VOICE_NAME = "narrator myne"
REMOTE_TTS_TIMEOUT = aiohttp.ClientTimeout(total=1800, sock_connect=30)
REMOTE_RETRY_FIRST_S = 5.0
REMOTE_RETRY_MAX_S = 120.0
REMOTE_BATCH_SIZE = 64  # 4 workers (2 per GPU) x batch=16 on omnivoice-batch
REMOTE_BATCH_MAX_CHARS = 16_000  # keep base64 WAV JSON well under llama-swap-queue's 128 MiB cap
REMOTE_IN_FLIGHT = 2  # keep 2 batches in flight to hide WireGuard download + local Opus encode
LENGTH_BUCKET_WINDOW = 512  # length-sort within 512-segment windows (minimal padding + early chapters first)
ENCODE_CONCURRENCY = 8
BATCH_SIZE = 64


class BatchUnsupportedError(Exception):
    """Raised when a remote /v1/audio/speech endpoint does not accept list `input` batches."""


def _json_bytes(obj) -> bytes:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _normalize_gender(value: object) -> str | None:
    s = str(value or "").strip().lower()
    if not s or s == "unknown":
        return None
    if s.startswith("m"):
        return "male"
    if s.startswith("f"):
        return "female"
    return None


def _character_gender(char: dict | None) -> str | None:
    if not isinstance(char, dict):
        return None
    prof = char.get("profile")
    if isinstance(prof, dict):
        g = _normalize_gender(prof.get("gender"))
        if g:
            return g
    return _normalize_gender(char.get("gender"))


def _resolve_gender_voice(gender: str | None, voices, cfg: ServerConfig) -> str:
    if gender == "male":
        if cfg.narrator_voice_male and voices.get(cfg.narrator_voice_male) is not None:
            return cfg.narrator_voice_male
        for v in voices.list():
            if v.source != "character" and v.name.strip().casefold() == MALE_VOICE_NAME:
                return v.id
    elif gender == "female":
        if cfg.narrator_voice_female and voices.get(cfg.narrator_voice_female) is not None:
            return cfg.narrator_voice_female
        for v in voices.list():
            if v.source != "character" and v.name.strip().casefold() == FEMALE_VOICE_NAME:
                return v.id
    default = voices.default(cfg.default_voice)
    return default.id if default is not None else ""


def _narration_weights(narration: list, book: dict | None) -> tuple[list[tuple[str, int, int]], int]:
    """Return ([(cid, weight, first_order)], total_paragraphs) for non-null narrating character IDs, sorted by weight desc."""
    if not narration:
        return [], 0
    chapters = (book or {}).get("chapters") or []
    weights: dict[str, int] = {}
    first: dict[str, int] = {}
    total_paras = 0
    if chapters:
        # Compute exact paragraph span per narration run across the book.
        ch_lens = [len(ch.get("paragraphs") or []) for ch in chapters]
        offsets: list[int] = []
        acc = 0
        for n in ch_lens:
            offsets.append(acc)
            acc += n
        total_paras = acc
        runs = sorted(narration, key=lambda r: (r[0], r[1]))
        for idx, run in enumerate(runs):
            ci, pi, cid = run[0], run[1], run[2]
            if not cid or ci >= len(offsets):
                continue
            start = offsets[ci] + min(pi, ch_lens[ci])
            if idx + 1 < len(runs) and runs[idx + 1][0] < len(offsets):
                nci, npi = runs[idx + 1][0], runs[idx + 1][1]
                end = offsets[nci] + min(npi, ch_lens[nci])
            else:
                end = total_paras
            span = max(1, end - start)
            weights[cid] = weights.get(cid, 0) + span
            first.setdefault(cid, idx)
    else:
        for idx, run in enumerate(narration):
            cid = run[2] if len(run) >= 3 else None
            if not cid:
                continue
            weights[cid] = weights.get(cid, 0) + 1
            first.setdefault(cid, idx)
    return sorted(((cid, w, first[cid]) for cid, w in weights.items()), key=lambda t: (-t[1], t[2])), total_paras


def _earliest_appearances(lines: dict, book: dict | None) -> dict[str, int]:
    """Map character ID -> earliest quotation appearance index."""
    order: dict[str, int] = {}
    if book and book.get("chapters"):
        idx = 0
        for ch in book["chapters"]:
            for q in ch.get("quotes") or []:
                qid = q[0]
                sp = (lines.get(qid) or {}).get("speaker")
                if sp and sp not in order:
                    order[sp] = idx
                idx += 1
    else:
        for idx, line in enumerate(lines.values()):
            sp = line.get("speaker")
            if sp and sp not in order:
                order[sp] = idx
    return order


def choose_base_narrator(script: dict, voices, cfg: ServerConfig, book: dict | None = None) -> dict:
    """Deterministically choose the book's narrator-only voice from the MC's gender.

    1. Dominant first-person narrator from `script["narration"]` (or `script["narrator"]`), if gendered.
    2. Otherwise, main characters (`role == "main"` first) by highest line count (tie-break: earliest appearance).
    3. Map male -> Storyteller, female -> Narrator Myne, unknown -> site default_voice.
    """
    from .dramatize import ScriptStore, find_character

    chars = script.get("characters") or {}
    mc_cid: str | None = None
    gender: str | None = None

    # 1. Dominant first-person narrator (must cover >= 20% of paragraphs when book length is known, so a
    # short author afterword in a third-person novel doesn't override the main protagonist).
    nar_weights, total_paras = _narration_weights(script.get("narration") or [], book)
    for cid, weight, _ in nar_weights:
        if total_paras >= 50 and weight < total_paras * 0.2:
            continue
        g = _character_gender(chars.get(cid))
        if g:
            mc_cid, gender = cid, g
            break

    if gender is None and script.get("narration") and isinstance(script.get("narrator"), str) and script["narrator"].strip():
        narr_name = script["narrator"].strip()
        author = str((book or {}).get("author") or "").strip().casefold()
        if not author or narr_name.casefold() != author:
            cid = find_character(script, narr_name)
            if cid:
                g = _character_gender(chars.get(cid))
                if g:
                    mc_cid, gender = cid, g

    # 2. Main character fallback (third-person narration or ungendered narrator)
    if gender is None and chars:
        public = ScriptStore.public(script)
        lines = public.get("lines") or {}
        counts: dict[str, int] = {}
        for line in lines.values():
            sp = line.get("speaker")
            if sp:
                counts[sp] = counts.get(sp, 0) + 1
        earliest = _earliest_appearances(lines, book)
        fallback_order = {cid: i for i, cid in enumerate(chars)}
        ranked = sorted(
            chars.items(),
            key=lambda kv: (
                0 if kv[1].get("role") == "main" else 1,
                -counts.get(kv[0], 0),
                earliest.get(kv[0], 10**9 + fallback_order[kv[0]]),
            ),
        )
        for cid, c in ranked:
            g = _character_gender(c)
            if g:
                mc_cid, gender = cid, g
                break

    voice_id = _resolve_gender_voice(gender, voices, cfg)
    return {"voice": voice_id, "gender": gender or "unknown", "mc": mc_cid}


def ensure_base_narrator(app: web.Application, book_id: str, *, save: bool = True) -> dict:
    """Compute and (if missing or referencing a deleted voice) save `script['base_narrator']`."""
    from .app import CONFIG_KEY, VOICES_KEY
    from .dramatize import DRAMA_STORE_KEY

    store = app[DRAMA_STORE_KEY]
    voices = app[VOICES_KEY]
    cfg = app[CONFIG_KEY]
    book = store.book(book_id)
    script = store.script(book_id)
    existing = script.get("base_narrator")
    if (
        isinstance(existing, dict)
        and (existing.get("user") or existing.get("gender") in ("male", "female"))
        and existing.get("voice")
        and voices.get(existing["voice"]) is not None
    ):
        return existing
    chosen = choose_base_narrator(script, voices, cfg, book)
    if save and chosen.get("voice") and existing != chosen:
        script["base_narrator"] = chosen
        store.save_script(book_id, script)
    return chosen


def base_final_text(raw_text: str, entries: list) -> str:
    """Engine-independent spoken text for base narrator clips (cleaned, sound marks flattened, respellings applied)."""
    text = render_sounds(clean_text(raw_text), None)
    return apply_pronunciations(text, entries, None)


def base_content_hash(raw_text: str, entries: list, voice_fingerprint: str, language: str | None) -> str:
    """Engine-independent content hash matching base narrator clips across OmniVoice and VoxCPM2."""
    final = base_final_text(raw_text, entries)
    return hashlib.sha256(_json_bytes([final, voice_fingerprint, None, language])).hexdigest()[:16]


def remote_tts_url(cfg: ServerConfig) -> str:
    url = (cfg.tts_remote_url or "").strip()
    if not url:
        url = (cfg.llm_remote_url or "").strip()
    return url.rstrip("/")


def parse_wav_pcm16(data: bytes, *, allow_empty: bool = False) -> tuple[int, bytes]:
    """Extract (sample_rate, mono PCM16LE bytes) from a WAV payload."""
    with wave.open(io.BytesIO(data), "rb") as w:
        rate = w.getframerate()
        channels = w.getnchannels()
        width = w.getsampwidth()
        frames = w.readframes(w.getnframes())
    if rate <= 0 or channels <= 0:
        raise ValueError("Empty or invalid WAV response")
    if width != 2:
        raise ValueError(f"Unsupported WAV sample width: {width}")
    if not frames:
        if allow_empty:
            return rate, b""
        raise ValueError("Empty or invalid WAV response")
    if channels == 1:
        return rate, frames
    arr = np.frombuffer(frames, dtype="<i2").reshape(-1, channels).mean(axis=1)
    return rate, np.clip(np.round(arr), -32768, 32767).astype("<i2").tobytes()


async def synthesize_remote_piece(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    owner: str,
    text: str,
    ref_audio_b64: str,
    ref_text: str | None,
    language: str | None,
    *,
    on_failure: Callable[[str], None] | None = None,
) -> tuple[int, bytes]:
    """Call POST <url>/audio/speech with infinite retry/backoff on transient errors or queue waits."""
    body: dict = {
        "model": model,
        "input": text,
        "response_format": "wav",
        "ref_audio": ref_audio_b64,
    }
    if ref_text:
        body["ref_text"] = ref_text
    if language:
        body["language"] = language
    headers = {"X-Queue-Owner": owner} if owner else None
    waits = 0

    async def backoff(why: str) -> None:
        nonlocal waits
        delay = min(REMOTE_RETRY_MAX_S, REMOTE_RETRY_FIRST_S * 2 ** waits)
        waits += 1
        if on_failure:
            on_failure(why)
        logger.warning("%s; retrying in %.0f s", why, delay)
        await asyncio.sleep(delay)

    while True:
        try:
            async with session.post(f"{url}/audio/speech", json=body, headers=headers,
                                    timeout=REMOTE_TTS_TIMEOUT) as r:
                status = r.status
                raw = await r.read()
        except (asyncio.TimeoutError, OSError, ClientError) as exc:
            await backoff(f"Remote TTS unreachable ({url}): {exc or type(exc).__name__}")
            continue
        if status == 429:
            await backoff("Remote TTS at request limit (HTTP 429)")
            continue
        if status in (500, 502, 503, 504):
            await backoff(f"Remote TTS HTTP {status}: {raw[:200].decode('utf-8', 'replace')}")
            continue
        if 400 <= status < 500:
            raise RuntimeError(f"Remote TTS HTTP {status}: {raw[:300].decode('utf-8', 'replace')}")
        try:
            return parse_wav_pcm16(raw, allow_empty=True)
        except (wave.Error, ValueError, EOFError) as exc:
            await backoff(f"Remote TTS returned unreadable WAV (HTTP {status}): {exc}")


async def synthesize_remote_batch(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    owner: str,
    texts: list[str],
    ref_audio_b64: str,
    ref_text: str | None,
    language: str | None,
    *,
    on_failure: Callable[[str], None] | None = None,
) -> list[tuple[int, bytes]]:
    """Call POST <url>/audio/speech with a batch list `input` (omnivoice-batch contract).

    Returns [(sample_rate, mono_pcm16_bytes), ...] in exact input order (empty bytes for empty items).
    Raises BatchUnsupportedError on HTTP 400/422 or raw WAV response so callers can fall back cleanly.
    """
    if not texts:
        return []
    body: dict = {
        "model": model,
        "input": list(texts),
        "response_format": "wav",
        "ref_audio": ref_audio_b64,
    }
    if ref_text:
        body["ref_text"] = ref_text
    if language:
        body["language"] = language
    headers = {"X-Queue-Owner": owner} if owner else None
    waits = 0

    async def backoff(why: str) -> None:
        nonlocal waits
        delay = min(REMOTE_RETRY_MAX_S, REMOTE_RETRY_FIRST_S * 2 ** waits)
        waits += 1
        if on_failure:
            on_failure(why)
        logger.warning("%s; retrying in %.0f s", why, delay)
        await asyncio.sleep(delay)

    while True:
        try:
            async with session.post(f"{url}/audio/speech", json=body, headers=headers,
                                    timeout=REMOTE_TTS_TIMEOUT) as r:
                status = r.status
                raw = await r.read()
        except (asyncio.TimeoutError, OSError, ClientError) as exc:
            await backoff(f"Remote TTS batch unreachable ({url}): {exc or type(exc).__name__}")
            continue
        if status == 429:
            await backoff("Remote TTS batch at request limit (HTTP 429)")
            continue
        if status in (500, 502, 503, 504):
            await backoff(f"Remote TTS batch HTTP {status}: {raw[:200].decode('utf-8', 'replace')}")
            continue
        if status in (400, 422):
            raise BatchUnsupportedError(f"HTTP {status}: {raw[:200].decode('utf-8', 'replace')}")
        if 400 <= status < 500:
            raise RuntimeError(f"Remote TTS batch HTTP {status}: {raw[:300].decode('utf-8', 'replace')}")
        if raw.startswith(b"RIFF"):
            raise BatchUnsupportedError("Remote TTS returned raw WAV instead of batch JSON")
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            await backoff(f"Remote TTS batch returned unreadable JSON (HTTP {status}): {exc}")
            continue
        audio_list = payload.get("audio") if isinstance(payload, dict) else None
        if not isinstance(audio_list, list) or len(audio_list) != len(texts):
            await backoff(f"Remote TTS batch response length mismatch (got {len(audio_list) if isinstance(audio_list, list) else type(audio_list).__name__}, expected {len(texts)})")
            continue
        default_sr = int(payload.get("sample_rate") or 24000)
        try:
            out: list[tuple[int, bytes]] = []
            for b64_wav in audio_list:
                if not b64_wav:
                    out.append((default_sr, b""))
                    continue
                wav_bytes = base64.b64decode(b64_wav)
                out.append(parse_wav_pcm16(wav_bytes, allow_empty=True))
            return out
        except (ValueError, wave.Error, EOFError) as exc:
            await backoff(f"Remote TTS batch returned unreadable WAV item: {exc}")


EMPTY_CLIP_S = 0.1


def _silent_opus_placeholder(rate: int) -> tuple[int, float, bytes]:
    """Encode a brief silent 64k mono Opus clip when remote TTS produces 0 audio frames."""
    from .bookfile import encode_opus

    out_rate = rate if rate > 0 else 24000
    samples = max(1, int(round(out_rate * EMPTY_CLIP_S)))
    pcm = b"\x00\x00" * samples
    return out_rate, pcm_duration_s(pcm, out_rate), encode_opus(pcm, out_rate)


def _finish_and_encode_opus(cfg: ServerConfig, rate: int, pcm: bytes) -> tuple[int, float, bytes]:
    from .bookfile import encode_opus

    if cfg.trim_silence and pcm:
        pcm = tighten(pcm, rate)
    if cfg.level_speech and pcm:
        pcm = normalize(pcm, rate, None)
    if not pcm:
        return rate, 0.0, b""
    return rate, pcm_duration_s(pcm, rate), encode_opus(pcm, rate)


async def synthesize_remote_opus(
    session: aiohttp.ClientSession,
    cfg: ServerConfig,
    url: str,
    model: str,
    ref_audio_b64: str,
    ref_text: str | None,
    final_text: str,
    language: str | None,
    *,
    on_failure: Callable[[str], None] | None = None,
) -> tuple[int, float, bytes]:
    """Synthesize a segment via remote OmniVoice, apply tighten/normalize, and single-encode 64k mono Opus."""
    pieces = split_for_synthesis(final_text, MAX_CHUNK_CHARS)
    rate = 24000
    pcm_parts: list[bytes] = []
    for piece in pieces:
        rate, part = await synthesize_remote_piece(
            session, url, model, cfg.llm_remote_owner, piece, ref_audio_b64, ref_text, language,
            on_failure=on_failure,
        )
        pcm_parts.append(part)
    pcm = b"".join(pcm_parts)
    if not pcm:
        return rate, 0.0, b""
    return await asyncio.to_thread(_finish_and_encode_opus, cfg, rate, pcm)


def _pack_piece_batches(
    missing: list[tuple[dict, str, str]],
    max_pieces: int,
    *,
    bucket_window: int = LENGTH_BUCKET_WINDOW,
    max_chars: int = REMOTE_BATCH_MAX_CHARS,
) -> list[list[tuple[int, str, bool]]]:
    """Pack missing segments' split pieces into length-bucketed batches of at most `max_pieces`.

    Within each `bucket_window` of segments (preserving coarse chapter order so early chapters finish
    first), segments are sorted by their longest piece length so every remote batch holds similar-length
    pieces (minimizing diffusion/vocoder padding waste across workers). Whole segments are kept together
    in one batch whenever they fit, and `max_chars` caps worst-case base64 WAV payload size.
    """
    batches: list[list[tuple[int, str, bool]]] = []
    win = max(1, bucket_window)
    for start in range(0, len(missing), win):
        window_items: list[tuple[int, int, list[tuple[int, str, bool]]]] = []
        for seg_idx in range(start, min(len(missing), start + win)):
            _, final, _ = missing[seg_idx]
            pieces = split_for_synthesis(final, MAX_CHUNK_CHARS)
            if not pieces:
                continue
            tagged = [(seg_idx, p, i == len(pieces) - 1) for i, p in enumerate(pieces)]
            max_len = max(len(p) for p in pieces)
            window_items.append((max_len, len(pieces), tagged))
        window_items.sort(key=lambda item: (item[0], item[1]))

        cur: list[tuple[int, str, bool]] = []
        cur_chars = 0
        for _, _, tagged in window_items:
            seg_chars = sum(len(t) for _, t, _ in tagged)
            if len(tagged) <= max_pieces:
                if cur and (len(cur) + len(tagged) > max_pieces or (max_chars > 0 and cur_chars + seg_chars > max_chars)):
                    batches.append(cur)
                    cur = []
                    cur_chars = 0
                cur.extend(tagged)
                cur_chars += seg_chars
            else:
                if cur:
                    batches.append(cur)
                    cur = []
                    cur_chars = 0
                for off in range(0, len(tagged), max_pieces):
                    chunk = tagged[off : off + max_pieces]
                    if len(chunk) == max_pieces:
                        batches.append(chunk)
                    else:
                        cur = list(chunk)
                        cur_chars = sum(len(t) for _, t, _ in cur)
        if cur:
            batches.append(cur)
    return batches


async def voice_book_narrator(
    app: web.Application,
    session: aiohttp.ClientSession,
    book_id: str,
    *,
    should_yield: Callable[[], bool] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    on_failure: Callable[[str], None] | None = None,
    batch_size: int = BATCH_SIZE,
    remote_batch_size: int = REMOTE_BATCH_SIZE,
    max_in_flight: int = REMOTE_IN_FLIGHT,
) -> dict:
    """Pre-voice all missing speakable segments of `book_id` in its MC-matched base narrator voice via remote TTS.

    Uses length-bucketed 64-piece batched synthesis (`omnivoice-batch`) with overlapped HTTP prefetching
    and parallel background Opus encoding, automatically falling back to single-item requests if the
    server rejects list `input` (HTTP 400/422) or returns raw WAV.
    Resumable: skips segments that already have a valid 64k `:base` clip for `(voice, content)` in `book.elvenbook`.
    Commits every `batch_size` clips (and before yielding) so progress is durable and immediately playable.
    """
    from . import bookfile
    from .app import CONFIG_KEY, VOICES_KEY, pronunciations_for
    from .dramatize import DRAMA_STORE_KEY, ScriptStore
    from .zipappend import AppendZip

    cfg = app[CONFIG_KEY]
    url = remote_tts_url(cfg)
    model = (cfg.tts_remote_model or "omnivoice-batch").strip() or "omnivoice-batch"
    if not url:
        return {"skipped": "no remote TTS URL configured"}

    store = app[DRAMA_STORE_KEY]
    book = store.book(book_id)
    if book is None:
        return {"error": "no such book"}

    async with store.lock(book_id):
        base_info = ensure_base_narrator(app, book_id, save=True)
        script = store.script(book_id)

    voice_id = base_info.get("voice") or ""
    voice = app[VOICES_KEY].get(voice_id) if voice_id else None
    if voice is None or voice.wav_path is None or not voice.wav_path.exists():
        return {"error": f"base narrator voice {voice_id!r} not available"}

    public = ScriptStore.public(script)
    segs = bookfile.segments(book, public)
    entries = pronunciations_for(app, book_id)
    language = bookfile.LANGS.get((book.get("language") or "en")[:2].lower())

    # Ensure book.elvenbook exists with current metadata before reading audio/index.json.
    eb_path = bookfile.file_path(app, book_id)
    if not eb_path.exists():
        await asyncio.to_thread(bookfile.sync, app, book_id, 0)

    def _read_index() -> tuple[dict, set[str]]:
        if not eb_path.exists():
            return {}, set()
        z = AppendZip.open(eb_path)
        idx = json.loads(z.read("audio/index.json")) if "audio/index.json" in z else {}
        return idx, set(z.names())

    index, names = await asyncio.to_thread(_read_index)
    speakable: list[tuple[dict, str, str]] = []  # (seg, final_text, content_hash)
    missing: list[tuple[dict, str, str]] = []
    for seg in segs:
        cleaned = clean_text(seg["text"])
        if not is_speakable(cleaned) or len(cleaned) > MAX_TEXT_CHARS:
            continue
        final = base_final_text(seg["text"], entries)
        if not is_speakable(final):
            continue
        content = hashlib.sha256(_json_bytes([final, voice.fingerprint, None, language])).hexdigest()[:16]
        speakable.append((seg, final, content))
        slot = index.get(f"{seg['id']}{bookfile.BASE_SUFFIX}")
        if (
            slot is not None
            and slot.get("entry") in names
            and slot.get("voice") == voice.id
            and slot.get("content") == content
            and slot.get("bitrate") == OPUS_BITRATE
        ):
            continue
        missing.append((seg, final, content))

    total = len(speakable)
    done = total - len(missing)
    if on_progress:
        on_progress(done, total)

    async def _save_state(complete: bool) -> None:
        async with store.lock(book_id):
            s = store.script(book_id)
            s["base_narrator"] = base_info
            s["narrator_voiced"] = {
                "voice": voice.id,
                "engine": model,
                "segments": total,
                "voiced": done,
                "complete": complete,
                "updated": round(time.time()),
            }
            store.save_script(book_id, s)

    if not missing:
        await _save_state(True)
        return {"voiced": done, "segments": total, "added": 0, "complete": True, "yielded": False}

    ref_audio_b64 = base64.b64encode(voice.wav_path.read_bytes()).decode("ascii")
    pending: list[dict] = []
    added = 0
    yielded = False
    use_batch = True
    encode_sem = asyncio.Semaphore(ENCODE_CONCURRENCY)

    async def _flush() -> None:
        nonlocal pending
        if not pending:
            return
        batch = pending
        pending = []
        await asyncio.to_thread(bookfile.store_base_clips, app, book_id, batch, voice, model)
        await _save_state(done >= total)

    async def _encode_completed(completed: list[tuple[int, int, bytes]]) -> None:
        nonlocal done, added

        async def _one(seg_idx: int, rate: int, pcm: bytes) -> dict | None:
            seg, final, content = missing[seg_idx]
            out_rate = rate if rate > 0 else 24000
            async with encode_sem:
                try:
                    if pcm:
                        out_rate, duration_s, opus_bytes = await asyncio.to_thread(_finish_and_encode_opus, cfg, out_rate, pcm)
                    else:
                        duration_s, opus_bytes = 0.0, b""
                    if not opus_bytes:
                        logger.warning("%s/%s: remote TTS produced empty audio for %r; storing %.0f ms silent placeholder",
                                       book_id, seg["id"], final[:80], EMPTY_CLIP_S * 1000)
                        out_rate, duration_s, opus_bytes = await asyncio.to_thread(_silent_opus_placeholder, out_rate)
                except (RuntimeError, subprocess.SubprocessError) as exc:
                    logger.warning("%s/%s: failed to encode base narrator clip (%s)", book_id, seg["id"], exc)
                    return None
            if not opus_bytes:
                return None
            key = cache_key(
                engine=model, voice=voice.fingerprint, language=language,
                delivery=None, seed=voice.seed, text=final, trim=cfg.trim_silence, v=3,
            )
            return {
                "seg": seg,
                "rate": out_rate,
                "duration": duration_s,
                "data": opus_bytes,
                "key": key,
                "content": content,
            }

        encoded_items = await asyncio.gather(*(_one(si, r, p) for si, r, p in completed))
        for item in encoded_items:
            done += 1
            if item is not None:
                pending.append(item)
                added += 1
        if on_progress:
            on_progress(done, total)
        if len(pending) >= batch_size:
            await _flush()

    piece_batches = _pack_piece_batches(missing, max(1, remote_batch_size))
    accum: dict[int, tuple[int, list[bytes]]] = {}
    batch_idx = 0
    encode_task: asyncio.Task | None = None

    def _collect_completed(
        pbatch: list[tuple[int, str, bool]],
        results: list[tuple[int, bytes]],
    ) -> list[tuple[int, int, bytes]]:
        completed: list[tuple[int, int, bytes]] = []
        for (seg_idx, piece_text, is_last), (rate, pcm) in zip(pbatch, results):
            prev_rate, parts = accum.get(seg_idx, (rate, []))
            if pcm:
                parts.append(pcm)
            else:
                logger.warning("%s/%s: remote TTS returned 0-frame WAV for piece %r",
                               book_id, missing[seg_idx][0]["id"], piece_text[:80])
            if is_last:
                accum.pop(seg_idx, None)
                completed.append((seg_idx, rate or prev_rate, b"".join(parts)))
            else:
                accum[seg_idx] = (rate or prev_rate, parts)
        return completed

    async def _schedule_encode(completed: list[tuple[int, int, bytes]]) -> None:
        nonlocal encode_task
        if encode_task is not None:
            await encode_task
            encode_task = None
        if completed:
            encode_task = asyncio.create_task(_encode_completed(completed))

    async def _drain_encode() -> None:
        nonlocal encode_task
        if encode_task is not None:
            await encode_task
            encode_task = None

    def _start_batch_task(idx: int) -> tuple[int, list[tuple[int, str, bool]], asyncio.Task]:
        pbatch = piece_batches[idx]
        texts = [t for _, t, _ in pbatch]
        task = asyncio.create_task(
            synthesize_remote_batch(
                session, url, model, cfg.llm_remote_owner, texts, ref_audio_b64, voice.ref_text, language,
                on_failure=on_failure,
            )
        )
        return idx, pbatch, task

    try:
        # Probe with batch 0 solo first so HTTP 422 fallback and single-batch yields behave cleanly.
        if use_batch and batch_idx < len(piece_batches):
            if should_yield and should_yield():
                yielded = True
            else:
                pbatch0 = piece_batches[batch_idx]
                try:
                    results0 = await synthesize_remote_batch(
                        session, url, model, cfg.llm_remote_owner,
                        [t for _, t, _ in pbatch0], ref_audio_b64, voice.ref_text, language,
                        on_failure=on_failure,
                    )
                except BatchUnsupportedError as exc:
                    logger.info("%s: remote TTS does not support batch input (%s); falling back to single-item requests",
                                book_id, exc)
                    use_batch = False
                except RuntimeError as exc:
                    logger.warning("%s: batch request failed (%s); falling back to single-item for this batch", book_id, exc)
                    use_batch = False
                else:
                    completed0 = _collect_completed(pbatch0, results0)
                    batch_idx += 1
                    await _schedule_encode(completed0)

        # Pipelined batched loop: keep up to `max_in_flight` batches running on the remote GPU pool
        # while encoding and committing the previous batch in the background.
        if use_batch and not yielded and batch_idx < len(piece_batches):
            in_flight: list[tuple[int, list[tuple[int, str, bool]], asyncio.Task]] = []
            pipeline_depth = max(1, max_in_flight)
            next_to_dispatch = batch_idx

            def _refill() -> None:
                nonlocal next_to_dispatch, yielded
                while len(in_flight) < pipeline_depth and next_to_dispatch < len(piece_batches):
                    if should_yield and should_yield():
                        yielded = True
                        break
                    in_flight.append(_start_batch_task(next_to_dispatch))
                    next_to_dispatch += 1

            _refill()
            while in_flight:
                idx, pbatch, task = in_flight.pop(0)
                try:
                    results = await task
                except (BatchUnsupportedError, RuntimeError) as exc:
                    logger.warning("%s: pipelined batch %d failed (%s); falling back to single-item", book_id, idx, exc)
                    for _, _, other in in_flight:
                        other.cancel()
                    for _, _, other in in_flight:
                        try:
                            await other
                        except (asyncio.CancelledError, Exception):
                            pass
                    in_flight.clear()
                    use_batch = False
                    batch_idx = idx
                    break

                completed = _collect_completed(pbatch, results)
                batch_idx = idx + 1
                # Refill the remote GPU pipeline BEFORE awaiting background encode so GPUs never go idle.
                if not yielded:
                    _refill()
                await _schedule_encode(completed)

        await _drain_encode()

        # Single-item fallback mode: process remaining segments one by one (checking should_yield between each).
        if not use_batch and not yielded and batch_idx < len(piece_batches):
            remaining_seg_idxs: list[int] = []
            seen_s: set[int] = set()
            for pb in piece_batches[batch_idx:]:
                for seg_idx, _, _ in pb:
                    if seg_idx not in seen_s:
                        seen_s.add(seg_idx)
                        remaining_seg_idxs.append(seg_idx)
            for seg_idx in remaining_seg_idxs:
                if should_yield and should_yield():
                    yielded = True
                    break
                seg, final, content = missing[seg_idx]
                try:
                    rate, duration_s, opus_bytes = await synthesize_remote_opus(
                        session, cfg, url, model, ref_audio_b64, voice.ref_text, final, language,
                        on_failure=on_failure,
                    )
                    if not opus_bytes:
                        logger.warning("%s/%s: remote TTS produced empty audio for %r; storing %.0f ms silent placeholder",
                                       book_id, seg["id"], final[:80], EMPTY_CLIP_S * 1000)
                        rate, duration_s, opus_bytes = await asyncio.to_thread(_silent_opus_placeholder, rate)
                except (RuntimeError, subprocess.SubprocessError) as exc:
                    logger.warning("%s/%s: skipping base narrator clip (%s)", book_id, seg["id"], exc)
                    continue
                done += 1
                if opus_bytes:
                    key = cache_key(
                        engine=model, voice=voice.fingerprint, language=language,
                        delivery=None, seed=voice.seed, text=final, trim=cfg.trim_silence, v=3,
                    )
                    pending.append({
                        "seg": seg,
                        "rate": rate,
                        "duration": duration_s,
                        "data": opus_bytes,
                        "key": key,
                        "content": content,
                    })
                    added += 1
                if on_progress:
                    on_progress(done, total)
                if len(pending) >= batch_size:
                    await _flush()
    finally:
        if encode_task is not None and not encode_task.done():
            await encode_task

    await _flush()
    complete = not yielded and done >= total
    await _save_state(complete)
    return {"voiced": done, "segments": total, "added": added, "complete": complete, "yielded": yielded}
