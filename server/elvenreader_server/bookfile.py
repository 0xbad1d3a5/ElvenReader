"""Book files (.elvenbook): one file per book holding everything a reader needs, including the speech made so far.

It is a storage format, not something the website downloads: the server keeps `data/books/<id>/book.elvenbook`
up to date in the background, and the file can be copied to another server (POST /api/library/import) or read by
another client. Layout (a zip, written append-only; see zipappend.py):

    mimetype                      "application/x-elvenbook" (stored, first entry)
    manifest.json                 format, format_version, id, title, author, language, series, volume, engine,
                                  segments, voiced, cover, images ({EPUB path: entry}), created, updated
    text/book.json                chapters: title, paragraphs, quotes ([id, paragraph, start, end]),
                                  images ({paragraph: [EPUB paths]}, shown before it), end_images
    images/...                    the book's pictures (manifest.images maps EPUB paths to them), images/cover.jpg
    analysis/script.json          characters (cast: name, aliases, role, profile, voice...), lines
                                  ({quote id: speaker, delivery}), narration ([chapter, paragraph, narrator])
    analysis/segments.jsonl       the spoken units in reading order (see segments())
    analysis/pronunciations.json  the pronunciation entries that apply to the book
    voices/<id>.json, <id>.wav    every voice the book uses: description, reference clip and its transcript
    audio/index.json              {segment id: {entry, duration, rate, bitrate, voice, engine, key, content},
                                   "<id>:base": {..., segment, variant: "base"} when base narrator audio differs}
    audio/c<chapter>/<id>.opus    speech made so far, Ogg Opus mono 64 kbit/s, one clip per segment
    audio/c<chapter>/<id>.base.opus  optional base-narrator clip (characterization disabled) when it differs
    source/book.epub              the original EPUB
    x-server/script.json, meta.json   the server's own records, so an import loses nothing; readers ignore x-*

New clips are appended in batches, never one file write per sentence; replaced data stays behind as dead bytes
until the file is compacted (when more than a quarter of it is dead). Readers must ignore unknown keys and files.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import shutil
import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from aiohttp import web

from .audio import OPUS_BITRATE, normalize
from .text import MAX_TEXT_CHARS, clean_text, engine_text, is_speakable, trailing_pause_ms
from .zipappend import AppendZip, ZipFormatError

logger = logging.getLogger("elvenreader.bookfile")

FILE_NAME = "book.elvenbook"
SUFFIX = ".elvenbook"
MIMETYPE = b"application/x-elvenbook"
FORMAT = "elvenbook"
FORMAT_VERSION = 1
BASE_SUFFIX = ":base"
OFFLINE_CLIPS_MAX_BATCH = 500
CLIPS_PER_COMMIT = 300
COMPACT_MIN_DEAD = 16 << 20
COMPACT_DEAD_SHARE = 0.25
# The viewer's pauses after a passage: before the next passage of the same paragraph, a new paragraph, or a new scene
# (the EPUB's scene breaks, book.json "breaks").
SAME_PARAGRAPH_PAUSE_MS, PARAGRAPH_PAUSE_MS, SCENE_BREAK_PAUSE_MS = 120, 450, 1200
# Language names the engines take, by the book's language code (viewer.html: LANGS).
LANGS = {"en": "English", "de": "German", "fr": "French", "es": "Spanish", "it": "Italian", "pt": "Portuguese",
         "ja": "Japanese", "zh": "Chinese", "ko": "Korean", "ru": "Russian", "nl": "Dutch", "pl": "Polish"}
_BUSY = ("queued", "running", "casting")
_WRITING = ("running", "casting")  # a queued book doesn't change until its analysis runs: its file may follow edits


def _json_bytes(obj) -> bytes:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _segment_id(index_key: str, entry: dict | None = None) -> str:
    if entry and entry.get("segment"):
        return str(entry["segment"])
    return index_key[:-len(BASE_SUFFIX)] if index_key.endswith(BASE_SUFFIX) else index_key


def _is_base_entry(index_key: str, entry: dict | None = None) -> bool:
    return (entry is not None and entry.get("variant") == "base") or index_key.endswith(BASE_SUFFIX)


def _voiced_counts(index: dict) -> tuple[int, int, int]:
    """(distinct voiced segments, characterized clips, base-narrator clips)."""
    distinct = {_segment_id(k, v) for k, v in index.items()}
    base = sum(1 for k, v in index.items() if _is_base_entry(k, v))
    characterized = len(index) - base
    return len(distinct), characterized, base


# ---------------------------------------------------------------- segments


def narrator_at(narration: list, ci: int, pi: int) -> str | None:
    who = None
    for c, p, cid in narration:
        if c < ci or (c == ci and p <= pi):
            who = cid
        else:
            break
    return who


def _pieces(text: str, quotes: list, lines: dict) -> list[tuple]:
    """("n", start, end) narration and ("q", start, end, id) quotation pieces of a paragraph; quoted terms
    inside a sentence (mentions) stay in the narration."""
    out, pos = [], 0
    for qid, _, s, e in quotes:
        line = lines.get(qid)
        if line and line.get("mention") and not line.get("speaker"):
            continue
        if s > pos:
            out.append(("n", pos, s))
        out.append(("q", s, e, qid))
        pos = e
    if pos < len(text):
        out.append(("n", pos, len(text)))
    return out


_TUNING_NAMES = ("guidance", "temperature")  # app.TUNING: a line's own speech settings


def segments(book: dict, public: dict) -> list[dict]:
    """The book as the reader speaks it: one segment per narration piece or quotation, in reading order, each
    with its text, who voices it (a character id; None = the book's default narrator voice), the voice id set
    for that character (None = the default voice), delivery, and the pause to leave after it.

    Must match how viewer.html splits paragraphs (pieces(), renderParagraph()) and asks for speech
    (unitRequest()), or the clips stored here are not the ones the website plays."""
    chars = {c["id"]: c for c in public.get("characters", [])}
    lines = public.get("lines", {})
    narration = public.get("narration") or []
    out: list[dict] = []
    for ci, ch in enumerate(book.get("chapters", [])):
        by_para: dict[int, list] = {}
        for q in ch.get("quotes", []):
            by_para.setdefault(q[1], []).append(q)
        for pi, text in enumerate(ch.get("paragraphs", [])):
            narrator = chars.get(narrator_at(narration, ci, pi))
            n = 0
            for piece in _pieces(text, sorted(by_para.get(pi, []), key=lambda q: q[2]), lines):
                if piece[0] == "n":
                    _, s, e = piece
                    if not any(c.isalnum() for c in text[s:e]):
                        continue
                    out.append({"id": f"c{ci}p{pi}n{n}", "chapter": ci, "paragraph": pi, "start": s, "end": e,
                                "kind": "narration", "text": text[s:e].strip(),
                                "speaker": narrator["id"] if narrator else None,
                                "voice": narrator.get("voice") if narrator else None, "delivery": None})
                    n += 1
                    continue
                _, s, e, qid = piece
                line = lines.get(qid)
                c = chars.get(line["speaker"]) if line and line.get("speaker") else None
                # Quotations given to the narrator (signs, titles) are read in the narration's voice.
                reader = c or (narrator if line else None)
                out.append({"id": qid, "chapter": ci, "paragraph": pi, "start": s, "end": e, "kind": "quote",
                            "text": (line or {}).get("say") or text[s:e], "speaker": reader["id"] if reader else None,
                            "voice": reader.get("voice") if reader else None,
                            "delivery": line.get("delivery") if line else None,
                            **{k: line[k] for k in _TUNING_NAMES if line and line.get(k) is not None}})
    chapters = book.get("chapters", [])
    for i, seg in enumerate(out):
        nxt = out[i + 1] if i + 1 < len(out) else None
        same = nxt is not None and (nxt["chapter"], nxt["paragraph"]) == (seg["chapter"], seg["paragraph"])
        scene = (nxt is not None and not same
                 and nxt["paragraph"] in (chapters[nxt["chapter"]].get("breaks") or []))
        seg["pause_ms"] = trailing_pause_ms(clean_text(seg["text"]), SAME_PARAGRAPH_PAUSE_MS if same
                                            else SCENE_BREAK_PAUSE_MS if scene else PARAGRAPH_PAUSE_MS)
    return out


@dataclass
class Render:
    key: str  # the audio cache key /api/tts uses
    content: str  # words, voice, delivery and language only: the same across speech models
    voice: object
    engine: str


class Renderer:
    """What /api/tts (app.SynthesisPlan) decides for a segment, for a whole book at once."""

    def __init__(self, app: web.Application, book_id: str, book: dict, script: dict | None = None):
        from .app import CONFIG_KEY, ENGINES_KEY, VOICES_KEY, pronunciations_for
        from .dramatize import DRAMA_STORE_KEY
        from .pronunciation import PHONEME_FORMATS

        self.cfg = app[CONFIG_KEY]
        self.engine_id = self.cfg.default_engine
        manager = app[ENGINES_KEY]
        self.specs, self.models_dir = manager.specs, manager.models_dir
        self.spec = self.specs.get(self.engine_id)
        self.store = app[VOICES_KEY]
        self._voices: dict = {}
        self.default = self.store.default(self.cfg.default_voice)
        if script is None and DRAMA_STORE_KEY in app:
            script = app[DRAMA_STORE_KEY].script(book_id)
        base_meta = (script or {}).get("base_narrator") or {}
        base_vid = base_meta.get("voice") if (base_meta.get("user") or base_meta.get("gender") in ("male", "female")) else None
        self.base_voice = (self.get(base_vid) if base_vid else None) or self.default
        narr_vid = (script or {}).get("narrator_voice") or ""
        self.narrator_voice = (self.get(narr_vid) if narr_vid else None) or self.base_voice
        self.entries = pronunciations_for(app, book_id)
        self.formats = PHONEME_FORMATS
        self.language = LANGS.get((book.get("language") or "en")[:2].lower())

    def get(self, voice_id: str | None):
        if voice_id not in self._voices:
            self._voices[voice_id] = self.store.get(voice_id) if voice_id else None
        return self._voices[voice_id]

    def voice(self, voice_id: str | None):
        return self.get(voice_id) or self.narrator_voice

    def _render(self, seg: dict, *, base: bool) -> Render | None:
        from .app import line_tuning, synthesis_key
        from .narrator_voice import base_content_hash
        from .pronunciation import apply

        text = clean_text(seg["text"])
        voice = self.base_voice if base else self.voice(seg.get("voice"))
        if self.spec is None or voice is None or not is_speakable(text) or len(text) > MAX_TEXT_CHARS:
            return None
        engine_id = self.cfg.default_engine
        spec = self.specs[engine_id]
        final = apply(engine_text(spec, text), self.entries, self.formats.get(spec.phonemes))
        delivery = None if base else (((seg.get("delivery") or "").strip() or None) if spec.delivery else None)
        tuning = line_tuning(self.cfg, engine_id, spec, {} if base else seg)
        key = synthesis_key(self.cfg, engine_id, spec, voice, final, self.language, delivery, voice.seed, tuning)
        if base:
            content = base_content_hash(seg["text"], self.entries, voice.fingerprint, self.language)
        else:
            content = hashlib.sha256(_json_bytes([final, voice.fingerprint, delivery, self.language]
                                                 + ([tuning] if tuning else []))).hexdigest()[:16]
        return Render(key, content, voice, engine_id)

    def render(self, seg: dict) -> Render | None:
        return self._render(seg, base=False)

    def render_base(self, seg: dict) -> Render | None:
        """How /api/tts renders `seg` with characterization disabled: book base narrator voice, no delivery,
        default tuning."""
        return self._render(seg, base=True)


# ---------------------------------------------------------------- audio


_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


def _ffmpeg(args: list[str], data: bytes) -> bytes:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is not installed")
    r = subprocess.run([ffmpeg, "-v", "error", *args], input=data, capture_output=True, timeout=120,
                       creationflags=_NO_WINDOW)
    if r.returncode or not r.stdout:
        raise RuntimeError("ffmpeg failed: " + r.stderr.decode("utf-8", "replace")[-300:])
    return r.stdout


def encode_opus(pcm: bytes, rate: int) -> bytes:
    return _ffmpeg(["-f", "s16le", "-ar", str(rate), "-ac", "1", "-i", "pipe:0", "-c:a", "libopus",
                    "-b:a", OPUS_BITRATE, "-f", "ogg", "pipe:1"], pcm)


def decode_opus(data: bytes, rate: int) -> bytes:
    return _ffmpeg(["-i", "pipe:0", "-f", "s16le", "-ar", str(rate), "-ac", "1", "pipe:1"], data)


# ---------------------------------------------------------------- state


@dataclass
class BookFiles:
    dirty: set = field(default_factory=set)  # books with new speech since their last sync
    seen: dict = field(default_factory=dict)  # book -> its inputs when last synced
    voice_files: dict = field(default_factory=dict)  # book -> the voice files it used
    readers: dict = field(default_factory=dict)  # book -> (file stamp, AppendZip, {cache key: index entry})
    revisions: dict = field(default_factory=dict)  # book -> (input stamp, offline revision summary)
    locks: dict = field(default_factory=dict)
    guard: threading.Lock = field(default_factory=threading.Lock)

    def lock(self, book_id: str) -> threading.Lock:
        with self.guard:
            return self.locks.setdefault(book_id, threading.Lock())


BOOKFILES_KEY = web.AppKey("bookfiles", BookFiles)


def _state(app: web.Application) -> BookFiles:
    if BOOKFILES_KEY not in app:
        app[BOOKFILES_KEY] = BookFiles()
    return app[BOOKFILES_KEY]


def mark_dirty(app: web.Application, book_id: str) -> None:
    if BOOKFILES_KEY in app:
        app[BOOKFILES_KEY].dirty.add(book_id)


def file_path(app: web.Application, book_id: str) -> Path:
    from .dramatize import DRAMA_STORE_KEY

    return app[DRAMA_STORE_KEY].dir(book_id) / FILE_NAME


def _reader(app: web.Application, book_id: str):
    """Stamp-cached (stamp, AppendZip, by_key, by_base_seg, by_base_vc) for `book_id`, or None."""
    try:
        path = file_path(app, book_id)
    except ValueError:
        return None
    if not path.exists():
        return None
    st = _state(app)
    stat = path.stat()
    stamp = (stat.st_size, stat.st_mtime_ns)
    cached = st.readers.get(book_id)
    if cached is None or cached[0] != stamp:
        z = AppendZip.open(path)
        index = json.loads(z.read("audio/index.json")) if "audio/index.json" in z else {}
        by_key = {v["key"]: v for v in index.values() if v.get("entry") in z and v.get("key")}
        by_base_seg = {}
        by_base_vc = {}
        for k, v in index.items():
            if not _is_base_entry(k, v) or v.get("entry") not in z:
                continue
            by_base_seg[_segment_id(k, v)] = v
            if v.get("voice") and v.get("content"):
                by_base_vc[(v["voice"], v["content"])] = v
        cached = (stamp, z, by_key, by_base_seg, by_base_vc)
        st.readers[book_id] = cached
    return cached


def stored_opus(app: web.Application, book_id: str, key: str) -> tuple[int, float, bytes] | None:
    """The clip with this cache key from the book's file as raw Ogg Opus (sample rate, duration_s, bytes);
    None if it has none. No lock: a commit only appends, so the file as last opened stays readable; after a
    compaction the file's stamp changes and it is opened again (a read caught mid-swap fails its CRC check
    and gives None)."""
    try:
        cached = _reader(app, book_id)
        if cached is None:
            return None
        hit = cached[2].get(key)
        data = cached[1].read(hit["entry"]) if hit else None
    except (OSError, ValueError, KeyError, ZipFormatError) as exc:
        logger.warning("%s: could not read %s: %s", book_id, FILE_NAME, exc)
        return None
    if data is None:
        return None
    return int(hit["rate"]), float(hit.get("duration") or 0.0), data


def stored_base_opus(
    app: web.Application,
    book_id: str,
    *,
    segment: str | None = None,
    voice_id: str | None = None,
    content: str | None = None,
) -> tuple[int, float, bytes, str] | None:
    """A pre-voiced narrator-only `.base.opus` clip from the book's file, matched engine-independently by
    `(segment, voice, content)` or `(voice, content)`. Returns (rate, duration_s, opus_bytes, engine)."""
    try:
        cached = _reader(app, book_id)
        if cached is None:
            return None
        _, z, _, by_base_seg, by_base_vc = cached
        hit = None
        if segment:
            cand = by_base_seg.get(segment)
            if cand is not None:
                voice_ok = not voice_id or cand.get("voice") == voice_id
                content_ok = not content or cand.get("content") == content
                if voice_ok and content_ok:
                    hit = cand
        if hit is None and voice_id and content:
            hit = by_base_vc.get((voice_id, content))
        data = z.read(hit["entry"]) if hit else None
    except (OSError, ValueError, KeyError, ZipFormatError) as exc:
        logger.warning("%s: could not read base clip from %s: %s", book_id, FILE_NAME, exc)
        return None
    if data is None:
        return None
    return int(hit["rate"]), float(hit.get("duration") or 0.0), data, str(hit.get("engine") or "")


def stored_clip(app: web.Application, book_id: str, key: str) -> tuple[int, bytes] | None:
    """The clip with this cache key from the book's file, decoded to PCM (sample rate, bytes); None if absent."""
    got = stored_opus(app, book_id, key)
    if got is None:
        return None
    rate, _, data = got
    try:
        return rate, decode_opus(data, rate)
    except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
        logger.warning("%s: could not decode a stored clip: %s", book_id, exc)
        return None


# ---------------------------------------------------------------- sync


def sync(app: web.Application, book_id: str, max_clips: int = CLIPS_PER_COMMIT, keep_audio: bool | None = None) -> dict:
    """Bring the book's file up to date: text, pictures, analysis, voices and every clip of it in the audio
    cache that the file doesn't have yet (at most `max_clips` new ones; "more" says whether some are left).
    Clips whose words, voice or delivery changed are dropped; clips made with other settings (another speech
    model) are kept until new ones replace them. While the book waits for (or is in) an analysis, `keep_audio`
    (the default then) keeps every clip it has: lines not labelled again yet look changed, but mostly come back
    the same (dropping them once lost 843 clips of a book half way through being labelled again)."""
    from .app import CACHE_KEY, CONFIG_KEY
    from .dramatize import DRAMA_STORE_KEY, ScriptStore, picture_refs
    from .series import series_info

    cfg = app[CONFIG_KEY]
    store = app[DRAMA_STORE_KEY]
    st = _state(app)
    with st.lock(book_id):
        book = store.book(book_id)
        if book is None:
            return {"error": "no such book"}
        script = store.script(book_id)
        if keep_audio is None:
            keep_audio = script.get("status") in _BUSY
        public = ScriptStore.public(script)
        d = store.dir(book_id)
        path = d / FILE_NAME
        try:
            z = AppendZip.open(path)
        except ZipFormatError as exc:
            damaged = path.with_name(f"{path.name}.damaged-{int(time.time())}")
            logger.warning("%s: %s is unreadable (%s); kept as %s, starting a new one", book_id, FILE_NAME, exc,
                           damaged.name)
            path.replace(damaged)
            z = AppendZip(path)
        writes: dict[str, tuple[bytes, bool]] = {}

        def put(name: str, data: bytes, compress: bool = True) -> None:
            if not z.same(name, data):
                writes[name] = (data, compress)

        if "mimetype" not in z:
            writes["mimetype"] = (MIMETYPE, False)
        put("text/book.json", _json_bytes(book))
        images = {}
        for ref in picture_refs(book):
            f = store.picture_file(book_id, ref)
            if f is not None and f.exists():
                images[ref] = f"images/{f.name}"
                if images[ref] not in z:
                    writes[images[ref]] = (f.read_bytes(), False)
        cover = store.cover(book_id)
        if cover is not None:
            put("images/cover.jpg", cover.read_bytes(), False)
        epub = d / "book.epub"
        if epub.exists() and (z.member("source/book.epub") is None or z.member("source/book.epub").size != epub.stat().st_size):
            writes["source/book.epub"] = (epub.read_bytes(), False)
        put("analysis/script.json", _json_bytes(public))
        put("x-server/script.json", _json_bytes(script))
        if (d / "meta.json").exists():
            put("x-server/meta.json", (d / "meta.json").read_bytes())
        if (d / "bookmarks.json").exists():  # where each reader is (bookmark.py)
            put("x-server/bookmarks.json", (d / "bookmarks.json").read_bytes())

        renderer = Renderer(app, book_id, book, script=script)
        put("analysis/pronunciations.json", _json_bytes([e.to_json() for e in renderer.entries]))
        segs = segments(book, public)
        index = json.loads(z.read("audio/index.json")) if "audio/index.json" in z else {}
        renders = []
        base_renders = []
        for seg in segs:
            r = renderer.render(seg)
            r_base = renderer.render_base(seg)
            base_slot_key = f"{seg['id']}{BASE_SUFFIX}"
            existing_base = index.get(base_slot_key)
            has_other_engine_base = (
                existing_base is not None
                and existing_base.get("entry") in z
                and existing_base.get("engine") != renderer.engine_id
            )
            if r_base is not None and r is not None and r_base.key == r.key and not has_other_engine_base:
                r_base = None  # plain narration already matches base narrator (and no pre-voiced remote base exists)
            voice = r.voice if r else renderer.voice(seg.get("voice"))
            seg["voice"] = voice.id if voice else None  # the voice it is read in (the default when none is set)
            seg["speakable"] = is_speakable(clean_text(seg["text"]))
            renders.append(r)
            base_renders.append(r_base)
        put("analysis/segments.jsonl", b"".join(_json_bytes(s) + b"\n" for s in segs))

        cache = app[CACHE_KEY]
        new_index: dict[str, dict] = {}
        clips, more, encode_error = 0, False, None

        def sync_slot(slot_key: str, seg: dict, r: Render | None, *, base: bool) -> None:
            nonlocal clips, more, encode_error
            old = index.get(slot_key)
            if old is not None and old.get("entry") not in z:
                old = None
            if r is None:
                if (renderer.spec is None or keep_audio) and old is not None:
                    new_index[slot_key] = old  # the speech model is unknown here, or the analysis isn't done
                return
            if old is not None and old.get("key") == r.key:
                new_index[slot_key] = old
                return
            if encode_error is None and cache.has(r.key):
                if clips >= max_clips:
                    more = True
                    if old is not None:
                        new_index[slot_key] = old
                    return
                name = f"audio/c{seg['chapter']}/{seg['id']}.base.opus" if base else f"audio/c{seg['chapter']}/{seg['id']}.opus"
                extra = {"segment": seg["id"], "variant": "base"} if base else {}
                # Prefer already-encoded 64k Opus from cache so each clip is only encoded once.
                got_opus = cache.peek_opus(r.key)
                if got_opus is not None:
                    rate, duration_s, data = got_opus
                    writes[name] = (data, False)
                    new_index[slot_key] = {"entry": name, "duration": round(duration_s, 3), "rate": rate,
                                           "bitrate": OPUS_BITRATE, "voice": r.voice.id, "engine": r.engine,
                                           "key": r.key, "content": r.content, **extra}
                    clips += 1
                    return
                got = cache.peek(r.key)
                if got is not None:
                    rate, pcm = got
                    if cfg.level_speech:  # clips cached before levelling (or evening out) existed
                        pcm = normalize(pcm, rate, None if base else seg.get("delivery"))
                    try:
                        data = encode_opus(pcm, rate)
                    except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
                        encode_error = str(exc)
                        logger.warning("%s: speech not stored: %s", book_id, exc)
                    else:
                        writes[name] = (data, False)
                        new_index[slot_key] = {"entry": name, "duration": round(len(pcm) / 2 / rate, 3), "rate": rate,
                                               "bitrate": OPUS_BITRATE, "voice": r.voice.id, "engine": r.engine,
                                               "key": r.key, "content": r.content, **extra}
                        clips += 1
                        return
            if old is not None and (old.get("content") == r.content or keep_audio):
                # Made with other settings: still the right words in the right voice. Or the book is being
                # analysed again: the line will likely come back as it was.
                new_index[slot_key] = old

        for seg, r, r_base in zip(segs, renders, base_renders):
            sync_slot(seg["id"], seg, r, base=False)
            base_slot_key = f"{seg['id']}{BASE_SUFFIX}"
            existing_base = index.get(base_slot_key)
            # Pre-voiced .base.opus clips are never overwritten or dropped by normal syncs when the
            # user changes narrator_voice or default_voice, or when VoxCPM2 clips exist in cache.
            if (
                existing_base is not None
                and existing_base.get("entry") in z
                and (
                    existing_base.get("engine") != renderer.engine_id
                    or r is None
                    or existing_base.get("key") != r.key
                )
            ):
                new_index[base_slot_key] = existing_base
            elif r_base is not None:
                sync_slot(base_slot_key, seg, r_base, base=True)
        live = {v["entry"] for v in new_index.values()}
        if keep_audio:  # clips of segments the new analysis has (for now) merged or split stay too
            new_index.update({sid: v for sid, v in index.items()
                              if sid not in new_index and v.get("entry") in z and v["entry"] not in live})
            live = {v["entry"] for v in new_index.values()}

        used = (
            {s["voice"] for s in segs if s.get("voice")}
            | {c["voice"] for c in public["characters"] if c.get("voice")}
            | {v["voice"] for v in new_index.values() if v.get("voice")}
            | ({script["narrator_voice"]} if script.get("narrator_voice") else set())
            | ({script["base_narrator"]["voice"]} if (script.get("base_narrator") or {}).get("voice") else set())
        )
        voice_entries, voice_files = set(), []
        for vid in sorted(used):
            v = renderer.get(vid)
            if v is None or v.wav_path is None:
                continue
            jname, wname = f"voices/{vid}.json", f"voices/{vid}.wav"
            voice_entries |= {jname, wname}
            voice_files.append(v.wav_path.with_suffix(".json"))
            vjson = _json_bytes(v.to_json())
            if not z.same(jname, vjson) or wname not in z:
                writes[jname] = (vjson, True)
                writes[wname] = (v.wav_path.read_bytes(), False)
        deletes = {n for n in z.names() if n.startswith("voices/") and n not in voice_entries}
        deletes |= {v["entry"] for v in index.values() if v.get("entry") in z and v["entry"] not in live}
        put("audio/index.json", _json_bytes(new_index))
        voiced, voiced_characterized, voiced_base = _voiced_counts(new_index)

        if writes or deletes:
            info = series_info(app, book_id)
            try:
                created = json.loads(z.read("manifest.json")).get("created") if "manifest.json" in z else None
            except (ValueError, ZipFormatError):
                created = None
            now = round(time.time())
            manifest = {
                "format": FORMAT, "format_version": FORMAT_VERSION, "id": book_id,
                "title": book.get("title", ""), "author": book.get("author", ""), "language": book.get("language", ""),
                "series": info["series"], "volume": info["volume"], "engine": renderer.engine_id,
                "segments": len(segs), "voiced": voiced,
                "voiced_characterized": voiced_characterized, "voiced_base": voiced_base,
                "cover": "images/cover.jpg" if cover is not None else None, "images": images,
                "created": created or now, "updated": now,
            }
            writes["manifest.json"] = (json.dumps(manifest, ensure_ascii=False, indent=1).encode("utf-8"), True)
            z.commit(writes, deletes, meta={"format": FORMAT})
        compacted = bool(z.size) and z.dead > max(COMPACT_MIN_DEAD, z.size * COMPACT_DEAD_SHARE) and z.compact()
        st.readers.pop(book_id, None)
        st.voice_files[book_id] = voice_files
        return {"written": len(writes), "deleted": len(deletes), "clips": clips, "voiced": voiced,
                "voiced_characterized": voiced_characterized, "voiced_base": voiced_base,
                "segments": len(segs), "more": more, "size": z.size, "dead": z.dead, "generation": z.generation,
                "compacted": compacted, **({"error": encode_error} if encode_error else {})}


def store_base_clips(app: web.Application, book_id: str, batch: list[dict], voice, engine_id: str) -> dict:
    """Atomically append a batch of pre-voiced narrator-only `.base.opus` clips into `book.elvenbook`.

    Each item in `batch` has `{seg, rate, duration, data, key, content}`. Never touches characterized
    `<id>.opus` clips. Bundles `voice` into `voices/` if absent and updates `manifest.json` counts."""
    from .dramatize import DRAMA_STORE_KEY

    if not batch:
        return {"written": 0}
    path = file_path(app, book_id)
    if not path.exists():
        sync(app, book_id, max_clips=0)
    st = _state(app)
    with st.lock(book_id):
        z = AppendZip.open(path)
        index = json.loads(z.read("audio/index.json")) if "audio/index.json" in z else {}
        writes: dict[str, tuple[bytes, bool]] = {}
        if "mimetype" not in z:
            writes["mimetype"] = (MIMETYPE, False)
        if voice is not None and voice.wav_path is not None and voice.wav_path.exists():
            jname, wname = f"voices/{voice.id}.json", f"voices/{voice.id}.wav"
            vjson = _json_bytes(voice.to_json())
            if not z.same(jname, vjson) or wname not in z:
                writes[jname] = (vjson, True)
                writes[wname] = (voice.wav_path.read_bytes(), False)
        for item in batch:
            seg = item["seg"]
            slot_key = f"{seg['id']}{BASE_SUFFIX}"
            name = f"audio/c{seg['chapter']}/{seg['id']}.base.opus"
            writes[name] = (item["data"], False)
            index[slot_key] = {
                "entry": name,
                "duration": round(float(item["duration"]), 3),
                "rate": int(item["rate"]),
                "bitrate": OPUS_BITRATE,
                "voice": voice.id,
                "engine": engine_id,
                "key": item["key"],
                "content": item["content"],
                "segment": seg["id"],
                "variant": "base",
            }
        writes["audio/index.json"] = (_json_bytes(index), True)
        voiced, voiced_characterized, voiced_base = _voiced_counts(index)
        if "manifest.json" in z:
            manifest = json.loads(z.read("manifest.json"))
            manifest.update(
                voiced=voiced,
                voiced_characterized=voiced_characterized,
                voiced_base=voiced_base,
                updated=round(time.time()),
            )
            writes["manifest.json"] = (json.dumps(manifest, ensure_ascii=False, indent=1).encode("utf-8"), True)
        z.commit(writes, set(), meta={"format": FORMAT})
        compacted = bool(z.size) and z.dead > max(COMPACT_MIN_DEAD, z.size * COMPACT_DEAD_SHARE) and z.compact()
        st.readers.pop(book_id, None)
        if book_id in st.seen and DRAMA_STORE_KEY in app:
            st.seen[book_id] = _inputs(app, book_id)
        return {"written": len(batch), "voiced": voiced, "voiced_characterized": voiced_characterized,
                "voiced_base": voiced_base, "compacted": compacted}


def forget(app: web.Application, book_id: str, segment_ids, *, compact: bool = False) -> list[str]:
    """Drop these passages' speech from the book file and the audio cache, so it is made again when they are next
    played: a take the speech checks let through before they were made stricter (one of Kirito's lines stopped
    before its last sentence; '"paper"' came out "tap heaper"). Speech only in the cache so far (not yet in the
    book file) is dropped too. Passing segment_ids=None forgets every clip in the book (including any orphaned
    entries in audio/index.json). Returns the passages that had speech."""
    from .app import CACHE_KEY
    from .dramatize import DRAMA_STORE_KEY, ScriptStore

    st = _state(app)
    path = file_path(app, book_id)
    drop_all = segment_ids is None
    wanted = None if drop_all else list(dict.fromkeys(segment_ids))
    wanted_set = None if drop_all else set(wanted)
    cached = []
    store = app[DRAMA_STORE_KEY]
    book = store.book(book_id)
    if book is not None:
        renderer = Renderer(app, book_id, book)
        for seg in segments(book, ScriptStore.public(store.script(book_id))):
            if not (drop_all or seg["id"] in wanted_set):
                continue
            hit = False
            for r in (renderer.render(seg), renderer.render_base(seg)):
                if r is not None and app[CACHE_KEY].has(r.key):
                    app[CACHE_KEY].discard(r.key)
                    hit = True
            if hit:
                cached.append(seg["id"])
    with st.lock(book_id):
        if not path.exists():
            return cached
        z = AppendZip.open(path)
        index = json.loads(z.read("audio/index.json")) if "audio/index.json" in z else {}
        gone = list(index) if drop_all else [k for k, v in index.items() if _segment_id(k, v) in wanted_set]
        if not gone:
            if compact and z.dead > 0:
                z.compact()
                st.readers.pop(book_id, None)
            return cached
        for k in gone:
            app[CACHE_KEY].discard(index[k]["key"])
        gone_set = set(gone)
        kept = {} if drop_all else {k: v for k, v in index.items() if k not in gone_set}
        live = {v.get("entry") for v in kept.values()}
        deletes = {index[k]["entry"] for k in gone if index[k].get("entry") in z} - live
        writes = {"audio/index.json": (_json_bytes(kept), True)}
        if "manifest.json" in z:
            manifest = json.loads(z.read("manifest.json"))
            voiced, voiced_characterized, voiced_base = _voiced_counts(kept)
            manifest.update(voiced=voiced, voiced_characterized=voiced_characterized,
                            voiced_base=voiced_base, updated=round(time.time()))
            writes["manifest.json"] = (json.dumps(manifest, ensure_ascii=False, indent=1).encode("utf-8"), True)
        z.commit(writes, deletes, meta={"format": FORMAT})
        if (compact and z.dead > 0) or (z.size and z.dead > max(COMPACT_MIN_DEAD, z.size * COMPACT_DEAD_SHARE)):
            z.compact()
        st.readers.pop(book_id, None)
    gone_segments = [_segment_id(k, index[k]) for k in gone]
    logger.info("%s: speech of %d passage(s) forgotten; made again when played", book_id, len(set(gone_segments)))
    return list(dict.fromkeys(cached + gone_segments))


def sync_all(app: web.Application, book_id: str) -> dict:
    """sync() until every cached clip of the book is in its file."""
    total = 0
    while True:
        r = sync(app, book_id)
        total += r.get("clips", 0)
        if not r.get("more"):
            return {**r, "clips": total}


def _inputs(app: web.Application, book_id: str) -> tuple:
    """Everything a sync depends on except the audio cache (new speech marks the book dirty instead)."""
    from .app import CONFIG_KEY, PRON_KEY
    from .dramatize import DRAMA_STORE_KEY

    d = app[DRAMA_STORE_KEY].dir(book_id)
    files = [d / n for n in ("book.json", "script.json", "meta.json", "bookmarks.json", "cover.jpg", FILE_NAME)]
    files += [app[PRON_KEY].path, *_state(app).voice_files.get(book_id, [])]
    stamps = tuple(f.stat().st_mtime_ns if f.exists() else 0 for f in files)
    cfg = app[CONFIG_KEY]
    return stamps + (cfg.default_engine, cfg.default_voice, cfg.trim_silence,
                     json.dumps(cfg.engine_options, sort_keys=True))


async def sweep(app: web.Application) -> None:
    """Sync every book that changed since its last sync, except while it is being analysed or cast."""
    from .dramatize import DRAMA_STORE_KEY

    store = app[DRAMA_STORE_KEY]
    st = _state(app)
    for book_id in store.ids():
        if book_id not in st.dirty and st.seen.get(book_id) == _inputs(app, book_id):
            continue
        if store.script(book_id).get("status") in _WRITING:
            continue  # its labels change every few seconds: synced when it is done
        st.dirty.discard(book_id)
        try:
            r = await asyncio.to_thread(sync_all, app, book_id)
            if r.get("written") or r.get("deleted"):
                logger.info("%s: %s updated (%d new clips, %d of %d segments voiced, %.1f MB%s)", book_id, FILE_NAME,
                            r["clips"], r["voiced"], r["segments"], r["size"] / 1e6,
                            ", compacted" if r["compacted"] else "")
        except Exception:  # noqa: BLE001 - one book's trouble must not stop the others
            logger.exception("%s: updating %s failed", book_id, FILE_NAME)
        st.seen[book_id] = _inputs(app, book_id)


# ---------------------------------------------------------------- import


def _script_from_public(public: dict) -> dict:
    """The server's script record from a book file's analysis/script.json (a file without x-server/)."""
    lines, corrections = {}, {}
    tuned = {name: {qid: line[name] for qid, line in (public.get("lines") or {}).items() if line.get(name) is not None}
             for name in _TUNING_NAMES}
    for qid, line in (public.get("lines") or {}).items():
        if line.get("corrected"):
            corrections[qid] = {"speaker": line.get("speaker"), "delivery": line.get("delivery"),
                                **({"mention": True} if line.get("mention") else {})}
            if line.get("say"):  # the spoken form belongs to the analysis under the correction
                base = line.get("analysis") or {}
                lines[qid] = {"speaker": base.get("speaker"), "delivery": base.get("delivery"), "say": line["say"]}
        else:
            lines[qid] = {"speaker": line.get("speaker"), "delivery": line.get("delivery"),
                          **({"mention": True} if line.get("mention") else {}),
                          **({"say": line["say"]} if line.get("say") else {})}
    characters = {c["id"]: {k: v for k, v in c.items() if k not in ("id", "lines")}
                  for c in public.get("characters") or [] if c.get("id")}
    return {"status": public.get("status", "none"), "progress": public.get("progress", 0.0),
            "detail": public.get("detail", ""), "model": public.get("model", ""), "characters": characters,
            "lines": lines, "corrections": corrections, "chunks_done": [], "narration": public.get("narration") or [],
            **({"narrator_voice": public["narrator_voice"]} if public.get("narrator_voice") else {}),
            **{name: v for name, v in tuned.items() if v}}


def book_id_of(path: Path) -> str:
    """The id of the book in a book file (its manifest), without adding it."""
    try:
        z = AppendZip.open(path)
        return str(json.loads(z.read("manifest.json")).get("id") or "")
    except (ZipFormatError, KeyError, ValueError, OSError) as exc:
        raise ValueError(f"Not an ElvenReader book file: {exc}") from exc


def import_file(app: web.Application, path: Path, replace: bool = False) -> str:
    """Add a book file to the library: its book, pictures, analysis, voices (those this PC doesn't have; a voice
    with the same id but other audio stays as it is here) and pronunciations; the file itself is copied in and
    keeps its speech. Raises ValueError for a file that isn't a book file, FileExistsError for a book already
    in the library (unless `replace`). Returns the book's id."""
    from .app import PRON_KEY, VOICES_KEY, pronunciations_for
    from .dramatize import DRAMA_STORE_KEY
    from .pronunciation import series_key

    store = app[DRAMA_STORE_KEY]
    try:
        z = AppendZip.open(path)
        manifest = json.loads(z.read("manifest.json"))
    except (ZipFormatError, KeyError, ValueError, OSError) as exc:
        raise ValueError(f"Not an ElvenReader book file: {exc}") from exc
    if manifest.get("format") != FORMAT:
        raise ValueError("Not an ElvenReader book file")
    if int(manifest.get("format_version") or 0) > FORMAT_VERSION:
        raise ValueError("This book file was made by a newer ElvenReader")
    book_id = str(manifest.get("id") or "")
    d = store.dir(book_id)  # ValueError for a bad id
    if store.book(book_id) is not None and not replace:
        raise FileExistsError(f"'{manifest.get('title') or book_id}' is already in the library")
    book = json.loads(z.read("text/book.json"))
    cover = z.read(manifest["cover"]) if manifest.get("cover") in z else None
    st = _state(app)
    with st.lock(book_id):
        d.mkdir(parents=True, exist_ok=True)
        store.save_book(book_id, {**book, **({"cover": base64.b64encode(cover).decode()} if cover else {})})
        if "x-server/meta.json" in z:
            kept = json.loads(z.read("x-server/meta.json"))
            meta_path = d / "meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta.update({k: kept[k] for k in ("series", "title", "title_user") if k in kept})
            meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        if "x-server/bookmarks.json" in z:  # where each reader was: each profile keeps its newer place
            from .bookmark import merge

            merge(app, book_id, json.loads(z.read("x-server/bookmarks.json")))
        for ref, name in (manifest.get("images") or {}).items():
            f = store.picture_file(book_id, ref)
            if f is not None and name in z:
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(z.read(name))
        if "source/book.epub" in z:
            (d / "book.epub").write_bytes(z.read("source/book.epub"))
        if "x-server/script.json" in z:
            script = json.loads(z.read("x-server/script.json"))
        else:
            script = _script_from_public(json.loads(z.read("analysis/script.json")))
        if script.get("status") in _BUSY:
            script.update(status="none", detail="imported before its analysis had finished")
        store.save_script(book_id, script)

        voices = app[VOICES_KEY]
        for name in z.names():
            if not (name.startswith("voices/") and name.endswith(".json")):
                continue
            raw = json.loads(z.read(name))
            vid, wav = raw.get("id"), name[:-5] + ".wav"
            if not vid or wav not in z:
                continue
            have = voices.get(vid)
            if have is None:
                voices.add(raw.get("name") or vid, z.read(wav), raw.get("ref_text") or "",
                           language=raw.get("language") or "", instruct=raw.get("instruct") or "",
                           seed=raw.get("seed"), source=raw.get("source") or "upload",
                           description=raw.get("description") or "", voice_id=vid)
            elif have.audio_sha != raw.get("audio_sha"):
                logger.warning("%s: voice %s differs on this PC; this PC's is kept", book_id, vid)

        if "analysis/pronunciations.json" in z:
            from .series import book_series

            pron = app[PRON_KEY]
            series = book_series(app, book_id)
            here = {(e.key(), e.respelling, e.phonemes) for e in pronunciations_for(app, book_id)}
            for e in json.loads(z.read("analysis/pronunciations.json")):
                term = e.get("term") or ""
                key = term if e.get("case_sensitive") else term.casefold()
                if (key, e.get("respelling") or "", e.get("phonemes") or "") in here:
                    continue
                # Its series' entries stay series entries; the others (another PC's user-wide entries, or
                # site-wide ones from before users) apply to this book only.
                in_series = e.get("series") and not e.get("book") and series_key(e["series"]) == series_key(series)
                try:
                    pron.add(term, e.get("respelling") or "", phonemes=e.get("phonemes") or "",
                             case_sensitive=bool(e.get("case_sensitive")),
                             book=None if in_series else book_id, series=series if in_series else None)
                except ValueError:
                    continue

        target = d / FILE_NAME
        if Path(path).resolve() != target.resolve():
            tmp = target.with_name(target.name + ".import")
            shutil.copyfile(path, tmp)
            tmp.replace(target)
        st.readers.pop(book_id, None)
        st.seen.pop(book_id, None)
    if script.get("status") == "done":
        from .series import remember

        try:
            remember(app, book_id)
        except Exception:  # noqa: BLE001 - the book is in; the series memory can catch up later
            logger.exception("%s: could not add the imported cast to its series", book_id)
    return book_id


def _file_sha16(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _stat_key(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
        return (st.st_size, st.st_mtime_ns)
    except OSError:
        return None


def offline_revision(app: web.Application, book_id: str, script: dict | None = None) -> dict:
    """Lightweight revision summary for offline clients to detect format, script, or narrator-audio updates."""
    from .dramatize import DRAMA_STORE_KEY, ScriptStore

    store = app[DRAMA_STORE_KEY]
    d = store.dir(book_id)
    book_p = d / "book.json"
    script_p = d / "script.json"
    cover_p = store.cover(book_id)
    file_p = d / FILE_NAME
    stamp = (_stat_key(book_p), _stat_key(script_p), _stat_key(cover_p) if cover_p else None, _stat_key(file_p))
    bf = _state(app)
    cached = bf.revisions.get(book_id)
    if cached is not None and cached[0] == stamp:
        return dict(cached[1])

    s = script if script is not None else store.script(book_id)
    public = ScriptStore.public(s)
    h = hashlib.sha256()
    if book_p.exists():
        h.update(book_p.read_bytes())
    h.update(_json_bytes(public))
    if cover_p and cover_p.exists():
        h.update(f"cover:{cover_p.stat().st_size}:{cover_p.stat().st_mtime_ns}".encode("utf-8"))
    script_hash = h.hexdigest()[:16]

    format_version = FORMAT_VERSION
    generation = 0
    segments_count = 0
    voiced_base = 0
    voiced_base_bytes = 0
    audio_hash = ""
    try:
        reader = _reader(app, book_id)
    except (ZipFormatError, ValueError, OSError):
        reader = None
    if reader is not None:
        _, z, _, by_base_seg, _ = reader
        generation = z.generation
        if "manifest.json" in z:
            try:
                manifest = json.loads(z.read("manifest.json"))
                format_version = int(manifest.get("format_version") or FORMAT_VERSION)
                segments_count = int(manifest.get("segments") or 0)
            except (ValueError, ZipFormatError):
                pass
        voiced_base = len(by_base_seg)
        ah = hashlib.sha256()
        for sid in sorted(by_base_seg):
            v = by_base_seg[sid]
            ah.update(f"{sid}:{v.get('content') or ''}:{v.get('voice') or ''}\n".encode("utf-8"))
            m = z.member(v["entry"])
            if m is not None:
                voiced_base_bytes += m.size
        audio_hash = ah.hexdigest()[:16] if by_base_seg else ""

    rev = {
        "format_version": format_version,
        "generation": generation,
        "script_hash": script_hash,
        "audio_hash": audio_hash,
        "segments": segments_count,
        "voiced_base": voiced_base,
        "voiced_base_bytes": voiced_base_bytes,
        "base_narrator_voice": public.get("base_narrator_voice") or "",
    }
    bf.revisions[book_id] = (stamp, rev)
    return dict(rev)


# ---------------------------------------------------------------- routes


async def file_status(request: web.Request) -> web.Response:
    """GET /api/books/{book}/file: the book file's size, dead bytes, generation and how much of it is voiced."""
    book_id = request.match_info["book"]
    try:
        path = file_path(request.app, book_id)
    except ValueError as exc:
        return web.json_response({"error": str(exc)}, status=400)
    if not path.exists():
        try:
            rev = await asyncio.to_thread(offline_revision, request.app, book_id)
        except Exception:  # noqa: BLE001
            rev = None
        return web.json_response({"exists": False, **({"offline": rev} if rev else {})})

    def read() -> dict:
        z = AppendZip.open(path)
        manifest = json.loads(z.read("manifest.json")) if "manifest.json" in z else {}
        voiced = manifest.get("voiced", 0)
        rev = offline_revision(request.app, book_id)
        return {"exists": True, "path": str(path), "size": z.size, "dead": z.dead, "generation": z.generation,
                "format_version": rev["format_version"],
                "script_hash": rev["script_hash"],
                "audio_hash": rev["audio_hash"],
                "base_narrator_voice": rev["base_narrator_voice"],
                "segments": manifest.get("segments", 0), "voiced": voiced,
                "voiced_characterized": manifest.get("voiced_characterized", voiced),
                "voiced_base": manifest.get("voiced_base", 0),
                "voiced_base_bytes": rev["voiced_base_bytes"],
                "updated": manifest.get("updated")}

    try:
        return web.json_response(await asyncio.to_thread(read))
    except (ZipFormatError, ValueError, OSError) as exc:
        return web.json_response({"error": f"unreadable: {exc}"}, status=500)


async def offline_manifest(request: web.Request) -> web.Response:
    """GET /api/books/{book}/offline-manifest: versioned manifest of text/assets and pre-voiced narrator clips."""
    from .dramatize import DRAMA_STORE_KEY, picture_refs

    book_id = request.match_info["book"]
    store = request.app[DRAMA_STORE_KEY]
    try:
        book = store.book(book_id)
    except ValueError as exc:
        return web.json_response({"error": str(exc)}, status=400)
    if book is None:
        return web.json_response({"error": "No such book"}, status=404)

    def build() -> dict:
        rev = offline_revision(request.app, book_id)
        cover_p = store.cover(book_id)
        cover_info = (
            {"hash": _file_sha16(cover_p), "size": cover_p.stat().st_size}
            if cover_p and cover_p.exists()
            else None
        )
        pictures: dict[str, dict] = {}
        for ref in picture_refs(book):
            p = store.picture_file(book_id, ref)
            if p is not None and p.exists():
                pictures[ref] = {"hash": _file_sha16(p), "size": p.stat().st_size}
        clips: dict[str, list] = {}
        try:
            reader = _reader(request.app, book_id)
        except (ZipFormatError, ValueError, OSError):
            reader = None
        if reader is not None:
            _, z, _, by_base_seg, _ = reader
            for seg_id, entry in by_base_seg.items():
                m = z.member(entry["entry"])
                if m is None:
                    continue
                clips[seg_id] = [str(entry.get("content") or ""), m.size]
        return {
            "id": book_id,
            **rev,
            "assets": {"cover": cover_info, "pictures": pictures},
            "clips": clips,
        }

    data = await asyncio.to_thread(build)
    return web.json_response(data, headers={"Cache-Control": "no-store"})


async def offline_clips(request: web.Request) -> web.Response:
    """GET or POST /api/books/{book}/offline-clips:
      POST JSON: {"segments": [...], "format": "opus"|"mp3"}
      GET query: ?segments=id1,id2,...&format=opus|mp3  (for Background Fetch)
    Streams requested narrator-only (.base.opus) clips directly from book.elvenbook in binary frames:
      [u32_be header_len][utf8 JSON {"id", "content", "mime", "size"}][raw audio bytes] ..."""
    from .audio import OPUS_CONTENT_TYPE, EncodeError
    from .audio import encode as encode_audio
    from .dramatize import DRAMA_STORE_KEY

    book_id = request.match_info["book"]
    store = request.app[DRAMA_STORE_KEY]
    try:
        if store.book(book_id) is None:
            return web.json_response({"error": "No such book"}, status=404)
    except ValueError as exc:
        return web.json_response({"error": str(exc)}, status=400)
    if request.method == "GET":
        raw_segs = request.query.get("segments", "")
        seg_ids = [s.strip() for s in raw_segs.split(",") if s.strip()]
        fmt = request.query.get("format", "opus").strip().lower()
    else:
        try:
            body = await request.json()
        except ValueError:
            return web.json_response({"error": "Body must be JSON"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"error": "Body must be a JSON object"}, status=400)
        seg_ids = body.get("segments")
        fmt = str(body.get("format") or "opus").strip().lower()
    if (
        not isinstance(seg_ids, list)
        or not seg_ids
        or len(seg_ids) > OFFLINE_CLIPS_MAX_BATCH
        or not all(isinstance(s, str) and s for s in seg_ids)
    ):
        return web.json_response(
            {"error": f"segments must be a list of 1..{OFFLINE_CLIPS_MAX_BATCH} segment ids"},
            status=400,
        )
    if fmt not in ("opus", "mp3"):
        return web.json_response({"error": "format must be opus or mp3"}, status=400)

    def read_raw() -> tuple[int, int, str, list[tuple[str, str, int, bytes]]]:
        for attempt in range(2):
            try:
                reader = _reader(request.app, book_id)
                if reader is None:
                    return (0, FORMAT_VERSION, "", [])
                _, z, _, by_base_seg, _ = reader
                rev = offline_revision(request.app, book_id)
                items: list[tuple[str, str, int, bytes]] = []
                seen: set[str] = set()
                for sid in seg_ids:
                    if sid in seen:
                        continue
                    seen.add(sid)
                    entry = by_base_seg.get(sid)
                    if entry is None:
                        continue
                    raw = z.read(entry["entry"])
                    items.append((sid, str(entry.get("content") or ""), int(entry.get("rate") or 24000), raw))
                return (z.generation, rev["format_version"], rev["audio_hash"], items)
            except (ZipFormatError, OSError):
                _state(request.app).readers.pop(book_id, None)
                if attempt == 1:
                    raise
        return (0, FORMAT_VERSION, "", [])

    try:
        generation, fmt_ver, audio_hash, items = await asyncio.to_thread(read_raw)
    except (ZipFormatError, OSError) as exc:
        return web.json_response({"error": f"Could not read book file: {exc}"}, status=500)

    buf = bytearray()
    for sid, content, rate, opus_bytes in items:
        if fmt == "mp3":
            try:
                pcm = await asyncio.to_thread(decode_opus, opus_bytes, rate)
                data, mime = await encode_audio(pcm, rate, "mp3")
            except (RuntimeError, OSError, subprocess.SubprocessError, EncodeError) as exc:
                logger.warning("%s/%s: mp3 transcode failed, skipping: %s", book_id, sid, exc)
                continue
        else:
            data, mime = opus_bytes, OPUS_CONTENT_TYPE
        hdr = _json_bytes({"id": sid, "content": content, "mime": mime, "size": len(data)})
        buf.extend(struct.pack(">I", len(hdr)))
        buf.extend(hdr)
        buf.extend(data)

    return web.Response(
        body=bytes(buf),
        content_type="application/octet-stream",
        headers={
            "Cache-Control": "no-store",
            "X-Elvenbook-Generation": str(generation),
            "X-Elvenbook-Format-Version": str(fmt_ver),
            "X-Elvenbook-Audio-Hash": audio_hash,
        },
    )


async def file_sync(request: web.Request) -> web.Response:
    """POST /api/books/{book}/file/sync: bring the book file up to date now."""
    from .dramatize import DRAMA_STORE_KEY

    book_id = request.match_info["book"]
    try:
        if request.app[DRAMA_STORE_KEY].book(book_id) is None:
            return web.json_response({"error": "no such book"}, status=404)
    except ValueError as exc:
        return web.json_response({"error": str(exc)}, status=400)
    st = _state(request.app)
    st.dirty.discard(book_id)
    r = await asyncio.to_thread(sync_all, request.app, book_id)
    st.seen[book_id] = _inputs(request.app, book_id)
    return web.json_response(r)


async def file_forget(request: web.Request) -> web.Response:
    """POST /api/books/{book}/file/forget {"segments": [passage ids]} or {"all": true}: make these passages' (or
    every passage's) speech again when next played (forget()). Returns {"forgotten": [the ones that had speech]}."""
    from .dramatize import DRAMA_STORE_KEY

    book_id = request.match_info["book"]
    try:
        if request.app[DRAMA_STORE_KEY].book(book_id) is None:
            return web.json_response({"error": "no such book"}, status=404)
    except ValueError as exc:
        return web.json_response({"error": str(exc)}, status=400)
    try:
        body = await request.json()
    except ValueError:
        body = None
    from .permissions import can_book

    if not can_book(request, book_id):
        return web.json_response({"error": "That book isn't in your library"}, status=403)
    if isinstance(body, dict) and body.get("all") is True:
        # Every passage: the whole book is read again with the voices as they are now, and dead bytes are compacted.
        gone = await asyncio.to_thread(forget, request.app, book_id, None, compact=True)
        return web.json_response({"forgotten": gone})
    ids = body.get("segments") if isinstance(body, dict) else None
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids) or not 0 < len(ids) <= 10000:
        return web.json_response({"error": "segments must be a list of passage ids"}, status=400)
    gone = await asyncio.to_thread(forget, request.app, book_id, ids)
    return web.json_response({"forgotten": gone})


def _parse_byte_range(header: str | None, total: int) -> tuple[int, int] | str | None:
    """Parse a single HTTP byte range (RFC 9110). Returns (start, end) inclusive, None (full), or 'invalid' (416)."""
    if not header:
        return None
    h = header.strip()
    if not h.lower().startswith("bytes="):
        return None
    spec = h[6:].strip()
    if "," in spec or "-" not in spec:
        return "invalid"
    left, right = spec.split("-", 1)
    left, right = left.strip(), right.strip()
    if total <= 0:
        return "invalid"
    try:
        if left == "":
            if not right:
                return "invalid"
            suffix = int(right)
            if suffix <= 0:
                return "invalid"
            return (max(0, total - suffix), total - 1)
        start = int(left)
        end = total - 1 if right == "" else int(right)
    except ValueError:
        return "invalid"
    if start < 0 or end < start or start >= total:
        return "invalid"
    return (start, min(end, total - 1))


def _build_bundle_plan(app: web.Application, book_id: str) -> dict:
    """Deterministic virtual byte layout for GET /api/books/{book}/offline-bundle (assets + .base.opus clips)."""
    from .audio import OPUS_CONTENT_TYPE
    from .dramatize import DRAMA_STORE_KEY, PICTURE_TYPES, cover_thumbnail, picture_refs

    store = app[DRAMA_STORE_KEY]
    book = store.book(book_id)
    if book is None:
        raise FileNotFoundError(book_id)
    rev = offline_revision(app, book_id)
    frames: list[dict] = []
    offset = 0

    def add_frame(hdr_obj: dict, kind: str, src, payload_size: int) -> None:
        nonlocal offset
        hdr = _json_bytes(hdr_obj)
        prefix = struct.pack(">I", len(hdr)) + hdr
        end = offset + len(prefix) + payload_size
        frames.append({
            "start": offset,
            "end": end,
            "prefix": prefix,
            "kind": kind,
            "src": src,
            "size": payload_size,
        })
        offset = end

    cover_p = store.cover(book_id)
    if cover_p and cover_p.exists():
        thumb = cover_thumbnail(cover_p, 800)
        sz = thumb.stat().st_size
        add_frame(
            {"kind": "asset", "path": "__cover__", "hash": _file_sha16(cover_p), "mime": "image/jpeg", "size": sz},
            "file",
            thumb,
            sz,
        )

    seen_pics: set[str] = set()
    for ref in picture_refs(book):
        if ref in seen_pics:
            continue
        seen_pics.add(ref)
        p = store.picture_file(book_id, ref)
        if p is None or not p.exists():
            continue
        sz = p.stat().st_size
        mime = PICTURE_TYPES.get(p.suffix.lower(), "application/octet-stream")
        add_frame(
            {"kind": "asset", "path": ref, "hash": _file_sha16(p), "mime": mime, "size": sz},
            "file",
            p,
            sz,
        )

    zip_path: Path | None = None
    try:
        reader = _reader(app, book_id)
    except (ZipFormatError, ValueError, OSError):
        reader = None
    if reader is not None:
        _, z, _, by_base_seg, _ = reader
        zip_path = z.path
        for sid in sorted(by_base_seg):
            entry = by_base_seg[sid]
            m = z.member(entry["entry"])
            if m is None:
                continue
            add_frame(
                {
                    "kind": "clip",
                    "id": sid,
                    "content": str(entry.get("content") or ""),
                    "mime": OPUS_CONTENT_TYPE,
                    "size": m.size,
                },
                "zip",
                (z, m),
                m.size,
            )

    etag = f'"{rev["script_hash"]}-{rev["audio_hash"]}-{offset}"'
    return {
        "rev": rev,
        "frames": frames,
        "total": offset,
        "etag": etag,
        "zip_path": zip_path,
    }


async def offline_bundle(request: web.Request) -> web.StreamResponse:
    """GET/HEAD /api/books/{book}/offline-bundle: single resumable binary stream of assets + narrator (.base.opus) clips.
    Supports exact Content-Length, ETag/If-Range, and HTTP Range (206 Partial Content) for Android Background Fetch."""
    book_id = request.match_info["book"]
    try:
        plan = await asyncio.to_thread(_build_bundle_plan, request.app, book_id)
    except ValueError as exc:
        return web.json_response({"error": str(exc)}, status=400)
    except FileNotFoundError:
        return web.json_response({"error": "No such book"}, status=404)
    except (ZipFormatError, OSError) as exc:
        return web.json_response({"error": f"Could not read book file: {exc}"}, status=500)

    total = plan["total"]
    rev = plan["rev"]
    etag = plan["etag"]
    range_hdr = request.headers.get("Range")
    if_range = request.headers.get("If-Range")
    if range_hdr and if_range and if_range.strip() != etag:
        range_hdr = None

    parsed = _parse_byte_range(range_hdr, total)
    if parsed == "invalid":
        return web.Response(
            status=416,
            headers={"Content-Range": f"bytes */{total}", "Accept-Ranges": "bytes", "ETag": etag},
        )

    if parsed is None:
        status = 200
        start, end = 0, total - 1
    else:
        status = 206
        start, end = parsed
    content_len = (end - start + 1) if total > 0 else 0

    headers = {
        "Content-Type": "application/octet-stream",
        "Content-Length": str(content_len),
        "Accept-Ranges": "bytes",
        "ETag": etag,
        "Cache-Control": "no-store",
        "X-Elvenbook-Generation": str(rev["generation"]),
        "X-Elvenbook-Format-Version": str(rev["format_version"]),
        "X-Elvenbook-Audio-Hash": rev["audio_hash"],
    }
    if status == 206:
        headers["Content-Range"] = f"bytes {start}-{end}/{total}"

    if request.method == "HEAD" or content_len == 0:
        return web.Response(status=status, body=b"", headers=headers)

    resp = web.StreamResponse(status=status, headers=headers)
    await resp.prepare(request)

    frames = [fr for fr in plan["frames"] if fr["end"] > start and fr["start"] <= end]
    zip_path = plan["zip_path"]

    def read_chunk_group(group: list[dict]) -> bytes:
        out = bytearray()
        zf = open(zip_path, "rb") if (zip_path and any(fr["kind"] == "zip" for fr in group)) else None
        try:
            for fr in group:
                f_start = max(start, fr["start"]) - fr["start"]
                f_end = min(end + 1, fr["end"]) - fr["start"]
                prefix = fr["prefix"]
                plen = len(prefix)
                if f_start < plen:
                    out.extend(prefix[f_start : min(f_end, plen)])
                p_start = max(0, f_start - plen)
                p_end = max(0, f_end - plen)
                if p_end <= p_start:
                    continue
                if fr["kind"] == "file":
                    with open(fr["src"], "rb") as fp:
                        fp.seek(p_start)
                        out.extend(fp.read(p_end - p_start))
                else:
                    z, m = fr["src"]
                    data = z._read(zf, m)
                    out.extend(data[p_start:p_end])
        finally:
            if zf is not None:
                zf.close()
        return bytes(out)

    # Group frames into ~512 KB streaming writes so memory stays small while throughput stays high.
    idx = 0
    while idx < len(frames):
        group: list[dict] = []
        gbytes = 0
        while idx < len(frames) and (not group or gbytes < 512 * 1024):
            fr = frames[idx]
            group.append(fr)
            gbytes += min(end + 1, fr["end"]) - max(start, fr["start"])
            idx += 1
        chunk = await asyncio.to_thread(read_chunk_group, group)
        await resp.write(chunk)

    await resp.write_eof()
    return resp


def setup(app: web.Application) -> None:
    from .app import CONFIG_KEY

    _state(app)
    interval = app[CONFIG_KEY].book_file_sync_s

    async def _ctx(app: web.Application):
        task = None
        if interval > 0:
            async def _loop():
                await asyncio.sleep(min(60.0, interval))
                while True:
                    try:
                        await sweep(app)
                    except Exception:  # noqa: BLE001
                        logger.exception("book file sweep failed")
                    await asyncio.sleep(interval)

            task = asyncio.ensure_future(_loop())
        yield
        if task is not None:
            task.cancel()

    app.cleanup_ctx.append(_ctx)
    app.router.add_get("/api/books/{book}/file", file_status)
    app.router.add_post("/api/books/{book}/file/sync", file_sync)
    app.router.add_post("/api/books/{book}/file/forget", file_forget)
    app.router.add_get("/api/books/{book}/offline-manifest", offline_manifest)
    app.router.add_get("/api/books/{book}/offline-bundle", offline_bundle)
    app.router.add_get("/api/books/{book}/offline-clips", offline_clips)
    app.router.add_post("/api/books/{book}/offline-clips", offline_clips)
