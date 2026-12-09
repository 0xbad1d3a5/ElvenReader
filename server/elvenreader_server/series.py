"""Series memory: the cast of a series (dossiers and voices) carried from one volume to the next.

The series is detected from the book title ("Sasaki and Peeps, Vol. 10" -> "Sasaki and Peeps")
and can be overridden per book. When a new volume is analysed, its characters start from the
series cast with the same names, aliases, dossier and voices; the volume's own read refines
the dossier. Finished casts and user edits are written back.
"""
from __future__ import annotations

import copy
import json
import re
import time
from pathlib import Path

from aiohttp import web

_VOLUME = re.compile(
    r"[\s,:;\-\u2013\u2014(\[]*\b(?:vol(?:ume)?|v|book|part|no|tome|#)\.?\s*\d+(?:\.\d+)?\b.*$", re.IGNORECASE)
_TRAILING_NUMBER = re.compile(r"[\s,:\-\u2013\u2014]+\d+\s*$")
_SLUG = re.compile(r"[^a-z0-9]+")
MIN_LINES = 3


def series_name(title: str) -> str:
    name = _VOLUME.sub("", title or "").strip()
    name = _TRAILING_NUMBER.sub("", name).strip(" ,:;-")
    return name or (title or "").strip()


_VOLUME_NUMBER = re.compile(r"\b(?:vol(?:ume)?|v|book|part|no|tome)\.?\s*(\d+(?:\.\d+)?)\b|#\s*(\d+)", re.IGNORECASE)
_NAT = re.compile(r"(\d+(?:\.\d+)?)")


def _natural_key(text: str) -> tuple:
    parts = _NAT.split((text or "").strip().casefold())
    return tuple((0, float(p), "") if i % 2 else (1, 0.0, p) for i, p in enumerate(parts) if p)


def volume_key(title: str) -> list[float]:
    """Sort key for the volumes of a series: "Part 2 Volume 3" -> [2, 3]; "Vol. 10" -> [10]; "Book 7" -> [7]."""
    nums = [float(a or b) for a, b in _VOLUME_NUMBER.findall(title or "")]
    if not nums:
        m = re.search(r"(\d+(?:\.\d+)?)\s*$", (title or "").strip())
        nums = [float(m.group(1))] if m else []
    return nums


def series_slug(name: str) -> str:
    return _SLUG.sub("-", name.lower()).strip("-")[:60] or "series"


class SeriesStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        return self.root / f"{series_slug(name)}.json"

    def get(self, name: str) -> dict:
        p = self.path(name)
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            from .dramatize import normalize_names
            from .profile import migrate as migrate_profiles

            normalize_names(data)  # older entries may hold "a prisoner"
            migrate_profiles(data)  # dossiers -> voice profiles
            data.pop("names_v", None)
            data.pop("profile_v", None)
            return data
        return {"name": name, "books": {}, "characters": {}}

    def save(self, data: dict) -> None:
        data["updated"] = time.time()
        self.path(data["name"]).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    def all(self) -> list[dict]:
        out = []
        for p in sorted(self.root.glob("*.json")):
            try:
                out.append(json.loads(p.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
        return out


SERIES_KEY = web.AppKey("series", SeriesStore)


def book_series(app: web.Application, book_id: str) -> str:
    from .dramatize import DRAMA_STORE_KEY

    summary = app[DRAMA_STORE_KEY].summary(book_id) or {}
    return summary.get("series") or series_name(summary.get("title", ""))


def seed(app: web.Application, book_id: str, script: dict, replace_generated: bool = False,
         earlier_only: bool = True) -> int:
    """Start a book's cast from its series (names, aliases, dossier, voices); returns how many.

    Only characters met in earlier volumes come in: the labeller is told who may return, never who appears
    later in the series (a later volume's characters are unknown here, and spoil it). A volume whose number
    can't be read (no "Vol. 3" in its title) counts as earlier. Extras come in when they appeared in two or more
    earlier volumes; a walk-on of one (the Scarecrow of an Oz quest) is not expected again. Without
    `earlier_only` (a labelled book taking the series' voices: those without lines here are dropped after),
    every volume counts.

    With `replace_generated` (applying a series to a book that was already cast), a voice this book made
    for itself (designed or pooled) gives way to the series' voice; voices the reader chose stay."""
    from .dramatize import DRAMA_STORE_KEY, ensure_character

    name = book_series(app, book_id)
    if not name:
        return 0
    data = app[SERIES_KEY].get(name)
    here = volume_key((app[DRAMA_STORE_KEY].summary(book_id) or {}).get("title", "") or data["books"].get(book_id, ""))

    def earlier(b: str) -> bool:
        if not earlier_only:
            return True
        k = volume_key(data["books"].get(b, "") or (app[DRAMA_STORE_KEY].summary(b) or {}).get("title", ""))
        return not here or not k or k < here

    n = 0
    for entry in data["characters"].values():
        before = [b for b in entry.get("books", []) if b != book_id and earlier(b)]
        if not before:
            continue  # learned from this very book, or only from later volumes
        if entry.get("role") == "extra" and not entry.get("role_user") and len(before) < 2:
            continue  # a walk-on of one earlier volume
        cid = ensure_character(script, entry["name"], entry.get("gender", "unknown"), entry.get("age", "unknown"),
                               entry.get("aliases", []))
        if cid is None:
            continue
        c = script["characters"][cid]
        if entry.get("dossier") and not c.get("dossier"):
            c["dossier"] = copy.deepcopy(entry["dossier"])
        if entry.get("dossier_user"):
            c["dossier_user"] = {**entry["dossier_user"], **(c.get("dossier_user") or {})}
        if entry.get("profile") and not c.get("profile"):
            c["profile"] = copy.deepcopy(entry["profile"])
        if entry.get("profile_user"):
            c["profile_user"] = {**entry["profile_user"], **(c.get("profile_user") or {})}
        generated = (c.get("voice") or "").startswith((f"ch-{book_id[:8]}-", "pool-")) and not c.get("voice_user")
        if entry.get("voice") and (not c.get("voice") or (replace_generated and generated)):
            c["voice"] = entry["voice"]
            if entry.get("description"):
                c["description"] = entry["description"]
            if entry.get("voice_spec"):
                c["voice_spec"] = copy.deepcopy(entry["voice_spec"])
        if entry.get("description") and not c.get("description"):
            c["description"] = entry["description"]
        if entry.get("voice_spec") and not c.get("voice_spec"):
            c["voice_spec"] = copy.deepcopy(entry["voice_spec"])
        if entry.get("role"):  # a floor: the volume's own read can raise the tier, not lower it
            c["role_series"] = entry["role"]
            c.setdefault("role", entry["role"])
        if entry.get("role_user") and not c.get("role_user"):
            c["role_user"] = c["role"] = entry["role_user"]
        c["from_series"] = name
        if entry.get("unnamed"):
            c["unnamed"] = True
        n += 1
    return n


def same_character_elsewhere(app: web.Application, book_id: str, cid: str) -> list[tuple[str, str]]:
    """The same character in the other books of this book's series: (book, character id) pairs, matched by
    id, name or alias."""
    from .dramatize import DRAMA_STORE_KEY, find_character

    store = app[DRAMA_STORE_KEY]
    c = store.script(book_id).get("characters", {}).get(cid)
    name = book_series(app, book_id)
    if c is None or not name:
        return []
    names = [c.get("name", ""), *c.get("aliases", [])]
    out = []
    for other in store.ids():
        if other == book_id or series_slug(book_series(app, other)) != series_slug(name):
            continue
        s = store.script(other)
        hit = cid if cid in s.get("characters", {}) else next(
            (h for h in (find_character(s, n) for n in names if n) if h), None)
        if hit:
            out.append((other, hit))
    return out


async def propagate_voice(app: web.Application, book_id: str, cid: str, old: str | None, new: str | None,
                          may=None) -> list[str]:
    """A character's new voice also goes to the same character in the series' other books, where they still
    had the old voice (a voice chosen differently for one volume is left alone). `may(book_id)`: whether the user
    may change that book (permissions.can_book; others' libraries are left alone). Returns the books changed."""
    from .app import VOICES_KEY
    from .dramatize import DRAMA_STORE_KEY, follow_voice

    if not new or new == old:
        return []
    store = app[DRAMA_STORE_KEY]
    changed = []
    for other, ocid in same_character_elsewhere(app, book_id, cid):
        if may is not None and not may(other):
            continue
        async with store.lock(other):
            s = store.script(other)
            c = s["characters"].get(ocid)
            if c is None or (c.get("voice") or None) != (old or None):
                continue
            c["voice"] = new
            c["voice_user"] = True
            follow_voice(c, app[VOICES_KEY])
            store.save_script(other, s)
            changed.append(other)
    return changed


def _higher(new: str | None, old: str | None, user: bool = False) -> str | None:
    """The series' tier for a character: the reader's choice, otherwise the highest tier seen so far."""
    from .roles import RANK

    if user or old not in RANK:
        return new if new in RANK else old
    return new if new in RANK and RANK[new] > RANK[old] else old


def remember(app: web.Application, book_id: str, only: str | None = None) -> str:
    """Write the book's main cast (or one character) to its series."""
    from .dramatize import DRAMA_STORE_KEY, ScriptStore, norm_name

    store = app[DRAMA_STORE_KEY]
    name = book_series(app, book_id)
    if not name:
        return ""
    s = store.script(book_id)
    lines = {c["id"]: c["lines"] for c in ScriptStore.public(s)["characters"]}
    series = app[SERIES_KEY].get(name)
    series["books"][book_id] = (store.summary(book_id) or {}).get("title", "")
    by_name = {norm_name(e["name"]): k for k, e in series["characters"].items()}
    if not only:  # entries learned only from this book that are gone now (merged, renamed) are dropped
        current = {norm_name(c["name"]) for c in s["characters"].values()}
        for key, e in list(series["characters"].items()):
            if set(e.get("books", [])) <= {book_id} and norm_name(e["name"]) not in current:
                del series["characters"][key]
        by_name = {norm_name(e["name"]): k for k, e in series["characters"].items()}
    for cid, c in s["characters"].items():
        if only and cid != only:
            continue
        if not only and lines.get(cid, 0) < MIN_LINES and not c.get("user") and c.get("role") != "main":
            continue
        key = by_name.get(norm_name(c["name"])) or next(
            (by_name[norm_name(a)] for a in c.get("aliases", []) if norm_name(a) in by_name), cid)
        old = series["characters"].get(key, {})
        others = set(old.get("books", [])) - {book_id}  # aliases learned from other volumes are kept
        dossier = {k: v for k, v in (c.get("dossier") or {}).items() if k not in ("facts", "revisions")}
        series["characters"][key] = {
            "name": c["name"],
            **({"unnamed": True} if c.get("unnamed") else {}),
            "aliases": sorted((set(old.get("aliases", [])) if others else set()) | set(c.get("aliases", []))),
            "gender": c.get("gender", "unknown"),
            "age": c.get("age", "unknown"),
            "description": c.get("description", ""),
            **({"voice_spec": copy.deepcopy(c["voice_spec"])} if c.get("voice_spec") else
               {"voice_spec": copy.deepcopy(old["voice_spec"])} if old.get("voice_spec") else {}),
            "dossier": dossier or old.get("dossier", {}),
            "dossier_user": {**old.get("dossier_user", {}), **(c.get("dossier_user") or {})},
            "profile": c.get("profile") or old.get("profile", {}),
            "profile_user": {**old.get("profile_user", {}), **(c.get("profile_user") or {})},
            "voice": c.get("voice") or old.get("voice"),
            # Tiers from other volumes are a floor; this volume's own earlier tier is simply replaced.
            "role": _higher(c.get("role_user") or c.get("role_auto") or c.get("role"),
                            old.get("role") if others else None, user=bool(c.get("role_user"))),
            "role_user": c.get("role_user"),
            "books": sorted(set(old.get("books", [])) | {book_id}),
        }
        if not series["characters"][key]["role"]:
            series["characters"][key].pop("role")
        if not series["characters"][key]["role_user"]:
            series["characters"][key].pop("role_user")
    app[SERIES_KEY].save(series)
    return name


def forget_aliases(app: web.Application, book_id: str, removed: dict[str, list[str]]) -> int:
    """Aliases the reader took away from characters (dramatize.detach_alias) also leave the series' memory, so
    later volumes don't file that name under the wrong character again. Returns how many were removed."""
    from .dramatize import norm_name

    name = book_series(app, book_id)
    if not name or not app[SERIES_KEY].path(name).exists():
        return 0
    gone = {norm_name(a) for aliases in removed.values() for a in aliases}
    series = app[SERIES_KEY].get(name)
    n = 0
    for entry in series["characters"].values():
        keep = [a for a in entry.get("aliases", []) if norm_name(a) not in gone]
        n += len(entry.get("aliases", [])) - len(keep)
        entry["aliases"] = keep
    if n:
        app[SERIES_KEY].save(series)
    return n


async def list_series(request: web.Request) -> web.Response:
    """Every series: its stored memory plus `volumes` (its library books in volume order, each with `added_by`: the
    names of the users who added it), `cast` and `voiced`."""
    from .dramatize import DRAMA_STORE_KEY
    from .permissions import book_users, can_book, hidden_books, is_tester
    from .profiles import all_users

    store = request.app[DRAMA_STORE_KEY]
    hidden = hidden_books(request)
    hidden_in: set[str] = set()  # series with books the user may not see
    names = {u["id"]: u["name"] for u in all_users(request.app)}
    groups: dict[str, dict] = {}
    for data in request.app[SERIES_KEY].all():
        chars = data.get("characters", {})
        groups[series_slug(data["name"])] = {**data, "cast": len(chars),
                                             "voiced": sum(1 for e in chars.values() if e.get("voice")), "volumes": []}
    for book_id in store.ids():
        if book_id in hidden:
            hidden_in.add(series_slug(series_info(request.app, book_id)["series"]))
            continue
        info = series_info(request.app, book_id)
        g = groups.setdefault(series_slug(info["series"]), {"name": info["series"], "characters": {}, "books": {},
                                                            "cast": 0, "voiced": 0, "volumes": []})
        g["volumes"].append({"id": book_id, "title": info["title"], "auto": info["auto"], "volume": info["volume"],
                             "added_by": [names[u] for u in book_users(request.app, book_id) if u in names],
                             "can_edit": can_book(request, book_id)})
    for g in groups.values():
        g["volumes"].sort(key=lambda b: (b["volume"] or [float("inf")], b["title"]))
    if is_tester(request):  # only the series of their own books
        groups = {k: g for k, g in groups.items() if g["volumes"]}
    else:  # not a series only books they may not see are in
        groups = {k: g for k, g in groups.items() if g["volumes"] or k not in hidden_in}
    return web.json_response({"series": sorted(groups.values(), key=lambda g: g["name"].lower())})


def series_info(app: web.Application, book_id: str) -> dict:
    from .dramatize import DRAMA_STORE_KEY

    summary = app[DRAMA_STORE_KEY].summary(book_id) or {}
    detected = series_name(summary.get("title", ""))
    return {"series": summary.get("series") or detected, "auto": not summary.get("series"), "detected": detected,
            "title": summary.get("title", ""), "volume": volume_key(summary.get("title", ""))}


def sort_books_by_series(app: web.Application, book_ids) -> list[str]:
    """Canonical processing order for multiple books: multi-book series grouped by series name and
    sorted by numeric volume tuple (handling Part/Vol pairs, half-volumes, and multi-digit volumes),
    followed by standalone books sorted by natural title."""
    from .dramatize import DRAMA_STORE_KEY

    ids = list(book_ids)
    if len(ids) <= 1:
        return ids
    # Count series membership across the whole library (plus the given set) so even a single queued
    # volume of an existing multi-volume series is recognised as a series book.
    all_ids = set(ids)
    if DRAMA_STORE_KEY in app:
        all_ids.update(app[DRAMA_STORE_KEY].ids())
    counts: dict[str, int] = {}
    infos: dict[str, dict] = {}
    for bid in all_ids:
        info = series_info(app, bid)
        infos[bid] = info
        slug = series_slug(info["series"]) if info["series"] else ""
        if slug:
            counts[slug] = counts.get(slug, 0) + 1

    def key(bid: str) -> tuple:
        info = infos[bid]
        sname = info.get("series") or ""
        slug = series_slug(sname) if sname else ""
        vol = info.get("volume") or []
        title = info.get("title") or bid
        is_single = 0 if (counts.get(slug, 0) >= 2 or bool(vol) or not info.get("auto", True)) else 1
        has_vol = 0 if vol else 1
        return (is_single, _natural_key(sname or title), has_vol, tuple(vol), _natural_key(title), bid)

    return sorted(ids, key=key)


def _write_meta_series(app: web.Application, book_id: str, name: str) -> None:
    from .dramatize import DRAMA_STORE_KEY

    store = app[DRAMA_STORE_KEY]
    meta_path = store.dir(book_id) / "meta.json"
    # A book stored before meta.json existed starts from its summary, so the title etc. aren't lost.
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else dict(store.summary(book_id) or {})
    meta["series"] = name.strip()
    meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")


def forget(app: web.Application, book_id: str, name: str) -> None:
    """Take a book out of a series' memory: what only it taught is dropped, shared entries lose the book."""
    store = app[SERIES_KEY]
    if not store.path(name).exists():
        return
    data = store.get(name)
    data["books"].pop(book_id, None)
    for key, e in list(data["characters"].items()):
        books = [b for b in e.get("books", []) if b != book_id]
        if not books and book_id in e.get("books", []):
            del data["characters"][key]
        else:
            e["books"] = books
    if data["books"] or data["characters"]:
        store.save(data)
    else:
        store.path(name).unlink(missing_ok=True)


def unseed(script: dict, name: str) -> int:
    """Remove characters a series brought in that the book never gave a line (the series was wrong)."""
    from .dramatize import ScriptStore

    lines = {c["id"]: c["lines"] for c in ScriptStore.public(script)["characters"]}
    gone = [cid for cid, c in script["characters"].items()
            if c.get("from_series") and series_slug(c["from_series"]) == series_slug(name)
            and not lines.get(cid) and not c.get("user")]
    for cid in gone:
        del script["characters"][cid]
    return len(gone)


def _others_in(app: web.Application, book_id: str, name: str) -> int:
    """Characters the series learned from other books (what applying it would bring)."""
    data = app[SERIES_KEY].get(name)
    return sum(1 for e in data["characters"].values() if set(e.get("books", [])) - {book_id})


async def apply_series(app: web.Application, book_id: str) -> int:
    """Give a book its series' cast now, without labelling it again: series characters join the cast (so the
    labelling still to come can use them), matching characters take the series' voice, profile and tier.
    A finished book then drops series characters who have no lines in it."""
    from .dramatize import DRAMA_STORE_KEY, follow_voice, prune_characters
    from .app import VOICES_KEY

    store = app[DRAMA_STORE_KEY]
    async with store.lock(book_id):
        s = store.script(book_id)
        n = seed(app, book_id, s, replace_generated=True, earlier_only=s.get("status") != "done")
        s["series_seeded"] = max(n, 1)
        if s.get("status") == "done":
            prune_characters(s)
        for c in s["characters"].values():
            follow_voice(c, app[VOICES_KEY])
        store.save_script(book_id, s)
        done = s.get("status") == "done"
    if done:  # otherwise the cast is written to the series when it is created
        remember(app, book_id)
    return n


async def set_book_series(request: web.Request) -> web.Response:
    """{"series": "Name"} sets a book's series ("" detects it from the title). The book leaves its old
    series' memory. {"apply": true} also gives the book the new series' cast now (apply_series); otherwise
    the book's cast is written to the series only when that can't overwrite what other volumes taught it
    (`can_apply` then says the series has a cast to apply). GET returns the book's series info."""
    from .dramatize import DRAMA_STORE_KEY

    store = request.app[DRAMA_STORE_KEY]
    book_id = request.match_info["book"]
    if store.book(book_id) is None:
        return web.json_response({"error": "book not uploaded"}, status=404)
    if request.method == "GET":
        info = series_info(request.app, book_id)
        return web.json_response({**info, "can_apply": _others_in(request.app, book_id, info["series"]) > 0})
    body = await request.json() if request.can_read_body else {}
    old = book_series(request.app, book_id)
    if isinstance(body.get("series"), str):
        _write_meta_series(request.app, book_id, body["series"])
    name = book_series(request.app, book_id)
    if series_slug(name) != series_slug(old):
        forget(request.app, book_id, old)
        async with store.lock(book_id):
            s = store.script(book_id)
            if unseed(s, old):
                store.save_script(book_id, s)
    others = _others_in(request.app, book_id, name)
    applied = None
    if body.get("apply"):
        applied = await apply_series(request.app, book_id)
    elif body.get("remember", True) and not others:
        remember(request.app, book_id)
    return web.json_response({**series_info(request.app, book_id), "can_apply": others > 0 and applied is None,
                              "applied": applied, "data": request.app[SERIES_KEY].get(name)})


def _merge_entry(into: dict, e: dict) -> None:
    into["aliases"] = sorted(set(into.get("aliases", [])) | set(e.get("aliases", [])) | ({e["name"]} - {into["name"]}))
    into["books"] = sorted(set(into.get("books", [])) | set(e.get("books", [])))
    for k in ("voice", "description", "profile", "dossier"):
        if not into.get(k) and e.get(k):
            into[k] = e[k]
    for k in ("profile_user", "dossier_user"):
        into[k] = {**(e.get(k) or {}), **(into.get(k) or {})}
    if e.get("role_user") and not into.get("role_user"):
        into["role_user"] = into["role"] = e["role_user"]
    elif not into.get("role_user"):
        role = _higher(e.get("role"), into.get("role"))
        if role:
            into["role"] = role


async def rename_series(request: web.Request) -> web.Response:
    """{"from": "Old", "to": "New"}: renames a series for all its books; if "New" exists, merges into it
    (characters with the same name or alias become one; the existing series' voices win)."""
    from .dramatize import DRAMA_STORE_KEY, norm_name

    body = await request.json() if request.can_read_body else {}
    src_name, dst_name = str(body.get("from") or "").strip(), str(body.get("to") or "").strip()
    if not src_name or not dst_name:
        return web.json_response({"error": "Give the series' current and new name"}, status=400)
    app, store = request.app, request.app[SERIES_KEY]
    src = store.get(src_name)
    same = series_slug(src_name) == series_slug(dst_name)
    dst = src if same else store.get(dst_name)
    dst["name"] = dst_name
    books = [b for b in app[DRAMA_STORE_KEY].ids() if series_slug(book_series(app, b)) == series_slug(src_name)]
    if not same:
        index = {}
        for key, e in dst["characters"].items():
            for n in (e["name"], *e.get("aliases", [])):
                index.setdefault(norm_name(n), key)
        for key, e in src["characters"].items():
            hit = next((index[norm_name(n)] for n in (e["name"], *e.get("aliases", [])) if norm_name(n) in index), None)
            if hit:
                _merge_entry(dst["characters"][hit], e)
            else:
                new_key = key if key not in dst["characters"] else f"{key}-{series_slug(src_name)}"[:80]
                dst["characters"][new_key] = e
                for n in (e["name"], *e.get("aliases", [])):
                    index.setdefault(norm_name(n), new_key)
        dst["books"].update(src.get("books", {}))
    for b in books:
        _write_meta_series(app, b, dst_name)
        async with app[DRAMA_STORE_KEY].lock(b):
            s = app[DRAMA_STORE_KEY].script(b)
            changed = False
            for c in s["characters"].values():
                if c.get("from_series") and series_slug(c["from_series"]) == series_slug(src_name):
                    c["from_series"] = dst_name
                    changed = True
            if changed:
                app[DRAMA_STORE_KEY].save_script(b, s)
    store.save(dst)
    if not same:
        store.path(src_name).unlink(missing_ok=True)
    from .app import PRON_KEY

    app[PRON_KEY].rename_series(src_name, dst_name)  # the series' pronunciations follow it
    return web.json_response({"series": dst_name, "books": books, "merged": not same and bool(src["characters"]),
                              "data": dst})


def setup(app: web.Application) -> None:
    from .app import CONFIG_KEY

    app[SERIES_KEY] = SeriesStore(app[CONFIG_KEY].data_path / "series")
    app.router.add_get("/api/series", list_series)
    app.router.add_post("/api/series/rename", rename_series)
    app.router.add_get("/api/books/{book}/series", set_book_series)
    app.router.add_post("/api/books/{book}/series", set_book_series)
