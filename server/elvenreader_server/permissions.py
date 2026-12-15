"""Who may change what.

Every user reads the whole library, except testers (a user's `role`), who see only the books they added. Each user
changes only the books they added (a book's `users` in its meta.json):
their analysis, cast, voices, pronunciations, series. Adding an EPUB someone else has gives you your own copy of the
book (library.own_copy); a book shared from before that may be changed by all its users. Books from before users are
the owner's.

The owner (profiles.py: the server's own token) is the admin and may change anything. Other users change only their
books, the voices only their books' characters use, and pronunciations of their books (and of a series whose books
are all theirs). Site-wide things (settings, the Voices page, series names, the analysis queue's order, users) are the
admin's. Anyone may read, hear speech, keep their own bookmarks and report wrong analysis. `check` runs for every
request (app.auth_middleware); handlers that need the request body (pronunciations, a voice copy, design options)
check themselves.
"""
from __future__ import annotations

import re

from aiohttp import web

_BOOK = re.compile(r"^/api/books/([A-Za-z0-9_-]+)(/.*)?$")
_VOICE = re.compile(r"^/api/voices/([A-Za-z0-9_-]+)(/.*)?$")
_QUEUE_NARRATOR = re.compile(r"^/api/queue/narrator/([A-Za-z0-9_-]+)(/.*)?$")
_QUEUE_BOOK = re.compile(r"^/api/queue/([A-Za-z0-9_-]+)(/.*)?$")
# Changes anyone may make: hearing speech, their own bookmarks and reports, what a device saw.
_ANYONE = {"/api/tts", "/api/client-log", "/api/activity", "/api/transcribe"}
_READ = ("GET", "HEAD", "OPTIONS")


def _user(request: web.Request) -> dict | None:
    from .profiles import USER_KEY

    return request.get(USER_KEY)


def is_admin(request: web.Request) -> bool:
    user = _user(request)
    return bool(user and user.get("owner"))


def is_tester(request: web.Request) -> bool:
    """A tester (profiles.py `role`) sees only the books they added: not the site library."""
    user = _user(request)
    return bool(user and user.get("role") == "tester" and not user.get("owner"))


def can_see(request: web.Request, book_id: str) -> bool:
    """Whether the user may see a book at all. The admin sees everything; a tester only their own books; everyone
    else every book except those only testers added."""
    if is_admin(request):
        return True
    if is_tester(request):
        return can_book(request, book_id)
    return book_id not in hidden_books(request)


def _testers(app: web.Application) -> set[str]:
    from .profiles import all_users

    return {u["id"] for u in all_users(app) if u.get("role") == "tester" and not u.get("owner")}


def hidden_books(request: web.Request) -> set[str]:
    """The books the user may not see, to leave out of lists: for a tester, everyone else's; for other users, the
    books only testers added (unless the user added it too); none for the admin."""
    if is_admin(request):
        return set()
    from .dramatize import DRAMA_STORE_KEY

    ids = request.app[DRAMA_STORE_KEY].ids()
    if is_tester(request):
        return {b for b in ids if not can_book(request, b)}
    testers = _testers(request.app)
    if not testers:
        return set()
    me = (_user(request) or {}).get("id")
    return {b for b in ids if (users := set(book_users(request.app, b))) and users <= testers and me not in users}


def book_users(app: web.Application, book_id: str) -> list[str]:
    """The users whose library has the book (the owner's, for a book from before users)."""
    from .dramatize import DRAMA_STORE_KEY
    from .profiles import all_users

    try:
        meta = app[DRAMA_STORE_KEY].summary(book_id) or {}
    except ValueError:
        return []
    return meta.get("users") or [u["id"] for u in all_users(app) if u.get("owner")]


def can_book(request: web.Request, book_id: str) -> bool:
    """Whether the request's user may change the book: they added it (or they're the admin)."""
    if is_admin(request):
        return True
    user = _user(request)
    return bool(user) and user["id"] in book_users(request.app, book_id)


def can_voice(request: web.Request, voice_id: str) -> bool:
    """Whether the user may change a voice: only their books' characters use it (or they're the admin)."""
    if is_admin(request):
        return True
    from .voice_edit import voice_usage

    users = voice_usage(request.app).get(voice_id, [])
    return bool(users) and all(not u.get("default") and can_book(request, u["book"]) for u in users)


def can_series(request: web.Request, series: str) -> bool:
    """Whether the user may change something of a whole series (its pronunciations): all its books are theirs."""
    if is_admin(request):
        return True
    from .dramatize import DRAMA_STORE_KEY
    from .series import book_series, series_slug

    books = [b for b in request.app[DRAMA_STORE_KEY].ids() if series_slug(book_series(request.app, b) or "") == series_slug(series)]
    return bool(books) and all(can_book(request, b) for b in books)


def forbidden(what: str = "This belongs to someone else") -> web.Response:
    return web.json_response({"error": what}, status=403)


def _unseen(request: web.Request) -> web.Response | None:
    """A tester asking for a book that isn't theirs gets the same answer as for a book that doesn't exist."""
    from .dramatize import DRAMA_STORE_KEY

    path, method = request.path, request.method
    m = _BOOK.match(path) or _QUEUE_NARRATOR.match(path) or (None if path == "/api/queue/narrator" else _QUEUE_BOOK.match(path))
    books = [m.group(1)] if m else [b for b in request.query.get("ids", "").split(",") if b] if path == "/api/covers" else []
    for book in books:
        if can_see(request, book):
            continue
        try:
            exists = request.app[DRAMA_STORE_KEY].book(book) is not None
        except ValueError:
            continue  # not a book id: the handler says so
        if not exists and method == "POST" and path == f"/api/books/{book}":
            continue  # adding a new book
        return web.json_response({"error": "No such book"}, status=404)
    if m := _VOICE.match(path):  # a character voice of a book they may not see
        from .voice_edit import hidden_voices

        if m.group(1) in hidden_voices(request):
            return web.json_response({"error": "No such voice"}, status=404)
    return None


def check(request: web.Request) -> web.Response | None:
    """None if the request's user may do this; otherwise the 403 answer (404 for a book they may not see)."""
    path, method = request.path, request.method
    if not is_admin(request) and (unseen := _unseen(request)) is not None:
        return unseen
    if is_admin(request) or method in _READ:
        return None
    if path == "/api/library/import":
        return forbidden("Testers can't add books") if is_tester(request) else None
    if path in _ANYONE:
        return None
    if m := _BOOK.match(path):  # a book: anyone adds one (they may change it then); otherwise it must be theirs
        book, rest = m.group(1), m.group(2) or ""
        if method == "POST" and rest == "":
            return forbidden("Testers can't add books") if is_tester(request) else None
        if rest in ("/bookmark", "/reports", "/offline-clips"):
            return None
        return None if can_book(request, book) else forbidden("You can only change books you added")
    if m := _VOICE.match(path):
        rest = m.group(2) or ""
        if method == "DELETE" and rest == "":
            return forbidden("Only the admin deletes voices")
        if rest in ("/duplicate", "/design"):  # checked by the handler (the character / book in the body)
            return None
        return None if can_voice(request, m.group(1)) else forbidden("That voice is also used in books that aren't yours")
    if path.startswith("/api/pronunciations"):
        return None  # checked by the handler (the entry's book or series)
    if (m := _QUEUE_NARRATOR.match(path)) and method == "POST":
        return None if can_book(request, m.group(1)) else forbidden("You can only change books you added")
    if path != "/api/queue/narrator" and (m := _QUEUE_BOOK.match(path)) and method in ("DELETE", "POST"):
        return None if can_book(request, m.group(1)) else forbidden("You can only change books you added")
    return forbidden("Only the admin can change this")
