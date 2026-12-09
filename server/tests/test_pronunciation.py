import pytest

from elvenreader_server.cache import AudioCache, cache_key
from elvenreader_server.pronunciation import (
    PHONEME_FORMATS,
    Entry,
    PronunciationStore,
    apply,
    effective_entries,
    entries_version,
    normalize_phonemes,
    speakable_respelling,
)


def E(term, respelling, **kw):
    return Entry(term=term, respelling=respelling, **kw)


HERMIONE = E("Hermione", "her-MY-oh-nee")


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Hermione smiled.", "her-my-oh-nee smiled."),
        ("hermione smiled.", "her-my-oh-nee smiled."),
        ("It was Hermione's wand.", "It was her-my-oh-nee's wand."),
        ("It was Hermione\u2019s wand.", "It was her-my-oh-nee\u2019s wand."),
        ("Two Hermiones met.", "Two her-my-oh-nees met."),
        ("\u201cHermione!\u201d", "\u201cher-my-oh-nee!\u201d"),
        ("Hermioneville is a town.", "Hermioneville is a town."),  # not a whole word
        ("SuperHermione", "SuperHermione"),
    ],
)
def test_whole_word_possessive_and_plural(text, expected):
    assert apply(text, [HERMIONE]) == expected


def test_case_sensitive_entry_only_matches_exact_case():
    entry = E("Reading", "REDD-ing", case_sensitive=True)  # the town, not the verb
    assert apply("We drove to Reading.", [entry]) == "We drove to redd-ing."
    assert apply("She was reading.", [entry]) == "She was reading."


def test_multi_word_names_beat_single_words_and_span_whitespace():
    entries = [E("Sirius", "SEER-ee-us"), E("Sirius Black", "SEER-ee-us BLACK-k")]
    assert apply("Sirius  Black laughed. Sirius left.", entries) == "seer-ee-us black-k laughed. seer-ee-us left."


def test_phonemes_used_when_engine_supports_them_else_respelling():
    entry = E("Hermione", "her-MY-oh-nee", phonemes="hh er0 m ay1 ah0 n iy0")
    assert entry.phonemes == "hh er0 m ay1 ah0 n iy0"  # raw until stored
    entry.phonemes = normalize_phonemes(entry.phonemes)
    assert apply("Hermione ran.", [entry], PHONEME_FORMATS["cmu_brackets"]) == "[HH ER0 M AY1 AH0 N IY0] ran."
    assert apply("Hermione ran.", [entry], PHONEME_FORMATS["cmu_annotated"]) == "<Hermione|HH ER0 M AY1 AH0 N IY0> ran."
    assert apply("Hermione ran.", [entry]) == "her-my-oh-nee ran."
    # A possessive can't be expressed in phonemes, so the respelling is used.
    assert apply("Hermione's", [entry], PHONEME_FORMATS["cmu_brackets"]) == "her-my-oh-nee's"


def test_normalize_phonemes_rejects_non_arpabet():
    assert normalize_phonemes("[b ey1 s]") == "B EY1 S"
    assert normalize_phonemes("hɜːˈmaɪəni") == ""


def test_speakable_respelling_lowercases_stress_caps_only():
    assert speakable_respelling("her-MY-oh-nee") == "her-my-oh-nee"
    assert speakable_respelling("Shiv-awn") == "shiv-awn"
    assert speakable_respelling("Siobhan Shivawn") == "Siobhan Shivawn"


def test_book_entries_override_the_series_for_same_term():
    entries = [
        E("Hermione", "her-MY-oh-nee", series="Potter"),
        E("hermione", "HER-mee-own", book="b1"),
        E("Gandalf", "GAN-dalf", series="Potter"),
    ]
    for_b1 = {e.term.casefold(): e.respelling for e in effective_entries(entries, "b1", "Potter")}
    assert for_b1 == {"hermione": "HER-mee-own", "gandalf": "GAN-dalf"}
    for_other = {e.term.casefold(): e.respelling for e in effective_entries(entries, "b2", "Potter")}
    assert for_other["hermione"] == "her-MY-oh-nee"
    assert effective_entries(entries, None) == []  # no book or series: nothing applies


def test_store_crud_and_listing(tmp_path):
    store = PronunciationStore(tmp_path / "p.json")
    g = store.add("Hermione", "her-MY-oh-nee", series="Potter")
    b = store.add("Hermione", "HER-mee-own", book="b1")
    store.add("Hermione", "her-MY-oh-nee-2", series="potter")  # same scope + term replaces
    assert len(store.all()) == 2
    listing = store.listing("b1", "Potter")
    assert [e["respelling"] for e in listing["series"]] == ["her-MY-oh-nee-2"] and "global" not in listing
    assert [e["scope"] for e in listing["book"]] == ["book"]
    assert store.update(b.id, respelling="her-MEE-own").respelling == "her-MEE-own"
    assert store.delete(b.id) and not store.delete(b.id)
    reloaded = PronunciationStore(tmp_path / "p.json")
    assert [e.respelling for e in reloaded.all()] == ["her-MY-oh-nee-2"]
    assert g.id not in [e.id for e in reloaded.all()]  # replaced entry is gone
    with pytest.raises(ValueError):
        store.add("...", "x", series="Potter")
    with pytest.raises(ValueError):
        store.add("Name", "", series="Potter")
    with pytest.raises(ValueError):  # no site-wide entries
        store.add("Name", "nayme")


def test_editing_an_entry_changes_text_version_and_cache_key():
    entries = [E("Hermione", "her-MY-oh-nee")]
    text1 = apply("Hermione ran.", entries)
    v1 = entries_version(entries)
    key1 = cache_key(engine="omnivoice", voice="v", text=text1)
    entries[0].respelling = "her-MEE-oh-nee"
    text2 = apply("Hermione ran.", entries)
    assert text1 != text2
    assert entries_version(entries) != v1
    assert cache_key(engine="omnivoice", voice="v", text=text2) != key1
    # Unrelated sentences keep their key, so their cached audio stays valid.
    assert apply("Ron ran.", entries) == "Ron ran."


def test_audio_cache_roundtrip_and_prune(tmp_path):
    cache = AudioCache(tmp_path, max_bytes=3000)
    k1, k2 = cache_key(a=1), cache_key(a=2)
    assert cache.get(k1) is None
    cache.put(k1, 24000, b"\x01\x00" * 1000)
    assert cache.get(k1) == (24000, b"\x01\x00" * 1000)
    cache.put(k2, 16000, b"\x02\x00" * 1000)  # over the limit: oldest goes
    assert cache.get(k2) == (16000, b"\x02\x00" * 1000)
    assert cache.stats()["bytes"] <= 3000

    # Opus cache roundtrip, discard, and unified pruning
    k3, k4 = cache_key(a=3), cache_key(a=4)
    cache.put_opus(k3, 48000, 1.25, b"OggS" + b"\x03" * 900)
    assert cache.has(k3) and cache.has_opus(k3) and cache.peek(k3) is None
    assert cache.peek_opus(k3) == (48000, 1.25, b"OggS" + b"\x03" * 900)
    assert cache.get_opus(k3) == (48000, 1.25, b"OggS" + b"\x03" * 900)
    cache.discard(k3)
    assert not cache.has(k3) and cache.peek_opus(k3) is None
    cache.put_opus(k4, 48000, 2.0, b"OggS" + b"\x04" * 2000)
    assert cache.get_opus(k4) == (48000, 2.0, b"OggS" + b"\x04" * 2000)
    assert cache.stats()["bytes"] <= 3000


def test_series_entries_apply_to_their_series_and_books_win():
    entries = [
        E("myne", "my-nuh", series="Ascendance of a Bookworm"),
        E("Myne", "MEE-nuh", book="v3", case_sensitive=True),
        E("Lutz", "loots", series="ascendance-of-a-bookworm!"),  # matched like series names are
        E("Lutz", "lutts", series="Another Series"),
    ]
    say = lambda book, series: {e.term.casefold(): e.respelling for e in effective_entries(entries, book, series)}
    assert say("v1", "Ascendance of a Bookworm") == {"myne": "my-nuh", "lutz": "loots"}
    assert say("v3", "Ascendance of a Bookworm") == {"myne": "MEE-nuh", "lutz": "loots"}
    assert say("x", "Sasaki and Peeps") == {}
    assert say(None, None) == {}


def test_series_entries_follow_a_rename_or_merge(tmp_path):
    store = PronunciationStore(tmp_path / "p.json")
    store.add("Myne", "my-nuh", series="Bookworm")
    store.add("Lutz", "loots", series="Bookworm")
    store.add("Lutz", "lootz", series="Ascendance of a Bookworm")
    assert store.add("Benno", "ben-oh", series="Bookworm", book="v1").scope == "book"  # a book is narrower
    assert store.rename_series("Bookworm", "Ascendance of a Bookworm") == 1  # Myne moves; Lutz keeps the target's
    listing = store.listing(None, "ascendance of a bookworm")
    assert sorted((e["term"], e["respelling"]) for e in listing["series"]) == [("Lutz", "lootz"), ("Myne", "my-nuh")]
    assert all(e["scope"] == "series" for e in listing["series"])


def test_user_entries_apply_to_their_books_under_series_and_book():
    entries = [
        E("ma'am", "MAM", user="p-me"),
        E("Myne", "mine", user="p-me"),
        E("myne", "my-nuh", series="Bookworm"),
        E("Lutz", "loots", user="p-her"),
    ]
    say = lambda book, series, users: {e.term.casefold(): e.respelling for e in effective_entries(entries, book, series, users)}
    assert say("v1", "Bookworm", ["p-me"]) == {"ma'am": "MAM", "myne": "my-nuh"}  # the series wins
    assert say("v1", "Bookworm", ["p-her"]) == {"lutz": "loots", "myne": "my-nuh"}  # another user's book: not mine
    assert say("x", "Other", []) == {}


def test_store_user_scope(tmp_path):
    store = PronunciationStore(tmp_path / "p.json")
    mine = store.add("ma'am", "MAM", user="p-me")
    assert mine.scope == "user" and store.add("ma'am", "MAHM", user="p-me").id != mine.id
    assert [e.respelling for e in store.all()] == ["MAHM"]  # same user + term replaces
    assert store.add("ma'am", "x", user="p-me", book="b1").scope == "book"  # a book is narrower
    listing = store.listing("b1", None, ["p-me"])
    assert [e["respelling"] for e in listing["user"]] == ["MAHM"] and [e["respelling"] for e in listing["book"]] == ["x"]
    assert store.listing("b2", None, ["p-other"])["user"] == []

