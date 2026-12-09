"""Canonical structured acoustic voice specification and deterministic prompt renderer.

Separates audible vocal qualities (gender, vocal age, 5 centered acoustic scales, optional trait chips,
and accent) from visual appearance/lore so voice-design models receive clean, concrete acoustic prompts
(~10-24 words) with zero visual bleed and no contradictory trait combinations.
"""
from __future__ import annotations

import re

GENDERS: tuple[str, ...] = ("male", "female")
VOCAL_AGES: tuple[str, ...] = ("child", "teen", "young_adult", "adult", "middle_aged", "elder")

VOCAL_AGE_LABELS: dict[str, str] = {
    "child": "Child",
    "teen": "Teen",
    "young_adult": "Young",
    "adult": "Adult",
    "middle_aged": "Mid",
    "elder": "Elder",
}

# Mapping between vocal_age enum and legacy profile/script age strings.
VOCAL_AGE_TO_LEGACY: dict[str, str] = {
    "child": "child",
    "teen": "teen",
    "young_adult": "young adult",
    "adult": "adult",
    "middle_aged": "middle-aged",
    "elder": "elderly",
}
_LEGACY_TO_VOCAL_AGE: dict[str, str] = {
    "child": "child",
    "kid": "child",
    "boy": "child",
    "girl": "child",
    "teen": "teen",
    "teenager": "teen",
    "adolescent": "teen",
    "young_adult": "young_adult",
    "young adult": "young_adult",
    "young": "young_adult",
    "adult": "adult",
    "middle_aged": "middle_aged",
    "middle-aged": "middle_aged",
    "middle aged": "middle_aged",
    "mid": "middle_aged",
    "elder": "elder",
    "elderly": "elder",
    "old": "elder",
    "senior": "elder",
}

# 5 centered 5-point scales: index 2 is always "normal" and omitted from rendered prompts.
SCALES: dict[str, tuple[str, ...]] = {
    "pitch": ("very_low", "low", "normal", "high", "very_high"),
    "texture": ("silky", "smooth", "normal", "husky", "raspy"),
    "pace": ("slow", "measured", "normal", "brisk", "rapid"),
    "intonation": ("monotone", "restrained", "normal", "expressive", "theatrical"),
    "refinedness": ("rough", "casual", "normal", "refined", "aristocratic"),
}

SCALE_META: list[dict] = [
    {"key": "pitch", "label": "Pitch", "values": list(SCALES["pitch"]),
     "labels": ["Very low", "Low", "Normal", "High", "Very high"]},
    {"key": "texture", "label": "Texture", "values": list(SCALES["texture"]),
     "labels": ["Silky", "Smooth", "Normal", "Husky", "Raspy"]},
    {"key": "pace", "label": "Pace", "values": list(SCALES["pace"]),
     "labels": ["Slow", "Measured", "Normal", "Brisk", "Rapid"]},
    {"key": "intonation", "label": "Intonation", "values": list(SCALES["intonation"]),
     "labels": ["Monotone", "Restrained", "Normal", "Expressive", "Theatrical"]},
    {"key": "refinedness", "label": "Refinedness", "values": list(SCALES["refinedness"]),
     "labels": ["Rough", "Casual", "Normal", "Refined", "Aristocratic"]},
]

# Optional trait chips (deduplicated, capped per group so prompts stay crisp and never hum).
TONES: tuple[str, ...] = (
    "thin", "bright", "warm", "rich", "deep_chested",
    "soft_spoken", "booming", "breathy", "creaky", "nasal",
)
DISPOSITIONS: tuple[str, ...] = (
    "cold", "stern", "calm", "gentle", "cheerful",
    "playful", "sly", "gruff", "timid", "haughty",
)
HABITS: tuple[str, ...] = (
    "clipped", "drawling", "halting", "singsong", "mumbling", "robotic",
)
CHIP_GROUPS: dict[str, tuple[str, ...]] = {
    "tone": TONES,
    "disposition": DISPOSITIONS,
    "habit": HABITS,
}
MAX_CHIPS_PER_GROUP = 3

ACCENTS: tuple[str, ...] = (
    "",
    "British",
    "Scottish",
    "Irish",
    "Southern",
    "Australian",
    "French",
    "German",
    "Russian",
    "Italian",
    "Spanish",
    "Japanese",
    "Chinese",
    "Indian",
    "Eastern European",
)
_ACCENT_BY_FOLD: dict[str, str] = {a.casefold(): a for a in ACCENTS if a}
_ACCENT_ALIASES: dict[str, str] = {
    "none": "",
    "neutral": "",
    "american": "",
    "standard": "",
    "uk": "British",
    "english": "British",
    "rp": "British",
    "posh": "British",
    "us southern": "Southern",
    "american southern": "Southern",
    "aussie": "Australian",
    "slavic": "Eastern European",
}

_CHIP_LABELS: dict[str, str] = {
    "thin": "Thin", "bright": "Bright", "warm": "Warm", "rich": "Rich", "deep_chested": "Deep-chested",
    "soft_spoken": "Soft-spoken", "booming": "Booming", "breathy": "Breathy", "creaky": "Creaky", "nasal": "Nasal",
    "cold": "Cold", "stern": "Stern", "calm": "Calm", "gentle": "Gentle", "cheerful": "Cheerful",
    "playful": "Playful", "sly": "Sly", "gruff": "Gruff", "timid": "Timid", "haughty": "Haughty",
    "clipped": "Clipped", "drawling": "Drawling", "halting": "Halting", "singsong": "Singsong",
    "mumbling": "Mumbling", "robotic": "Robotic",
}

# Prompt phrase tables (shared verbatim with viewer.html via schema_public()).
_IDENTITY_NOUN: dict[str, dict[str, str]] = {
    "male": {
        "child": "young boy",
        "teen": "teenage boy",
        "young_adult": "young man",
        "adult": "adult man",
        "middle_aged": "middle-aged man",
        "elder": "elderly man",
    },
    "female": {
        "child": "young girl",
        "teen": "teenage girl",
        "young_adult": "young woman",
        "adult": "adult woman",
        "middle_aged": "middle-aged woman",
        "elder": "elderly woman",
    },
}

_SCALE_PHRASES: dict[str, dict[str, str]] = {
    "pitch": {"very_low": "very deep pitch", "low": "low pitch", "high": "high pitch", "very_high": "very high pitch"},
    "texture": {"silky": "silky", "smooth": "smooth", "husky": "husky", "raspy": "raspy"},
    "pace": {"slow": "slow pace", "measured": "measured pace", "brisk": "brisk pace", "rapid": "rapid pace"},
    "intonation": {
        "monotone": "monotone delivery", "restrained": "restrained delivery",
        "expressive": "expressive delivery", "theatrical": "theatrical delivery",
    },
    "refinedness": {
        "rough": "rough manner", "casual": "casual manner",
        "refined": "refined manner", "aristocratic": "aristocratic manner",
    },
}

_TONE_PHRASES: dict[str, str] = {
    "thin": "thin", "bright": "bright", "warm": "warm", "rich": "rich", "deep_chested": "deep-chested",
    "soft_spoken": "soft-spoken", "booming": "booming", "breathy": "breathy", "creaky": "creaky", "nasal": "nasal",
}

# Mutually exclusive pairs within a chip group (earlier chip wins).
_INTRA_CONFLICTS: dict[str, tuple[tuple[str, str], ...]] = {
    "tone": (
        ("soft_spoken", "booming"),
        ("thin", "rich"),
        ("thin", "deep_chested"),
        ("bright", "deep_chested"),
    ),
    "disposition": (
        ("cold", "cheerful"),
        ("cold", "gentle"),
        ("stern", "playful"),
        ("timid", "haughty"),
        ("gruff", "gentle"),
    ),
    "habit": (
        ("clipped", "drawling"),
        ("singsong", "robotic"),
    ),
}


def default_spec(gender: str = "female", vocal_age: str = "adult") -> dict:
    return normalize_spec({"gender": gender, "vocal_age": vocal_age})


def _norm_token(value: object) -> str:
    return re.sub(r"[\s\-]+", "_", str(value or "").strip().lower())


def _norm_accent(value: object) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    cleaned = re.sub(r"\s+accent$", "", raw, flags=re.IGNORECASE).strip()
    fold = cleaned.casefold()
    if fold in _ACCENT_ALIASES:
        return _ACCENT_ALIASES[fold]
    if fold in _ACCENT_BY_FOLD:
        return _ACCENT_BY_FOLD[fold]
    return ""


def _filter_chips(raw_items: object, allowed: tuple[str, ...], conflicts: tuple[tuple[str, str], ...],
                  forbidden: set[str] | None = None) -> list[str]:
    if isinstance(raw_items, str):
        items = [x for x in re.split(r"[,;]+", raw_items) if x.strip()]
    elif isinstance(raw_items, (list, tuple, set)):
        items = list(raw_items)
    else:
        return []
    allowed_set = set(allowed)
    blocked = set(forbidden or ())
    out: list[str] = []
    for item in items:
        tok = _norm_token(item)
        if tok not in allowed_set or tok in blocked or tok in out:
            continue
        if any((tok == a and b in out) or (tok == b and a in out) for a, b in conflicts):
            continue
        out.append(tok)
        if len(out) >= MAX_CHIPS_PER_GROUP:
            break
    return out


def normalize_spec(raw: dict | None) -> dict:
    """Validate, fill defaults, and strip contradictory trait combinations from a voice spec."""
    d = raw if isinstance(raw, dict) else {}

    g_raw = str(d.get("gender") or "").strip().lower()
    gender = "male" if g_raw.startswith("m") else "female"

    age_raw = str(d.get("vocal_age") or d.get("age") or "").strip().lower()
    vocal_age = _LEGACY_TO_VOCAL_AGE.get(age_raw) or _LEGACY_TO_VOCAL_AGE.get(_norm_token(age_raw)) or "adult"
    if vocal_age not in VOCAL_AGES:
        vocal_age = "adult"

    scales: dict[str, str] = {}
    for key, opts in SCALES.items():
        tok = _norm_token(d.get(key))
        scales[key] = tok if tok in opts else "normal"

    # Cross-field guards against physically or acoustically contradictory combos.
    forbid_tone: set[str] = set()
    forbid_disp: set[str] = set()
    forbid_habit: set[str] = set()

    if vocal_age == "child":
        forbid_tone |= {"deep_chested", "booming", "creaky"}
        if scales["pitch"] == "very_low":
            scales["pitch"] = "low"
    if scales["texture"] in ("silky", "smooth"):
        forbid_tone.add("creaky")
    if scales["intonation"] == "monotone":
        forbid_habit.add("singsong")
    if scales["intonation"] in ("expressive", "theatrical"):
        forbid_habit.add("robotic")
    if scales["pace"] in ("brisk", "rapid"):
        forbid_habit.add("drawling")
    if scales["refinedness"] == "aristocratic":
        forbid_disp.add("gruff")
    if scales["refinedness"] == "rough":
        forbid_disp.add("haughty")

    tone = _filter_chips(d.get("tone"), TONES, _INTRA_CONFLICTS["tone"], forbid_tone)
    disposition = _filter_chips(d.get("disposition"), DISPOSITIONS, _INTRA_CONFLICTS["disposition"], forbid_disp)
    habit = _filter_chips(d.get("habit"), HABITS, _INTRA_CONFLICTS["habit"], forbid_habit)
    accent = _norm_accent(d.get("accent"))

    return {
        "gender": gender,
        "vocal_age": vocal_age,
        **scales,
        "tone": tone,
        "disposition": disposition,
        "habit": habit,
        "accent": accent,
    }


def step_age(spec: dict, step: int) -> tuple[dict, str, str]:
    """Move `vocal_age` by `step` bands (-1 younger, +1 older). Raises ValueError if already at the bound."""
    norm = normalize_spec(spec)
    cur = norm["vocal_age"]
    idx = VOCAL_AGES.index(cur)
    nxt = max(0, min(len(VOCAL_AGES) - 1, idx + step))
    if nxt == idx:
        edge = "youngest" if step < 0 else "oldest"
        raise ValueError(f"Already at the {edge} vocal age ({VOCAL_AGE_LABELS[cur]})")
    updated = normalize_spec({**norm, "vocal_age": VOCAL_AGES[nxt]})
    return updated, VOCAL_AGE_TO_LEGACY[cur], VOCAL_AGE_TO_LEGACY[VOCAL_AGES[nxt]]


def _join_words(items: list[str]) -> str:
    if len(items) <= 1:
        return items[0] if items else ""
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def render_prompt(spec: dict | None) -> str:
    """Render a normalized voice spec into a concise, purely acoustic voice-design prompt (~10-24 words)."""
    s = normalize_spec(spec)
    lead_adjs: list[str] = []
    tex = _SCALE_PHRASES["texture"].get(s["texture"])
    if tex:
        lead_adjs.append(tex)
    for t in s["tone"]:
        phrase = _TONE_PHRASES.get(t)
        if phrase and phrase not in lead_adjs:
            lead_adjs.append(phrase)
    noun = _IDENTITY_NOUN[s["gender"]][s["vocal_age"]]
    head_phrase = f"{', '.join(lead_adjs)} {noun}" if lead_adjs else noun
    article = "An" if head_phrase[0].lower() in "aeiou" else "A"
    parts = [f"{article} {head_phrase}'s voice"]

    for scale_key in ("pitch", "pace", "intonation", "refinedness"):
        phrase = _SCALE_PHRASES[scale_key].get(s[scale_key])
        if phrase:
            parts.append(phrase)
    if s["accent"]:
        parts.insert(2 if s["pitch"] != "normal" else 1, f"{s['accent']} accent")
    if s["disposition"]:
        parts.append(f"{_join_words(s['disposition'])} tone")
    if s["habit"]:
        parts.append(f"{_join_words(s['habit'])} speech")
    return ", ".join(parts) + "."


def spec_from_profile(c: dict) -> dict:
    """Best-effort deterministic voice_spec from a character's existing profile/metadata (fallback when LLM
    isn't used or when initializing the editor for a legacy character)."""
    from .profile import effective as profile_of

    prof = profile_of(c) if isinstance(c, dict) else {}
    gender = prof.get("gender") or c.get("gender") or "female"
    age = prof.get("apparent_age") or c.get("age") or "adult"
    accent = c.get("accent") or ""
    blob = " ".join(str(x or "") for x in (
        c.get("temperament"), prof.get("speech_style"), prof.get("notes"),
    )).lower()

    if not accent:
        for a in ACCENTS:
            if a and re.search(rf"\b{re.escape(a.lower())}\b", blob):
                accent = a
                break

    def _pick(words: tuple[str, ...]) -> list[str]:
        found = []
        for w in words:
            pat = w.replace("_", r"[\s\-]+")
            if re.search(rf"\b{pat}\b", blob):
                found.append(w)
        return found

    raw = {
        "gender": gender,
        "vocal_age": age,
        "accent": accent,
        "tone": _pick(TONES),
        "disposition": _pick(DISPOSITIONS),
        "habit": _pick(HABITS),
    }
    for key, opts in SCALES.items():
        for opt in opts:
            if opt != "normal" and re.search(rf"\b{opt.replace('_', r'[\\s\\-]+')}\b", blob):
                raw[key] = opt
                break
    return normalize_spec(raw)


LLM_VOICE_SPEC_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "gender": {"type": "string", "enum": list(GENDERS)},
        "vocal_age": {"type": "string", "enum": list(VOCAL_AGES)},
        "pitch": {"type": "string", "enum": list(SCALES["pitch"])},
        "texture": {"type": "string", "enum": list(SCALES["texture"])},
        "pace": {"type": "string", "enum": list(SCALES["pace"])},
        "intonation": {"type": "string", "enum": list(SCALES["intonation"])},
        "refinedness": {"type": "string", "enum": list(SCALES["refinedness"])},
        "tone": {"type": "array", "items": {"type": "string", "enum": list(TONES)}, "maxItems": MAX_CHIPS_PER_GROUP},
        "disposition": {"type": "array", "items": {"type": "string", "enum": list(DISPOSITIONS)},
                        "maxItems": MAX_CHIPS_PER_GROUP},
        "habit": {"type": "array", "items": {"type": "string", "enum": list(HABITS)}, "maxItems": MAX_CHIPS_PER_GROUP},
        "accent": {"type": "string", "enum": list(ACCENTS)},
    },
    "required": [
        "gender", "vocal_age", "pitch", "texture", "pace", "intonation", "refinedness",
        "tone", "disposition", "habit", "accent",
    ],
}

VOICE_FROM_PROFILE_PROMPT = (
    "Choose structured acoustic voice traits for an audiobook character based on their profile. "
    "Use ONLY audible vocal qualities (never visual appearance, hair, clothes, or lore). "
    "Follow the character's apparent age and gender for vocal_age and gender (a centuries-old being in a "
    "child's body has vocal_age 'child', putting their true maturity into refinedness/pace/disposition). "
    "Leave scales at 'normal' unless the character clearly calls for a departure, pick at most 1-2 chips "
    "per group when fitting (empty [] if none apply), and leave accent '' unless a specific accent fits."
)


def schema_public() -> dict:
    """Public schema metadata served by GET /api/voice-spec so viewer.html stays 100% in sync."""
    return {
        "genders": [{"value": g, "label": g.title()} for g in GENDERS],
        "vocal_ages": [{"value": a, "label": VOCAL_AGE_LABELS[a]} for a in VOCAL_AGES],
        "scales": SCALE_META,
        "chip_groups": [
            {"key": "tone", "label": "Tone & weight",
             "items": [{"value": x, "label": _CHIP_LABELS[x]} for x in TONES]},
            {"key": "disposition", "label": "Disposition",
             "items": [{"value": x, "label": _CHIP_LABELS[x]} for x in DISPOSITIONS]},
            {"key": "habit", "label": "Speech habit",
             "items": [{"value": x, "label": _CHIP_LABELS[x]} for x in HABITS]},
        ],
        "max_chips_per_group": MAX_CHIPS_PER_GROUP,
        "accents": list(ACCENTS),
        "defaults": default_spec(),
        "phrases": {
            "identity": _IDENTITY_NOUN,
            "scales": _SCALE_PHRASES,
            "tone": _TONE_PHRASES,
        },
        "conflicts": {k: [list(pair) for pair in v] for k, v in _INTRA_CONFLICTS.items()},
    }
