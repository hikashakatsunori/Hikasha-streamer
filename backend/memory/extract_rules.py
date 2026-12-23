"""Rule-based profile, preference, people/pet, activity and reminder extraction."""

from __future__ import annotations

import re

from .constants import *  # noqa: F401,F403
from .text import *  # noqa: F401,F403
from .fact_candidate import _bad_pref_value, _singularize_thing

_CLAUSE_BREAK_RE = re.compile(r"[.!?;]|,\s+|\s+(?:but|however|so|then|because)\s+", re.IGNORECASE)
_DENIAL_WORD_RE = re.compile(
    r"\b(?:didn'?t|did not|don'?t|do not|doesn'?t|never|not|no|without|wasn'?t|isn'?t|aren'?t)\b",
    re.IGNORECASE,
)


def _denied_before(text: str, pos: int) -> bool:
    """True when the clause immediately before a match is a denial.

    "I didn't say I like cats" must not be mined as "They like cats". Only the
    fragment since the last clause boundary is checked, so a real contrast
    ("I don't like coffee, but I love tea") still keeps the second preference.
    """
    prefix = text[max(0, pos - 90):pos]
    frag = _CLAUSE_BREAK_RE.split(prefix)[-1]
    return bool(_DENIAL_WORD_RE.search(frag))


def extract_profile_rules(t: str, add, add_explicit_reminder) -> None:
    # Split coordinated first-person clauses at sentence level so each clause
    # is matched separately ("I'm into X and I'm a fan of Y" -> two prefs)
    # while keeping simple lists like "cats and dogs" intact.
    t = re.sub(
        r"(?<!^)(?:,\s*)?\s+(?:and|but|so)\s+"
        r"(?=(?:(?:also|usually|often|sometimes|really|mostly|then)\s+)*"
        r"i(?:'m|'ve|'d|'ll)?\b)",
        ". ",
        t,
        flags=re.IGNORECASE,
    )

    # ---- name ---------------------------------------------------------------
    for m in re.finditer(
        r"\bmy name(?:'s| is)\s+([A-Za-z][A-Za-z'\-]{1,24}(?:\s+[A-Za-z][A-Za-z'\-]{1,24})?)",
        t,
        re.IGNORECASE,
    ):
        value = m.group(1).strip()
        words = value.split()
        if len(words) == 2 and words[1].lower().strip(".,") in {
            "is", "was", "and", "but", "too", "lol", "haha", "right", "now", "here", "please",
        }:
            value = words[0]
        add("profile:name", "profile", f"Their name is {value}", value, confidence=0.95)
    for m in re.finditer(r"\b(?:you can |please |just )?call me\s+([A-Za-z][A-Za-z'\-]{1,24})", t, re.IGNORECASE):
        value = m.group(1).strip()
        if value.lower() not in _NOT_A_NAME:
            add("profile:name", "profile", f"Their name is {value}", value, confidence=0.95)
    # NOTE: "I'm <word>" is NOT treated as a name.  It matched ordinary states
    # ("I'm serious", "I'm even...", "I'm tired") and overwrote profile:name;
    # explicit "my name is X" / "call me X" above cover real introductions.

    # ---- location -----------------------------------------------------------
    for m in re.finditer(r"\bi live in\s+([^.,!?;]{2,60})", t, re.IGNORECASE):
        value = _clean_value(m.group(1))
        add("profile:location", "profile", f"They live in {value}", value)
    for m in re.finditer(r"\bi(?:'m| am) from\s+([^.,!?;]{2,60})", t, re.IGNORECASE):
        value = _clean_value(m.group(1))
        add("profile:location", "profile", f"They're from {value}", value)
    for m in re.finditer(r"\bi moved to\s+([^.,!?;]{2,60})", t, re.IGNORECASE):
        value = _clean_value(m.group(1))
        add("profile:location", "profile", f"They live in {value}", value)

    # ---- work / study -------------------------------------------------------
    for m in re.finditer(r"\bi work\s+(at|for|as)\s+([^.,!?;]{2,60})", t, re.IGNORECASE):
        prep, value = m.group(1).lower(), _clean_value(m.group(2))
        add("profile:job", "profile", f"They work {prep} {value}", value)
    for m in re.finditer(r"\bmy job is\s+([^.,!?;]{2,60})", t, re.IGNORECASE):
        value = _clean_value(m.group(1))
        add("profile:job", "profile", f"Their job is {value}", value)
    for m in re.finditer(r"\bi(?:'m| am)\s+(a|an)\s+([^.,!?;]{2,50})", t, re.IGNORECASE):
        article, value = m.group(1).lower(), _clean_value(m.group(2))
        if _ROLE_RE.match(value):
            add("profile:job", "profile", f"They're {article} {value}", value)
    for m in re.finditer(r"\bi(?:'m| am) studying\s+([^.,!?;]{2,60})", t, re.IGNORECASE):
        value = _clean_value(m.group(1))
        add("profile:study", "profile", f"They study {value}", value)
    for m in re.finditer(r"\bi(?:'m| am) majoring in\s+([^.,!?;]{2,50})", t, re.IGNORECASE):
        value = _clean_value(m.group(1))
        add("profile:study", "profile", f"They study {value}", value)
    for m in re.finditer(r"\bi study\s+([^.,!?;]{2,60})", t, re.IGNORECASE):
        value = _clean_value(m.group(1))
        add("profile:study", "profile", f"They study {value}", value)

    # ---- preferences --------------------------------------------------------
    # Allow natural phrasing: "I think I enjoy ...", "I also usually enjoy ...",
    # "I'm really into ...", "I'm a big fan of ...", "I prefer ...".
    # NOTE: "I feel like ..." is NOT a preference ("I feel like X" is a state
    # or desire, e.g. "I feel like I'm not good enough" / "I feel like eating
    # pizza"); keep "feel" out of the optional prefix and require explicit
    # "I think/guess/suppose [that] I like ..." phrasing instead.
    pos_pat = re.compile(
        r"\bi(?:\s+(?:think|guess|suppose))?\s+(?:i\s+)?"
        r"(?:(?:also|usually|mostly|generally|often|sometimes|really|absolutely|kinda|kind of|actually|just|simply|still)\s+)*"
        r"(like|love|enjoy|adore|prefer)\s+([^.,!?;]{2,70})",
        re.IGNORECASE,
    )
    for m in pos_pat.finditer(t):
        if _denied_before(t, m.start()):
            continue
        verb, raw = m.group(1).lower(), m.group(2)
        value = _clean_value(raw)
        if _bad_pref_value(value):
            continue
        value = re.sub(r"\bmy\b", "their", value, flags=re.IGNORECASE)
        value = _clean_value(value)
        if not value:
            continue
        norm_verb = "love" if verb in ("love", "adore") else ("prefer" if verb == "prefer" else "like")
        add(
            f"pref:pos:{_norm_value(value)}",
            "preference",
            f"They {norm_verb} {value}",
            value,
            singleton=False,
            polarity="pos",
        )
    into_pat = re.compile(
        r"\bi(?:'m| am)\s+(?:(?:really|very|quite|kinda|kind of|also|usually|actually)\s+)*"
        r"(?:into|a fan of|a big fan of|fond of)\s+([^.,!?;]{2,70})",
        re.IGNORECASE,
    )
    for m in into_pat.finditer(t):
        if _denied_before(t, m.start()):
            continue
        value = _clean_value(m.group(1))
        if _bad_pref_value(value) or not value:
            continue
        value = re.sub(r"\bmy\b", "their", value, flags=re.IGNORECASE)
        add(
            f"pref:pos:{_norm_value(value)}",
            "preference",
            f"They like {value}",
            value,
            singleton=False,
            polarity="pos",
        )
    neg_pat = re.compile(
        r"\bi(?:\s+(?:think|feel|guess|suppose))?\s+(?:i\s+)?"
        r"(?:(?:also|usually|mostly|really|absolutely|actually|just|simply|still)\s+)*"
        r"(hate|dislike|can't stand|cannot stand|don't like|do not like|don't really like|do not really like)\s+([^.,!?;]{2,70})",
        re.IGNORECASE,
    )
    for m in neg_pat.finditer(t):
        if _denied_before(t, m.start()):
            continue
        verb, raw = m.group(1).lower(), m.group(2)
        value = _clean_value(raw)
        if _bad_pref_value(value):
            continue
        value = re.sub(r"\bmy\b", "their", value, flags=re.IGNORECASE)
        value = _clean_value(value)
        if not value:
            continue
        norm_verb = "hate" if verb == "hate" else "don't like"
        add(
            f"pref:neg:{_norm_value(value)}",
            "preference",
            f"They {norm_verb} {value}",
            value,
            singleton=False,
            polarity="neg",
        )
    for m in re.finditer(
        r"\bmy favou?rite\s+([a-z][a-z' ]{1,30}?)\s+(?:is|are)\s+([^.,!?;]{1,60})",
        t,
        re.IGNORECASE,
    ):
        if _denied_before(t, m.start()):
            continue
        thing, value = _clean_value(m.group(1)).lower(), _clean_value(m.group(2))
        thing = _singularize_thing(thing)
        value = re.sub(r"^(?:now|currently|actually|really|still)\s+", "", value, flags=re.IGNORECASE).strip()
        if thing and value:
            add(f"favorite:{_norm_value(thing)}", "favorite", f"Their favorite {thing} is {value}", value)

    # ---- durable personal facts (allergies, diet, birthday) ------------------
    # High-value facts that must survive across sessions even though they are
    # not likes/dislikes/activities. Conservative patterns only; denial-aware.
    for m in re.finditer(r"\bi(?:'m| am)\s+allergic\s+to\s+([^.,!?;]{2,60})", t, re.IGNORECASE):
        if _denied_before(t, m.start()):
            continue
        value = _clean_value(m.group(1), 60)
        low_v = value.lower()
        if not value or low_v in _BAD_PREF_VALUES or low_v.startswith(("it", "that", "this", "everything", "anything")):
            continue
        add(
            f"allergy:{_norm_value(value)}",
            "profile",
            f"They are allergic to {value}",
            value,
            singleton=False,
            confidence=0.92,
            importance=0.9,
        )
    for m in re.finditer(r"\bi(?:'m| am)\s+(?:a\s+|an\s+)?(vegetarian|vegan|pescatarian)\b", t, re.IGNORECASE):
        if _denied_before(t, m.start()):
            continue
        value = m.group(1).lower()
        add(
            "profile:diet",
            "profile",
            f"They are {value}",
            value,
            singleton=True,
            confidence=0.9,
            importance=0.82,
        )
    for m in re.finditer(
        r"\bi(?:\s+don'?t| do not| can'?t| cannot)\s+(eat|drink)\s+([^.,!?;]{2,50})",
        t,
        re.IGNORECASE,
    ):
        if _denied_before(t, m.start()):
            continue
        verb, raw = m.group(1).lower(), m.group(2)
        if re.match(
            r"^(?:right now|today|tonight|anymore|now|much|anything|at the moment|it|that|this)\b",
            raw.strip(),
            re.IGNORECASE,
        ):
            continue
        value = _clean_value(raw, 50)
        if not value or _bad_pref_value(value):
            continue
        add(
            f"pref:neg:{_norm_value(value)}",
            "preference",
            f"They don't {verb} {value}",
            value,
            singleton=False,
            polarity="neg",
        )
    for m in re.finditer(r"\bmy birthday is\s+(?:on\s+)?([^.,!?;]{2,40})", t, re.IGNORECASE):
        if _denied_before(t, m.start()):
            continue
        value = _clean_value(m.group(1), 40)
        if not value or value.lower() in _BAD_PREF_VALUES:
            continue
        add(
            "profile:birthday",
            "profile",
            f"Their birthday is {value}",
            value,
            singleton=True,
            confidence=0.92,
            importance=0.85,
        )

    # ---- people / pets ------------------------------------------------------
    rel_pat = re.compile(
        rf"\bmy\s+(?:(?:younger|older|little|big|best|close)\s+)?({_RELATIONS_ALT})(?:'s name is|'s named| is named| named|,? name is)\s+([^.,!?;]{{1,50}})",
        re.IGNORECASE,
    )
    for m in rel_pat.finditer(t):
        rel_raw, raw = m.group(1).lower(), m.group(2)
        rel = _RELATION_MAP[rel_raw]
        value = _clean_value(raw, 50)
        if not value:
            continue
        category = "pet" if rel in ("dog", "cat", "pet") else "person"
        if category == "pet":
            add(f"pet:{rel}", "pet", f"Their {rel} is named {value}", value)
        else:
            add(f"person:{rel}", "person", f"Their {rel} is {value}", value)
    rel_called_pat = re.compile(
        rf"\bmy\s+(?:(?:younger|older|little|big|best|close)\s+)?({_RELATIONS_ALT})\s+is\s+(?:called|named)\s+([^.,!?;]{{1,50}})",
        re.IGNORECASE,
    )
    for m in rel_called_pat.finditer(t):
        rel_raw, raw = m.group(1).lower(), m.group(2).strip()
        rel = _RELATION_MAP[rel_raw]
        if not _looks_like_name(raw, raw):
            continue
        value = _clean_value(raw, 40)
        if not value:
            continue
        if rel in ("dog", "cat", "pet"):
            add(f"pet:{rel}", "pet", f"Their {rel} is named {value}", value)
        else:
            add(f"person:{rel}", "person", f"Their {rel} is {value}", value)
    rel_is_pat = re.compile(
        rf"\bmy\s+(?:(?:younger|older|little|big|best|close)\s+)?({_RELATIONS_ALT})\s+is\s+([^.,!?;]{{1,50}})",
        re.IGNORECASE,
    )
    for m in rel_is_pat.finditer(t):
        rel_raw, raw = m.group(1).lower(), m.group(2).strip()
        rel = _RELATION_MAP[rel_raw]
        if not _looks_like_name(raw, raw):
            continue
        value = _clean_value(raw, 40)
        if rel in ("dog", "cat", "pet"):
            add(f"pet:{rel}", "pet", f"Their {rel} is named {value}", value)
        else:
            add(f"person:{rel}", "person", f"Their {rel} is {value}", value)
    for m in re.finditer(
        r"\bi have (?:a |an )?(dog|cat|pet|puppy|kitten)(?:\s+named|\s+called|\s+whose name is|,? named)\s+([^.,!?;]{1,30})",
        t,
        re.IGNORECASE,
    ):
        animal = _RELATION_MAP[m.group(1).lower()]
        value = _clean_value(m.group(2), 30)
        if value:
            add(f"pet:{animal}", "pet", f"Their {animal} is named {value}", value)
    # "my sister Elena ..." / "my best friend Marcus ..." / "my older sister Mia ..."
    relation_name_pat = re.compile(
        rf"\bmy\s+(?:(?:younger|older|little|big|best|close)\s+)?({_RELATIONS_ALT})\s+([A-Z][a-z'\-]{{1,20}})\b"
    )
    for m in relation_name_pat.finditer(t):
        rel_raw, raw = m.group(1).lower(), m.group(2).strip()
        rel = _RELATION_MAP[rel_raw]
        if rel in ("dog", "cat", "pet"):
            continue
        if raw.lower() in _NOT_A_NAME or raw.lower() in {"adopted", "bought", "got", "named", "called"}:
            continue
        add(f"person:{rel}", "person", f"Their {rel} is {raw}", raw)
    # ASR often drops capitalization: "my sister elena adopted ...".
    relation_lower_pat = re.compile(
        rf"\bmy\s+(?:(?:younger|older|little|big|best|close)\s+)?({_RELATIONS_ALT})\s+([a-z][a-z'\-]{{1,20}})\s+"
        r"(?:adopted|got|bought|started|works?|lives?|likes?|loves?|has|had|is|was)\b",
        re.IGNORECASE,
    )
    for m in relation_lower_pat.finditer(t):
        rel_raw, raw = m.group(1).lower(), m.group(2).strip()
        rel = _RELATION_MAP[rel_raw]
        if rel in ("dog", "cat", "pet"):
            continue
        if raw.lower() in _NOT_A_NAME or raw.lower() in {
            "adopted", "bought", "got", "named", "called", "is", "was", "has", "had", "works", "lives",
            "likes", "loves", "started", "really", "also", "always", "usually", "still",
        }:
            continue
        add(f"person:{rel}", "person", f"Their {rel} is {raw}", raw, confidence=0.8)
    # "I have a younger sister named Mia" / "I have an older brother called Tom".
    have_rel_named_pat = re.compile(
        r"\bi have\s+(?:a|an|one|two|three|\d+)?\s*(?:(?:younger|older|little|big)\s+)?"
        r"(sister|brother)\s+(?:named|called)\s+([A-Za-z][A-Za-z'\-]{1,24})",
        re.IGNORECASE,
    )
    for m in have_rel_named_pat.finditer(t):
        rel_raw, raw = m.group(1).lower(), m.group(2).strip()
        rel = _RELATION_MAP[rel_raw]
        if raw.lower() in _NOT_A_NAME:
            continue
        add(f"person:{rel}", "person", f"Their {rel} is {raw}", raw, confidence=0.85)
    # "my sister adopted a tiny kitten named Nori" -> pet fact even without "I have".
    for m in re.finditer(
        rf"\bmy\s+({_RELATIONS_ALT})\s+.*?\badopted\s+(?:a|an)\s+"
        r"(?:(?:tiny|little|cute|new|young|sweet)\s+)?(puppy|kitten|dog|cat|pet)"
        r"(?:\s+(?:named|called)\s+([A-Za-z][A-Za-z'\-]{1,24}))?",
        t,
        re.IGNORECASE,
    ):
        animal = _RELATION_MAP[m.group(2).lower()]
        value = _clean_value(m.group(3) or "", 30)
        if value:
            add(f"pet:{animal}", "pet", f"Their {animal} is named {value}", value, confidence=0.82)

    # ---- ongoing activities / goals (category F) ---------------------------
    activity_pat = re.compile(
        r"\bi(?:'m| am)\s+(building|working on|making|writing|learning|practicing|practising|"
        r"creating|designing|training for|cooking|baking|reading|playing|"
        r"trying to\s+(?:build|make|write|learn|practice|practise|create|design|cook|bake|read|play|study|fix|start))"
        r"\s+([^.,!?;]{3,90})",
        re.IGNORECASE,
    )
    for m in activity_pat.finditer(t):
        if _denied_before(t, m.start()):
            continue
        verb = m.group(1).lower()
        obj = _clean_value(m.group(2), 90)
        if not obj:
            continue
        text_value = f"They are {verb} {obj}"
        value = f"{verb} {obj}"
        add(
            f"activity:{_hash_key(value)}",
            "activity",
            text_value,
            value,
            singleton=False,
            confidence=0.85,
            importance=0.78,
        )
    goal_pat = re.compile(
        r"\b(?:my goal is to|i(?:'m| am) planning to|i plan to|i(?:'m| am) training for|i want to|i(?:'m| am) hoping to)\s+([^.,!?;]{3,90})",
        re.IGNORECASE,
    )
    for m in goal_pat.finditer(t):
        if _denied_before(t, m.start()):
            continue
        obj = _clean_value(m.group(1), 90)
        if not obj:
            continue
        text_value = f"Their goal is to {obj}"
        add(
            f"goal:{_hash_key(obj)}",
            "goal",
            text_value,
            obj,
            singleton=False,
            confidence=0.82,
            importance=0.75,
        )
    plan_a_pat = re.compile(
        r"\bi(?:'m| am) planning\s+(a|an)\s+([^.,!?;]{3,90})",
        re.IGNORECASE,
    )
    for m in plan_a_pat.finditer(t):
        if _denied_before(t, m.start()):
            continue
        article, obj = m.group(1).lower(), _clean_value(m.group(2), 90)
        if not obj:
            continue
        value = f"{article} {obj}"
        add(
            f"goal:{_hash_key(value)}",
            "goal",
            f"They are planning {value}",
            value,
            singleton=False,
            confidence=0.82,
            importance=0.75,
        )

    # ---- explicit "remember ..." -------------------------------------------
    # One sentence per reminder ([^.!?]): "remember that my passport expires in
    # April. I'm allergic to peanuts." stores only the passport sentence, while
    # the allergy sentence is handled by its own rule.
    for m in re.finditer(r"\b(?:please\s+)?(?:remember|don'?t forget)\s+(?:that\s+)?([^.!?]{3,140})", t, re.IGNORECASE):
        add_explicit_reminder(m.group(1), confidence=0.95)
    # Explicit correction of a previously remembered fact:
    # "actually my passport expires in April, not March." -> new explicit fact
    # with evidence "correction_of:<old>" so the superseded reminder is
    # deactivated (first-person corrections are handled by the profile {
    # preference/activity rules above).
    for m in re.finditer(
        r"\bactually[,]?\s+([^.!?;]{4,100}?),\s*not\s+([^.,!?;]{2,40})(?=[.!?]|$)",
        t,
        re.IGNORECASE,
    ):
        new_val = _clean_value(m.group(1), 140)
        old_val = _clean_value(m.group(2), 60)
        low_new = new_val.lower()
        if not new_val or not old_val or len(new_val.split()) < 3:
            continue
        if re.match(r"^(?:i\b|you\b|we\b|it'?s\b|it\s+is\b|that'?s\b|that\s+is\b)", low_new):
            continue
        add(
            f"explicit:{_hash_key(new_val)}",
            "explicit",
            f"They asked you to remember: {new_val}",
            new_val,
            singleton=False,
            confidence=0.9,
            importance=0.85,
            evidence=f"correction_of:{old_val}",
        )
