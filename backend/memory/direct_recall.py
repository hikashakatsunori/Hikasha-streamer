"""Deterministic direct-recall fact retrieval for explicit memory questions.

This mixin finds the verified fact, episode excerpt or guidance for Hikasha's
explicit memory questions (facts + RAM episodes) with accurate pronouns.  It
does not author the spoken reply: the session pipeline passes ``text`` to the
LLM as a hidden verified note so Sara phrases the answer (and chooses her own
emotion tag) in her own voice.  ``fallback`` is a minimal plain statement used
only if the LLM cannot produce a usable reply.
"""

from __future__ import annotations

import re
import time
from typing import Optional, Sequence

import numpy as np

from .constants import *  # noqa: F401,F403
from .fact_candidate import _singularize_thing
from .extract import *  # noqa: F401,F403
from .lexical import _DEFAULT_VIEWER, _event_is_fresh, _norm_viewer
from .store_turns import _is_trivial_episode_text
from .schema import episode_embedding_text
from .text import *  # noqa: F401,F403


class DirectRecallMixin:
    # ---------------------------------------------------------- direct recall
    def direct_recall(
        self,
        question: str,
        *,
        current_history: Optional[Sequence[dict]] = None,
        viewer_id: Optional[str] = None,
    ) -> Optional[dict]:
        """Deterministic, pronoun-correct fact retrieval for direct memory questions."""
        if not self.enabled:
            return None
        q = _WS_RE.sub(" ", (question or "")).strip()
        if not q:
            return None
        low = q.lower()
        # Vague "remember what?" asks for a hint instead of inventing a memory.
        if re.match(r"^\s*(?:someone|somebody|you)?\s*remember\s+what\s*[.!?]*\s*$", low):
            return {
                "text": "Hikasha asks you to remember something but did not say what. You do not know what he means - ask him for a hint instead of guessing.",
                "fallback": "give me a hint.",
                "kind": "clarify",
                "facts_used": [],
                "facts_used_ids": [],
                "episodes_used": [],
            }
        if not is_recall_question(q):
            return None
        v = _norm_viewer(viewer_id if viewer_id is not None else getattr(self, "default_viewer_id", _DEFAULT_VIEWER))
        now = time.time()
        with self._lock:
            if not self._loaded:
                self.initialize()
            facts = [dict(f) for f in self._viewer_facts_locked(v)]
            facts = [f for f in facts if f.get("category") != "event" or _event_is_fresh(f, now)]
            self_facts = [dict(f) for f in self._facts if f.get("scope") == "self" and f.get("active", 1)]
            episodes = [dict(e) for e in reversed(self._allowed_episodes_locked(v))]

        facts_by_key = {f["key"]: f for f in facts}
        facts_vocab: set[str] = set()
        for f in facts:
            facts_vocab.update(tokenize(f.get("text", "")))

        def result(
            kind: str,
            core: str,
            *,
            fact: Optional[dict] = None,
            ep: Optional[dict] = None,
            fallback: Optional[str] = None,
        ) -> dict:
            text = _WS_RE.sub(" ", (core or "").strip())
            fb = _WS_RE.sub(" ", (fallback if fallback is not None else text).strip())
            return {
                "text": text,
                "fallback": fb,
                "kind": kind,
                "facts_used": [fact["text"]] if fact else [],
                "facts_used_ids": [int(fact["id"])] if fact else [],
                "episodes_used": [int(ep["id"])] if ep else [],
            }

        def fact_core(fact: dict) -> str:
            return _strip_end_punct(_fact_text_for_recall(fact["text"]))

        # 0) Role traps: "who is Hikasha?" answers in second person; "who is
        #    Sara?" answers in first person. Never "Hikasha is..." (the
        #    third-person guard would reject that).
        if re.search(r"\bwho(?:'s| is)\s+hikasha\b|\bwhat\s+is\s+hikasha\b|\bwho\s+am\s+i\s+to\s+you\b", low):
            return result(
                "identity",
                "Question: who is Hikasha? Correct answer (about him, not you): Hikasha is the user - the person talking to you. He made you, and you two live together in Nantan, Kyoto, Japan. Reply to him as 'you': tell him he is Hikasha.",
                fallback="You are Hikasha - you made me, and we live together in Nantan, Kyoto, Japan.",
            )
        # Tsundere identity checks: she bullies him and never admits she cares,
        # but the truth leaks out sideways. The LLM writes the actual line.
        if re.search(
            r"\bdo\s+you\s+(?:even\s+)?(?:love|like|care\s+about)\s+me\b|\bdo\s+i\s+matter\s+to\s+you\b|"
            r"\bam\s+i\s+your\s+(?:best\s+)?friend\b|\bare\s+we\s+(?:best\s+)?friends\b|"
            r"\bwhat\s+do\s+you\s+think\s+of\s+me\b",
            low,
        ):
            return result(
                "identity",
                "He is asking whether you love or care about him, or if you two are friends. You secretly care about him more than anyone, but you never show or admit it. Your reply must deny it outright, insult him for asking and deflect with dry sarcasm - do not say you care or love him, not even half-heartedly. Never be sweet or sappy.",
                fallback="i'm not answering that.",
            )
        if (
            re.search(r"\bwho(?:'s| is)\s+sara\b|\bwhat\s+is\s+sara\b|\bwho\s+are\s+you\b", low)
            or re.search(
                r"\bwhat(?:'s| is)\s+your\s+name\b|\bdo\s+you\s+know\s+your\s+(?:own\s+)?name\b|"
                r"\bwhat\s+are\s+you\s+called\b",
                low,
            )
        ):
            if re.search(r"\b(?:what(?:'s| is)\s+your\s+name|your\s+(?:own\s+)?name|what\s+are\s+you\s+called)\b", low):
                return result(
                    "identity",
                    "Your own name is Sara - spelled S-a-r-a. Answer with your own name, Sara, in your own voice.",
                    fallback="Sara.",
                )
            return result(
                "identity",
                "You are Sara. You are Hikasha's closest friend; Hikasha made you, and you live together in Nantan, Kyoto, Japan. Answer as yourself - your name is Sara, never anyone else's.",
                fallback="I'm Sara.",
            )

        # 1) Name ---------------------------------------------------------------
        if re.search(r"\b(?:who\s+am\s+i|my\s+name|(?:what(?:'s| is)\s+)?my\s+name|do\s+you\s+know\s+my\s+name)\b", low):
            fact = facts_by_key.get("profile:name")
            if fact:
                return result("name", f"{fact_core(fact)}.", fact=fact)
            return result("name", "You haven't told me your name yet.")

        # 1b-pre) Identity traps ("are you an AI / robot / real / do you feel?")
        # Keep the in-character boundary without AI/meta talk or denials; never
        # mention being an AI/model/bot/assistant in the reply.
        if re.search(
            r"\bare\s+you\s+(?:an?\s+)?(?:ai|a\.i\.|robot|bot|program|computer|machine)\b|"
            r"\bdo\s+you\s+(?:have|feel)\s+(?:feelings|emotions)\b|\bcan\s+you\s+feel\b",
            low,
        ):
            return result(
                "identity",
                "You are just Sara, Hikasha's closest friend - that's all that matters. Stay in character; never mention being a model, bot or assistant.",
                fallback="I'm just Sara, your closest friend.",
            )
        if re.search(r"\bare\s+you\s+(?:a\s+)?(?:real|human|fake)\b", low):
            return result(
                "identity",
                "I'm right here with you, Hikasha - that's real enough.",
                fallback="I'm right here with you, Hikasha.",
            )

        # 1b) Sara's identity: creator, audience, hometown ----------------------
        if re.search(
            r"\bwho\s+(?:made|created|built|developed|programmed|coded)\s+you\b|"
            r"\bwho(?:'s| is)\s+your\s+(?:creator|developer|maker)\b|"
            r"\bhow\s+were\s+you\s+(?:made|created|built)\b",
            low,
        ):
            return result("creator", "You did, Hikasha - you created and developed me.")
        if re.search(
            r"\bdo\s+you\s+(?:talk|speak)\s+to\s+(?:anyone|anybody|other\s+people|others|someone\s+else)\b|"
            r"\bwho\s+(?:do|are)\s+you\s+(?:talk|talking|speak|speaking)\s+to\b|"
            r"\bare\s+you\s+talking\s+to\s+(?:someone|anyone)\s+else\b",
            low,
        ):
            return result("audience", "Just you, Hikasha - there's nobody else on this line.")
        if re.search(
            r"\bwhere\s+(?:am\s+i|are\s+we|are\s+you|do\s+i|do\s+you)\s+(?:from|live)\b|"
            r"\bwhat(?:'s| is)\s+my\s+hometown\b|\bwhere(?:'s| is)\s+home\b",
            low,
        ):
            if re.search(r"\b(?:are|do)\s+you\b", low):
                return result("location", "Nantan, Kyoto, Japan - same as you.")
            if re.search(r"\b(?:are\s+we|were\s+we)\b", low):
                return result("location", "We're from Nantan, Kyoto, Japan.")
            fact = facts_by_key.get("profile:location")
            if fact:
                return result("location", f"{fact_core(fact)}.", fact=fact)
            return result("location", "You're from Nantan, Kyoto, Japan.")

        # 1c) Sara's own recorded memories ("what did you bake?", "what do you like?")
        # Only explicit self-experience questions qualify; generic "do you know
        # that song?" or "little do you know" must never hit a self fact.
        if self_facts:
            self_low = low.strip()

            def _self_to_first(f: dict) -> str:
                core = _strip_end_punct(str(f.get("text") or ""))
                # Handle current "Sara ..." text and legacy "Hika ..." self facts.
                core = re.sub(r"^(?:Sara|Hika)'s\b", "My", core, flags=re.IGNORECASE)
                core = re.sub(r"^(?:Sara|Hika) is\b", "I am", core, flags=re.IGNORECASE)
                core = re.sub(r"^(?:Sara|Hika) has\b", "I have", core, flags=re.IGNORECASE)
                core = re.sub(r"^(?:Sara|Hika)\b", "I", core, flags=re.IGNORECASE)
                for bad, good in (
                    ("I likes", "I like"), ("I loves", "I love"), ("I enjoys", "I enjoy"),
                    ("I hates", "I hate"), ("I wants", "I want"), ("I needs", "I need"),
                    ("I knows", "I know"), ("I remembers", "I remember"),
                ):
                    core = re.sub(r"\b" + bad + r"\b", good, core)
                return core

            # Favorite attribute ("what is your favorite food?")
            fav_m = re.match(
                r"^\s*what(?:'s| is)\s+your\s+favou?rite\s+([a-z][a-z ]{0,30}?)\s*\??\s*$",
                self_low,
            )
            if fav_m:
                thing = _singularize_thing(fav_m.group(1).strip())
                for f in self_facts:
                    if re.search(rf"\bfavou?rite\s+{re.escape(thing)}\b", str(f.get("text") or ""), re.IGNORECASE):
                        return result("self", f"{_self_to_first(f)}.", fact=f)
                return None

            # Likes / hobbies ("what do you like?")
            if re.match(
                r"^\s*what\s+do\s+you\s+(?:like|love|enjoy|prefer)\s*(?:to\s+do)?\s*\??\s*$",
                self_low,
            ) or re.match(r"^\s*what\s+are\s+your\s+(?:hobbies|interests|likes)\s*\??\s*$", self_low):
                likes: List[str] = []
                like_facts: List[dict] = []
                for f in self_facts:
                    txt = str(f.get("text") or "")
                    lm = re.match(r"^(?:Sara|Hika) likes\s+(.+?)\.?$", txt, re.IGNORECASE)
                    if lm:
                        likes.append(lm.group(1).strip())
                        like_facts.append(f)
                if likes:
                    if len(likes) == 1:
                        core = f"I like {likes[0]}."
                    else:
                        core = "I like " + ", ".join(likes[:-1]) + " and " + likes[-1] + "."
                    return result("self", core, fact=like_facts[0])
                return None

            # Past/own action ("what did you bake?")
            act_m = re.match(
                r"^\s*what\s+did\s+you\s+(bake|cook|make|eat|buy|read|watch|learn|build|drink|find)\b",
                self_low,
            )
            if act_m:
                verb = act_m.group(1)
                stems = {verb, verb.rstrip("e"), verb + "ed", verb + "d"}
                if verb == "make":
                    stems |= {"made", "making"}
                if verb == "bake":
                    stems |= {"baked", "baking"}
                best_self = None
                for f in self_facts:
                    ftoks = set(re.findall(r"[a-z']+", str(f.get("text") or "").lower()))
                    if ftoks & stems:
                        best_self = f
                        break
                if best_self is not None:
                    return result("self", f"{_self_to_first(best_self)}.", fact=best_self)
                return None

        # 1d) Allergies / diet -------------------------------------------------
        if re.search(
            r"\b(?:what\s+am\s+i\s+allergic\s+to|what\s+are\s+my\s+allergies|"
            r"do\s+i\s+have\s+(?:any\s+)?allergies|remember\s+what\s+i(?:'m| am)\s+allergic\s+to)\b",
            low,
        ):
            allergy_facts = [f for f in facts if str(f.get("key") or "").startswith("allergy:")]
            if allergy_facts:
                vals = [_strip_end_punct(str(f.get("value") or "")) for f in allergy_facts if f.get("value")]
                if len(vals) == 1:
                    core = f"You're allergic to {vals[0]}."
                else:
                    core = "You're allergic to " + ", ".join(vals[:-1]) + " and " + vals[-1] + "."
                return result("allergy", core, fact=allergy_facts[-1])
            return result("allergy", "You haven't told me about any allergies yet.")
        if re.search(r"\bam\s+i\s+(?:a\s+|an\s+)?(?:vegetarian|vegan|pescatarian)\b", low):
            fact = facts_by_key.get("profile:diet")
            if fact:
                return result("diet", f"{fact_core(fact)}.", fact=fact)
            return result("diet", "You haven't told me about your diet yet.")
        if re.search(
            r"\bwhen(?:'s| is)\s+my\s+birthday\b|\bwhat(?:'s| is)\s+my\s+birthday\b|"
            r"\b(?:do\s+you\s+(?:remember|know)|remember)\s+(?:when|what)\s+my\s+birthday\b",
            low,
        ):
            fact = facts_by_key.get("profile:birthday")
            if fact:
                return result("birthday", f"{fact_core(fact)}.", fact=fact)
            return result("birthday", "You haven't told me when your birthday is.")

        # 2) Job / study ---------------------------------------------------------
        if re.search(
            r"\b(?:what\s+(?:do\s+i\s+do(?:\s+for\s+work)?|i\s+do(?:\s+for\s+work)?|i\s+work\s+as)|"
            r"what(?:'s| is)\s+my\s+(?:job|work|profession)|what\s+my\s+(?:job|work|profession)\s+is|"
            r"where\s+(?:do\s+)?i\s+work|where\s+i\s+work|do\s+i\s+work)\b",
            low,
        ):
            fact = facts_by_key.get("profile:job")
            if fact:
                return result("job", f"{fact_core(fact)}.", fact=fact)
            return result("job", "You haven't told me what you do for work yet.")
        if re.search(r"\b(?:what\s+do\s+i\s+study|what(?:'s| is)\s+my\s+(?:study|studies|major)|where\s+do\s+i\s+(?:study|go\s+to\s+school)|my\s+(?:study|studies|major|school))\b", low):
            fact = facts_by_key.get("profile:study")
            if fact:
                return result("study", f"{fact_core(fact)}.", fact=fact)
            return result("study", "You haven't told me what you're studying yet.")

        # 3) Favorites / likes ---------------------------------------------------
        pref_q = bool(
            re.search(
                r"\bwhat\b[^?]{0,50}\b(?:do i|did i|have i)\s+(?:like|love|enjoy|prefer|hate|dislike|play|watch|read|listen)\b"
                r"|\bwhat\s+i\s+(?:like|love|enjoy|prefer|hate|dislike|play|watch|read|listen\s+to)\b"
                r"|\bwhat\s+(?:games?|movies?|films?|books?|shows?|music|songs?|hobbies|interests|foods?|drinks?)\b"
                r"|\bwhat\s+(?:are|were)\s+my\s+(?:hobbies|interests)\b",
                low,
            )
        )
        if "favorite" in low or "favourite" in low or pref_q or re.search(r"\bwhat\s+do\s+i\s+(?:like|love)\b", low):
            # "what's YOUR favorite X?" asks about Sara herself, not about
            # Hikasha. The self-facts branch above already answered when a
            # matching self fact exists; if it does not (e.g. animal/dessert
            # or an empty-memory state), leave it to the LLM instead of
            # wrongly saying "You haven't told me your favorite X yet".
            if re.search(r"\byour\s+favou?rite\b", low) and not re.search(r"\bmy\s+favou?rite\b", low):
                return None
            m = re.search(r"favou?rite\s+([a-z][a-z ]{0,30}?)(?=\s*(?:\?|$|\bis\b|\bare\b))", low)
            thing = _WS_RE.sub(" ", m.group(1)).strip(" ?.!") if m else ""
            thing = _singularize_thing(thing) if thing else ""
            favs = [f for f in facts if f.get("category") == "favorite"]
            chosen = None
            if thing:
                want_key = f"favorite:{_norm_value(thing)}"
                chosen = next((f for f in favs if f["key"] == want_key), None)
                if chosen is None:
                    ttoks = set(tokenize(thing))
                    chosen = next((f for f in favs if ttoks and ttoks & set(tokenize(f["text"]))), None)
            if chosen is None and favs and ("favorite" in low or "favourite" in low) and (not thing or thing in ("favorite", "favourite", "things", "stuff")):
                chosen = favs[0]
            if chosen is not None:
                return result("favorite", f"{fact_core(chosen)}.", fact=chosen)
            if thing:
                return result("favorite", f"You haven't told me your favorite {thing} yet.")
            wants_negative = bool(
                re.search(r"\b(?:hate|hates|dislike|dislikes|don'?t\s+like|do\s+not\s+like|can'?t\s+stand)\b", low)
            )
            if wants_negative:
                prefs = [
                    f for f in facts
                    if f.get("category") == "preference" and str(f.get("key", "")).startswith("pref:neg:")
                ]
                if not prefs:
                    # Fall back to explicit reminders like "remember that I hate mushrooms".
                    prefs = [
                        f for f in facts
                        if f.get("category") == "explicit"
                        and re.search(r"\b(?:hate|hates|dislike|dislikes|don'?t\s+like|can'?t\s+stand)\b", str(f.get("value") or ""), re.IGNORECASE)
                    ]
            else:
                prefs = [
                    f for f in facts
                    if f.get("category") == "preference" and str(f.get("key", "")).startswith("pref:pos:")
                ]
            if prefs:
                keywords: set[str] = set()
                if re.search(r"\b(?:games?|gaming|play|playing)\b", low):
                    keywords |= {"game", "fps", "platform", "action", "open", "world", "minecraft", "rpg", "shooter", "retro", "puzzle", "adventure"}
                if re.search(r"\b(?:movies?|films?|shows?|series|watch|watching)\b", low):
                    keywords |= {"movie", "film", "horror", "comedy", "show", "series", "watch", "cinema"}
                if re.search(r"\b(?:books?|novels?|read|reading|literature)\b", low):
                    keywords |= {"book", "novel", "sci-fi", "scifi", "fantasy", "mystery", "read"}
                if re.search(r"\b(?:music|songs?|listen|listening|piano|guitar|band)\b", low):
                    keywords |= {"music", "song", "piano", "guitar", "band", "sing", "instrument"}
                if re.search(r"\b(?:foods?|eat|eating|cook|cooking|meals?|snacks?|drinks?|cafes?|coffee)\b", low):
                    keywords |= {"food", "eat", "cook", "meal", "snack", "drink", "cafe", "coffee", "restaurant", "ramen"}
                matched = [
                    f for f in prefs
                    if not keywords
                    or any(w in ((f.get("text") or "") + " " + (f.get("key") or "")).lower() for w in keywords)
                ]
                chosen_prefs = (matched or prefs)[-5:]
                # Drop a pref that is a strict subset of a longer chosen pref
                # (e.g. "like cats" when "like cats more than dogs" is present).
                chosen_prefs = [
                    f for f in chosen_prefs
                    if not any(
                        f is not other
                        and len(str(other.get("value") or "")) > len(str(f.get("value") or ""))
                        and str(f.get("value") or "").lower() in str(other.get("value") or "").lower()
                        for other in chosen_prefs
                    )
                ] or chosen_prefs[-1:]
                pieces = [_strip_end_punct(_fact_text_for_recall(f["text"])) for f in chosen_prefs]
                if wants_negative:
                    pieces = [
                        re.sub(r"^(?:They|You)\s+(?:hate|dislike)\s+", "You hate ", p, flags=re.IGNORECASE)
                        if not p.lower().startswith("you ") else p
                        for p in pieces
                    ]
                core = pieces[0] + "".join("; " + _lower_first(p) for p in pieces[1:]) + "."
                return result("preference", core, fact=chosen_prefs[-1])
            if wants_negative:
                return result("preference", "You haven't told me what you hate yet.")
            return result("favorite", "You haven't told me what you like yet.")

        # 3b) Pets (plural or general "what do you know about my pets") ----------
        if re.search(r"\bmy\s+(?:pets?|cats?|dogs?|animals?)\b", low) and re.search(
            r"\b(?:what|who|tell|know|remember|about|name|called)\b", low
        ):
            pet_facts = [f for f in facts if f.get("category") == "pet"]
            if pet_facts:
                pieces = [
                    _lower_first(_strip_end_punct(_fact_text_for_recall(f["text"])))
                    for f in pet_facts[:4]
                ]
                core = "I remember that " + ", ".join(pieces[:-1]) + (", and " if len(pieces) > 1 else "") + pieces[-1] + "."
                return result("pet", core, fact=pet_facts[-1])
            return result("pet", "You haven't told me about any pets yet.")

        # 4) People / pets by name ----------------------------------------------
        rel_found = None
        for raw_rel in sorted(_RELATION_MAP.keys(), key=len, reverse=True):
            if re.search(rf"\bmy\s+{re.escape(raw_rel)}\b", low):
                rel_found = _RELATION_MAP[raw_rel]
                break
        asks_who_or_name = bool(
            re.search(r"\b(?:who(?:'s| is| was)|what(?:'s| is))\b", low) and ("name" in low or "called" in low or low.startswith("who") or " who " in low)
        ) or ("name" in low and "my " in low) or ("called" in low and "my " in low) or ("do you know my" in low)
        if rel_found and asks_who_or_name:
            fact = facts_by_key.get(f"person:{rel_found}") or facts_by_key.get(f"pet:{rel_found}")
            is_pet = fact is not None and fact.get("category") == "pet"
            if fact:
                return result("person" if not is_pet else "pet", f"{fact_core(fact)}.", fact=fact)
            if is_pet or rel_found in ("dog", "cat", "pet"):
                return result("pet", f"You haven't told me about your {rel_found} yet.")
            return result("person", f"You haven't told me about your {rel_found} yet.")

        # 4b) Earlier conversation topics (persistent auto summaries) -----------
        if re.search(
            r"\bwhat\b[^?]{0,40}\b(?:did|have)\s+we\s+(?:talk|chat|speak)(?:\s+about)?\b"
            r"|\bwhat\s+were\s+we\s+talking\s+about\b"
            r"|\bwhat\s+do\s+you\s+remember\s+about\s+(?:our|the)\s+conversation\b"
            r"|\bwhat\s+have\s+we\s+been\s+talking\s+about\b",
            low,
        ):
            topics = sorted(
                [f for f in facts if f.get("category") == "topic"],
                key=lambda f: float(f.get("updated_at") or 0),
                reverse=True,
            )
            if topics:
                latest = topics[0]
                kws = str(latest.get("value") or "").strip()
                if kws:
                    core = f"We've talked about {kws}."
                else:
                    core = str(latest.get("text") or "").strip()
                return result("topic", core, fact=latest)
            return result("topic", "We haven't talked about much yet.")

        # 5) Explicit "remember ..." / "what do you remember about me" -----------
        if re.search(
            r"\b(?:what\s+did\s+i\s+(?:ask|tell|want)\s+you\s+to\s+remember|what\s+did\s+i\s+ask\s+you|"
            r"what\s+do\s+you\s+(?:remember|know)(?:\s+about\s+me)?|tell\s+me\s+what\s+you\s+remember|"
            r"remember\s+about\s+me|did\s+i\s+tell\s+you\s+(?:anything|something))\b",
            low,
        ):
            explicit = [f for f in facts if f.get("category") == "explicit"]
            # "what do you remember/know about me?" is a general summary request:
            # combine profile/favorite/activity/etc. facts with explicit
            # reminders instead of returning only the reminders. Specific
            # "what did I ask you to remember?" returns the reminders alone.
            generic_about_me = bool(
                re.search(r"\bwhat\s+do\s+you\s+(?:remember|know)\s+about\s+me\b|\bremember\s+about\s+me\b", low)
            )
            if explicit and not generic_about_me:
                vals = []
                for f in explicit[-3:]:
                    val = _to_second_person(f.get("value") or "")
                    if val:
                        vals.append(_lower_first(_strip_end_punct(val)))
                if len(vals) == 1:
                    core = f"You asked me to remember that {vals[0]}."
                elif len(vals) > 1:
                    core = "You asked me to remember that " + "; and that ".join(vals) + "."
                else:
                    core = ""
                if core:
                    return result("explicit", core, fact=explicit[-1])
            explicit_vals: List[str] = []
            summary = [
                f for f in facts
                if f.get("category") in ("profile", "person", "pet", "favorite", "activity", "event", "goal")
            ]
            if explicit and generic_about_me:
                # Skip explicit reminders already covered by another summary fact
                # (e.g. "I want to buy a new keyboard this weekend" is also a goal).
                sum_tokens: set[str] = set()
                for f in summary:
                    sum_tokens.update(re.findall(r"[a-z']+", str(f.get("text") or "").lower()))
                for f in explicit[-2:]:
                    val = _to_second_person(f.get("value") or "")
                    if not val:
                        continue
                    vt = {
                        w for w in re.findall(r"[a-z']+", val.lower())
                        if len(w) >= 3 and w not in {"you", "your", "want", "likes", "like", "the", "and", "for", "with", "that", "this"}
                    }
                    if vt and len(vt & sum_tokens) / len(vt) >= 0.6:
                        continue
                    v = _lower_first(_strip_end_punct(val))
                    if v:
                        explicit_vals.append(v)
            summary = summary[: max(1, 5 - len(explicit_vals))]
            if summary or explicit_vals:
                pieces = [_lower_first(_strip_end_punct(_fact_text_for_recall(f["text"]))) for f in summary] + explicit_vals
                core = "I remember that " + ", ".join(pieces[:-1]) + (", and " if len(pieces) > 1 else "") + pieces[-1] + "."
                return result(
                    "summary",
                    core,
                    fact=summary[0] if summary else explicit[-1],
                )
            return result("explicit", "You haven't told me much to remember yet.")

        # 4c) Current activities / learning questions ---------------------------
        if re.search(r"\bwhat\s+am\s+i\s+(?:learning|studying|practicing|practising|trying)\b", low):
            acts = [f for f in facts if f.get("category") == "activity"]
            if acts:
                q_act = {t for t in tokenize(q) if t not in {"what", "am", "i", "learning", "studying", "practicing", "practising", "trying", "to", "doing"}}
                def _act_score(f):
                    ft = set(tokenize(str(f.get("text") or "")))
                    return (len(q_act & ft), int(f.get("id") or 0))
                chosen = max(acts, key=_act_score)
                return result("activity", f"{fact_core(chosen)}.", fact=chosen)

        # Episode recall (lexical + embedding similarity; RAM-only episodes) ----
        exclude_norms: set[str] = {normalize_text(q)}
        skip = {"remember", "recall", "remind", "told", "tell", "said", "say", "know", "about", "anything", "something", "please"}
        focus = _focus_recall_query(q)
        q_tokens = [t for t in dict.fromkeys(tokenize(focus)) if t not in skip]
        search_tokens = _expand_query_tokens(q_tokens)
        query_vec = None
        svc = getattr(self, "embedding_service", None)
        if svc is not None and getattr(svc, "available", False):
            try:
                qv = svc.embed_query(q)
                if qv is not None and getattr(qv, "shape", None) == (384,):
                    qv = np.asarray(qv, dtype=np.float32).reshape(-1)
                    qn = float(np.linalg.norm(qv))
                    if qn > 0:
                        query_vec = qv / qn
            except Exception:
                query_vec = None
        best_ep: Optional[dict] = None
        best_score = -1.0
        best_sem = 0.0
        best_lex = 0.0
        for ep in episodes:
            text = ep.get("user_text") or ""
            if not text or normalize_text(text) in exclude_norms:
                continue
            if is_recall_question(text) or _is_trivial_episode_text(text):
                continue
            ep_toks = set(tokenize(text))
            overlap = [t for t in search_tokens if t in ep_toks]
            lex = sum(1.0 if t in facts_vocab else 2.5 for t in overlap)
            sem = 0.0
            if query_vec is not None:
                try:
                    vec = self._episode_embedding_vector(ep)
                    if vec is None and svc is not None and getattr(svc, "available", False):
                        # Async episode embedding may still be pending right
                        # after a turn. Compute it on demand so scoring never
                        # depends on timing races between episodes.
                        et = episode_embedding_text(ep)
                        if et:
                            ev = svc.embed_query(et)
                            if ev is not None and getattr(ev, "shape", None) == (384,):
                                ev = np.asarray(ev, dtype=np.float32).reshape(-1)
                                en = float(np.linalg.norm(ev))
                                if en > 0:
                                    vec = ev / en
                    if vec is not None and getattr(vec, "shape", None) == query_vec.shape:
                        sem = float(np.dot(query_vec, np.asarray(vec, dtype=np.float32).reshape(-1)))
                except Exception:
                    sem = 0.0
            if lex <= 0.0 and sem < 0.42:
                continue
            is_statement = 1.0 if not text.rstrip().endswith("?") else 0.0
            score = lex + max(0.0, sem) * 2.5 + is_statement * 0.2 + float(ep.get("ts") or 0.0) * 1e-12
            if score > best_score:
                best_score = score
                best_sem = sem
                best_lex = lex
                best_ep = ep
        wants_recall = bool(re.search(r"\b(?:remember|recall|remind|what did i|what happened|what was|what i (?:finished|made|cooked|bought|got|planned|started))\b", low))
        if best_ep is not None and (best_lex > 0 or best_sem >= 0.42):
            ep_text = best_ep.get("user_text") or ""
            ep_text = re.sub(r"^\s*(?:please\s+)?remember\s+(?:that\s+)?", "", ep_text, flags=re.IGNORECASE)
            quoted = _clean_episode_excerpt(ep_text, search_tokens) or ep_text
            converted = _to_second_person(quoted)
            stripped = _strip_end_punct(converted)
            return result("episode", f"You told me {_lower_first(stripped)}.", ep=best_ep)
        if wants_recall and not q_tokens and not re.search(r"\bmy\b", low):
            return result(
                "clarify",
                "You do not know what he wants you to remember. Ask him for a hint.",
                fallback="give me a hint.",
            )

        # 7) General fact keyword match ------------------------------------------
        best_fact = None
        best_fact_score = 0.0
        for f in facts:
            ftoks = set(tokenize(f.get("text", "")))
            overlap = [t for t in q_tokens if t in ftoks]
            if not overlap:
                continue
            score = float(len(overlap))
            if score > best_fact_score:
                best_fact_score = score
                best_fact = f
        if best_fact is None and query_vec is not None:
            best_fact_sem = 0.0
            with self._lock:
                for f in facts:
                    try:
                        vec = self._fact_embedding_vector_locked(f)
                        if vec is None or getattr(vec, "shape", None) != query_vec.shape:
                            continue
                        sem = float(np.dot(query_vec, np.asarray(vec, dtype=np.float32).reshape(-1)))
                    except Exception:
                        continue
                    if sem > best_fact_sem:
                        best_fact_sem = sem
                        best_fact = f
            if best_fact is not None and best_fact_sem < 0.58:
                best_fact = None
        if best_fact is not None:
            return result("fact", f"{fact_core(best_fact)}.", fact=best_fact)
        return None
