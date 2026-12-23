"""Hybrid semantic + BM25 retrieval mixin (hs-embed-1 query path, scoring and gating)."""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from datetime import datetime
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .constants import *  # noqa: F401,F403
from .embedding_model import HS_EMBED_DIM, HS_EMBED_MODEL_ID, HS_EMBED_REVISION
from .fact_candidate import (
    _answer_examples_footer,
    _fact_text_for_prompt,
    _self_text_for_prompt,
    _singularize_thing,
)
from .lexical import _DEFAULT_VIEWER, _event_is_fresh, _expand_lex_query, _lex_tokens
from .text import *  # noqa: F401,F403


class HybridRecallMixin:
    # ----------------------------------------------------------- hybrid path
    @staticmethod
    def _build_embedding_query(q_text: str, history: Sequence[dict]) -> str:
        low = q_text.lower().strip()
        q_tokens = tokenize(q_text)
        deictic = bool(
            re.search(
                r"\b(?:it|its|it's|that|this|those|these|them|there|one|same|again|else|he|she|they|him|her|their|his|what about|and\??$)\b",
                low,
            )
        )
        # Only attach recent history for genuine follow-up fragments. Short
        # complete questions such as "What games do I enjoy?" or "What's my
        # name?" must be embedded on their own so an unrelated previous turn
        # cannot hijack retrieval.
        question_or_self_ref = bool(
            re.search(
                r"\b(?:what|who|where|when|why|which|how|do|did|does|is|are|was|were|"
                r"can|could|would|should|have|has|my|your|our|tell|remind)\b",
                low,
            )
        )
        fragment = len(q_tokens) <= 2 and not question_or_self_ref
        if deictic or fragment:
            parts: List[str] = []
            for m in history[-4:]:
                if not isinstance(m, dict):
                    continue
                role = m.get("role")
                content = _WS_RE.sub(" ", str(m.get("content") or "")).strip()
                if role in ("user", "assistant") and content:
                    parts.append(content[:220])
            if parts:
                return (" ".join(parts) + " " + q_text).strip()[:1200]
        return q_text

    @staticmethod
    def _normalize_retrieval_query(q_text: str, viewer_name: str = "") -> str:
        out = q_text or ""
        # Resolve the viewer's own stored display name to a viewer-neutral
        # reference (Alex's -> the viewer's) so the name fact does not dominate
        # every query that mentions the viewer by name.
        if viewer_name and len(viewer_name.strip()) >= 2:
            nm = re.escape(viewer_name.strip())
            out = re.sub(r"\b" + nm + r"'s\b", "the viewer's", out, flags=re.IGNORECASE)
            out = re.sub(r"\b" + nm + r"\b", "the viewer", out, flags=re.IGNORECASE)
        # Address Hikasha directly for self-memory queries.
        out = re.sub(r"\bhikasha's\b", "your", out, flags=re.IGNORECASE)
        out = re.sub(r"\bhikasha\b", "you", out, flags=re.IGNORECASE)
        return out

    def _build_context_hybrid(
        self,
        q_text: str,
        q_tokens: Sequence[str],
        *,
        history: Sequence[dict],
        session_id: Optional[str],
        exclude_norms: set[str],
        recall_intent: bool,
        max_facts: int,
        max_episodes: int,
        viewer_id: str,
    ) -> Tuple[str, dict]:
        t_start = time.perf_counter()
        svc = self.embedding_service
        low_original = q_text.lower()
        # Self-memory scope (Hika's own recorded memories) activates only for
        # actual self-reference questions, not every message containing "you"
        # (e.g. "you good" or "you pick" must not inject self facts).
        self_ref = bool(
            re.search(
                r"\b(?:what|which|where|when|who)\s+(?:do|did|does|are|is|was|were|have|has)?\s*you\b|"
                r"\b(?:tell me about yourself|about yourself|about you|your favou?rite|your own)\b|"
                r"\bwhat\s+did\s+you\s+(?:bake|cook|make|eat|do|learn|build|say|watch|read|play|buy|find)\b|"
                r"\bwhat\s+do\s+you\s+(?:like|love|enjoy|prefer|hate|think|remember|know)\b|"
                r"\bhow\s+(?:are|was|is|did)\s+your\b",
                low_original,
            )
        )
        # Public stream facts activate only on stream/audience wording; the
        # generic word "viewer" (used to normalize stored viewer names) must
        # not open public memories to unrelated personal queries.
        public_ref = bool(re.search(r"\b(?:stream|streaming|viewers|followers|audience|public|quiz night)\b", low_original))
        conversation_recall_query = bool(
            re.search(r"\b(?:talk|talked|talking|chat|chatted|conversation|discuss|discussed|earlier|topics?)\b", low_original)
        )
        preference_query = bool(
            re.search(
                r"\b(?:what|which)\b[^?]{0,50}\b(?:do i|did i|have i)\s+"
                r"(?:like|love|enjoy|prefer|hate|dislike|play|watch|read|listen)\b"
                r"|\bwhat\s+(?:games?|movies?|films?|books?|shows?|music|songs?|hobbies|interests|foods?|drinks?|pets?|animals?)\b"
                r"[^?]{0,40}\b(?:do i|did i|my)\b"
                r"|\b(?:my|what are my)\s+(?:hobbies|interests)\b"
                r"|\bwhat\s+do\s+i\s+(?:like|love|enjoy|prefer|play|watch|read)\b",
                low_original,
            )
        )

        # Snapshot candidates + current embeddings under lock, then release lock
        # before waiting on the embedding worker (its index callback needs lock).
        missing_jobs: List[dict] = []
        fact_cands: List[dict] = []
        ep_cands: List[dict] = []
        viewer_name = ""
        now = time.time()
        with self._lock:
            if not self._loaded:
                self.initialize()
            allowed_facts = self._allowed_facts_locked(viewer_id)
            allowed_eps = self._allowed_episodes_locked(viewer_id)
            viewer_name = self._viewer_display_name_locked(viewer_id)
        query_norm = self._normalize_retrieval_query(q_text, viewer_name)
        embedding_query_text = self._build_embedding_query(query_norm, history)
        # Favorite-attribute mismatch guard: asking for "favorite X" when no
        # favorite X fact exists must not inject a different favorite attribute.
        fav_thing = ""
        favorite_mismatch = False
        fav_m = re.search(r"\bfavou?rite\s+([a-z][a-z ]{0,40})", query_norm.lower())
        if fav_m:
            raw_thing = re.split(
                r"\b(?:is|are|was|were|now|currently|today|again|these|days|right|at|the|moment|of)\b|\?",
                fav_m.group(1),
                maxsplit=1,
            )[0]
            fav_thing = _singularize_thing(raw_thing.strip(" ?.!"))
            if fav_thing and fav_thing not in ("favorite", "favourite", "things", "stuff"):
                tnorm = _norm_value(fav_thing)
                fav_keys = [
                    str(f.get("key") or "")
                    for f in allowed_facts
                    if f.get("category") == "favorite"
                    and f.get("scope") == "viewer"
                    and f.get("viewer_id") == viewer_id
                ]
                has_fav = any(
                    (k == f"favorite:{tnorm}")
                    or (tnorm.startswith(k.split("favorite:", 1)[1] + " ") if k.startswith("favorite:") else False)
                    for k in fav_keys
                )
                favorite_mismatch = not has_fav
        scope_filtered = 0
        with self._lock:
            for f in allowed_facts:
                if not _event_is_fresh(f, now):
                    continue
                scope = f.get("scope", "viewer")
                if scope == "self" and not self_ref:
                    scope_filtered += 1
                    continue
                if scope == "public" and not public_ref:
                    scope_filtered += 1
                    continue
                if scope == "viewer" and f.get("viewer_id", _DEFAULT_VIEWER) != viewer_id:
                    scope_filtered += 1
                    continue
                vec = self._fact_embedding_vector_locked(f)
                if vec is None and self._service_available():
                    job = self._fact_job(f)
                    if job is not None:
                        missing_jobs.append(job)
                force_reject = "favorite_attribute_mismatch" if favorite_mismatch else ""
                fact_cands.append(
                    {
                        "kind": "fact",
                        "id": int(f["id"]),
                        "key": f"fact:{int(f['id'])}",
                        "scope": scope,
                        "viewer_id": f.get("viewer_id", _DEFAULT_VIEWER),
                        "memory": dict(f),
                        "text": str(f.get("text") or ""),
                        "ts": float(f.get("updated_at") or f.get("created_at") or 0.0),
                        "vector": vec,
                        "force_reject": force_reject,
                    }
                )
            for ep in allowed_eps:
                if ep.get("viewer_id", _DEFAULT_VIEWER) != viewer_id:
                    continue
                text = ep.get("user_text") or ""
                if not text or normalize_text(text) in exclude_norms:
                    continue
                if is_recall_question(text):
                    continue
                vec = self._episode_embedding_vector(ep)
                if vec is None and self._service_available():
                    job = self._episode_job(ep)
                    if job is not None:
                        missing_jobs.append(job)
                ep_cands.append(
                    {
                        "kind": "episode",
                        "id": int(ep["id"]),
                        "key": f"episode:{int(ep['id'])}",
                        "scope": "viewer",
                        "viewer_id": ep.get("viewer_id", _DEFAULT_VIEWER),
                        "memory": dict(ep),
                        "text": str(ep.get("user_text") or ""),
                        "embedding_text": " ".join(
                            x for x in (str(ep.get("user_text") or ""), str(ep.get("assistant_text") or "")) if x
                        ).strip(),
                        "ts": float(ep.get("ts") or 0.0),
                        "vector": vec,
                        "force_reject": "favorite_attribute_mismatch" if favorite_mismatch else "",
                    }
                )
        if missing_jobs:
            self._submit_jobs(missing_jobs)

        query_emb: Optional[np.ndarray] = None
        q_t0 = time.perf_counter()
        if svc is not None and getattr(svc, "available", False):
            try:
                query_emb = svc.embed_query(embedding_query_text)
            except Exception as exc:  # noqa: BLE001
                log.warning("[MemoryEmbedding] query embedding failed (%s); lexical fallback", type(exc).__name__)
                query_emb = None
        q_ms = (time.perf_counter() - q_t0) * 1000.0

        if query_emb is None or getattr(query_emb, "shape", None) != (HS_EMBED_DIM,):
            text, meta = self._build_context_lexical(
                q_text,
                q_tokens,
                session_id=session_id,
                exclude_norms=exclude_norms,
                recall_intent=recall_intent,
                max_facts=max_facts,
                max_episodes=max_episodes,
                viewer_id=viewer_id,
                mode="lexical_fallback",
                extra_debug={
                    "query_embedding_ok": False,
                    "query_embedding_ms": round(q_ms, 2),
                    "rejection_reasons": ["query_embedding_unavailable"],
                },
            )
            meta["query_embedding_ok"] = False
            meta["query_embedding_ms"] = round(q_ms, 2)
            meta["retrieval_latency_ms"] = round((time.perf_counter() - t_start) * 1000.0, 2)
            self.last_context_meta = meta
            return text, meta

        query_emb = np.asarray(query_emb, dtype=np.float32).reshape(-1)
        qn = float(np.linalg.norm(query_emb))
        if qn > 0:
            query_emb = query_emb / qn
        all_cands = fact_cands + ep_cands
        cand_tokens: Dict[str, Counter] = {}
        doc_lens: List[int] = []
        for c in all_cands:
            toks = _lex_tokens(c.get("embedding_text") or c.get("text") or "")
            cnt = Counter(toks)
            cand_tokens[c["key"]] = cnt
            doc_lens.append(sum(cnt.values()))
        avgdl = (sum(doc_lens) / len(doc_lens)) if doc_lens else 1.0
        df: Counter = Counter()
        for cnt in cand_tokens.values():
            for term in cnt.keys():
                df[term] += 1
        N = max(1, len(all_cands))
        q_terms = _expand_lex_query(list(dict.fromkeys(_lex_tokens(embedding_query_text))))
        k1, b = 1.2, 0.75
        lex_scores: Dict[str, float] = {}
        for c in all_cands:
            cnt = cand_tokens[c["key"]]
            dl = sum(cnt.values())
            bm25 = 0.0
            for t, qw in q_terms:
                tf = cnt.get(t, 0)
                if not tf:
                    continue
                idf = math.log(1.0 + (N - df[t] + 0.5) / (df[t] + 0.5))
                bm25 += qw * idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / max(1.0, avgdl)))
            lex_scores[c["key"]] = bm25 / (bm25 + 2.0) if bm25 > 0 else 0.0

        sem_w = float(getattr(self, "semantic_weight", 0.65))
        lex_w = float(getattr(self, "lexical_weight", 0.35))
        half_life = max(0.1, float(getattr(self, "recency_half_life_days", 21.0)))
        min_sim = float(getattr(self, "min_similarity", 0.40))
        min_score = float(getattr(self, "min_hybrid_score", 0.30))
        rel_cutoff = float(getattr(self, "relative_score_cutoff", 0.89))
        min_lexical = 0.25
        declarative = not bool(
            re.search(
                r"[?]|\b(?:what|who|where|when|which|why|how|do|did|does|can|could|would|should|remember|remind|recall|tell\s+me)\b",
                low_original,
            )
        )
        episode_query = bool(
            re.search(
                r"\b(?:what\s+happened|what\s+did|what\s+was|what\s+were|where\s+did|when\s+did|how\s+did|do\s+you\s+remember|recall|remind)\b",
                low_original,
            )
        )
        q_expanded = {t for t, _w in _expand_lex_query(list(dict.fromkeys(_lex_tokens(embedding_query_text))))}
        activity_stems = q_expanded & {
            "build", "construct", "mak", "creat", "cook", "bak", "read", "writ",
            "learn", "practic", "play", "train", "watch", "prepar", "relocat", "mov",
        }
        q_norm_low = query_norm.lower()
        scored: List[dict] = []
        for c in all_cands:
            mem = c["memory"]
            vec = c.get("vector")
            has_sem = vec is not None and getattr(vec, "shape", None) == query_emb.shape
            semantic = float(np.dot(query_emb, vec)) if has_sem else 0.0
            lexical = float(lex_scores.get(c["key"], 0.0))
            age_days = max(0.0, (now - float(c["ts"])) / 86400.0)
            recency = 0.5 ** (age_days / half_life) if c["ts"] else 0.0
            if c["kind"] == "fact":
                importance = float(mem.get("importance") if mem.get("importance") is not None else 0.5)
                confidence = float(mem.get("confidence") if mem.get("confidence") is not None else 0.85)
                evidence_quality = 1.0 if mem.get("evidence") else 0.6
            else:
                importance = float(mem.get("importance") if mem.get("importance") is not None else 0.55)
                confidence = float(mem.get("confidence") if mem.get("confidence") is not None else 0.8)
                evidence_quality = 1.0 if mem.get("user_text") else 0.5
            score = (
                sem_w * max(0.0, semantic)
                + lex_w * lexical
                + 0.08 * recency
                + 0.07 * importance
                + 0.04 * confidence
                + 0.03 * evidence_quality
            )
            # Small interpretable intent priors (post-scoring boosts):
            #  * activity questions favor memories sharing the activity verb;
            #  * "what happened/what did..." questions favor episodic memories;
            #  * explicit attribute questions favor the matching structured fact.
            boost = 0.0
            if activity_stems and (set(cand_tokens[c["key"]].keys()) & activity_stems):
                boost += 0.10
            if episode_query and c["kind"] == "episode":
                boost += 0.09
            if c["kind"] == "fact":
                cat = mem.get("category")
                key = str(mem.get("key") or "")
                if cat == "profile":
                    if key == "profile:job" and re.search(r"\b(?:job|work|profession|career|employ\w*|company)\b", q_norm_low):
                        boost += 0.05
                    elif key == "profile:location" and re.search(r"\b(?:live|location|city|where|move|relocat\w*)\b", q_norm_low):
                        boost += 0.04
                    elif key == "profile:study" and re.search(r"\b(?:study|studies|school|major|college|university)\b", q_norm_low):
                        boost += 0.04
                elif cat == "favorite" and "favorite" in q_norm_low:
                    boost += 0.02
                if preference_query and cat == "preference":
                    boost += 0.08
                elif preference_query and cat == "favorite" and "favorite" in q_norm_low:
                    boost += 0.03
                if cat == "topic" and not conversation_recall_query:
                    boost -= 0.10
                if (
                    preference_query
                    and cat == "profile"
                    and key == "profile:job"
                    and not re.search(r"\b(?:job|work|profession|career|employ\w*|company|developer|programmer|engineer)\b", low_original)
                ):
                    # "What games do I enjoy?" should not favor "game developer"
                    # merely because of the shared token "game".
                    boost -= 0.12
            score += boost
            rejection = ""
            if c.get("force_reject"):
                rejection = str(c["force_reject"])
            elif not has_sem:
                # Missing/stale embedding: keep lexical-only fallback viable.
                if lexical <= 0.0:
                    rejection = "no_embedding_and_no_lexical_match"
            elif not (semantic >= min_sim or lexical >= min_lexical):
                rejection = "below_similarity_threshold"
            elif (
                c["kind"] == "fact"
                and mem.get("category") == "topic"
                and not conversation_recall_query
                and semantic < max(min_sim, 0.52)
                and lexical < 0.30
            ):
                # Auto conversation topic summaries are long keyword lists;
                # require a stronger match unless the user is explicitly asking
                # about earlier conversation/topics.
                rejection = "topic_summary_below_threshold"
            elif declarative and not recall_intent and not self_ref and not public_ref and semantic < max(min_sim, 0.55):
                rejection = "below_declarative_similarity_threshold"
            elif score < min_score and not (not has_sem and lexical > 0.0):
                rejection = "below_hybrid_threshold"
            scored.append(
                {
                    **c,
                    "has_semantic": has_sem,
                    "semantic": round(semantic, 5),
                    "lexical": round(lexical, 5),
                    "recency": round(recency, 5),
                    "importance": round(importance, 3),
                    "confidence": round(confidence, 3),
                    "evidence_quality": round(evidence_quality, 2),
                    "boost": round(boost, 3),
                    "score": round(float(score), 5),
                    "rejected": rejection,
                    "selected": False,
                }
            )
        if self_ref:
            # Self-reference questions ("what did you bake?") should prefer
            # Hika's own recorded memory over a viewer episode that merely
            # mentions it. Boost only the strongest self candidate so weaker
            # self memories still have to pass the relative score cutoff.
            top_self = None
            for c in scored:
                if c["kind"] == "fact" and c.get("scope") == "self" and not c["rejected"]:
                    if top_self is None or (c["score"], c["semantic"], c["lexical"]) > (
                        top_self["score"],
                        top_self["semantic"],
                        top_self["lexical"],
                    ):
                        top_self = c
            if top_self is not None:
                top_self["boost"] = round(float(top_self["boost"]) + 0.12, 3)
                top_self["score"] = round(float(top_self["score"]) + 0.12, 5)
        scored.sort(key=lambda c: (c["score"], c["semantic"], c["lexical"], c["ts"]), reverse=True)
        # Relative cutoff: never keep a long tail of weak/irrelevant candidates
        # just because they crossed the absolute floor.
        top_score = next((c["score"] for c in scored if not c["rejected"]), 0.0)
        if top_score <= 0:
            cutoff = min_score
        elif top_score >= min_score:
            cutoff = max(min_score, top_score * rel_cutoff)
        else:
            # Lexical-only fallback candidates can sit below the hybrid floor.
            cutoff = top_score * rel_cutoff
        for c in scored:
            if not c["rejected"] and c["score"] < cutoff:
                # Explicit preference/interest questions should keep relevant
                # preference facts that clear the absolute thresholds even if a
                # generic topic/episode summary scores higher.
                if (
                    preference_query
                    and c.get("kind") == "fact"
                    and c.get("memory", {}).get("category") == "preference"
                    and c.get("semantic", 0.0) >= min_sim
                    and c.get("score", 0.0) >= min_score
                ):
                    continue
                c["rejected"] = "below_relative_score_cutoff"
        eligible = [c for c in scored if not c["rejected"]]
        selected_facts: List[dict] = []
        selected_eps: List[dict] = []
        for c in eligible:
            if c["kind"] == "fact" and len(selected_facts) < max(0, int(max_facts)):
                selected_facts.append(c)
            elif c["kind"] == "episode" and len(selected_eps) < max(0, int(max_episodes)):
                selected_eps.append(c)

        def render(chosen_facts: List[dict], chosen_episodes: List[dict]) -> Tuple[str, dict, List[str]]:
            viewer_facts = [c for c in chosen_facts if c["scope"] == "viewer"]
            self_facts = [c for c in chosen_facts if c["scope"] == "self"]
            public_facts = [c for c in chosen_facts if c["scope"] == "public"]
            lines: List[str] = []
            who = "Hikasha" if (viewer_name or "Hikasha").strip().lower() == "hikasha" else f"Hikasha ({viewer_name})"
            header = (
                f'{who} told you these things about himself. They are about HIM, '
                f'not about you (Hika). When you talk to him, say "you":'
            )
            if viewer_facts or public_facts:
                for c in viewer_facts + public_facts:
                    mem = c["memory"]
                    quoted = _fact_text_for_prompt(mem["text"], viewer_name)
                    line = f'- Hikasha said: "{quoted}"'
                    if mem.get("category") == "event":
                        ts = mem.get("event_at") or mem.get("updated_at")
                        dt = datetime.fromtimestamp(float(ts)).strftime("%Y-%m-%d")
                        line = line.rstrip(".") + f' (noted {dt}).'
                    lines.append(line)
            else:
                header = ""
            if self_facts:
                self_header = f"Your own recorded memories (you are Hika, not {viewer_name}):"
                header = (header + "\n" + self_header) if header else self_header
                for c in self_facts:
                    lines.append(f"- {_self_text_for_prompt(c['memory']['text'])}")
            for c in chosen_episodes:
                ep = c["memory"]
                excerpt = _WS_RE.sub(" ", ep["user_text"]).strip()
                if len(excerpt) > 150:
                    excerpt = excerpt[:147].rstrip() + "..."
                when = self._format_when(ep["ts"], now)
                lines.append(f'- Earlier ({when}) {viewer_name} told you: "{excerpt}"')
            if not lines:
                return "", {}, []
            note = f" Lines under 'Your own recorded memories' are about you, Hika; do not call them {viewer_name}'s." if self_facts else ""
            footer = _answer_examples_footer(
                [c["memory"]["text"] for c in viewer_facts],
                has_episodes=bool(chosen_episodes),
                viewer_name=viewer_name,
            ) + note
            text = "\n".join([h for h in [header, *lines] if h])
            if footer:
                text += "\n" + footer
            ids = [f"fact:{c['id']}" for c in viewer_facts + self_facts + public_facts] + [f"episode:{c['id']}" for c in chosen_episodes]
            kept = {
                "viewer_facts": viewer_facts,
                "self_facts": self_facts,
                "public_facts": public_facts,
                "episodes": chosen_episodes,
                "selected_ids": ids,
            }
            return text, kept, ids

        chosen_facts = list(selected_facts)
        chosen_episodes = list(selected_eps)
        text, kept, ids = render(chosen_facts, chosen_episodes)
        budget = _MEMORY_CONTEXT_MAX_CHARS
        while len(text) > budget and (chosen_facts or chosen_episodes):
            pool = [(c["score"], 0, c["key"], "ep") for c in chosen_episodes] + [
                (c["score"], 1, c["key"], "fact") for c in chosen_facts
            ]
            if not pool:
                break
            _score, _kind_rank, key, what = min(pool, key=lambda x: (x[0], -x[1]))
            if what == "ep":
                chosen_episodes = [c for c in chosen_episodes if c["key"] != key]
            else:
                chosen_facts = [c for c in chosen_facts if c["key"] != key]
            text, kept, ids = render(chosen_facts, chosen_episodes)
        selected_keys = set(ids)
        debug_candidates = []
        for c in scored:
            c["selected"] = c["key"] in selected_keys
            if c["selected"]:
                explanation = "selected"
            elif c["rejected"]:
                explanation = c["rejected"]
            else:
                explanation = "not_selected_by_rank_or_budget"
            debug_candidates.append(
                {
                    "id": c["id"],
                    "memory_key": c["key"],
                    "kind": c["kind"],
                    "scope": c["scope"],
                    "viewer_id": c["viewer_id"],
                    "memory_id": c["id"],
                    "text_preview": (c.get("embedding_text") or c.get("text") or "")[:160],
                    "semantic": c["semantic"],
                    "lexical": c["lexical"],
                    "recency": c["recency"],
                    "importance": c["importance"],
                    "confidence": c["confidence"],
                    "evidence_quality": c["evidence_quality"],
                    "boost": c.get("boost", 0.0),
                    "score": c["score"],
                    "has_embedding": c["has_semantic"],
                    "selected": c["selected"],
                    "rejection_reason": None if c["selected"] else explanation,
                }
            )
        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        kept_fact_cs = kept.get("viewer_facts", []) + kept.get("self_facts", []) + kept.get("public_facts", [])
        meta: dict = {
            "facts": len(kept_fact_cs),
            "self_facts": len(kept.get("self_facts", [])),
            "episodes": len(kept.get("episodes", [])),
            "chars": len(text),
            "fact_texts": [c["memory"]["text"] for c in kept_fact_cs],
            "episode_ids": [int(c["id"]) for c in kept.get("episodes", [])],
            "selected_ids": ids,
            "ranked_selected_ids": [c["key"] for c in scored if c["key"] in selected_keys],
            "fact_ids": [int(c["id"]) for c in kept_fact_cs],
            "viewer_id": viewer_id,
            "mode": "hybrid",
            "query_embedding_ok": True,
            "query_embedding_ms": round(q_ms, 2),
            "retrieval_latency_ms": total_ms,
        }
        debug = {
            "query": q_text[:300],
            "normalized_query": query_norm[:300],
            "embedding_query": embedding_query_text[:400],
            "viewer_id": viewer_id,
            "session_id": session_id,
            "mode": "hybrid",
            "model_id": HS_EMBED_MODEL_ID,
            "revision": HS_EMBED_REVISION,
            "dimension": 384,
            "query_embedding_ok": True,
            "query_embedding_ms": round(q_ms, 2),
            "total_latency_ms": total_ms,
            "candidates": debug_candidates,
            "selected_ids": ids,
            "scope_filtered": scope_filtered,
            "thresholds": {
                "min_similarity": min_sim,
                "min_lexical": min_lexical,
                "min_hybrid_score": min_score,
                "relative_score_cutoff": rel_cutoff,
            },
        }
        self.last_context_meta = meta
        self.last_retrieval_debug = debug
        if not text:
            meta["chars"] = 0
            return "", meta
        return text, meta
