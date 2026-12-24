"""ConversationMemory retrieval mixin: scopes, direct recall, lexical context and entrypoint."""

from __future__ import annotations

import math
import time
from collections import Counter
from datetime import datetime
from typing import Iterable, List, Optional, Sequence, Tuple

from .constants import *  # noqa: F401,F403
from .direct_recall import DirectRecallMixin
from .extract import *  # noqa: F401,F403
from .fact_candidate import (
    _answer_examples_footer,
    _fact_text_for_prompt,
    _is_low_value_fact,
    _self_text_for_prompt,
)
from .hybrid_recall import HybridRecallMixin
from .lexical import _DEFAULT_VIEWER, _event_is_fresh, _norm_viewer
from .text import *  # noqa: F401,F403


class RecallMixin(DirectRecallMixin, HybridRecallMixin):
    # ------------------------------------------------------------ scope filters
    def _allowed_facts_locked(self, viewer_id: str) -> List[dict]:
        """Facts eligible for prompt notes/UI summary.

        Seeded core identity facts (source_session='core-identity') stay in
        SQLite for deterministic direct recall, but are excluded from memory
        notes because identity is already stated in the system prompt. Repeated
        second-person identity lines in memory notes were confusing the model
        about who is who. Low-value extracted chatter is filtered too.
        """
        v = _norm_viewer(viewer_id)
        out: List[dict] = []
        for f in self._facts:
            if str(f.get("source_session") or "") == "core-identity":
                continue
            if _is_low_value_fact(str(f.get("category") or ""), str(f.get("value") or ""), str(f.get("text") or "")):
                continue
            scope = f.get("scope", "viewer")
            vv = f.get("viewer_id", _DEFAULT_VIEWER)
            if scope == "viewer":
                if vv == v:
                    out.append(f)
            elif scope in ("self", "public"):
                out.append(f)
        return out

    def _viewer_display_name_locked(self, viewer_id: str) -> str:
        """Display name used as explicit subject in rendered memory notes."""
        v = _norm_viewer(viewer_id)
        for f in self._facts:
            if (
                f.get("scope", "viewer") == "viewer"
                and f.get("viewer_id", _DEFAULT_VIEWER) == v
                and f.get("key") == "profile:name"
            ):
                name = str(f.get("value") or "").strip()
                if name:
                    return name
        return "Hikasha" if v == _DEFAULT_VIEWER else "the user"

    def _viewer_facts_locked(self, viewer_id: str) -> List[dict]:
        v = _norm_viewer(viewer_id)
        return [
            f
            for f in self._facts
            if f.get("scope", "viewer") == "viewer" and f.get("viewer_id", _DEFAULT_VIEWER) == v
        ]

    def _allowed_episodes_locked(self, viewer_id: str) -> List[dict]:
        v = _norm_viewer(viewer_id)
        return [
            ep
            for ep in self._episodes
            if ep.get("scope", "viewer") == "viewer"
            and ep.get("viewer_id", _DEFAULT_VIEWER) == v
        ]

    # ------------------------------------------------------- legacy selection
    def _select_facts_locked(
        self,
        q_tokens: Iterable[str],
        now: float,
        facts: Optional[Sequence[dict]] = None,
    ) -> List[dict]:
        qset = set(q_tokens)
        facts = list(self._facts if facts is None else facts)

        def relevance(f: dict) -> int:
            ftoks = set(tokenize(f["text"]))
            return len(ftoks & qset)

        singletons = [f for f in facts if f["category"] in ("profile", "self", "person", "pet", "favorite")]
        prefs = [f for f in facts if f["category"] == "preference"]
        explicits = [f for f in facts if f["category"] == "explicit"]
        events = [f for f in facts if f["category"] == "event" and _event_is_fresh(f, now)]

        singletons.sort(
            key=lambda f: (
                _CATEGORY_PRIORITY.get(f["category"], 9),
                _KEY_PRIORITY.get(f["key"], 5),
                -relevance(f),
                -float(f["updated_at"]),
            )
        )
        prefs.sort(key=lambda f: (-relevance(f), -float(f["updated_at"])))
        explicits.sort(key=lambda f: (-relevance(f), -float(f["updated_at"])))
        events.sort(key=lambda f: (-relevance(f), -float(f["updated_at"])))

        selected: List[dict] = []
        selected.extend(prefs[:6])
        selected.extend(explicits[:4])
        selected.extend(events[:4])
        selected.extend(singletons)
        # Ensure singleton facts always take precedence if we must trim.
        selected = singletons[: self.max_facts_in_prompt] + [
            f
            for f in selected
            if f not in singletons[: self.max_facts_in_prompt]
        ][: max(0, self.max_facts_in_prompt - min(len(singletons), self.max_facts_in_prompt))]
        out: List[dict] = []
        seen_ids: set[int] = set()
        for f in selected:
            fid = int(f["id"])
            if fid in seen_ids:
                continue
            seen_ids.add(fid)
            out.append(f)
        return out[: self.max_facts_in_prompt]

    def _select_episodes_locked(
        self,
        q_tokens: Sequence[str],
        exclude_text_norms: set[str],
        recall_intent: bool,
        k: int,
        exclude_session_id: Optional[str] = None,
        episodes: Optional[Sequence[dict]] = None,
    ) -> List[dict]:
        source_eps = self._episodes if episodes is None else episodes
        candidates = [
            ep
            for ep in source_eps
            if ep.get("user_text")
            and normalize_text(ep["user_text"]) not in exclude_text_norms
            and not (exclude_session_id and ep.get("session_id") == exclude_session_id)
        ]
        if not candidates or k <= 0:
            return []
        q_tokens = list(dict.fromkeys(q_tokens))
        if not q_tokens and not recall_intent:
            return []
        n = len(candidates)
        ep_tokens: List[set[str]] = [set((ep.get("keywords") or "").split()) for ep in candidates]
        df = Counter()
        for toks in ep_tokens:
            for t in toks:
                df[t] += 1
        idf = {t: math.log(1.0 + (n + 1.0) / (df.get(t, 0) + 1.0)) for t in set(q_tokens)}
        now = time.time()
        scored: List[Tuple[float, dict]] = []
        for ep, toks in zip(candidates, ep_tokens):
            overlap = [t for t in q_tokens if t in toks]
            if not overlap:
                continue
            score = sum(idf.get(t, 0.0) for t in overlap)
            age_days = max(0.0, (now - float(ep["ts"])) / 86400.0)
            score += 0.08 * math.exp(-age_days / 14.0) + 0.05 * max(0, len(overlap) - 1)
            scored.append((score, ep))
        scored.sort(key=lambda item: (item[0], float(item[1]["ts"])), reverse=True)
        threshold = 0.45
        picked = [ep for score, ep in scored if score >= threshold][:k]
        if recall_intent and len(picked) < min(2, k):
            picked_ids = {int(e["id"]) for e in picked}
            for ep in sorted(candidates, key=lambda e: float(e["ts"]), reverse=True):
                if int(ep["id"]) in picked_ids:
                    continue
                picked.append(ep)
                picked_ids.add(int(ep["id"]))
                if len(picked) >= min(2, k):
                    break
        return picked

    @staticmethod
    def _format_when(ts: float, now: Optional[float] = None) -> str:
        now = now or time.time()
        dt = datetime.fromtimestamp(float(ts))
        today = datetime.fromtimestamp(now).date()
        delta = (today - dt.date()).days
        if delta <= 0:
            return "earlier today"
        if delta == 1:
            return "yesterday"
        if delta < 7:
            return f"{delta} days ago"
        return dt.strftime("%b %d")

    # ------------------------------------------------------ context formatting
    def _build_context_lexical(
        self,
        q_text: str,
        q_tokens: Sequence[str],
        *,
        session_id: Optional[str],
        exclude_norms: set[str],
        recall_intent: bool,
        max_facts: int,
        max_episodes: int,
        viewer_id: str,
        mode: str = "lexical",
        extra_debug: Optional[dict] = None,
    ) -> Tuple[str, dict]:
        meta: dict = {
            "facts": 0,
            "self_facts": 0,
            "episodes": 0,
            "chars": 0,
            "fact_texts": [],
            "episode_ids": [],
            "selected_ids": [],
            "fact_ids": [],
            "viewer_id": viewer_id,
            "mode": mode,
        }
        with self._lock:
            if not self._loaded:
                self.initialize()
            allowed_facts = self._allowed_facts_locked(viewer_id)
            allowed_eps = self._allowed_episodes_locked(viewer_id)
            facts_sel = self._select_facts_locked(q_tokens, time.time(), facts=allowed_facts)
            episodes_sel = self._select_episodes_locked(
                q_tokens,
                exclude_norms,
                recall_intent,
                max_episodes,
                exclude_session_id=None if recall_intent else session_id,
                episodes=allowed_eps,
            )
            if max_facts != self.max_facts_in_prompt:
                facts_sel = facts_sel[:max_facts]
            else:
                facts_sel = facts_sel[:max_facts]
            # split self facts out for prompt clarity while keeping legacy format
            viewer_facts = [f for f in facts_sel if f.get("scope", "viewer") == "viewer"]
            self_facts = [f for f in facts_sel if f.get("scope") == "self"]
            public_facts = [f for f in facts_sel if f.get("scope") == "public"]
            viewer_name = self._viewer_display_name_locked(viewer_id)
        selected_ids: List[str] = []
        now = time.time()
        if not facts_sel and not episodes_sel:
            meta["viewer_id"] = viewer_id
            dbg = {
                "query": q_text[:300],
                "viewer_id": viewer_id,
                "mode": mode,
                "selected_ids": [],
                "candidates": [],
                "latency_ms": 0.0,
                **(extra_debug or {}),
            }
            self.last_context_meta = meta
            self.last_retrieval_debug = dbg
            return "", meta
        who = "Hikasha" if (viewer_name or "Hikasha").strip().lower() == "hikasha" else f"Hikasha ({viewer_name})"
        header = (
            f'{who} told you these things about himself. They are about HIM, '
            f'not about you (Sara). When you talk to him, say "you":'
        )
        lines: List[str] = []
        fact_lines: List[Tuple[str, dict]] = []
        for f in viewer_facts + public_facts:
            quoted = _fact_text_for_prompt(f["text"], viewer_name)
            line = f'- Hikasha said: "{quoted}"'
            if f["category"] == "event":
                ts = f.get("event_at") or f.get("updated_at")
                dt = datetime.fromtimestamp(float(ts)).strftime("%Y-%m-%d")
                line = line.rstrip(".") + f' (noted {dt}).'
            lines.append(line)
            fact_lines.append((line, f))
        self_header = ""
        self_lines: List[Tuple[str, dict]] = []
        if self_facts:
            self_header = f"Your own recorded memories (you are Sara, not {viewer_name}):"
            for f in self_facts:
                ln = f"- {_self_text_for_prompt(f['text'])}"
                self_lines.append((ln, f))
                lines.append(ln)
        for ep in episodes_sel:
            excerpt = _WS_RE.sub(" ", ep["user_text"]).strip()
            if len(excerpt) > 150:
                excerpt = excerpt[:147].rstrip() + "..."
            when = self._format_when(ep["ts"], now)
            lines.append(f'- Earlier ({when}) {viewer_name} told you: "{excerpt}"')
        block_header = header + (("\n" + self_header) if self_header else "")
        block_lines = [block_header] + lines
        budget = _MEMORY_CONTEXT_MAX_CHARS
        while len("\n".join(block_lines)) > budget and len(lines) > len(viewer_facts) + len(public_facts) + len(self_facts):
            lines.pop()
        kept_fact_pairs = [(ln, f) for ln, f in fact_lines if ln in lines]
        footer = _answer_examples_footer(
            [f["text"] for _, f in kept_fact_pairs],
            has_episodes=len(lines) > len(viewer_facts) + len(public_facts) + len(self_facts),
            viewer_name=viewer_name,
        )
        if self_facts:
            footer += f" Lines under 'Your own recorded memories' are about you, Sara; do not call them {viewer_name}'s."
        while (
            len("\n".join([block_header] + lines)) + (1 + len(footer) if footer else 0) > budget
            and len(lines) > 1
        ):
            removed = lines.pop()
            kept_fact_pairs = [(ln, f) for ln, f in kept_fact_pairs if ln != removed]
            self_lines = [(ln, f) for ln, f in self_lines if ln != removed]
            footer = _answer_examples_footer(
                [f["text"] for _, f in kept_fact_pairs],
                has_episodes=len(lines) > len(viewer_facts) + len(public_facts) + len(self_facts),
                viewer_name=viewer_name,
            )
            if self_lines:
                footer += f" Lines under 'Your own recorded memories' are about you, Sara; do not call them {viewer_name}'s."
        if not lines:
            self.last_context_meta = meta
            return "", meta
        text = "\n".join([block_header] + lines)
        if footer:
            text = text + "\n" + footer
        # Determine which entries survived
        kept_viewer = [f for ln, f in kept_fact_pairs if f.get("scope", "viewer") == "viewer"]
        kept_public = [f for ln, f in kept_fact_pairs if f.get("scope") == "public"]
        kept_self = [f for ln, f in kept_fact_pairs if f.get("scope") == "self"]
        kept_episodes = episodes_sel[: max(0, len([ln for ln in lines if ln.startswith("- Earlier (")]))]
        selected_ids = [f"fact:{int(f['id'])}" for f in kept_viewer + kept_self + kept_public]
        selected_ids += [f"episode:{int(e['id'])}" for e in kept_episodes]
        total_facts = len(kept_viewer) + len(kept_self) + len(kept_public)
        meta.update(
            {
                "facts": total_facts,
                "self_facts": len(kept_self),
                "episodes": len(kept_episodes),
                "chars": len(text),
                "fact_texts": [f["text"] for f in kept_viewer + kept_self + kept_public],
                "episode_ids": [int(e["id"]) for e in kept_episodes],
                "selected_ids": selected_ids,
                "ranked_selected_ids": selected_ids,
                "fact_ids": [int(f["id"]) for f in kept_viewer + kept_self + kept_public],
                "viewer_id": viewer_id,
                "mode": mode,
            }
        )
        dbg = {
            "query": q_text[:300],
            "viewer_id": viewer_id,
            "mode": mode,
            "selected_ids": selected_ids,
            "candidates": [],
            "latency_ms": 0.0,
            **(extra_debug or {}),
        }
        self.last_context_meta = meta
        self.last_retrieval_debug = dbg
        return text, meta

    # -------------------------------------------------------------- entrypoint
    def build_context(
        self,
        user_text: str,
        *,
        session_id: Optional[str] = None,
        current_history: Optional[Sequence[dict]] = None,
        max_facts: Optional[int] = None,
        max_episodes: Optional[int] = None,
        viewer_id: Optional[str] = None,
        use_embeddings: Optional[bool] = None,
    ) -> Tuple[str, dict]:
        """Return (memory_block_for_prompt, meta). Empty string when nothing relevant."""
        meta: dict = {
            "facts": 0,
            "self_facts": 0,
            "episodes": 0,
            "chars": 0,
            "fact_texts": [],
            "episode_ids": [],
            "selected_ids": [],
            "fact_ids": [],
        }
        self.last_context_meta = meta
        if not self.enabled:
            return "", meta
        q_text = (user_text or "").strip()
        if not q_text:
            return "", meta
        v = _norm_viewer(viewer_id if viewer_id is not None else getattr(self, "default_viewer_id", _DEFAULT_VIEWER))
        meta["viewer_id"] = v
        q_tokens = tokenize(q_text)
        recall_intent = bool(is_recall_question(q_text)) or any(
            w in q_text.lower() for w in ("my name", "my favorite", "my favourite", "about me")
        )
        history = list(current_history or [])
        exclude_norms: set[str] = set()
        for m in history[-12:]:
            if m.get("role") == "user" and m.get("content"):
                exclude_norms.add(normalize_text(m["content"]))
        exclude_norms.add(normalize_text(q_text))
        mf = self.max_facts_in_prompt if max_facts is None else max(0, int(max_facts))
        me = self.max_episodes_in_prompt if max_episodes is None else max(0, int(max_episodes))
        want_hybrid = (
            self.hybrid_enabled
            and getattr(self, "embedding_service", None) is not None
            and bool(getattr(self.embedding_service, "available", False))
            and use_embeddings is not False
        )
        if want_hybrid:
            return self._build_context_hybrid(
                q_text,
                q_tokens,
                history=history,
                session_id=session_id,
                exclude_norms=exclude_norms,
                recall_intent=recall_intent,
                max_facts=mf,
                max_episodes=me,
                viewer_id=v,
            )
        return self._build_context_lexical(
            q_text,
            q_tokens,
            session_id=session_id,
            exclude_norms=exclude_norms,
            recall_intent=recall_intent,
            max_facts=mf,
            max_episodes=me,
            viewer_id=v,
            mode="lexical",
            extra_debug={"query_embedding_ok": False, "reason": "embeddings_disabled_or_unavailable"},
        )
