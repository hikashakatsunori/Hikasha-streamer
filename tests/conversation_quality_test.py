"""Unit checks for Sara reply cleanup, quality gates, prompting and deterministic recall.

Runs without loading any model (pure Python + temp SQLite).
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import backend.llm as L  # noqa: E402
from backend import prompts as P  # noqa: E402
from backend.brain import fallbacks as F  # noqa: E402
from backend.brain.cleanup import ReplyStreamCleaner, _clean_display_text  # noqa: E402
from backend.config import Settings  # noqa: E402
from backend.memory import ConversationMemory  # noqa: E402

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    if ok:
        print(f"PASS - {name}" + (f" | {detail}" if detail else ""))
    else:
        failures.append(name)
        print(f"FAIL - {name}" + (f" | {detail}" if detail else ""))


def clean(text: str, context: str = "", **kwargs) -> tuple[str, dict]:
    return L.clean_reply_text(text, context_text=kwargs.get("context_text", context))


def run_cleanup_checks() -> None:
    heart = chr(0x2764) + chr(0xFE0F)
    reply, info = clean(f"[teasing] no. make me. {heart} <3", context_text="bro shut up")
    check(
        "cleanup strips legacy bracket tag, emoji, emoticon and keeps natural reply",
        reply == "no. make me." and info.get("tag") == "teasing" and all(ord(c) < 127 for c in reply),
        f"reply={reply!r} info={info}",
    )
    reply, _ = clean("Sure! *smiles* I'd love to hear about your day.")
    check("cleanup strips markdown/stage asterisks", reply == "Sure! I'd love to hear about your day.", reply)
    reply, _ = clean("Sara smiles and leans forward. That sounds rough, what happened?")
    check("cleanup drops third-person body narration sentence", reply == "That sounds rough, what happened?", reply)
    reply, _ = clean("I'm an AI language model, how can I help you?")
    check("cleanup drops assistant boilerplate", reply == "", reply)
    reply, _ = clean("Here is a memory note about Hikasha. How was your day?")
    check("cleanup drops meta leak sentence", reply == "How was your day?", reply)
    reply, _ = clean("I had a really rough day, but I'm okay now. Do you want to hear about it?")
    check("cleanup keeps natural multi-sentence reply and closing question", "Do you want to hear about it?" in reply and "I'm okay now" in reply, reply)
    reply, _ = clean("I'm making carne asada and pesto pasta for dinner, want some?")
    check("cleanup no longer drops ordinary/foreign food words", "carne asada" in reply and "pesto" in reply, reply)
    reply, _ = clean("hey hikasha, what's up?")
    check("cleanup preserves Hikasha vocative", reply == "hey hikasha, what's up?", reply)
    long_reply, _ = clean(" ".join(f"This is sentence number {i} with enough words to count." for i in range(1, 12)))
    check("cleanup caps runaway replies at five sentences", long_reply.count("sentence number") == 5, long_reply[:120])

    cleaner = ReplyStreamCleaner()
    out = cleaner.feed("[soft] Hey there. How was your day? I")
    out += cleaner.flush()
    check("stream cleaner handles tag prefix, sentences and trailing text", out == ["Hey there.", "How was your day?", "I"], str(out))
    cleaner2 = ReplyStreamCleaner()
    out2 = cleaner2.feed("Sara smiles softly. That's great news! I'm happy for you.")
    out2 += cleaner2.flush()
    check("stream cleaner drops narration but keeps real sentences", all("smiles" not in s for s in out2) and "That's great news!" in out2 and "I'm happy for you." in out2, str(out2))


def run_quality_checks() -> None:
    check("quality gate accepts natural short reactions", L._reply_is_conversational("no way, that's great!") and L._reply_is_conversational("nice."))
    check("quality gate rejects empty and boilerplate", not L._reply_is_conversational("") and not L._reply_is_conversational("As an AI language model, how can I help?"))
    check("quality gate rejects role swap", not L._reply_is_conversational("I built you, remember?") and not L._reply_is_conversational("I'm not Sara.") and not L._reply_is_conversational("Oh, I know your name! I made you after all."))
    check(
        "quality gate rejects self-pity / no-friends persona breaks",
        not L._reply_is_conversational("it makes me feel so lonely sometimes.")
        and not L._reply_is_conversational("I feel lonely tonight.")
        and not L._reply_is_conversational("I have no friends at all.")
        and L._reply_is_conversational("i just want a snack.")
        and L._reply_is_conversational("i'm sorry you're feeling lonely tonight."),
    )
    check(
        "quality gate rejects invented shared memories and forbidden persona details",
        not L._reply_is_conversational("that time we got stuck in traffic last week")
        and not L._reply_is_conversational("my cat always sits on the windowsill")
        and not L._reply_is_conversational("i had a long day at my job")
        and L._reply_is_conversational("i like cats and warm tea."),
    )
    check(
        "quality gate rejects stray third-person 'he' when no third person is in context",
        not L._reply_is_conversational("I wonder if he will like a new cozy blanket soon.", "yeah, what kind of song was it?")
        and not L._reply_is_conversational("He is probably hungry.", "it's raining outside")
        and L._reply_is_conversational("I wonder if he will like it.", "my brother is visiting", "my brother is visiting")
        and L._reply_is_conversational("I wonder if he will like it.", "my friend called", "he said hi"),
    )
    check(
        "quality gate rejects 'I forgot what we were doing / brain got fuzzy' amnesia lines",
        not L._reply_is_conversational("Oh! I'm so sorry, my brain got a little fuzzy from the heat.")
        and not L._reply_is_conversational("You're right, I was making the ramen! I'm so silly sometimes I forget what I was doing.")
        and not L._reply_is_conversational("I completely forgot we were cooking.")
        and L._reply_is_conversational("I forgot to tell you, I made tea earlier.")
        and L._reply_is_conversational("Oh, I forgot to ask - how was your day?"),
    )
    a = "Ugh, that really sounds rough. What happened at work today?"
    check(
        "repetition detector catches exact/near whole replies and long recycled sentences but allows short reactions",
        L._reply_is_repetitive(a, [a])
        and L._reply_is_repetitive("Ugh, that really sounds rough. What happened at work today?", ["ugh that really sounds rough what happened work today"])
        and L._reply_is_repetitive(
            "That sounds awful. I'm really sorry you have to deal with that every single week.",
            ["Hmm. I'm really sorry you have to deal with that every single week."],
        )
        and not L._reply_is_repetitive("that's awesome! congrats!", ["that's awesome! what a day."])
        and L._reply_is_repetitive("So what's on your mind?", ["What's on your mind? tell me more."])
        and L._reply_is_repetitive("What do you want to talk about?", ["So what do you want to talk about?"])
        and not L._reply_is_repetitive("haha, no! what about you?", ["that's awesome! what a day."]),
    )
    check("repetition detector allows distinct replies", not L._reply_is_repetitive("Tell me everything about the new job!", [a]))
    check(
        "repetition detector keeps continuity on the same topic (ramen/heater) instead of rejecting it",
        not L._reply_is_repetitive(
            "Okay, I will turn on the heater now while you shower. I'll be right here waiting for you when your ramen is ready.",
            ["Okay! I'll turn on the heater now so you can relax in your bath. Just tell me when you're all clean and ready for your hot bowl of ramen."],
            "so I want you to turn on the heater of my room.",
        ),
    )
    check(
        "fallback.py has no predefined reply pools or rule-based mood routing",
        not any(
            hasattr(F, name)
            for name in (
                "_FALLBACKS_BY_MOOD", "_VARIED_FALLBACKS", "_LEAD_FALLBACKS", "_pick_varied_fallback",
                "_is_down_user", "_is_serious_user", "_BANTER_INPUT_RE", "_AFFECTION_INPUT_RE",
                "_DISMISSIVE_DOWN_RE", "_SAD_INPUT_RE", "_GOODNIGHT_INPUT_RE",
            )
        ),
    )
    retry_hint = L._retry_hint("i had a rough day", [])
    check(
        "retry hint is a single generic LLM retry instruction (no mood branches, asks for emotion tag)",
        "emotion tag" in retry_hint and "ONE fresh" in retry_hint and "stock or template" in retry_hint
        and "[sympathetic]" not in retry_hint and "[happy]" not in retry_hint,
    )
    check(
        "candidate gate accepts good natural reply",
        L.HikaBrain._best_candidate([{"reply": "idk, but they're kinda cute! what about you?", "tag": "curious"}], "maybe a beagle?", False) is not None,
    )
    check(
        "candidate gate rejects third-person Hikasha in private chat but allows vocative",
        L.HikaBrain._best_candidate([{"reply": "so, what do you think hikasha would do if he found out?", "tag": "excited"}], "the story", False) is None
        and L.HikaBrain._best_candidate([{"reply": "hey hikasha, what's up?", "tag": "happy"}], "hey", False) is not None
        and L.HikaBrain._best_candidate([{"reply": "i'm Hikasha's best friend, obviously.", "tag": "warm"}], "are you my friend?", False) is not None,
    )
    check(
        "candidate gate rejects role swap and boilerplate",
        L.HikaBrain._best_candidate([{"reply": "i'm not sara, he's busy.", "tag": "neutral"}], "how are you", False) is None
        and L.HikaBrain._best_candidate([{"reply": "As an AI language model, I can help.", "tag": "neutral"}], "how are you", False) is None,
    )
    from backend.brain import brain as B

    check(
        "self-review verdict parser accepts OK and extracts MOCK/OFFTOPIC instructions",
        B._parse_review_verdict("OK") == ("ok", "")
        and B._parse_review_verdict("ok.") == ("ok", "")
        and B._parse_review_verdict("[neutral] OK") == ("ok", "")
        and B._parse_review_verdict("MOCK: drop the insults and ask what happened") == ("mock", "drop the insults and ask what happened")
        and B._parse_review_verdict("OFFTOPIC: answer his dinner question")[0] == "offtopic"
        and B._parse_review_verdict("OFFTOPIC: <short instruction to answer his latest message instead>") == ("offtopic", "")
        and B._parse_review_verdict("weird noise") == ("ok", ""),
    )
    check(
        "self-review is enabled by default and configurable",
        Settings().llm_self_review is True
        and bool(B.HikaBrain(Settings())._self_review_enabled())
        and B.HikaBrain(Settings()).status_dict().get("self_review") is True
        and B.HikaBrain(Settings()).status_dict().get("topic_guard") is False,
    )
    s_sr = Settings()
    s_sr.llm_self_review = False
    check(
        "self-review can be disabled explicitly",
        B.HikaBrain(s_sr)._self_review_enabled() is False
        and B.HikaBrain(s_sr).status_dict().get("self_review") is False,
    )

    # Embedding-based topic-drift guard (fake 384-dim embedder, no model).
    class _FakeEmbedder:
        available = True

        def __init__(self, table):
            self.table = table

        def embed_query(self, text):
            low = (text or "").lower()
            for key, vec in self.table.items():
                if key in low:
                    return np.asarray(vec, dtype=np.float32)
            return np.asarray(self.table["__default__"], dtype=np.float32)

    def _axis(i):
        v = [0.0] * 384
        v[i] = 1.0
        return v

    fake = _FakeEmbedder({
        "goodnight": _axis(0),
        "night night": _axis(0),
        "lonely": _axis(1),
        "not alone": _axis(1),
        "__default__": _axis(5),
    })
    s_tg = Settings()
    s_tg.llm_topic_guard = True
    tb = B.HikaBrain(s_tg, embedder=fake)
    tctx = tb._topic_guard_prepare(
        [{"role": "user", "content": "i'm feeling a bit lonely tonight"}],
        "goodnight sara",
        recall_mode=False,
        direct_note="",
    )
    drifted = tb._topic_drift_reason("you're not alone, talk to me", tctx)
    fresh = tb._topic_drift_reason("night night, sleep well", tctx)
    check(
        "topic-drift guard flags replies closer to an older user message than the latest one",
        tctx is not None
        and bool(drifted)
        and "lonely" in drifted.lower()
        and fresh == ""
        and tb._topic_guard_prepare([{"role": "user", "content": "i'm feeling a bit lonely tonight"}], "goodnight sara", recall_mode=True, direct_note="") is None
        and tb._topic_guard_prepare([{"role": "user", "content": "i'm feeling a bit lonely tonight"}], "goodnight sara", recall_mode=False, direct_note="Your name is Hikasha.") is None
        and tb.status_dict().get("topic_guard") is True,
        f"drift={drifted!r} fresh={fresh!r}",
    )
    check(
        "quality gate rejects Sara calling the user 'Sara' but allows self-introductions",
        not L._reply_is_conversational("That is okay, Sara. We just need to be careful with the money.")
        and not L._reply_is_conversational("Okay Sara, let's try making ramen together.")
        and not L._reply_is_conversational("Sara, are you okay?")
        and not L._reply_is_conversational("Good night, Sara.")
        and L._reply_is_conversational("I'm Sara, your best friend.")
        and L._reply_is_conversational("My name is Sara, and I like tea.")
        and L._reply_is_conversational("Okay Hikasha, let's try making ramen together."),
        "vocative Sara guard",
    )
    check("display cleanup is ASCII-only and strips controls", _clean_display_text("caf\u00e9 \u2764\ufe0f\x07 ok") == "caf ok", repr(_clean_display_text("caf\u00e9 \u2764\ufe0f\x07 ok")))
    check(
        "prompt style bank remains concise plain-ASCII banter",
        len(P.STYLE_EXAMPLE_BANK) >= 30
        and all("\n" not in raw and len(raw) <= 420 for _, raw in P.STYLE_EXAMPLE_BANK)
        and all(all(32 <= ord(c) <= 126 for c in raw) for _, raw in P.STYLE_EXAMPLE_BANK),
        f"{len(P.STYLE_EXAMPLE_BANK)} examples",
    )
    from backend.speech_style import (
        SPEECH_TAGS, extract_lead_tag, normalize_speech_tag, resolve_speech_tag, tag_emotion_payload,
    )

    check("legacy tag parser strips a leading tag and normalizes synonyms", extract_lead_tag("[Teasing] hi")[0] == "Teasing" and normalize_speech_tag("sarcastic") == "teasing" and normalize_speech_tag("serious") == "sympathetic")
    check(
        "resolve_speech_tag trusts only the LLM tag (no keyword heuristics override it)",
        resolve_speech_tag("annoyed", "i'm sorry, that sounds exhausting. what happened?", "I had a really rough day today") == "annoyed"
        and resolve_speech_tag("sympathetic", "that sounds amazing, congrats!", "i got the job!!") == "sympathetic"
        and resolve_speech_tag("not-a-tag", "anything", "anything") == "",
    )
    check(
        "tag_emotion_payload maps the LLM tag straight to avatar emotion; empty tag is neutral",
        tag_emotion_payload("annoyed")["emotion"] == "playful"
        and tag_emotion_payload("teasing")["speech_tag"] == "teasing"
        and tag_emotion_payload("sympathetic")["emotion"] == "sympathetic"
        and tag_emotion_payload("")["emotion"] == "neutral"
        and tag_emotion_payload("", "i'm sorry that sounds exhausting", "rough day")["emotion"] == "neutral",
    )
    check(
        "exposed emotion tags are the 9 canonical avatar tags",
        SPEECH_TAGS == ("teasing", "annoyed", "playful", "happy", "excited", "curious", "sympathetic", "sad", "neutral"),
    )


def run_prompt_checks() -> None:
    settings = Settings()
    brain = L.HikaBrain(settings)
    user = "hey hikasha, how's it going?"
    msgs = brain.build_messages(
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hey"}],
        user,
        memory_context="- Hikasha's favorite food is ramen.",
    )
    sys_msgs = [m for m in msgs if m["role"] == "system"]
    system_text = "\n".join(m["content"] for m in sys_msgs)
    last_user = msgs[-1]["content"]
    check(
        "build_messages keeps one static leading system message with grounding; memory notes ride in the final user turn",
        len(sys_msgs) == 1
        and msgs[0]["role"] == "system"
        and "Who is who" in system_text
        and "Hikasha is 'you/your'" in system_text
        and "favorite food is ramen" not in system_text
        and last_user.startswith(user)
        and "favorite food is ramen" in last_user
        and msgs[-2] == {"role": "assistant", "content": "hey"},
        f"{len(sys_msgs)} system messages",
    )
    msgs_b = brain.build_messages(
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hey"}],
        user,
        memory_context="- Hikasha's favorite food is sushi.",
    )
    check(
        "system message stays identical across turns with different memory notes (prefix-cache safe)",
        msgs_b[0] == msgs[0] and msgs_b[1:-1] == msgs[1:-1],
        f"sys_equal={msgs_b[0] == msgs[0]}",
    )
    from backend.speech_style import SPEECH_TAGS
    persona = brain.system_prompt()
    check(
        "persona exposes the LLM emotion tags and allows exactly one leading tag",
        "EMOTION TAG" in persona and all(f"[{tag}]" in persona for tag in SPEECH_TAGS)
        and "exactly ONE emotion tag" in persona and "no emojis" in persona.lower(),
        persona[:120],
    )
    check(
        "system suffix asks for one leading emotion tag (not 'no [tag] prefix')",
        "ONE leading emotion tag" in system_text and "no [tag] prefix" not in system_text,
    )
    check(
        "persona is consistent: tsundere hidden love, no filter/hard limits, no stock templates, own mood reading",
        "never show it and never admit it" in persona and "never show it" in persona
        and "no slurs" in persona and "stock or template" in persona
        and "Read Hikasha's tone and mood yourself" in persona
        and "ONE reaction, ONE mood and ONE emotion tag" in persona and "never use two tags" in persona
        and "no [tags]" not in persona and "no [tag]" not in persona,
    )
    check(
        "persona stays compact for the 4B context budget and includes tone examples",
        3500 <= len(persona) <= 8200
        and "Tone examples" in persona
        and "i'm serious." in persona and "i'm not going anywhere" in persona,
        f"{len(persona)} chars",
    )
    check(
        "focus directive enforces one thought/mood, LLM emotion tag, memory recall, consistency and fresh wording",
        "ONE clear thought" in brain._FOCUS_DIRECTIVE
        and "ONE emotion tag" in brain._FOCUS_DIRECTIVE
        and "Read his tone and mood yourself" in brain._FOCUS_DIRECTIVE
        and "Do not mix two unrelated subjects" in brain._FOCUS_DIRECTIVE
        and "never contradict" in brain._FOCUS_DIRECTIVE.lower()
        and "no stock or template" in brain._FOCUS_DIRECTIVE.lower()
        and "fill gaps" in brain._FOCUS_DIRECTIVE.lower(),
    )
    check(
        "no keyword situation-directive method or fallback.py examples are injected into prompts",
        not hasattr(brain, "_situation_directive")
        and "Hikasha is jabbing at you" not in last_user
        and "Hikasha is being soft" not in last_user
        and "What you remember" in last_user
        and "your real memories" in last_user and "fill gaps" in last_user,
    )
    check(
        "assistant-speak guard rejects 'I'll update my memory' meta talk",
        not L._reply_is_conversational("Oh, pistachio ice cream sounds delicious! I'll update my memory.")
        and L._reply_is_conversational("Oh, pistachio ice cream sounds delicious! I'll remember that."),
    )
    check(
        "quality gate rejects Sara talking about herself in the third person",
        not L._reply_is_conversational("It is okay to feel that way, Sara just felt happy too!")
        and not L._reply_is_conversational("Sara likes warm tea and rainy days.")
        and L._reply_is_conversational("I'm Sara, your closest friend.")
        and L._reply_is_conversational("My name is Sara, and I like tea."),
    )
    check(
        "quality gate rejects romantic pet names but allows honey tea",
        not L._reply_is_conversational("I am here, my love. Please tell me everything.")
        and not L._reply_is_conversational("Goodnight, sweetheart.")
        and not L._reply_is_conversational("That money sounds very little, my dear.")
        and L._reply_is_conversational("Let's drink honey tea together.")
        and L._reply_is_conversational("I made warm milk with honey just now."),
    )
    from backend.speech_style import tag_emotion_payload

    check(
        "avatar emotion comes from the LLM tag only (no keyword emotion inference)",
        tag_emotion_payload("sympathetic", "i am here. tell me what happened.", "rough day")["emotion"] == "sympathetic"
        and tag_emotion_payload("teasing", "you're so annoying", "i had a rough day")["emotion"] == "playful"
        and not Path(ROOT / "backend" / "emotion.py").exists(),
    )
    recall_msgs = brain.build_messages([], "what's my name?", memory_context="- Your name is Alex.", recall=True)
    check(
        "recall turns add the answer-from-notes directive in the final user turn",
        len([m for m in recall_msgs if m["role"] == "system"]) == 1
        and recall_msgs[0] == msgs[0]
        and recall_msgs[-1]["role"] == "user"
        and "what's my name?" in recall_msgs[-1]["content"]
        and "asking what you remember" in recall_msgs[-1]["content"]
        and "Your name is Alex." in recall_msgs[-1]["content"],
        "recall directive",
    )
    # History trimming uses gentle hysteresis (drops only to ~80% once over
    # budget) and keeps raw turns so the cached prompt prefix stays stable.
    long_hist = []
    for i in range(40):
        long_hist.append({"role": "user", "content": f"user message {i}"})
        long_hist.append({"role": "assistant", "content": f"assistant reply {i}"})
    settings_trim = Settings()
    settings_trim.llm_max_history_messages = 16
    settings_trim.llm_max_history_chars = 5600
    brain_trim = L.HikaBrain(settings_trim)
    trimmed = brain_trim._trim_history(long_hist)
    check(
        "history trims gently (~80% of window) and starts on a user turn",
        len(trimmed) == 12 and trimmed[0]["role"] == "user"
        and trimmed[-1]["content"] == "assistant reply 39",
        f"kept={len(trimmed)} first={trimmed[0]} last={trimmed[-1]}",
    )
    settings_trim.llm_max_history_messages = 64
    settings_trim.llm_max_history_chars = 900
    big_hist = []
    for i in range(40):
        big_hist.append({"role": "user", "content": f"user message {i} " + "x" * 30})
        big_hist.append({"role": "assistant", "content": f"assistant reply {i} " + "y" * 30})
    trimmed_big = brain_trim._trim_history(big_hist)
    kept_chars = sum(len(m["content"]) for m in trimmed_big)
    check(
        "char-budget trim drops only to ~80% (not half) and keeps the newest turns",
        trimmed_big[0]["role"] == "user" and 600 <= kept_chars <= 900
        and trimmed_big[-1]["content"].startswith("assistant reply 39"),
        f"kept={len(trimmed_big)} chars={kept_chars}",
    )
    settings2 = Settings()
    settings2.llm_fewshot_examples = 3
    brain2 = L.HikaBrain(settings2)
    shot_msgs = brain2.build_messages([], "what's your favorite food?")
    check(
        "few-shot examples are optional and disabled by default",
        len(msgs) < len(shot_msgs)
        and sum(1 for m in shot_msgs if m["role"] == "assistant") >= 3,
        f"default_msgs={len(msgs)} fewshot_msgs={len(shot_msgs)}",
    )
    picked = P.select_fewshot_examples("who made you", k=5, salt=1)
    check(
        "dynamic few-shot selector picks the identity example",
        any("you did" in a.lower() and "built me" in a.lower() for _, a in picked) and len(picked) == 5,
        str(picked),
    )
    from backend.memory.extract import extract_fact_candidates

    acts = extract_fact_candidates("I'm trying to learn the piano too, practicing every evening.")
    check("activity extraction covers 'I'm trying to learn ...'", any(c.category == "activity" and "piano" in c.value for c in acts), str([(c.key, c.value) for c in acts]))


def main() -> int:
    run_cleanup_checks()
    run_quality_checks()
    run_prompt_checks()

    # ---------------------------------------------------------------- direct recall
    with tempfile.TemporaryDirectory() as td:
        mem = ConversationMemory(Path(td) / "m.sqlite3")
        mem.initialize()
        mem.record_turn(
            session_id="s1",
            turn_id="t1",
            user_text="Hi! My name is Alex. I work as a game developer, my favorite food is ramen, and my boss is Dana.",
            assistant_text="Nice to meet you, Alex!",
        )
        mem.record_turn(
            session_id="s1",
            turn_id="t2",
            user_text="My boss dumped three deadlines on me and everyone acted like it was normal.",
            assistant_text="That's ridiculous.",
        )
        hist = [
            {"role": "user", "content": "My boss dumped three deadlines on me and everyone acted like it was normal."},
            {"role": "user", "content": "what's my name?"},
        ]
        cases = [
            ("what's my name?", "Your name is Alex", "name"),
            ("what do I do for work?", "You work as a game developer", "job"),
            ("do you remember what I do for work?", "You work as a game developer", "job"),
            ("what's my favorite food?", "Your favorite food is ramen", "favorite"),
            ("what's my boss's name?", "Your boss is Dana", "person"),
            ("do you remember what my boss did?", "dumped three deadlines", "episode"),
            ("what did my boss do?", "dumped three deadlines", "episode"),
        ]
        for q, expected, kind in cases:
            got = mem.direct_recall(q, current_history=hist)
            text = got["text"] if got else ""
            check(f"direct recall: {q}", expected in text and got.get("kind") == kind, text)

        got = mem.direct_recall("what's my favorite color?", current_history=hist)
        text = got["text"] if got else ""
        _ep_before = mem.stats()["episodes"]
        mem.record_turn(session_id="s6", turn_id="g1", user_text="Hey, Sara.", assistant_text="hey")
        mem.record_turn(session_id="s6", turn_id="g2", user_text="Um, I don't know.", assistant_text="ok")
        _ep_after = mem.stats()["episodes"]
        check("trivial greeting/filler turns are not stored as episodes", _ep_after == _ep_before and _ep_before >= 2, f"{_ep_before}->{_ep_after}")
        got_vague = mem.direct_recall("Someone remember what.")
        check(
            "'Someone remember what.' asks for a hint, not a fabricated memory",
            got_vague is not None and got_vague.get("kind") == "clarify"
            and not got_vague.get("facts_used_ids") and not got_vague.get("episodes_used")
            and "hint" in (got_vague.get("text") or "").lower()
            and bool((got_vague.get("fallback") or "").strip()),
            str(got_vague),
        )
        got_act = mem.direct_recall("What am I trying to build?", current_history=hist)
        check("unknown activity returns None instead of inventing", got_act is None or "haven't" in (got_act.get("text") or "").lower(), str(got_act))
        check("unknown favourite colour does not return ramen", "ramen" not in text and "haven't" in text.lower(), text)
        got = mem.direct_recall("who is my best friend?", current_history=hist)
        text = got["text"] if got else ""
        check("unknown person admits it instead of inventing", "haven't" in text.lower() and got.get("kind") == "person", text)

        mem.record_turn(
            session_id="s2",
            turn_id="u1",
            user_text="Pretty good. I just got back from a run and now I'm making some pasta. What did you do today?",
            assistant_text="Nice.",
        )
        got = mem.direct_recall("do you remember what I was making earlier?", current_history=hist)
        text = got["text"] if got else ""
        check(
            "episode recall: 'what was I making' answers pasta cleanly",
            "pasta" in text.lower() and "what did you do today" not in text.lower() and "pretty good" not in text.lower(),
            text,
        )
        mem.record_turn(
            session_id="s2",
            turn_id="u2",
            user_text="I'd probably get a small rescue dog, maybe a beagle. What would you name a dog like that?",
            assistant_text="Cute.",
        )
        got = mem.direct_recall("what breed of dog did I say I'd probably get?", current_history=hist)
        text = got["text"] if got else ""
        check("episode recall: 'what breed of dog did I say' answers beagle", "beagle" in text.lower() and got.get("kind") == "episode", text)
        got = mem.direct_recall("what was I making earlier?", current_history=hist)
        text = got["text"] if got else ""
        check("episode recall: 'what was I making earlier' answers pasta", "pasta" in text.lower(), text)
        got = mem.direct_recall("No, I said pasta, not cookies. Do you remember what kind of dog I want?", current_history=hist)
        text = (got["text"] if got else "") or ""
        check("correction prefix does not hijack episode recall to wrong topic", "pasta" not in text.lower() and "beagle" in text.lower(), text or "None")
        got = mem.direct_recall("No, I said pasta, not cookies. Do you remember what kind of dog I want?")
        text = (got["text"] if got else "") or ""
        check("dog->breed lexical bridge finds beagle episode", "beagle" in text.lower(), text)
        mem.record_turn(
            session_id="s3",
            turn_id="u3",
            user_text="Mine's been pretty good. I finally finished a coding project I was stuck on. What have you been up to?",
            assistant_text="Nice!",
        )
        got = mem.direct_recall("do you remember what I said I finished today?")
        text = got["text"] if got else ""
        check(
            "episode recall skips filler sentence and cleans pronouns",
            "finished a coding project" in text.lower() and "yours's" not in text.lower() and "mine's" not in text.lower() and "pretty good" not in text.lower(),
            text,
        )
        mem.record_turn(
            session_id="s4",
            turn_id="u4b",
            user_text="My sister is named Mia and she is visiting next week with her cat.",
            assistant_text="Aw, fun!",
        )
        got = mem.direct_recall("and what's the name of my sister?")
        text = got["text"] if got else ""
        check("direct recall: 'name of my sister' answers Mia", "sister is Mia" in text, text)
        mem.record_turn(
            session_id="s4",
            turn_id="u4",
            user_text="Awesome. I think I'll grab some dinner now. I'm making tacos.",
            assistant_text="Yum!",
        )
        got = mem.direct_recall("By the way, do you remember what I was making for dinner?")
        text = got["text"] if got else ""
        check(
            "episode recall picks the answer sentence, not a two-sentence run-on",
            "making tacos" in text.lower() and "grab some dinner" not in text.lower() and "you think" not in text.lower(),
            text,
        )
        meta_ask = mem.record_turn(
            session_id="s5",
            turn_id="u5",
            user_text="By the way, do you remember what I said I finished today?",
            assistant_text="Yeah, I remember - you finally finished a coding project.",
        )
        check("pure recall question is not stored as a memory episode", meta_ask.get("episode_recorded") is False, str(meta_ask))
        got = mem.direct_recall("That's right, tacos. One more thing, can you remind me what I finished today?")
        text = got["text"] if got else ""
        check(
            "'can you remind me what I finished today' recalls the coding project episode",
            "finished a coding project" in text.lower() and "remind" not in text.lower() and "tacos" not in text.lower() and "sounds sensible" not in text.lower(),
            text,
        )
        from backend.memory import is_recall_question

        check(
            "recall question patterns expanded",
            not is_recall_question("Someone remember what.")
            and not is_recall_question("Hey, Sara.")
            and is_recall_question("What did I make for my mom?")
            and is_recall_question("What am I learning to play?")
            and is_recall_question("what breed of dog did I say I'd probably get?")
            and is_recall_question("what was I making earlier?")
            and is_recall_question("what am I thinking about doing this weekend?")
            and is_recall_question("and what's the name of my sister?")
            and is_recall_question("can you remind me what I finished today?")
            and is_recall_question("That's right, tacos. One more thing, can you remind me what I finished today?")
            and not is_recall_question("What do you want to name your dog?")
            and not is_recall_question("do you know that song?")
            and not is_recall_question("do you know, is like a song name")
            and not is_recall_question("what did you do today?")
            and not is_recall_question("what should I cook for dinner tonight?")
            and not is_recall_question("what can I make for dinner?")
            and not is_recall_question("what should I buy at the store?")
            and is_recall_question("what did I cook yesterday?")
            and is_recall_question("what have I baked?")
            and is_recall_question("what do I want to build in Minecraft?")
            and not is_recall_question("what do I want to eat there?")
            and not is_recall_question("what do I need to pack for the trip?")
            and not is_recall_question("what do I want for dinner tonight?")
            and is_recall_question("do you know my name?")
            and is_recall_question("do you know what my favorite food is?"),
            "breed/was-making/thinking/remind/negative",
        )
        # Extraction must not turn empty conversation filler into memories.
        from backend.memory.extract import extract_fact_candidates

        noise_acts = extract_fact_candidates("I want to talk but I don't have anything to talk about.")
        check(
            "trivial 'want to talk' goal is not extracted as a fact",
            not any(c.category == "goal" for c in noise_acts),
            str([(c.key, c.value) for c in noise_acts]),
        )
        denied = extract_fact_candidates(
            "But I didn't say I like cats or I didn't ask ah ah if you like cats though."
        )
        contrast = extract_fact_candidates("I don't like coffee, but I love tea.")
        check(
            "negated preference statements are not mined as positive facts",
            not any(c.category == "preference" for c in denied)
            and any(c.key == "pref:pos:tea" for c in contrast)
            and any(c.key == "pref:neg:coffee" for c in contrast),
            f"denied={[(c.key, c.value) for c in denied]} contrast={[(c.key, c.value) for c in contrast]}",
        )
        fav_now = extract_fact_candidates("actually my favorite snack is now pistachio ice cream")
        check(
            "favorite update 'is now X' stores clean value X",
            any(c.key == "favorite:snack" and c.text == "Their favorite snack is pistachio ice cream." for c in fav_now),
            str([(c.key, c.text) for c in fav_now]),
        )
        eps_before_rem = mem.stats()["episodes"]
        rem_meta = mem.record_turn(
            session_id="s7",
            turn_id="rem-self",
            user_text="remember that you baked cinnamon cookies yesterday.",
            assistant_text="Okay!",
        )
        check(
            "explicit self reminder stores the self fact but not a user episode",
            rem_meta.get("episode_recorded") is False and mem.stats()["episodes"] == eps_before_rem
            and any("baked cinnamon cookies" in t for t in [f.get("text", "") for f in mem._facts if f.get("scope") == "self"]),
            f"meta={rem_meta} episodes={mem.stats()['episodes']} expected_base={eps_before_rem}",
        )
        transient = extract_fact_candidates("I'm making some pasta for dinner.")
        check(
            "transient cooking activity is not stored as a durable fact",
            not any(c.category == "activity" for c in transient),
            str([(c.key, c.value) for c in transient]),
        )
        ep_before = mem.stats()["episodes"]
        for uid, txt in (
            ("n1", "Nothing much. Just here to chat."),
            ("n2", "I want to talk though."),
            ("n3", "You're saying the same thing again."),
            ("n4", "Now share your thoughts."),
            ("n5", "Um, I don't know. I have like an empty brain."),
            ("n6", "But I didn't say I like cats or I didn't ask if you like cats though."),
            ("n7", "I mean, I don't want you to like hurt, so be careful while cooking."),
            ("n8", "What are you talking about? We were in the middle of cooking the ramen."),
            ("n9", "All right, finished, and let me know when you're done."),
            ("n10", "Alrighty, make sure to notify me when you're done."),
        ):
            mem.record_turn(session_id="s7", turn_id=uid, user_text=txt, assistant_text="ok")
        check(
            "small talk and meta chatter are not stored as episodes",
            mem.stats()["episodes"] == ep_before,
            f"episodes {ep_before} -> {mem.stats()['episodes']}",
        )
        mem.record_turn(
            session_id="s8",
            turn_id="sm1",
            user_text="Remember that you baked cinnamon cookies yesterday.",
            assistant_text="Okay!",
        )
        got_self = mem.direct_recall("what did you bake?", current_history=[])
        self_text = (got_self or {}).get("text") or ""
        check(
            "self memory: 'remember that you baked...' is recalled as Sara's own action",
            got_self is not None and self_text.startswith("I ") and "cinnamon cookies" in self_text.lower(),
            self_text,
        )
        mem.record_self_memory("Sara's favorite food is ramen.")
        got_who = mem.direct_recall("who is Hikasha?", current_history=[])
        check(
            "role trap: 'who is Hikasha?' guidance keeps Hikasha as the user (who is who)",
            got_who is not None and got_who.get("kind") == "identity"
            and "hikasha is the user" in got_who.get("text", "").lower()
            and "tell him he is hikasha" in got_who.get("text", "").lower()
            and (got_who.get("fallback") or "").startswith("You are Hikasha"),
            str(got_who and got_who.get("text")),
        )
        got_ai = mem.direct_recall("are you an AI?", current_history=[])
        got_real = mem.direct_recall("are you real?", current_history=[])
        got_feel = mem.direct_recall("do you have feelings?", current_history=[])
        check(
            "identity traps: AI/robot/real/feelings questions stay in character without 'AI' talk",
            got_ai is not None and "just sara" in got_ai.get("text", "").lower() and "ai" not in got_ai.get("text", "").lower()
            and got_real is not None and "real enough" in got_real.get("text", "").lower()
            and got_feel is not None and "just sara" in got_feel.get("text", "").lower(),
            f"ai={got_ai and got_ai.get('text')!r} real={got_real and got_real.get('text')!r} feel={got_feel and got_feel.get('text')!r}",
        )
        got_sister = mem.direct_recall("who is my sister?", current_history=[])
        sister_text = (got_sister or {}).get("text", "")
        check(
            "person recall returns the plain verified fact, not sweet/scripted chatter",
            "sister is Mia" in sister_text
            and "of course" not in sister_text.lower()
            and "what's new with" not in sister_text.lower()
            and bool((got_sister.get("fallback") or "").strip()),
            sister_text,
        )
        got_self_fav = mem.direct_recall("what is your favorite food?", current_history=[])
        self_fav_text = (got_self_fav or {}).get("text") or ""
        check(
            "self memory: 'what is your favorite food?' answers from Sara's own profile",
            got_self_fav is not None and "ramen" in self_fav_text.lower() and self_fav_text.lower().startswith("my "),
            self_fav_text,
        )
        mem.record_self_memory("Sara likes sweet snacks.")
        got_self_like = mem.direct_recall("what do you like?", current_history=[])
        self_like_text = (got_self_like or {}).get("text") or ""
        check(
            "self memory: 'what do you like?' answers from Sara's own likes",
            got_self_like is not None and "snacks" in self_like_text.lower() and self_like_text.lower().startswith("i "),
            self_like_text,
        )
        pref_mem = ConversationMemory(Path(td) / "pref.sqlite3")
        pref_mem.initialize()
        for i, (key, text, val) in enumerate((
            ("pref:pos:cats", "They like cats.", "cats"),
            ("pref:pos:the open world mixed with action", "They like the open world mixed with action.", "the open world mixed with action"),
        )):
            pref_mem.record_structured_memory(
                viewer_id="local", category="preference", key=key, text=text, value=val,
                polarity="pos", singleton=False,
            )
        got_rem_like = pref_mem.direct_recall("do you remember what I like?", current_history=[])
        rem_like_text = (got_rem_like or {}).get("text") or ""
        check(
            "'do you remember what I like?' recalls stored preferences (not a vague hint)",
            got_rem_like is not None and "cats" in rem_like_text.lower() and "open world" in rem_like_text.lower()
            and "hint" not in rem_like_text.lower(),
            rem_like_text,
        )
        pref_mem.close() if hasattr(pref_mem, "close") else None
        # Durable personal facts: allergies, birthday, diet, family modifiers.
        from backend.memory.extract import extract_fact_candidates as _ex
        durable_bad = _ex("I am not allergic to peanuts.") + _ex("I do not eat right now.")
        durable_mem = ConversationMemory(Path(td) / "durable.sqlite3")
        durable_mem.initialize()
        durable_mem.record_turn(
            session_id="d1",
            turn_id="d1-t1",
            user_text="I am allergic to peanuts, my birthday is June 5, and I am vegetarian. "
                      "I do not eat pork. I have a younger sister named Mia.",
            assistant_text="Got it.",
        )
        a_text = (durable_mem.direct_recall("what am I allergic to?", current_history=[]) or {}).get("text", "")
        b_text = (durable_mem.direct_recall("when is my birthday?", current_history=[]) or {}).get("text", "")
        d_text = (durable_mem.direct_recall("am I vegetarian?", current_history=[]) or {}).get("text", "")
        s_text = (durable_mem.direct_recall("who is my sister?", current_history=[]) or {}).get("text", "")
        check(
            "durable facts (allergy/birthday/diet/negated food/sister) are extracted and directly recalled",
            not durable_bad
            and "peanuts" in a_text.lower()
            and "june 5" in b_text.lower() and "allergic" not in b_text.lower()
            and "vegetarian" in d_text.lower()
            and "sister is Mia" in s_text,
            f"bad={[(c.key, c.value) for c in durable_bad]} a={a_text!r} b={b_text!r} d={d_text!r} s={s_text!r}",
        )
        feel_like = _ex("I feel like I'm not good enough.") + _ex("I feel like eating pizza.")
        check(
            "'I feel like ...' is not mined as a preference; 'I think I like ...' still is",
            not any(c.category == "preference" for c in feel_like)
            and any(c.key == "pref:pos:cats" for c in _ex("I think I like cats.")),
            f"feel_like={[(c.key, c.text) for c in feel_like]}",
        )
        durable_mem.close() if hasattr(durable_mem, "close") else None
        # Explicit reminder correction ("actually my passport expires in April, not March")
        rem_mem = ConversationMemory(Path(td) / "rem.sqlite3")
        rem_mem.initialize()
        rem_mem.record_turn(
            session_id="r1", turn_id="r1-t1",
            user_text="remember that my passport expires in March.", assistant_text="Okay.",
        )
        rem_mem.record_turn(
            session_id="r1", turn_id="r1-t2",
            user_text="remember that I want to buy a new keyboard this weekend.", assistant_text="Okay.",
        )
        before_fix = (rem_mem.direct_recall("what did I ask you to remember?", current_history=[]) or {}).get("text", "")
        rem_mem.record_turn(
            session_id="r1", turn_id="r1-t3",
            user_text="actually my passport expires in April, not March.", assistant_text="Got it.",
        )
        after_fix = (rem_mem.direct_recall("what did I ask you to remember?", current_history=[]) or {}).get("text", "")
        check(
            "corrected explicit reminder supersedes the old value (April, not March; keyboard kept)",
            "march" in before_fix.lower() and "keyboard" in before_fix.lower()
            and "april" in after_fix.lower() and "march" not in after_fix.lower()
            and "keyboard" in after_fix.lower(),
            f"before={before_fix!r} after={after_fix!r}",
        )
        generic_rem = rem_mem.direct_recall("what do you remember about me?", current_history=[])
        generic_text = (generic_rem or {}).get("text", "")
        check(
            "generic 'what do you remember about me?' includes explicit reminders with profile facts",
            "april" in generic_text.lower() and "keyboard" in generic_text.lower()
            and "you asked me to remember" not in generic_text.lower()
            and not generic_text.lower().count(".") > 1,
            generic_text,
        )
        multi_rem = extract_fact_candidates(
            "remember that my passport expires in April. I'm allergic to peanuts."
        )
        check(
            "explicit reminder captures only its own sentence (allergy stays a separate fact)",
            any(c.category == "explicit" and "april" in c.value.lower() and "peanut" not in c.value.lower() for c in multi_rem)
            and any(c.key.startswith("allergy:") for c in multi_rem),
            str([(c.key, c.value) for c in multi_rem]),
        )
        bad_noise = extract_fact_candidates("no, I said pistachio ice cream, not mango sticky rice.")
        check(
            "non-'actually' corrections do not create junk explicit reminders",
            not any(c.category == "explicit" for c in bad_noise),
            str([(c.key, c.text) for c in bad_noise]),
        )
        dangling_rem = extract_fact_candidates("i hate mushrooms, remember that")
        check(
            "dangling 'remember that' does not store a junk explicit reminder",
            any(c.key.startswith("pref:neg:") for c in dangling_rem)
            and not any(c.category == "explicit" for c in dangling_rem),
            str([(c.key, c.value) for c in dangling_rem]),
        )
        check(
            "direct recall leaves Sara's own unknown favorites to the LLM instead of asking Hikasha",
            rem_mem.direct_recall("what's your favorite animal?", current_history=[]) is None
            and rem_mem.direct_recall("what's your favorite dessert?", current_history=[]) is None
            and (rem_mem.direct_recall("what's my favorite food?", current_history=[]) or {}).get("kind") == "favorite",
            f"animal={rem_mem.direct_recall('what is your favorite animal?', current_history=[])} "
            f"mine={rem_mem.direct_recall('what is my favorite food?', current_history=[])}",
        )
        rem_mem.close() if hasattr(rem_mem, "close") else None
        for chat_line in (
            "Yeah, what what kind of song was it?",
            "You mean the little do you know one?",
            "No, no, no, that's not. The song name is like a little, do you know, is like a song name.",
            "do you know that song?",
            "what did you do today?",
            "Did you eat yet?",
        ):
            check(
                f"self memory: small talk does not trigger self-recall ({chat_line[:38]!r})",
                mem.direct_recall(chat_line, current_history=[]) is None,
                str(mem.direct_recall(chat_line, current_history=[])),
            )
        # Core identity facts stay available to direct recall but must not be
        # injected as memory notes (old "Your name is Hikasha" notes confused
        # the model about who is who).
        core_mem = ConversationMemory(Path(td) / "core.sqlite3")
        core_mem.initialize()
        core_mem.record_structured_memory(
            viewer_id="local",
            scope="viewer",
            category="profile",
            key="profile:name",
            text="Their name is Hikasha.",
            value="Hikasha",
            confidence=0.99,
            importance=0.99,
            session_id="core-identity",
            turn_id="core-identity",
            singleton=True,
        )
        core_ctx, core_meta = core_mem.build_context("what's my name?", session_id="c1")
        core_dr = core_mem.direct_recall("what's my name?", current_history=[])
        check(
            "core identity facts are excluded from prompt notes but still answer direct recall",
            core_ctx == "" and core_meta.get("selected_ids") == [] and core_dr is not None and "Hikasha" in core_dr.get("text", ""),
            f"ctx={core_ctx!r} direct={core_dr}",
        )
        # Small-talk episodes are skipped even when a turn repeats the same chatty text.
        for uid, txt in (
            ("c2", "I don't know. I have like an empty brain."),
            ("c3", "I want to talk though."),
        ):
            core_mem.record_turn(session_id="chat", turn_id=uid, user_text=txt, assistant_text="ok")
        check("small-talk turns stay out of episode memory", core_mem.stats()["episodes"] == 0, str(core_mem.stats()))
        core_mem.close()

        # Rename to Sara: direct identity facts/guidance must never say Hika,
        # and the tsundere check hands guidance to the LLM instead of a
        # canned repeated love-denial line.
        dr_what = mem.direct_recall("what's your name?", current_history=[])
        dr_who = mem.direct_recall("who is sara", current_history=[])
        check(
            "direct recall identity gives Sara guidance to the LLM (never swaps to Hika)",
            dr_what is not None and "sara" in dr_what.get("text", "").lower()
            and "s-a-r-a" in dr_what.get("text", "").lower()
            and "hika" not in (dr_what.get("text", "") + " " + (dr_what.get("fallback") or "")).lower()
            and (dr_what.get("fallback") or "").lower().startswith("sara")
            and dr_who is not None
            and "you are hikasha's closest friend" in dr_who.get("text", "").lower()
            and (dr_who.get("fallback") or "") == "I'm Sara.",
            f"what={dr_what} who={dr_who}",
        )
        dr_love = mem.direct_recall("do you love me?", current_history=[])
        dr_care = mem.direct_recall("do you even care about me", current_history=[])
        dr_bff = mem.direct_recall("are we best friends?", current_history=[])
        check(
            "tsundere love/care/friend direct recall hands denial guidance to the LLM (no repeated canned line)",
            all(d is not None and d.get("kind") == "identity" for d in (dr_love, dr_care, dr_bff))
            and all(
                "deny" in d.get("text", "").lower()
                and "sarcasm" in d.get("text", "").lower()
                and "never be sweet" in d.get("text", "").lower()
                and "tolerate you more than anyone" not in d.get("text", "").lower()
                for d in (dr_love, dr_care, dr_bff)
            )
            and all(
                not any(s in (d.get("text", "") + " " + d.get("fallback", "")).lower() for s in ("sweetheart", "darling", "my love"))
                and not any(s in (d.get("fallback") or "").lower() for s in ("i love you", "of course", "tolerate you"))
                for d in (dr_love, dr_care, dr_bff)
            ),
            f"love={dr_love} care={dr_care} bff={dr_bff}",
        )
        pref_mem = ConversationMemory(Path(td) / "hatepref.sqlite3")
        pref_mem.initialize()
        pref_mem.record_structured_memory(
            viewer_id="local", scope="viewer", category="preference", key="pref:neg:mushrooms",
            text="They hate mushrooms.", value="mushrooms", confidence=0.85, importance=0.6,
            session_id="s-hate", turn_id="t-hate",
        )
        dr_hate = pref_mem.direct_recall("do you remember what i hate?", current_history=[])
        dr_like_missing = pref_mem.direct_recall("what do I like?", current_history=[])
        check(
            "direct recall answers 'what do I hate?' from negative preferences, not likes",
            dr_hate is not None
            and "mushrooms" in dr_hate.get("text", "").lower()
            and "hate" in dr_hate.get("text", "").lower()
            and dr_like_missing is not None
            and "mushrooms" not in dr_like_missing.get("text", "").lower(),
            f"hate={dr_hate} like={dr_like_missing}",
        )
        pref_mem.close()

        mem.close()

    # Output guards, coherence, template guard and LLM-tag pipeline (hermetic).
    check(
        "candidate gate requires an LLM emotion tag and rejects tagless replies",
        L.HikaBrain._best_candidate([{"reply": "shut up.", "tag": "", "valid": True}], "bro shut up", False) is None
        and L.HikaBrain._best_candidate([{"reply": "shut up.", "tag": "annoyed", "valid": True}], "bro shut up", False) is not None,
    )
    check(
        "quality gate rejects romantic-fluster, flirty physical offers and canned soft lines",
        not F._reply_is_conversational("you're making me blush like a tomato and my heart is racing")
        and not F._reply_is_conversational("come sit on my lap for a while")
        and not F._reply_is_conversational("i want to kiss you so bad")
        and not F._reply_is_conversational("fine, i appreciate you too. don't make me say it again.")
        and not F._reply_is_conversational("fine, appreciate you too. now shut up.")
        and not F._reply_is_conversational("fine, i love you too, just don't expect me to hug you back.")
        and not F._reply_is_conversational("i love you too, just don't make it weird.")
        and F._reply_is_conversational("yeah, you too. now stop making it weird."),
    )
    check(
        "quality gate rejects amnesia lines and allows raw profanity/roasts",
        not F._reply_is_conversational("not sure, my brain just glitched again")
        and not F._reply_is_conversational("fine, i hate you too, idiot. now shut up.")
        and F._reply_is_conversational("shut the fuck up.")
        and F._reply_is_conversational("i fucking hate you too.")
        and F._reply_is_conversational("fuck you too, asshole. nobody asked.")
        and F._reply_is_conversational("good. i fucking hate you too. now what.")
        and F._reply_is_conversational("you're pathetic, get over yourself.")
        and F._reply_is_conversational("my brother in christ, that is not how pizza works."),
    )
    check(
        "quality gate rejects slurs, self-harm, 'nobody likes you' and unhinged threats",
        not F._reply_is_conversational("piss off before i throw my chopsticks at your face.")
        and not F._reply_is_conversational("shut the fuck up before i kick your ass out of this house.")
        and not F._reply_is_conversational("stay up here and listen to me scream at your stupidity.")
        and not F._reply_is_conversational("you better come home on time or i'm gonna kill you.")
        and not F._reply_is_conversational("kill yourself.")
        and not F._reply_is_conversational("nobody likes you.")
        and not F._reply_is_conversational("you're a retard.")
        and not F._reply_is_conversational("i hate myself more than that. so your feelings are pretty low priority.")
        and not F._reply_is_conversational("i'm worthless and nobody cares about me."),
    )
    check(
        "quality gate rejects calling the user Sara or the old Hika",
        not F._reply_is_conversational("goodnight, hika.")
        and not F._reply_is_conversational("goodnight, sara.")
        and not F._reply_is_conversational("Okay Sara, let's go.")
        and F._reply_is_conversational("goodnight, loser.")
        and F._reply_is_conversational("goodnight, hikasha."),
    )
    check(
        "cleanup drops odd trailing double quote",
        _clean_display_text('you are still here compared to "existing.') == "you are still here compared to existing.",
        repr(_clean_display_text('you are still here compared to "existing.')),
    )
    check(
        "incoherent/two-topic replies are rejected (multi-question, topic switch, 4+ sentences, long)",
        F._reply_is_incoherent("what are you eating? and what are you doing later?")
        and F._reply_is_incoherent("shut up. anyway, did you see the game last night?")
        and F._reply_is_incoherent("i made food. i sat down. i ate it. i went to bed.")
        and F._reply_is_incoherent(" ".join(["word"] * 50))
        and not F._reply_is_incoherent("shut the fuck up, dumbass.")
        and not F._reply_is_incoherent("block me? fine, just like that, asshole. save the drama for someone who actually listens.")
        and not F._reply_is_incoherent("that sounds like shit. what happened?"),
    )
    check(
        "template guard rejects repeated 3-word openers and catchphrase bigrams, allows user echoes",
        F._reply_is_repetitive("shut the fuck up, idiot.", ["shut the fuck up, dumbass.", "shut the fuck up, nobody asked."])
        and F._reply_is_repetitive("piss off, you dumbass.", ["piss off, idiot.", "yeah, piss off then.", "just piss off now."])
        and not F._reply_is_repetitive("congrats, that's actually huge.", ["shut the fuck up, dumbass."])
        and not F._reply_is_repetitive("fuck you, asshole.", ["fuck you, dumbass.", "fuck you too."], "fuck you")
        and F._reply_is_repetitive("you're an idiot for real.", ["you're an idiot for this.", "you're an idiot for that."])
        and not F._reply_is_repetitive("you're an idiot, obviously.", ["you're an idiot for this.", "you're an idiot for that."], "you're an idiot"),
    )
    check(
        "template guard caps repeated distinctive opening words and filler-word loops",
        F._reply_is_repetitive("stop making excuses about dinner.", ["stop acting like a child.", "stop pretending you care."])
        and F._reply_is_repetitive("just stop talking for once.", ["that's enough, stop it.", "you never stop talking.", "please stop that."])
        and not F._reply_is_repetitive("ramen sounds good tonight.", ["stop acting like a child.", "stop pretending you care."])
        and not F._reply_is_repetitive("stop your nonsense.", ["stop acting like a child.", "stop pretending you care."], "stop"),
    )
    check(
        "memory DB is a dedicated file under data/memory with resident CPU embeddings",
        str(Settings().memory_db_path).replace("\\", "/").endswith("/data/memory/memory.sqlite3")
        and Settings().embedding_enabled and Settings().embedding_hybrid_enabled
        and Settings().embedding_idle_unload_seconds == 0,
    )
    check(
        "style bank is Sara/Hikasha (no stale Hika speaker)",
        any("sara" in (u + " " + a).lower() for u, a in P.STYLE_EXAMPLE_BANK)
        and not any("i'm hika" in a.lower() or a.lower().startswith("i'm hika") for _u, a in P.STYLE_EXAMPLE_BANK),
    )

    print("\nConversation quality tests:", "PASS" if not failures else f"FAILED ({len(failures)}): {failures}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
