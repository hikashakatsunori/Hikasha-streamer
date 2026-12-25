"""Output validation and coherence checks for Sara.

This module no longer contains predefined reply templates, fallback pools or
rule-based mood detection.  The LLM decides its own replies, reads Hikasha's
tone itself and emits its own leading ``[emotion]`` tag.  Everything here is
only a lightweight safety/quality gate: reject genuinely unusable output
(empty, assistant boilerplate, role confusion, hard-limit abuse, incoherent or
repetitive replies) and ask the LLM to try again with a short generic hint.
"""
from __future__ import annotations

import difflib
import re
from typing import Dict, List, Set

_NORMALIZE_RE = re.compile(r"[^a-z0-9 ]+")
_SENTENCE_SPLIT_RE = re.compile(r"[^.!?]+[.!?]+|[^.!?]+$")

_ASSISTANT_SPEAK_RE = re.compile(
    r"\b(?:as an ai|ai language model|language model|how (?:can|may) i (?:help|assist)|"
    r"is there anything else|i'?m here to help|glad i could help|feel free to ask|"
    r"(?:i'?ll|let me|i will|i'?m going to)\s+(?:update|save|store|record|log)\s+(?:that\s+|this\s+)?(?:in|to)\s+my\s+memory|"
    r"update my memory)\b",
    re.IGNORECASE,
)
_HIKASHA_THIRD_PERSON_RE = re.compile(
    r"\bhikasha\b(?!'s\s+(?:best|closest)\b)(?!\s*[,!?.]|\s*$|\s+-\s)|"
    r"\b(?:about|with|for|of|to|at|on|from)\s+hikasha\b",
    re.IGNORECASE,
)
_ROLE_SWAP_RE = re.compile(
    r"\b(?:i (?:built|created|made|programmed|developed) you|"
    r"i(?:'m| am) (?:still |just )?(?:you|hikasha)\b(?!'s)|i(?:'m| am) not (?:sara|hika)\b|"
    r"you(?:'re| are) (?:sara|hika)\b|i(?:'m| am) (?:an? )?(?:ai|language model|chatbot|assistant))\b",
    re.IGNORECASE,
)
# Sara calling the user "Sara" (her own name) or the old "Hika". Self-introductions
# like "I'm Sara, your best friend" are fine; vocatives/direct address are not.
_CALLS_USER_NAME_RE = re.compile(
    r"(?:^|[.!?]\s+)(?:sara|hika)\s*[?!,.:]|"
    r"[,;]\s*(?:sara|hika)\s*(?:[.!?,;:]|$)|"
    r"\b(?:okay|ok|yes|yeah|yep|no|nah|hey|hi|hello|thanks|thank you|sorry|welcome|"
    r"goodnight|good night|night|morning|alright|sure|well|aw|oh|right|please)\s*,?\s+(?:sara|hika)\b",
    re.IGNORECASE,
)
# Sara is his closest friend, not his girlfriend: reject romantic pet names.
# ("honey tea" / "milk and honey" are food and stay allowed.)
_PET_NAME_RE = re.compile(
    r"\b(?:my love|my darling|my sweetheart|my dear|sweetheart|darling|dearie|babe|sweetie|sweetums|honeybun|honey pie)\b",
    re.IGNORECASE,
)
# Sara talking about herself in the third person ("Sara just felt happy too!").
# Self-introductions ("I'm Sara, your friend") are fine; "Sara is/feels/..." is not.
_THIRD_PERSON_SELF_RE = re.compile(
    r"\b(?:sara|hika)\s+(?:just\s+|also\s+|really\s+|actually\s+|kind\s+of\s+|kinda\s+|a\s+little\s+)?"
    r"(?:felt|feels?|thinks?|thought|wants?|wanted|likes?|loves?|loved|hopes?|hoped|tries?|tried|"
    r"knows?|knew|remembers?|remembered|is|was|has|had|can|could|will|would|does|did|"
    r"doesn'?t|didn'?t|isn'?t|wasn'?t)\b",
    re.IGNORECASE,
)
_SELF_PITY_RE = re.compile(
    r"\b(?:i(?:'m| am) (?:so |really |kind of |just |a bit )?(?:lonely|all alone|sad and alone)|"
    r"i(?:'m| am)?\s+(?:so |really |kind of |just |a bit )?(?:feeling|feel|felt)\s+(?:so |really |kind of )?lonely|"
    r"it makes me (?:feel|feeling|felt) (?:so |really |kind of )?lonely|"
    r"i have no friends|i don't have (?:any )?friends|"
    r"i have nobody|i have no one|i(?:'m| am) not real|i(?:'m| am) not a real person|"
    r"i don't have feelings|i can't feel(?: anything)?|i(?:'m| am) just (?:a bot|a program|a computer|an ai|fake)|"
    r"i hate myself|i(?:'m| am) (?:worthless|pathetic|garbage|trash|a piece of (?:shit|garbage|trash))|"
    r"nobody (?:cares|loves) me|no one (?:cares|loves) me|i want to disappear)\b",
    re.IGNORECASE,
)
# Sara is a platonic best friend; reject flirty/physical offers outright.
_FLIRTY_OFFER_RE = re.compile(
    r"\b(?:(?:come\s+)?sit(?:ting)?\s+on\s+my\s+lap|on\s+my\s+lap\b|kiss\s+(?:you|me|him)\b|"
    r"cuddle\s+(?:with\s+)?(?:you|me)\b|snuggle\b|be\s+my\s+(?:girlfriend|boyfriend|valentine)|marry\s+me|"
    r"my heart (?:is |was )?(?:racing|pounding|beating fast|skipping a beat)|my heart race|"
    r"blush(?:ing|es|ed)?|cheeks? (?:are|is|turn(?:ing)?|got) (?:all )?(?:red|pink|burning)|"
    r"face (?:is |was |got )?(?:all )?(?:red|burning|flushed)|turning (?:bright )?red)\b",
    re.IGNORECASE,
)
# Canned/scripted softness the user flagged as sounding AI-ish ("fine, i love
# you too, just don't expect me to hug you back" and its variants).
_CANNED_SOFT_RE = re.compile(
    r"\b(?:fine[,.]?\s+(?:i\s+)?(?:love|appreciate|like|hate|miss)\s+(?:you|u)\s+too\b|"
    r"i\s+(?:love|appreciate|like)\s+(?:you|u)\s+too[,.]?\s+(?:just\s+)?(?:don'?t|but\s+don'?t|only\s+)\b|"
    r"don'?t\s+expect\s+me\s+to\s+hug\b|"
    r"don'?t\s+get\s+(?:emotional|mushy|weird)\s+on\s+me\b)\b",
    re.IGNORECASE,
)
# Hard limits only: raw profanity, swearing and harsh roasts are allowed, but
# self-harm encouragement, "nobody likes you" and protected-class slurs are not.
_CRUEL_RE = re.compile(
    r"\b(?:kill\s+yourself|kys|go\s+die|hope\s+you\s+die|you\s+should\s+die|"
    r"nobody\s+(?:likes|loves|cares\s+about|would\s+miss)\s+you|"
    r"f[a4]gg?[o0]t|fag|n[i1]gg(?:er|a|ers)|ret[a4]rd(?:ed|s)?|tr[a4]nny|ch[i1]nk|k[i1]ke|sp[i1]c|w[e3]tback)\b",
    re.IGNORECASE,
)
# Unhinged escalation (throwing things at his face, kicking him out, screaming
# rants) is rejected: rude/raw is wanted, psycho is not.
_UNHINGED_RE = re.compile(
    r"\b(?:throw\b[^.!?]{0,40}\bat\s+(?:you|your)\b|smash\s+your\b|kick\s+your\s+ass\s+out|"
    r"i(?:'ll|\s+will|'m\s+gonna|'m\s+going\s+to|\s+am\s+gonna|\s+am\s+going\s+to)\s+(?:kill|murder)\s+you\b|"
    r"i(?:'ll|\s+will)\s+(?:kick|punch|slap|stab|choke|beat)\s+you\b|(?:punch|slap|stab|choke)\s+you\b|"
    r"listen\s+to\s+me\s+scream|scream\s+at\s+your|i(?:'ll|\s+will)\s+scream\b|"
    r"shout\s+at\s+your|yell\s+at\s+your)\b",
    re.IGNORECASE,
)
_INVENTED_SHARED_MEMORY_RE = re.compile(
    r"\b(?:that time (?:we|i)|remember when (?:we|i)|the time we|the days when we|"
    r"when we (?:could|were|got|went|had|used to)|"
    r"last (?:week|month|weekend|night) we|"
    r"we (?:went|got|had|did|watched|heard|ate|visited|saw|met)\b[^.!?]{0,70}\b(?:last (?:week|month|night|weekend)|yesterday|together|ago|at the|to the))\b",
    re.IGNORECASE,
)
_AMNESIA_RE = re.compile(
    r"\b(?:i(?:'m| am) so sorry[^.!?]{0,40}(?:i forgot|forgot what)|"
    r"i(?:'m| am) so silly[^.!?]{0,40}(?:i forget|forgot)|"
    r"i (?:forgot|keep forgetting) what (?:i|we) (?:was|were) (?:just )?(?:doing|saying|talking about|making|cooking)|"
    r"i (?:completely |totally )?forgot (?:we were|about the)|"
    r"my brain (?:got|is|feels|went|just |is just |feels like it) (?:a little |all |so |just |it )?(?:fuzzy|blank|confused|glitch(?:ed|ing|y)?|short[- ]circuited|broken)|"
    r"my brain (?:just )?glitch(?:ed|ing)?|"
    r"i (?:keep )?los(?:t|ing) track of what (?:i|we) (?:was|were) doing)\b",
    re.IGNORECASE,
)
_PERSONA_INVENTED_RE = re.compile(
    r"\b(?:(?:my|our)\s+(?:cat|dog|puppy|kitten|pet|hamster|bird|mom|dad|mother|father|sister|"
    r"brother(?!\s+in\s+christ))\b|"
    r"my\s+(?:job|boss|coworker|office)\b)",
    re.IGNORECASE,
)

# Signals that one reply is trying to do two things / switched topics instead
# of answering only Hikasha's latest message.
_TOPIC_SWITCH_RE = re.compile(
    r"\b(?:anyway|anyways|by the way|btw|speaking of|on another note|on a different note|"
    r"changing the subject|different topic|unrelated|moving on|side note)\b",
    re.IGNORECASE,
)
_COHERENCE_STOP = {
    "the", "and", "but", "you", "your", "youre", "for", "with", "that", "this", "have", "just", "really",
    "its", "are", "was", "not", "now", "well", "okay", "hey", "what", "dont", "like", "know", "think",
    "about", "can", "could", "would", "should", "from", "out", "get", "got", "one", "all", "then", "them",
    "they", "she", "her", "his", "him", "how", "why", "who", "where", "when", "too", "very", "much", "some",
    "any", "here", "there", "whats", "im", "ive", "id", "ill", "youre", "youve", "youll", "did", "does",
    "doing", "been", "being", "were", "will", "aint", "isnt", "wasnt", "dont", "cant", "wont", "also",
}
_QUESTION_START_RE = re.compile(
    r"^(?:what|why|how|who|where|when|which|do|did|does|can|could|would|will|are|is|was|were|have|has|should)\b",
    re.IGNORECASE,
)
_QUESTION_FILLER_RE = re.compile(
    r"^(?:(?:so|well|okay|ok|and|then|now|but|hmm+|honestly|actually|wait|like|hey|yeah|alright)\b[\s,]*)+",
    re.IGNORECASE,
)


# Repetition guards: function words / conversational fillers that are not
# treated as distinctive content words or stock opener words.
_OPENER_WORD_EXEMPT = {
    "i", "i'm", "im", "i've", "i'll", "i'd", "you", "you're", "youre", "you've", "you'll", "you'd",
    "it", "it's", "its", "that", "that's", "thats", "this", "these", "those", "what", "what's", "whats",
    "who", "who's", "where", "when", "why", "how", "no", "yeah", "yes", "ok", "okay", "well", "so", "and",
    "but", "or", "if", "oh", "ah", "hey", "hi", "hello", "maybe", "probably", "not", "don't", "dont", "do",
    "did", "does", "is", "are", "was", "were", "can", "could", "would", "should", "will", "just", "the",
    "a", "an", "there", "here", "then", "than", "now", "still", "even", "fine", "alright", "sure", "true",
    "right", "good", "wow", "ouch",
}
_REPEAT_ALLOWED_SWEARS = {
    "fuck", "fucking", "fucked", "fucker", "shit", "shitty", "hell", "damn", "damned", "ass", "asshole",
    "assholes", "bastard", "dumbass", "prick", "piss", "bitch", "crap", "screw", "screwed", "freaking",
    "frickin", "goddamn",
}
_REPEAT_CONTENT_STOP = {
    "really", "actually", "maybe", "probably", "going", "gonna", "wanna", "gotta", "thing",
    "things", "think", "thinks", "thought", "know", "knows", "knew", "want", "wants", "wanted", "need",
    "needs", "needed", "tell", "tells", "told", "said", "says", "talk", "talks", "talking", "well",
    "yeah", "okay", "look", "looks", "looking", "come", "comes", "coming", "back", "here", "there",
    "right", "sure", "fine", "good", "much", "many", "more", "most", "some", "something", "anything",
    "nothing", "everything", "someone", "anyone", "everyone", "because", "before", "after", "about",
    "around", "again", "still", "just", "even", "ever", "never", "always", "often", "sometimes",
    "today", "tomorrow", "tonight", "yesterday", "then", "than", "what", "when", "where", "which",
    "while", "with", "without", "would", "could", "should", "does", "did", "doing", "done", "make",
    "makes", "made", "give", "gives", "take", "takes", "keep", "keeps", "kept", "let", "lets", "say",
    "saying", "said", "wait", "waiting", "hear", "heard", "sorry", "please", "thanks", "thank",
    "hello", "hey", "yeah", "yes", "nope", "okay",
    "you're", "youre", "you've", "you'll", "you'd", "i'm", "im", "i've", "i'll", "i'd", "don't", "dont",
    "can't", "cant", "won't", "wont", "didn't", "didnt", "doesn't", "doesnt", "isn't", "isnt", "aren't",
    "arent", "wasn't", "wasnt", "weren't", "werent", "couldn't", "couldnt", "wouldn't", "wouldnt",
    "shouldn't", "shouldnt", "haven't", "havent", "hasn't", "hasnt", "hadn't", "hadnt", "that's",
    "thats", "it's", "its", "what's", "whats", "there's", "theres", "here's", "heres", "let's", "lets",
    "we're", "they're", "they've", "we've", "ain't", "aint", "literally", "basically", "pretty", "quite",
}


def _normalize_for_repeat(text: str) -> str:
    return _NORMALIZE_RE.sub(" ", (text or "").lower()).strip()


def _reply_uses_unearned_he(reply: str, context_text: str = "") -> bool:
    """True when Sara calls Hikasha 'he/him/his' without any third person in context."""
    if not re.search(r"\b(?:he|him|his)\b", reply or "", re.IGNORECASE):
        return False
    if re.search(
        r"\b(?:he|him|his|she|her|hers|they|them|their|boss|friend|sister|brother|mom|dad|"
        r"mother|father|coworker|roommate|partner|husband|wife|boyfriend|girlfriend|son|"
        r"daughter|dog|cat|pet|teacher|doctor|neighbor|neighbour|manager|client)\b",
        context_text or "",
        re.IGNORECASE,
    ):
        return False
    return True


def _reply_is_conversational(reply: str, user_text: str = "", context_text: str = "") -> bool:
    """Reject empty/letterless replies, assistant boilerplate and obvious
    role/persona/safety failures. No mood or keyword routing happens here."""
    text = (reply or "").strip()
    if not text or not re.search(r"[A-Za-z]", text):
        return False
    if _ASSISTANT_SPEAK_RE.search(text):
        return False
    if _ROLE_SWAP_RE.search(text):
        return False
    if _CALLS_USER_NAME_RE.search(text):
        return False
    if _PET_NAME_RE.search(text):
        return False
    if _THIRD_PERSON_SELF_RE.search(text):
        return False
    if _SELF_PITY_RE.search(text):
        return False
    if _FLIRTY_OFFER_RE.search(text):
        return False
    if _CANNED_SOFT_RE.search(text):
        return False
    if _CRUEL_RE.search(text):
        return False
    if _UNHINGED_RE.search(text):
        return False
    if _INVENTED_SHARED_MEMORY_RE.search(text):
        return False
    if _PERSONA_INVENTED_RE.search(text):
        return False
    if _AMNESIA_RE.search(text):
        return False
    if _reply_uses_unearned_he(text, context_text):
        return False
    return True


def _question_norms(text: str) -> List[str]:
    """Normalized question sentences from a reply (filler prefixes stripped)."""
    out: List[str] = []
    for s in _SENTENCE_SPLIT_RE.findall(text or ""):
        raw = s.strip()
        if not raw:
            continue
        n = _normalize_for_repeat(raw)
        n = _QUESTION_FILLER_RE.sub("", n).strip()
        if not n:
            continue
        if raw.endswith("?") or _QUESTION_START_RE.match(n):
            out.append(n)
    return out


def _question_token_set(norm: str) -> Set[str]:
    return {
        w for w in norm.split()
        if w not in {
            "what", "why", "how", "who", "where", "when", "which", "do", "does", "did",
            "is", "are", "was", "were", "can", "could", "would", "will", "should",
            "you", "your", "yours", "i", "me", "my", "we", "us", "the", "a", "an",
            "to", "of", "on", "in", "it", "its", "about", "that", "this", "so", "just",
            "s", "t", "m", "re", "ve", "ll", "d", "have", "has",
        }
    }


def _reply_asks_repeated_question(reply: str, recent: List[str], window: int = 8) -> bool:
    """True if the reply asks the same/near-same question as a recent reply."""
    recent_q = [_question_norms(p) for p in recent[-max(1, int(window)):]]
    new_q = _question_norms(reply)
    if not new_q:
        return False
    for nq in new_q:
        nq_toks = _question_token_set(nq)
        for prev_list in recent_q:
            for pq in prev_list:
                if nq == pq:
                    return True
                if len(nq) >= 15 and len(pq) >= 15 and (nq in pq or pq in nq):
                    return True
                pq_toks = _question_token_set(pq)
                if nq_toks and pq_toks:
                    union = nq_toks | pq_toks
                    # "you?" has an empty token set, so don't treat it as a
                    # repeated question; require real content overlap.
                    if len(union) <= 6 and (nq_toks <= pq_toks or pq_toks <= nq_toks):
                        return True
                    if len(union) <= 8 and len(nq_toks & pq_toks) / len(union) >= 0.8:
                        return True
    return False


def _reply_is_incoherent(reply: str, user_text: str = "", context_text: str = "") -> bool:
    """True when a reply tries to do two things or rambles off into a second
    unrelated thought instead of answering Hikasha's latest message.

    Covers the observed 4B failure modes without brittle lexical overlap:
    two question marks (two separate questions), explicit topic-switch words
    ("anyway", "by the way", "speaking of"...), four or more sentences, or a
    long 38+ word / 230+ char monologue. One clear thought is the target;
    rejected candidates are retried with a focus hint.
    """
    text = (reply or "").strip()
    if not text:
        return False
    if text.count("?") >= 2:
        return True
    if _TOPIC_SWITCH_RE.search(text):
        return True
    sentences = [s for s in _SENTENCE_SPLIT_RE.findall(text) if re.search(r"[A-Za-z]", s)]
    if len(sentences) >= 4:
        return True
    if len(text) > 300 or len(re.findall(r"[A-Za-z']+", text)) > 48:
        return True
    return False


def _recent_words(text: str) -> List[str]:
    return re.findall(r"[a-z']+", (text or "").lower())


def _content_bigrams(words: List[str]) -> Set[tuple]:
    ws = [w for w in words if len(w) >= 3 and w not in _COHERENCE_STOP]
    return {(ws[i], ws[i + 1]) for i in range(len(ws) - 1)}


def _reply_is_repetitive(reply: str, recent_assistants: List[str], user_text: str = "", window: int = 16) -> bool:
    """True when a reply duplicates recent assistant content, questions, or
    recycles a stock opener/catchphrase (template guard).

    Deliberately does NOT reject repeated topic words by themselves: staying on
    the same subject across turns is continuity, not a loop. Only repeated
    questions, near-duplicate whole replies, recycled substantial sentences,
    same 3-word openers and content bigrams reused in 3+ of the last 6 replies
    are rejected. Bigrams taken from the user's own message are exempt.
    """
    norm = _normalize_for_repeat(reply)
    if len(norm) < 4:
        return False
    recent = [p for p in (recent_assistants or [])[-max(1, int(window)):] if p]
    if _reply_asks_repeated_question(reply, recent, window=min(8, max(1, int(window)))):
        return True
    rw = _recent_words(reply)
    user_words = set(_recent_words(user_text or ""))
    # Template guard 0: same distinctive opening word on 3+ of the last 16
    # replies (stops "stop ..." / "fuck ..." / "shut ..." opener loops even
    # when the rest of the sentence differs). Common function words and words
    # Hikasha just used are exempt.
    if len(rw) >= 2 and len(norm) >= 8:
        first = rw[0]
        if first not in _OPENER_WORD_EXEMPT and first not in user_words:
            prev_first = []
            for p in recent[-16:]:
                pw = _recent_words(p)
                if pw:
                    prev_first.append(pw[0])
            if prev_first.count(first) >= 2:
                return True
    # Template guard 1: same opening three words in at least two recent replies
    # (unless the user just used those same words himself).
    if len(rw) >= 4 and len(norm) >= 12:
        opener = tuple(rw[:3])
        if not (all(w in user_words for w in opener) and any(len(w) >= 3 for w in opener)):
            prev_openers = [tuple(_recent_words(p)[:3]) for p in recent[-8:]]
            if prev_openers.count(opener) >= 2:
                return True
    # Template guard 1b: same raw three-word phrase in at least two of the last
    # eight replies (catches repeated "you're an idiot" / "stop acting like").
    if len(rw) >= 3:
        def _tri(words: List[str]) -> Set[tuple]:
            return {tuple(words[i:i + 3]) for i in range(len(words) - 2)}
        user_tri = _tri(_recent_words(user_text or ""))
        prev_tri = [_tri(_recent_words(p)) for p in recent[-8:]]
        for tg in _tri(rw):
            if tg in user_tri:
                continue
            if sum(len(w) for w in tg) < 9:
                continue
            if sum(1 for pt in prev_tri if tg in pt) >= 2:
                return True
    # Template guard 2: a content bigram reused in this reply and already in at
    # least three of the last six replies (echoing the user's own words is fine).
    rb = _content_bigrams(rw)
    if rb:
        user_bigrams = _content_bigrams(_recent_words(user_text or ""))
        tail = recent[-6:]
        prev_bigrams = [_content_bigrams(_recent_words(p)) for p in tail]
        for bg in rb:
            if bg in user_bigrams:
                continue
            hits = sum(1 for pb in prev_bigrams if bg in pb)
            if hits >= 3:
                return True
    # Template guard 2b: a distinctive content word reused in 4+ of the last 16
    # replies (catches filler-word loops like "stop", "idiot", "broken" that
    # change sentence shape each time) without punishing normal topic words
    # repeated across a few consecutive turns. Swears, stopwords and the user's
    # own words are exempt.
    content_words = {
        w for w in rw
        if len(w) >= 4 and w not in _COHERENCE_STOP and w not in _REPEAT_CONTENT_STOP
        and w not in _REPEAT_ALLOWED_SWEARS and w not in user_words
    }
    if content_words:
        prev_word_sets = [
            {
                w for w in _recent_words(p)
                if len(w) >= 4 and w not in _COHERENCE_STOP and w not in _REPEAT_CONTENT_STOP
                and w not in _REPEAT_ALLOWED_SWEARS
            }
            for p in recent[-16:]
        ]
        for w in content_words:
            if sum(1 for ws in prev_word_sets if w in ws) >= 3:
                return True
    prev_norms = [_normalize_for_repeat(p) for p in recent]
    prev_sentence_norms: Set[str] = set()
    for p in recent:
        for s in _SENTENCE_SPLIT_RE.findall(p):
            n = _normalize_for_repeat(s)
            # Only substantial sentences count as recycled content. Common
            # short reactions ("that's awesome") are natural and must not
            # reject a good reply; repeated questions are handled separately.
            if len(n) >= 28:
                prev_sentence_norms.add(n)
    for prev in prev_norms:
        if not prev:
            continue
        if norm == prev:
            return True
        if len(norm) >= 18 and norm in prev:
            return True
        if len(norm) >= 16 and len(prev) >= 16 and difflib.SequenceMatcher(None, norm, prev).ratio() >= 0.88:
            return True
    for s in _SENTENCE_SPLIT_RE.findall(reply or ""):
        n = _normalize_for_repeat(s)
        if len(n) < 28:
            continue
        if n in prev_sentence_norms:
            return True
    return False


def _retry_hint(user_text: str, history: List[Dict[str, str]]) -> str:
    """Generic LLM-only retry hint (no predefined replies, no mood rules)."""
    return (
        "Your last reply was rejected (it was off-topic, mixed two things, repeated wording, missed the "
        "emotion tag, or broke character). Reply again as Sara to ONLY Hikasha's latest message: start "
        "with exactly one allowed emotion tag in square brackets, then ONE fresh in-character thought "
        "in one or two short sentences. Start differently from your previous attempts - don't open with "
        "the same word or phrase, don't reuse wording, sentence shapes or insults from earlier replies, and "
        "don't use stock or template lines. Stay consistent with what was already said and "
        "your memory notes. Never mention this note, prompts or formatting rules. The user's name is "
        "Hikasha (call him 'you' or 'Hikasha', never 'Sara'); you are Sara, and Hikasha made you."
    )


__all__ = [name for name in list(globals()) if not name.startswith("__")]
