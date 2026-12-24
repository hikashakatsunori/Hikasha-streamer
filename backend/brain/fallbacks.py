"""Reply validation, repetition checks and natural fallbacks for Sara.

Kept intentionally small and model-agnostic: strong chat models should be
allowed to speak naturally, so this module no longer scores replies with
1B-era keyword heuristics. It only rejects genuinely unusable output (empty,
assistant boilerplate, role confusion, exact/near duplicate replies) and offers
short natural fallbacks when a turn cannot produce a usable reply.
"""
from __future__ import annotations

import difflib
import hashlib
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
# Hard limits only: raw profanity, swearing and harsh roasts are allowed (and
# encouraged by the persona), but self-harm encouragement, "nobody likes you"
# and protected-class slurs are still rejected.
_CRUEL_RE = re.compile(
    r"\b(?:kill\s+yourself|kys|go\s+die|hope\s+you\s+die|you\s+should\s+die|"
    r"nobody\s+(?:likes|loves|cares\s+about|would\s+miss)\s+you|"
    r"f[a4]gg?[o0]t|fag|n[i1]gg(?:er|a|ers)|ret[a4]rd(?:ed|s)?|tr[a4]nny|ch[i1]nk|k[i1]ke|sp[i1]c|w[e3]tback)\b",
    re.IGNORECASE,
)
# Unhinged escalation (throwing things at his face, kicking him out, screaming
# rants) is rejected: rude/raw is wanted, psycho is not.
_UNHINGED_RE = re.compile(
    r"\b(?:throw\b[^.!?]{0,40}\bat\s+your\b|smash\s+your\b|kick\s+your\s+ass\s+out|"
    r"i(?:'ll|\s+will)\s+(?:kick|punch|slap|stab|choke|beat)\s+you\b|(?:punch|slap|stab|choke)\s+you\b|"
    r"listen\s+to\s+me\s+scream|scream\s+at\s+your|i(?:'ll|\s+will)\s+scream\b|"
    r"shout\s+at\s+your|yell\s+at\s+your)\b",
    re.IGNORECASE,
)
# When Hikasha is actually down or serious, mockery / "you're overthinking it"
# / "grow up" / "that's pathetic" replies are rejected and retried.
_DISMISSIVE_DOWN_RE = re.compile(
    r"\b(?:that'?s\s+(?:so\s+|really\s+|just\s+)?(?:pathetic|ridiculous|cringe|silly)|"
    r"you(?:'re|\s+are)\s+(?:being\s+|just\s+|so\s+|really\s+|such\s+)?(?:pathetic|ridiculous|dramatic|overthinking|"
    r"worthless|useless|a\s+loser|a\s+failure|a\s+baby|too\s+sensitive)|you\s+(?:keep\s+|are\s+|'re\s+)?overthinking(?:\s+it)?|"
    r"stop\s+(?:whining|complaining|being\s+dramatic|being\s+a\s+baby)|grow\s+up|get\s+over\s+it)\b",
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

# Negation- and stutter-aware "is Hikasha down?" detector (used for retry hints
# and fallback tone only; the model is not required to follow keyword rules).
_SAD_INPUT_RE = re.compile(
    r"\b(?:rough|bad|terrible|awful|sad|down|tired|exhausted|stressed|upset|angry|mad|cry|crying|"
    r"sick|lonely|worried|anxious|hard|long day|rough day|broke up|fired|lost|hate|annoying|unfair|"
    r"overwhelmed|depressed|hurt|pain|burnout|burned out)\b",
    re.IGNORECASE,
)
# Multi-word "I'm really going through it" phrases that keyword lists miss
# (e.g. "i wonder what i'm even doing with my life", "i'm just kinda existing").
_DOWN_PHRASE_RE = re.compile(
    r"\b(?:what i(?:'m| am) (?:even )?doing with my (?:life|days)|"
    r"(?:i(?:'m| am) (?:just |kinda |kind of )?|(?:just|kinda|kind of) )existing(?: at this point| today| right now)?|"
    r"(?:everyone|everybody)(?: else)? (?:seems to )?(?:has|have|had) (?:their )?(?:life|things|it|everything) (?:all )?figured out|"
    r"i don'?t know what i(?:'m| am) doing(?: with my life)?|"
    r"(?:i )?(?:feel|feeling|felt) (?:so |really |kinda |kind of |a bit |pretty |totally )?"
    r"(?:lost|stuck|empty|worthless|like a failure|like a burden|like i'?m nothing)|"
    r"what'?s the point(?: of (?:it all|anything))?|"
    r"i(?:'m| am) (?:such )?a (?:mess|failure|burden)|"
    r"i(?:'m| am) not good enough|"
    r"i(?:'m| am) (?:so )?done with (?:everything|life|this)|"
    r"i(?:'m| am) (?:so |really |totally )?(?:overwhelmed|burnt out|burned out))\b",
    re.IGNORECASE,
)
_NEG_BEFORE_RE = re.compile(
    r"\b(?:not|never|no|n'?t|dont|don'?t|doesn'?t|isn'?t|ain'?t|aren'?t|wasn'?t|without)\s+"
    r"(?:really\s+|that\s+|even\s+|so\s+|too\s+|very\s+|feeling\s+|get\s+|getting\s+|being\s+)?$",
    re.IGNORECASE,
)
_HAPPY_INPUT_RE = re.compile(
    r"\b(?:got the job|new job|promotion|passed|won|engaged|accepted|good news|excited|amazing|"
    r"great news|birthday|graduated|hired|got into|dream job|i did it|finished|proud)\b",
    re.IGNORECASE,
)
_GREETING_INPUT_RE = re.compile(r"^\s*(?:hey|hi|hello|hiya|yo+|hey there|hi there)\b", re.IGNORECASE)
_AFFECTION_INPUT_RE = re.compile(
    r"\b(?:i\s+appreciate\s+you|love\s+(?:you|u)\b|you'?re\s+the\s+best|"
    r"thank(?:s| you)\s+(?:for\s+listening\s+)?sara|you'?re\s+my\s+best\s+friend|"
    r"say\s+it\s+(?:properly|like\s+you\s+mean\s+it|then))\b",
    re.IGNORECASE,
)
# Harsh/dramatic jabs that should get a dry, rude, unbothered clap-back (never
# a sad-mode response, never "fine, i hate you too, idiot").
_BANTER_INPUT_RE = re.compile(
    r"\b(?:i\s+(?:fucking\s+|really\s+)?hate\s+(?:you|u|ya)|i(?:'m|\s+am)\s+blocking\s+you|you'?re\s+blocked|"
    r"shut\s+(?:the\s+fuck\s+)?up|shut\s+it|stfu|fuck\s+(?:you|u|off)|piss\s+off|screw\s+(?:you|u)|you\s+suck|"
    r"you(?:\s+are|'?re)\s+(?:so\s+|such\s+|really\s+|just\s+|being\s+)?(?:annoying|dumb|stupid|silly|clueless|"
    r"an?\s+(?:idiot|asshole|dumbass)|a\s+(?:bitch|jerk|bastard|dork|nerd|clown|loser)|hopeless|insufferable)|"
    r"you\s+(?:idiot|dumbass|loser|asshole|bastard))\b",
    re.IGNORECASE,
)
_QUESTION_INPUT_RE = re.compile(
    r"^\s*(?:what|why|how|who|where|when|which|do|did|does|can|could|would|are|is|will|tell me)\b|\?",
    re.IGNORECASE,
)

_QUESTION_START_RE = re.compile(
    r"^(?:what|why|how|who|where|when|which|do|did|does|can|could|would|will|are|is|was|were|have|has|should)\b",
    re.IGNORECASE,
)
_QUESTION_FILLER_RE = re.compile(
    r"^(?:(?:so|well|okay|ok|and|then|now|but|hmm+|honestly|actually|wait|like|hey|yeah|alright)\b[\s,]*)+",
    re.IGNORECASE,
)

_FALLBACKS_BY_MOOD: Dict[str, List[str]] = {
    "affection": [
        "yeah, love you too. don't let it go to your head.",
        "i know. you're not so bad yourself, asshole.",
        "whatever, love you too. now shut up.",
        "okay, that's enough. you too, dumbass.",
    ],
    "banter": [
        "shut the fuck up.",
        "okay? and?",
        "good. stay mad.",
        "block me then. i'll wait.",
        "nobody asked.",
        "piss off.",
    ],
    "sad": [
        "that sounds like shit. what happened?",
        "okay. talk. what happened?",
        "start from the beginning.",
        "i'm listening. talk to me.",
    ],
    "happy": [
        "wait, really? nice. congrats.",
        "no shit? good. tell me everything.",
        "look at you. okay, that's actually huge. what happened first?",
        "nice. happy for you. what happened?",
    ],
    "greeting": [
        "hey. what's up?",
        "what do you want.",
        "oh great, you're back. what's up?",
        "yo. what's going on?",
    ],
    "question": [
        "how should i know? what do you think?",
        "no idea. what's your take?",
        "i don't know. what do you think?",
    ],
    "friend": [
        "obviously. i'm sara, your best friend. why do you ask?",
        "yeah, best friend. don't make it weird.",
    ],
    "mishap": [
        "that sucks. you okay?",
        "ugh, that's shit. what happened after?",
    ],
    "about_sara": [
        "honestly? just chilling and thinking about snacks.",
        "just being sara. no big plans, mostly snacks.",
    ],
    "idle": [
        "random one: what snack could you eat forever? mine is anything with sugar in it.",
        "i was just watching the rain. a nap sounds good right now.",
        "random thought: cats would be terrible at jobs but great at naps.",
    ],
}
_VARIED_FALLBACKS = [
    "wait, tell me more.",
    "huh, really? what happened?",
    "okay, go on.",
    "that's interesting. what else?",
    "wait, seriously?",
    "okay, i need context.",
    "hold on, explain that again.",
    "got it, go on.",
    "whatever, continue.",
    "hmm, tell me more about that.",
]
# Used when the user is stuck / has nothing to say: Sara leads with her own
# small thought, story or easy topic instead of interrogating the user.
_LEAD_FALLBACKS = [
    "fine, i'll start. i was just thinking about whether tea counts as a meal.",
    "okay, random one: what snack could you eat forever? mine is anything sweet.",
    "i keep thinking about warm bread. stupid, right?",
    "okay, random thought: if cats had jobs, they would all just nap in the sun.",
    "i've had the same song stuck in my head all afternoon and it's pissing me off.",
    "let's do something easy. you pick a color, i'll tell you what snack it reminds me of.",
    "random one: what's a movie you could watch again and again? mine is a dumb comedy.",
    "my turn. should i make tea or hot chocolate? hard decisions.",
    "i always burn toast. every single time. it's a talent.",
    "my favorite weather is a rainy afternoon with a warm drink. basic, i know.",
]
_LEAD_INPUT_RE = re.compile(
    r"\b(?:i\s+don'?t\s+know|idk|nothing(?:\s+much)?|not\s+much|"
    r"nothing\s+to\s+(?:talk|say)|don'?t\s+have\s+anything|"
    r"you\s+go\s+first|you\s+first|your\s+turn|share\s+your\s+thoughts|"
    r"you\s+pick|you\s+choose|you\s+start|empty\s+(?:brain|mind)|"
    r"what(?:'s| is)\s+on\s+my\s+mind|i\s+want\s+to\s+talk)\b",
    re.IGNORECASE,
)
_CHILL_FALLBACKS = [
    "that sounds nice. i'm being lazy too.",
    "same, i'm doing nothing today.",
    "good for you. i'm just sitting here.",
    "cool. slow day for me too.",
]


def _normalize_for_repeat(text: str) -> str:
    return _NORMALIZE_RE.sub(" ", (text or "").lower()).strip()


def _is_down_user(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    t = re.sub(r"\b(\w+)(?:,\s*\1\b|\s+\1\b)+", r"\1", t, flags=re.IGNORECASE)
    # "I hate you" / "I hate u" shouted mid-banter is playful drama, not Sara's
    # cue to get serious and apologize. Real "i hate my life" still matches.
    t_banter = re.sub(r"\b(?:i\s+)?hate\s+(?:you|u|ya)\b", " ", t, flags=re.IGNORECASE)
    for m in _SAD_INPUT_RE.finditer(t_banter):
        before = t_banter[: m.start()]
        if _NEG_BEFORE_RE.search(before):
            continue
        low_before = before.lower()
        # "I don't want you to get hurt" / "your feet are tired" describe
        # Sara or a hypothetical, not Hikasha being sad. Keep the negation
        # check attached to "you": a plain earlier "not" ("I'm not sad, just
        # tired") must not swallow the real feeling later in the sentence.
        if re.search(
            r"\b(?:don'?t|do not|never|not|no|without)\b[^.!?]{0,25}\b(?:you|your|u|ur)\b[^.!?]{0,25}$",
            low_before,
        ):
            continue
        if re.search(r"\b(?:you|your|u|ur)\b[^.!?]{0,30}$", low_before):
            continue
        return True
    for m in _DOWN_PHRASE_RE.finditer(t_banter):
        before = t_banter[: m.start()]
        if _NEG_BEFORE_RE.search(before):
            continue
        if re.search(
            r"\b(?:don'?t|do not|never|not|no|without)\b[^.!?]{0,25}\b(?:you|your|u|ur)\b[^.!?]{0,25}$",
            before.lower(),
        ):
            continue
        return True
    return False


_SERIOUS_INPUT_RE = re.compile(r"\b(?:i'?m|i am)\s+serious\b|\bi mean it\b", re.IGNORECASE)


def _is_serious_user(text: str) -> bool:
    """True for down/serious turns that must never get mockery back."""
    return _is_down_user(text) or bool(_SERIOUS_INPUT_RE.search(text or ""))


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
    """Reject only empty/letterless replies, assistant boilerplate and obvious
    role-model failures; everything else is left to the prompt/model."""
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
    if _is_serious_user(user_text or "") and _DISMISSIVE_DOWN_RE.search(text):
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


_REPEAT_COMPLAINT_RE = re.compile(
    r"\b(?:you'?re\s+(?:just\s+)?(?:saying|repeating)|same\s+thing\s+again|repeating\s+the\s+same|"
    r"you\s+keep\s+asking|why\s+are\s+you\s+asking)\b",
    re.IGNORECASE,
)
_REPEAT_COMPLAINT_FALLBACKS = [
    "yeah, my bad. i got stuck on repeat. what did you actually do today?",
    "fine, i'll stop repeating myself. say something else and i'll listen.",
    "okay, okay, different question: what are you doing later?",
]
def _reply_is_repetitive(reply: str, recent_assistants: List[str], user_text: str = "", window: int = 16) -> bool:
    """True when a reply duplicates recent assistant content or questions.

    Deliberately does NOT reject repeated topic words/bigrams: staying on the
    same subject (cooking ramen, a bath, a song) across turns is continuity,
    not a loop. Only repeated questions, near-duplicate whole replies and
    recycled substantial sentences are rejected.
    """
    norm = _normalize_for_repeat(reply)
    if len(norm) < 4:
        return False
    recent = [p for p in (recent_assistants or [])[-max(1, int(window)):] if p]
    if _reply_asks_repeated_question(reply, recent, window=min(8, max(1, int(window)))):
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
    """Short natural second-attempt directive after an unusable reply."""
    if _is_serious_user(user_text or ""):
        return (
            "Your last reply was unusable or too cold. Hikasha is clearly having a rough time or is being serious: "
            "respond like a real friend - drop the sarcasm, don't mock him or tell him he's overthinking, and be "
            "blunt, honest and on his side in one or two short natural sentences, then ask what happened. Don't get "
            "sweet or gushy. Never mention this note or any formatting tags."
        )
    return (
        "Your last reply was unusable or broke character. Reply directly to what Hikasha just said "
        "as Sara in one to three short, natural sentences. Be rude, blunt, raw and sarcastic - strong "
        "language is fine, don't soften it, don't gush and don't use canned 'fine, i ... too' lines. "
        "Remember: the user's name is Hikasha "
        "(call him 'you' or 'Hikasha', never 'Sara'); you are Sara, and Hikasha made you (you did "
        "not make him). Stay specific to his message, never mention prompts or instructions, no "
        "emojis or [tags]."
    )


def _pick_varied_fallback(recent: List[str], user_text: str = "") -> str:
    """Small natural fallback chosen for the turn's mood (varied by input)."""
    pool: List[str]
    if _is_serious_user(user_text or ""):
        pool = _FALLBACKS_BY_MOOD["sad"]
    elif _REPEAT_COMPLAINT_RE.search(user_text or ""):
        pool = _REPEAT_COMPLAINT_FALLBACKS
    elif _BANTER_INPUT_RE.search(user_text or ""):
        pool = _FALLBACKS_BY_MOOD["banter"]
    elif _AFFECTION_INPUT_RE.search(user_text or ""):
        pool = _FALLBACKS_BY_MOOD["affection"]
    elif _HAPPY_INPUT_RE.search(user_text or ""):
        pool = _FALLBACKS_BY_MOOD["happy"]
    elif re.search(r"\b(?:chilling|enjoying life|relaxing|lazy day|doing nothing|taking it easy)\b", user_text or "", re.IGNORECASE):
        pool = _CHILL_FALLBACKS
    elif _LEAD_INPUT_RE.search(user_text or ""):
        pool = _LEAD_FALLBACKS
    elif _GREETING_INPUT_RE.search(user_text or ""):
        pool = _FALLBACKS_BY_MOOD["greeting"]
    elif _QUESTION_INPUT_RE.search(user_text or ""):
        pool = _FALLBACKS_BY_MOOD["question"]
    else:
        pool = _VARIED_FALLBACKS
    seed = int(hashlib.sha1((user_text or "").encode("utf-8")).hexdigest()[:8], 16)
    for group in (pool, _LEAD_FALLBACKS, _VARIED_FALLBACKS):
        if not group:
            continue
        start = seed % len(group)
        rotated = group[start:] + group[:start]
        for line in rotated:
            if not _reply_is_repetitive(line, recent, user_text, window=30):
                return line
    return _VARIED_FALLBACKS[0]


__all__ = [name for name in list(globals()) if not name.startswith("__")]
