"""Shared regexes, stopwords, and extraction constants for conversation memory."""
from __future__ import annotations

import re

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\-]*")
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9']*")
_WS_RE = re.compile(r"\s+")

_STOPWORDS = set(
    """
    a an the and or but if then so because as of at by for with about against between into through during
    before after above below to from up down in out on off over under again further once here there when
    where why how all any both each few more most other some such no nor not only own same than too very
    can will just don should now is am are was were be been being have has had having do does did doing
    i me my myself we our ours ourselves you your yours yourself yourselves he him his himself she her hers
    herself it its itself they them their theirs themselves what which who whom this that these those
    really kinda sorta like think know want get got go going one thing things well yeah yes okay ok hey hi
    hello thanks thank please maybe actually honestly literally basically pretty quite lot bit much many
    was were been being would could should shall may might must shall about into onto out off
    today tomorrow yesterday tonight earlier week weeks recently lately right now still even ever never always often sometimes
    what's that's it's i'm i've i'd i'll you're you've you'll we're we've they're they've he's she's
    there's here's let's don't doesn't didn't can't won't isn't aren't wasn't weren't couldn't wouldn't
    shouldn't haven't hasn't hadn't gonna wanna gotta
    while whilst though although whereas whether anyway anyhow besides moreover furthermore however therefore thus hence meanwhile
    ago later soon almost nearly enough rather quite perhaps probably possibly definitely certainly surely usually often sometimes
    around near far away back yet already just only even really actually basically literally honestly maybe
    together apart instead otherwise last next month months year years day days hour hours moment
    named called weekend viewer user friend
    """.split()
)

_RELATION_MAP = {
    "mom": "mom",
    "mother": "mom",
    "mum": "mom",
    "dad": "dad",
    "father": "dad",
    "brother": "brother",
    "sister": "sister",
    "boss": "boss",
    "manager": "manager",
    "coworker": "coworker",
    "colleague": "coworker",
    "girlfriend": "girlfriend",
    "boyfriend": "boyfriend",
    "wife": "wife",
    "husband": "husband",
    "partner": "partner",
    "best friend": "best friend",
    "friend": "friend",
    "roommate": "roommate",
    "landlord": "landlord",
    "teacher": "teacher",
    "professor": "professor",
    "dog": "dog",
    "cat": "cat",
    "pet": "pet",
    "puppy": "dog",
    "kitten": "cat",
}
_RELATIONS_ALT = "|".join(sorted((re.escape(k) for k in _RELATION_MAP), key=len, reverse=True))

_PEOPLE_NAMES = (
    "girlfriend boyfriend boss manager coworker colleague mom mother mum dad father sister brother wife "
    "husband partner friend roommate landlord teacher professor"
).split()

_ROLE_RE = re.compile(
    r"^(?:[a-z][a-z'\-]*\s+){0,2}(?:student|teacher|nurse|doctor|engineer|developer|programmer|"
    r"software engineer|designer|artist|writer|manager|chef|driver|accountant|lawyer|scientist|"
    r"researcher|intern|freelancer|barista|waiter|waitress|photographer|editor|consultant|analyst|"
    r"marketer|musician|gamer|streamer|tutor|professor|mechanic|electrician|technician|architect|"
    r"pharmacist|therapist|counselor|receptionist|assistant)\b",
    re.IGNORECASE,
)

_NOT_A_NAME = {
    "a", "an", "the", "here", "there", "not", "no", "yes", "so", "really", "very", "too", "just", "kind",
    "nice", "mean", "rude", "great", "awesome", "cool", "crazy", "strict", "funny", "annoying", "busy",
    "tired", "sick", "back", "gone", "new", "old", "young", "real", "fake", "right", "wrong", "good", "bad",
    "fine", "okay", "ok", "mad", "angry", "sad", "happy", "friendly", "helpful", "smart", "stupid",
    "married", "single", "dead", "alive", "retired", "fired", "hired", "my", "your", "his", "her", "their",
    "called", "named", "known", "doing", "going", "working", "looking", "up", "to", "about", "around",
    "together", "pretty", "such", "always", "never", "still", "coming", "leaving", "home", "away",
    "awful", "terrible", "horrible", "wonderful", "fantastic", "amazing", "awesome", "sweet", "caring",
    "supportive", "loving", "funny", "fun", "boring", "lazy", "hardworking", "talented", "creative",
    "weird", "strange", "best", "worst", "sorry", "hungry", "thirsty", "ready", "done", "alone", "asleep",
    "awake", "late", "early", "sure", "bored", "excited", "scared", "worried", "trying", "from", "in", "at",
    "on", "with", "for", "to", "of", "as", "about", "currently", "married", "single", "good", "bad",
    "nice", "mean", "kind", "strict", "busy", "tired", "sick", "happy", "sad", "angry",
}

_BAD_PREF_STARTS = (
    "it when", "it if", "that when", "that if", "this when", "when ", "if ", "how ", "why ", "what ",
    "it ", "that ", "this ", "to be ", "being ", "my new ", "my job", "my work", "my day", "my week",
    "my life", "your ", "our ",
    # A preference value must not start with a clause/pronoun ("I feel like
    # I'm not good enough" is not "They like I'm not good enough").
    "i ", "i'", "im ", "i'm ", "i am ", "i feel", "i think", "i want", "i just", "i really", "i was",
)
_BAD_PREF_VALUES = {"it", "that", "this", "you", "him", "her", "them", "when", "how", "why", "what", "anything", "everything", "nothing"}

_EVENT_ARTICLES = {
    "interview": "an",
    "exam": "an",
    "appointment": "an",
    "presentation": "a",
    "test": "a",
    "date": "a",
    "trip": "a",
    "meeting": "a",
    "flight": "a",
    "surgery": "a",
    "wedding": "a",
    "party": "a",
    "deadline": "a",
}

_CATEGORY_PRIORITY = {
    "profile": 0,
    "self": 1,
    "person": 2,
    "pet": 3,
    "activity": 4,
    "favorite": 4,
    "preference": 5,
    "explicit": 6,
    "event": 7,
    "goal": 8,
    "topic": 9,
}
_KEY_PRIORITY = {
    "profile:name": 0,
    "profile:job": 1,
    "profile:study": 2,
    "profile:location": 3,
}
_RECALL_INTENT_RE = re.compile(
    r"(?:\b(?:what do you know about me|what have i told you|"
    r"what did i (?:tell|say to) you|do you know my name|what'?s my name|what is my name|"
    r"about me|did i tell you)\b|"
    r"\bwhat\b[^.!?]{0,60}\bdid\s+i\s+(?:say|tell|mention|want|need|ask)\b|"
    r"\bwhat\b[^.!?]{0,60}\b(?:am|was|are|were)\s+i\s+(?:thinking(?:\s+about)?|planning|considering|"
    r"hoping|dreaming\s+about|looking\s+for|getting|buying|adopting|making|cooking|working\s+on|"
    r"going\s+to\s+(?:get|buy|do|make|adopt))\b|"
    r"\bwhat\b[^.!?]{0,60}\b(?:do|did)\s+i\s+(?:want|need|plan|hope|intend|wish)\b"
    r"(?!\s+(?:to\s+(?:eat|drink|cook|order|have|wear|watch|play|do|buy|bring|take|pack)\b|"
    r"for\s+(?:dinner|lunch|breakfast|supper|today|tonight)\b))|"
    r"\bwhat\s+did\s+i\s+(?:say|tell|mention|want|need|ask)\b|"
    r"\bwhat\s+(?:was|am)\s+i\s+(?:making|saying|telling\s+you|talking(?:\s+about)?|working\s+on|doing|"
    r"thinking(?:\s+about)?|planning)\b|"
    r"\b(?:can|could|would)\s+you\s+remind\s+me\s+(?:what|who|where|when|which)\b|"
    r"\bwhat\b[^.!?]{0,40}\b(?:did|have)\s+we\s+(?:talk|chat|speak)(?:\s+about)?\b|"
    r"\bwhat\s+were\s+we\s+talking\s+about\b|\bwhat\s+have\s+we\s+been\s+talking\s+about\b|"
    r"\bwhat\s+do\s+you\s+remember\s+about\s+(?:our|the)\s+conversation\b|"
    r"\bremind\s+me\s+(?:what|who|where|when|which)\s+i\b|"
    r"\bwhat(?:'s| is)\s+the\s+name\s+of\s+my\b|"
    r"\bwhat\b[^.!?]{0,60}\b(?:did|have|had)\s+i\s+(?:just\s+)?(?:finished|finish|made|make|cooked|cook|baked|bake|bought|buy|got|get|planned|plan|decided|chose|picked|started|start|worked\s+on|work\s+on)\b)",
    re.IGNORECASE,
)
# Questions that ASK ABOUT stored facts ("do you remember what my favorite food
# is?", "what's my boss called?") must never be mined for new facts: the
# interrogative tail ("... is and what my boss is called") would otherwise be
# stored as a favorite/boss value and overwrite the real memory.
_RECALL_QUESTION_RE = re.compile(
    r"\b(?:do|did|can|could|would)\s+you\s+(?:still\s+|happen\s+to\s+)?(?:remember|recall)\b"
    r"|\b(?:do|did)\s+you\s+know\s+(?:my|our|what my|who my|where my|when my|if i|me about)\b"
    r"|\bwhat(?:'s| is| are| was| were)\s+my\b"
    r"|\bwhat(?:'s| is)\s+your\s+name\b|\bdo\s+you\s+know\s+your\s+(?:own\s+)?name\b|\bwhat\s+are\s+you\s+called\b"
    r"|\bdo\s+you\s+(?:even\s+)?(?:love|like|care\s+about)\s+me\b|\bdo\s+i\s+matter\s+to\s+you\b"
    r"|\bam\s+i\s+your\s+(?:best\s+)?friend\b|\bare\s+we\s+(?:best\s+)?friends\b|\bwhat\s+do\s+you\s+think\s+of\s+me\b"
    r"|\bwhat\s+my\b[^.!?]{0,80}\b(?:is|are|was|were)\b"
    r"|\bwho(?:'s| is| was)\s+my\b|\bwhat(?:'s| is)\s+the\s+name\s+of\s+my\b"
    r"|\bwhat\s+do\s+you\s+(?:remember|know)\b"
    r"|\bwhat\s+did\s+i\s+(?:tell|say|mention)\b"
    r"|\b(?:tell|remind)\s+me\s+(?:what|who|where|when)\b[^.!?]{0,60}\b(?:my|remember|i told you|i said|about me)\b",
    re.IGNORECASE,
)
_MEMORY_CONTEXT_MAX_CHARS = 1500


_RECALL_QUERY_RE = re.compile(
    r"\b(?:what|who|where|when|which)(?:'s| is| are| was| were)?\s+my\b"
    r"|\bwhat do i (?:do|like|love|hate|enjoy|prefer|study|work|play|watch|read)\b"
    r"|\bwhat\b[^.!?]{0,50}\bdo i\s+(?:enjoy|like|love|prefer|hate|dislike|play|watch|read|listen\s+to)\b"
    r"|\bwhat\s+(?:games?|movies?|films?|books?|shows?|music|songs?|hobbies|interests|pets?|animals?|foods?|drinks?)\b[^?]{0,30}\b(?:do i|did i|am i|are my|is my)\b"
    r"|\bwhere do i (?:live|work|study)\b"
    r"|\bwho (?:is|was) my\b"
    r"|\bwho(?:'s| is)\s+hikasha\b|\bwho(?:'s| is)\s+sara\b|\bwho\s+are\s+you\b"
    r"|\bwhat(?:'s| is)\s+your\s+name\b|\bdo\s+you\s+know\s+your\s+(?:own\s+)?name\b|\bwhat\s+are\s+you\s+called\b"
    r"|\bdo\s+you\s+(?:even\s+)?(?:love|like|care\s+about)\s+me\b|\bdo\s+i\s+matter\s+to\s+you\b"
    r"|\bam\s+i\s+your\s+(?:best\s+)?friend\b|\bare\s+we\s+(?:best\s+)?friends\b|\bwhat\s+do\s+you\s+think\s+of\s+me\b"
    r"|\bare\s+you\s+(?:an?\s+)?(?:ai|a\.i\.|robot|bot|program|computer|machine|fake|real|human)\b"
    r"|\bdo\s+you\s+(?:have|feel)\s+(?:feelings|emotions)\b|\bcan\s+you\s+feel\b"
    r"|\bdo you (?:still |actually )?(?:remember|recall)\b"
    r"|\bdo you know (?:my|our|what my|who my|where my|when my|if i|me about)\b"
    r"|\b(?:do|did|can|could|would|will)\s+you\s+(?:still\s+|actually\s+)?remember\s+(?:what|who|when|where|how)\b|\bremember\s+(?:what|who|when|where|how)\b[^.?!]*\?"
    r"|\bwhat(?:'s| is)\s+the\s+name\s+of\s+my\b"
    r"|\bwhat did my\b|\bwhat happened (?:with|to) my\b|\bwhat do you (?:remember|know) about\b"
    r"|\bwhat\b[^.!?]{0,60}\b(?:am|was)\s+i\s+(?:thinking(?:\s+about)?|planning|considering|hoping|getting|buying|adopting|learning|studying|practicing|practising|trying|making|cooking|baking|playing|watching|reading|building|working\s+on)\b"
    r"|\bwhat\s+(?:do|did)\s+i\s+(?:want|need|plan|hope|intend)\b"
    r"(?!\s+(?:to\s+(?:eat|drink|cook|order|have|wear|watch|play|do|buy|bring|take|pack)\b|"
    r"for\s+(?:dinner|lunch|breakfast|supper|today|tonight)\b))"
    r"|\bwhat did i (?:ask|tell|want) you to remember\b|\btell me what you remember\b"
    # Sara identity/audience/hometown questions (answered deterministically).
    r"|\bwho\s+(?:made|created|built|developed|programmed|coded)\s+you\b"
    r"|\bwho(?:'s| is)\s+your\s+(?:creator|developer|maker)\b"
    r"|\bhow\s+were\s+you\s+(?:made|created|built)\b"
    r"|\bdo\s+you\s+(?:talk|speak)\s+to\s+(?:anyone|anybody|other\s+people|others|someone\s+else)\b"
    r"|\bwho\s+(?:do|are)\s+you\s+(?:talk|talking|speak|speaking)\s+to\b"
    r"|\bare\s+you\s+talking\s+to\s+(?:someone|anyone)\s+else\b"
    r"|\bwhere\s+(?:am\s+i|are\s+we|are\s+you|do\s+i|do\s+you)\s+(?:from|live)\b"
    r"|\bwhat(?:'s| is)\s+my\s+hometown\b|\bwhere(?:'s| is)\s+home\b"
    # Sara's own recorded memories ("what did you bake?", "what do you like?").
    # Keep this narrow: generic small talk like "what did you do today?" must
    # not mark an episode text as a recall question.
    r"|\bwhat\s+did\s+you\s+(?:bake|cook|make|eat|buy|read|watch|learn|build)\b"
    r"|\bwhat\s+do\s+you\s+(?:like|love|enjoy|prefer|hate)\b"
    r"|\bwhat\s+do\s+you\s+remember\b"
    r"|\bwhat(?:'s| is)\s+your\s+favou?rite\b"
    # Durable personal facts (allergies, diet).
    r"|\bwhat\s+am\s+i\s+allergic\s+to\b|\bwhat\s+are\s+my\s+allergies\b"
    r"|\bdo\s+i\s+have\s+(?:any\s+)?allergies\b|\bremember\s+what\s+i(?:'m| am)\s+allergic\s+to\b"
    r"|\bam\s+i\s+(?:a\s+|an\s+)?(?:vegetarian|vegan|pescatarian)\b",
    re.IGNORECASE,
)

_CLAUSE_CUT_RE = re.compile(
    r"\s+(?:because|though|although|while|which|who)\b"
    r"|\s+(?:and|but|so|or)\s+(?:i|i'm|im|my|we|he|she|they|you|it|the|that|this|there|what|who|where|when|why|how)\b"
    r"|\s+(?:and|or)\s+(?:what|who|where|when|why|how)\b",
    re.IGNORECASE,
)

__all__ = [name for name in list(globals()) if not name.startswith("__")]
