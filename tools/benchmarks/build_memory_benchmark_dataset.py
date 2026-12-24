"""Generate the deterministic Sara memory retrieval benchmark dataset.

Produces tests/data/memory_benchmark_dataset.json (120 realistic scenarios
covering exact facts, paraphrases, follow-ups, pronouns, old/recent episodes,
Sara self memories, preference/fact changes, contradictions, ongoing goals,
unrelated lexical decoys, overlapping viewers, multi-session continuity,
multi-week timestamps and unknown-answer queries).

All memories are synthetic; no private user data is included.
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "memory_benchmark_dataset.json"


def main() -> int:
    memories: list[dict] = []

    def fact(label, viewer, key, text, value=None, *, scope="viewer", category="fact",
             confidence=0.92, importance=0.72, age_days=6.0, polarity="", event_in_days=None,
             evidence="synthetic benchmark memory"):
        memories.append({
            "label": label, "kind": "fact", "viewer_id": viewer, "scope": scope,
            "category": category, "key": key, "text": text,
            "value": value if value is not None else text,
            "confidence": confidence, "importance": importance,
            "age_days": age_days, "polarity": polarity,
            "event_in_days": event_in_days, "evidence": evidence,
        })

    def episode(label, viewer, session, turn, user_text, assistant_text, *, age_days=3.0,
                importance=0.6, confidence=0.82):
        memories.append({
            "label": label, "kind": "episode", "viewer_id": viewer,
            "session_id": session, "turn_id": turn,
            "user_text": user_text, "assistant_text": assistant_text,
            "age_days": age_days, "importance": importance, "confidence": confidence,
        })

    # ---- Sara's own memories (scope=self) ----
    for label, text, age in [
        ("fact:sara:cookies", "Hikasha spent the afternoon baking cinnamon cookies while watching the rain.", 1.0),
        ("fact:sara:novel", "Hikasha finished reading a mystery novel about a lighthouse keeper.", 7.0),
        ("fact:sara:walk", "Hikasha took a quiet walk through the virtual park and saw cherry blossoms.", 3.0),
        ("fact:sara:desk", "Hikasha reorganized her desk and placed her favorite mug beside the microphone.", 14.0),
        ("fact:sara:greeting", "Hikasha practiced a friendly new greeting for her viewers.", 5.0),
        ("fact:sara:playlist", "Hikasha made a relaxing rainy-day music playlist.", 10.0),
        ("fact:sara:pancakes", "Hikasha tried baking banana pancakes for breakfast.", 20.0),
        ("fact:sara:letter", "Hikasha wrote a thank-you letter to her viewers.", 30.0),
    ]:
        fact(label, "hikasha", f"self:{label}", text, text, scope="self", category="self",
             confidence=0.9, importance=0.85, age_days=age)

    # ---- Shared public stream events ----
    fact("fact:public:quiz", "public", "public:quiz_night",
         "Hikasha hosted a quiz night on stream to celebrate 100 followers.",
         scope="public", category="public_event", confidence=0.95, importance=0.7, age_days=4.0)
    fact("fact:public:schedule", "public", "public:schedule",
         "Hikasha's cozy stream happens every Friday evening.",
         scope="public", category="public_event", confidence=0.9, importance=0.6, age_days=12.0)

    # ---- Alex (viewer) ----
    fact("fact:alex:name", "alex", "profile:name", "Their name is Alex.", "Alex", category="profile", confidence=0.97, importance=0.95, age_days=40.0)
    fact("fact:alex:job", "alex", "profile:job", "They work as a game developer.", "game developer", category="profile", importance=0.9, age_days=35.0)
    fact("fact:alex:boss", "alex", "person:boss", "Their boss is Dana.", "Dana", category="person", confidence=0.9, importance=0.85, age_days=12.0)
    fact("fact:alex:location", "alex", "profile:location", "They live in Seattle.", "Seattle", category="profile", importance=0.85, age_days=45.0)
    fact("fact:alex:fav_food", "alex", "favorite:food", "Their favorite food is ramen.", "ramen", category="favorite", importance=0.8, age_days=20.0)
    fact("fact:alex:sister", "alex", "person:sister", "Their sister is Elena.", "Elena", category="person", importance=0.8, age_days=25.0)
    fact("fact:alex:dog", "alex", "pet:dog", "Their dog is named Max.", "Max", category="pet", importance=0.8, age_days=18.0)
    fact("fact:alex:activity_castle", "alex", "activity:minecraft_castle",
         "They are building a large Minecraft castle with a redstone drawbridge and secret tunnels.",
         "large Minecraft castle with a redstone drawbridge and secret tunnels",
         category="activity", confidence=0.88, importance=0.82, age_days=2.0)
    fact("fact:alex:piano", "alex", "activity:piano",
         "They are teaching themself to play the piano.", "play the piano",
         category="activity", confidence=0.86, importance=0.75, age_days=8.0)
    fact("fact:alex:goal_castle", "alex", "goal:minecraft_castle",
         "Their goal is to finish the Minecraft castle by next weekend.",
         "finish the Minecraft castle by next weekend",
         category="goal", confidence=0.86, importance=0.82, age_days=1.0)
    fact("fact:alex:pref_coffee_old", "alex", "pref:pos:coffee", "They love coffee.",
         "coffee", category="preference", confidence=0.86, importance=0.55, age_days=20.0, polarity="pos")
    fact("fact:alex:pref_coffee_new", "alex", "pref:neg:coffee", "They hate coffee now.",
         "coffee", category="preference", confidence=0.9, importance=0.62, age_days=1.0, polarity="neg")
    episode("episode:alex:castle", "alex", "alex-s1", "a-t1",
            "I'm building a huge Minecraft castle with a redstone drawbridge and secret tunnels.",
            "That sounds amazing! A secret tunnel sounds so fun.", age_days=2.0, importance=0.66)
    episode("episode:alex:boss", "alex", "alex-s2", "a-t2",
            "My boss Dana dumped three deadlines on me and everyone acted like it was normal.",
            "That's rough. Three deadlines at once is a lot to carry.", age_days=5.0, importance=0.65)
    episode("episode:alex:camping", "alex", "alex-s2", "a-t3",
            "I went camping at Mount Rainier last month and saw a family of deer by the lake.",
            "That sounds peaceful. I love that you saw deer by the water.", age_days=32.0, importance=0.62)
    episode("episode:alex:piano", "alex", "alex-s3", "a-t4",
            "I started learning piano last week and I can finally play a simple melody.",
            "Nice! A simple melody is a real milestone already.", age_days=8.0, importance=0.6)
    episode("episode:alex:tacos", "alex", "alex-current", "a-t5",
            "I'm making tacos for dinner tonight and I can't decide what topping to add.",
            "Tacos sound great! Maybe something crunchy and fresh?", age_days=0.02, importance=0.66)
    episode("episode:alex:hiking_old", "alex", "alex-s4", "a-t6",
            "I went hiking in the mountains and lost my favorite water bottle.",
            "Oh no, losing a favorite bottle is annoying.", age_days=60.0, importance=0.55)
    episode("episode:alex:recipe", "alex", "alex-s4", "a-t7",
            "I tried cooking spicy ramen with mushrooms and it turned out great.",
            "That sounds delicious! Mushrooms in spicy ramen are a great combo.", age_days=28.0, importance=0.58)

    # ---- Sam (viewer) ----
    fact("fact:sam:name", "sam", "profile:name", "Their name is Sam.", "Sam", category="profile", confidence=0.97, importance=0.95, age_days=30.0)
    fact("fact:sam:job", "sam", "profile:job", "They work as a nurse.", "nurse", category="profile", importance=0.9, age_days=25.0)
    fact("fact:sam:cat", "sam", "pet:cat", "Their cat is named Luna.", "Luna", category="pet", importance=0.82, age_days=9.0)
    fact("fact:sam:location", "sam", "profile:location", "They live in Austin.", "Austin", category="profile", importance=0.8, age_days=22.0)
    fact("fact:sam:fav_drink", "sam", "favorite:drink", "Their favorite drink is jasmine tea.", "jasmine tea", category="favorite", importance=0.75, age_days=14.0)
    fact("fact:sam:fav_food_old", "sam", "favorite:food", "Their favorite food is pizza.", "pizza", category="favorite", importance=0.7, age_days=25.0)
    fact("fact:sam:fav_food", "sam", "favorite:food", "Their favorite food is sushi.", "sushi", category="favorite", importance=0.78, age_days=3.0)
    fact("fact:sam:activity_pasta", "sam", "activity:pasta",
         "They are learning to make homemade pasta from scratch.", "homemade pasta",
         category="activity", confidence=0.88, importance=0.78, age_days=3.0)
    fact("fact:sam:activity_mc", "sam", "activity:minecraft_mansion",
         "They are building a modern mansion with glass walls in Minecraft.", "modern Minecraft mansion",
         category="activity", confidence=0.88, importance=0.78, age_days=4.0)
    fact("fact:sam:goal_5k", "sam", "goal:5k",
         "Their goal is to run a 5k charity race in the spring.", "run a 5k charity race in the spring",
         category="goal", confidence=0.86, importance=0.78, age_days=6.0)
    episode("episode:sam:pasta", "sam", "sam-s1", "s-t1",
            "I'm making homemade pasta from scratch for the first time tonight.",
            "Yum! Making pasta from scratch is a fun challenge.", age_days=3.0, importance=0.64)
    episode("episode:sam:hospital", "sam", "sam-s1", "s-t2",
            "My first week as a nurse at the hospital was exhausting but rewarding.",
            "That sounds intense. I'm glad it felt rewarding too.", age_days=14.0, importance=0.62)
    episode("episode:sam:cat", "sam", "sam-s2", "s-t3",
            "My cat Luna knocked my favorite mug off the table this morning.",
            "Oh no! Luna sounds mischievous.", age_days=6.0, importance=0.58)
    episode("episode:sam:5k", "sam", "sam-s2", "s-t4",
            "I signed up for a 5k charity run in the spring and started training.",
            "That's a great goal! Training for a 5k takes dedication.", age_days=20.0, importance=0.62)
    episode("episode:sam:movie", "sam", "sam-current", "s-t5",
            "I watched a documentary about deep sea creatures last night.",
            "Ooh, deep sea creatures are fascinating.", age_days=0.45, importance=0.58)
    episode("episode:sam:jazz", "sam", "sam-s3", "s-t6",
            "I went to a tiny jazz club with my sister and loved the live saxophone.",
            "A tiny jazz club sounds like a wonderful night.", age_days=35.0, importance=0.58)
    episode("episode:sam:exam", "sam", "sam-s3", "s-t7",
            "I passed my nursing certification exam on the first try.",
            "Congratulations! That's a huge achievement.", age_days=50.0, importance=0.62)
    episode("episode:sam:minecraft", "sam", "sam-s4", "s-t8",
            "I'm building a modern mansion with glass walls in Minecraft.",
            "A glass mansion sounds really stylish.", age_days=4.0, importance=0.64)

    # ---- Mia (viewer) ----
    fact("fact:mia:name", "mia", "profile:name", "Their name is Mia.", "Mia", category="profile", confidence=0.97, importance=0.95, age_days=48.0)
    fact("fact:mia:job", "mia", "profile:job", "They are a university student.", "university student", category="profile", importance=0.86, age_days=40.0)
    fact("fact:mia:location_old", "mia", "profile:location", "They live in Porto.", "Porto", category="profile", importance=0.75, age_days=120.0)
    fact("fact:mia:location", "mia", "profile:location", "They live in Lisbon.", "Lisbon", category="profile", importance=0.85, age_days=45.0)
    fact("fact:mia:fav_food", "mia", "favorite:food", "Their favorite food is pastel de nata.", "pastel de nata", category="favorite", importance=0.78, age_days=15.0)
    fact("fact:mia:fav_book", "mia", "favorite:book", "Their favorite book genre is mystery.", "mystery", category="favorite", importance=0.75, age_days=11.0)
    fact("fact:mia:pet", "mia", "pet:cat", "Their kitten is named Nori.", "Nori", category="pet", importance=0.82, age_days=9.0)
    fact("fact:mia:activity_story", "mia", "activity:short_story",
         "They are writing a short detective story set in a lighthouse.", "short detective story",
         category="activity", confidence=0.88, importance=0.78, age_days=4.0)
    fact("fact:mia:goal_story", "mia", "goal:short_story",
         "Their goal is to finish writing a short detective story this month.", "finish the short detective story",
         category="goal", confidence=0.86, importance=0.78, age_days=2.0)
    episode("episode:mia:kitten", "mia", "mia-s1", "m-t1",
            "I adopted a tiny kitten and named her Nori.",
            "Aww, Nori is such a cute name!", age_days=9.0, importance=0.62)
    episode("episode:mia:move", "mia", "mia-s2", "m-t2",
            "I moved to Lisbon last spring and I love the old bookshops.",
            "Lisbon sounds lovely, especially the bookshops.", age_days=45.0, importance=0.6)
    episode("episode:mia:short_story", "mia", "mia-s2", "m-t3",
            "I'm writing a short story about a detective who lives in a lighthouse.",
            "A lighthouse detective sounds like a great premise.", age_days=4.0, importance=0.62)
    episode("episode:mia:plant", "mia", "mia-current", "m-t4",
            "I bought a small fern for my desk yesterday.",
            "A little fern sounds perfect for a desk.", age_days=0.2, importance=0.55)
    episode("episode:mia:fantasy", "mia", "mia-s3", "m-t5",
            "I finished reading a fantasy trilogy about dragons in one weekend.",
            "A whole trilogy in one weekend is impressive!", age_days=21.0, importance=0.58)

    # ---- Jordan (viewer) ----
    fact("fact:jordan:name", "jordan", "profile:name", "Their name is Jordan.", "Jordan", category="profile", confidence=0.97, importance=0.95, age_days=55.0)
    fact("fact:jordan:job_old", "jordan", "profile:job", "They worked as a marketing assistant at Beta Labs.", "marketing assistant at Beta Labs", category="profile", confidence=0.85, importance=0.75, age_days=65.0)
    fact("fact:jordan:job_new", "jordan", "profile:job", "They work as a data analyst at Acme Corp.", "data analyst at Acme Corp", category="profile", confidence=0.92, importance=0.9, age_days=7.0)
    fact("fact:jordan:location_old", "jordan", "profile:location", "They live in Denver.", "Denver", category="profile", importance=0.72, age_days=70.0)
    fact("fact:jordan:location_new", "jordan", "profile:location", "They live in Boulder.", "Boulder", category="profile", importance=0.82, age_days=10.0)
    fact("fact:jordan:fav_food_old", "jordan", "favorite:food", "Their favorite food is pizza.", "pizza", category="favorite", importance=0.68, age_days=40.0)
    fact("fact:jordan:fav_food", "jordan", "favorite:food", "Their favorite food is tacos.", "tacos", category="favorite", importance=0.78, age_days=2.0)
    fact("fact:jordan:activity_guitar", "jordan", "activity:guitar",
         "They are learning to play the guitar and practice every evening.", "play the guitar",
         category="activity", confidence=0.88, importance=0.76, age_days=11.0)
    fact("fact:jordan:goal_guitar", "jordan", "goal:guitar",
         "Their goal is to perform one full song on the guitar by next month.", "perform a full song on guitar",
         category="goal", confidence=0.85, importance=0.76, age_days=5.0)
    episode("episode:jordan:guitar", "jordan", "jordan-s1", "j-t1",
            "I'm learning to play the guitar and practicing every evening.",
            "Practicing every evening is a great habit!", age_days=11.0, importance=0.58)
    episode("episode:jordan:promotion", "jordan", "jordan-s2", "j-t2",
            "I got a new job as a data analyst at Acme Corp and I start next week.",
            "Congratulations on the new job at Acme Corp!", age_days=7.0, importance=0.64)

    # ---- Scenario helpers ----
    scenarios: list[dict] = []

    def S(cat, query, viewer, relevant, irrelevant=(), *, context=(), session=None,
          expect_empty=False, explanation=""):
        scenarios.append({
            "id": f"sc{len(scenarios)+1:03d}",
            "category": cat,
            "query": query,
            "viewer_id": viewer,
            "session_id": session or f"bench-{viewer}-{len(scenarios)+1:03d}",
            "context": [{"role": r, "content": c} for r, c in context],
            "expected_relevant": list(relevant),
            "expected_irrelevant": list(irrelevant),
            "expect_empty": bool(expect_empty),
            "explanation": explanation,
        })

    # 1. Exact fact recall (8)
    S("exact_fact", "What is Alex's boss's name?", "alex", ["fact:alex:boss"], ["fact:sam:cat", "fact:mia:location"], explanation="Directly stored manager/boss fact for Alex.")
    S("exact_fact", "What is Sam's cat's name?", "sam", ["fact:sam:cat"], ["fact:alex:dog", "fact:mia:pet"], explanation="Sam's pet fact.")
    S("exact_fact", "Where does Mia live?", "mia", ["fact:mia:location"], ["fact:alex:location", "fact:mia:location_old"], explanation="Mia's current location is Lisbon, not old Porto.")
    S("exact_fact", "Where does Jordan work?", "jordan", ["fact:jordan:job_new"], ["fact:jordan:job_old", "fact:sam:job"], explanation="Jordan's current job is at Acme Corp.")
    S("exact_fact", "What is Alex's favorite food?", "alex", ["fact:alex:fav_food"], ["fact:sam:fav_food", "fact:mia:fav_food"], explanation="Alex's favorite food is ramen.")
    S("exact_fact", "What is Mia's favorite food?", "mia", ["fact:mia:fav_food"], ["fact:alex:fav_food", "fact:jordan:fav_food"], explanation="Mia's favorite food is pastel de nata.")
    S("exact_fact", "Who is Alex's sister?", "alex", ["fact:alex:sister"], ["fact:jordan:fav_food", "fact:alex:boss"], explanation="Alex's sister is Elena.")
    S("exact_fact", "What is Sam's favorite drink?", "sam", ["fact:sam:fav_drink"], ["fact:alex:fav_food", "fact:mia:fav_food"], explanation="Sam's favorite drink is jasmine tea.")

    # 2. Semantic paraphrase recall (8)
    S("semantic_paraphrase", "Which video game world is Alex constructing?", "alex", ["fact:alex:activity_castle", "episode:alex:castle"], ["fact:sam:activity_mc", "episode:sam:minecraft"], explanation="Paraphrase of building a Minecraft castle.")
    S("semantic_paraphrase", "What musical instrument is Alex learning?", "alex", ["fact:alex:piano", "episode:alex:piano"], ["fact:jordan:activity_guitar"], explanation="Alex is learning piano, not Jordan's guitar.")
    S("semantic_paraphrase", "What dish did Sam try preparing for the first time?", "sam", ["episode:sam:pasta", "fact:sam:activity_pasta"], ["fact:alex:fav_food", "episode:alex:recipe"], explanation="Sam is making homemade pasta for the first time.")
    S("semantic_paraphrase", "What pet did Mia bring home?", "mia", ["fact:mia:pet", "episode:mia:kitten"], ["fact:alex:dog", "fact:sam:cat"], explanation="Mia adopted kitten Nori.")
    S("semantic_paraphrase", "How does Alex feel about coffee nowadays?", "alex", ["fact:alex:pref_coffee_new"], ["fact:alex:pref_coffee_old", "fact:alex:fav_food"], explanation="Alex's current coffee preference is negative.")
    S("semantic_paraphrase", "What kind of book did Hikasha finish?", "alex", ["fact:sara:novel"], ["fact:mia:fav_book", "episode:mia:fantasy"], explanation="Hikasha's own memory of finishing a lighthouse mystery novel.")
    S("semantic_paraphrase", "Which city did Mia relocate to?", "mia", ["fact:mia:location", "episode:mia:move"], ["fact:mia:location_old", "fact:alex:location"], explanation="Mia moved to Lisbon.")
    S("semantic_paraphrase", "What company employs Jordan?", "jordan", ["fact:jordan:job_new", "episode:jordan:promotion"], ["fact:jordan:job_old", "fact:sam:job"], explanation="Jordan works at Acme Corp.")

    # 3. Short follow-up questions (8)
    S("short_followup", "What should I add to it?", "alex", ["episode:alex:castle", "fact:alex:activity_castle"], ["episode:sam:minecraft", "fact:sam:activity_mc"],
      context=[("user", "I'm building a huge Minecraft castle with a redstone drawbridge."), ("assistant", "That sounds amazing! A drawbridge is so cool.")], explanation="'It' refers to the Minecraft castle in recent context.")
    S("short_followup", "When is it due?", "alex", ["fact:alex:goal_castle"], ["fact:alex:piano", "fact:sam:goal_5k"],
      context=[("user", "My goal is to finish the Minecraft castle by next weekend."), ("assistant", "That sounds like a fun deadline.")], explanation="'It' refers to the castle goal deadline.")
    S("short_followup", "What's her name?", "mia", ["fact:mia:pet", "episode:mia:kitten"], ["fact:alex:dog", "fact:sam:cat"],
      context=[("user", "I adopted a kitten recently and named her Nori."), ("assistant", "Aww, kittens are adorable!")], explanation="'Her' refers to Mia's new kitten Nori.")
    S("short_followup", "How is that going?", "sam", ["episode:sam:pasta", "fact:sam:activity_pasta"], ["fact:jordan:activity_guitar", "episode:sam:jazz"],
      context=[("user", "I'm making homemade pasta from scratch for the first time."), ("assistant", "Yum, that sounds fun!")], explanation="'That' refers to Sam's pasta making.")
    S("short_followup", "What did she do?", "alex", ["episode:alex:boss"], ["fact:sam:cat", "episode:alex:camping"],
      context=[("user", "My boss Dana just dumped three deadlines on me and acted like it was normal."), ("assistant", "That's rough.")], explanation="'She' refers to Alex's boss Dana in context.")
    S("short_followup", "How often do you practice?", "jordan", ["episode:jordan:guitar", "fact:jordan:activity_guitar"], ["fact:alex:piano", "fact:jordan:goal_guitar"],
      context=[("user", "I've been learning guitar and practicing every evening."), ("assistant", "Nice, guitar is fun!")], explanation="Practice frequency for Jordan's guitar activity.")
    S("short_followup", "What should I put on it?", "alex", ["episode:alex:tacos"], ["episode:sam:pasta", "episode:alex:recipe"],
      context=[("user", "I'm making tacos for dinner and deciding on toppings."), ("assistant", "Tacos sound great!")], session="alex-current", explanation="'It' refers to the tacos from the current session.")
    S("short_followup", "Where did you put it?", "mia", ["episode:mia:plant"], ["episode:mia:kitten", "episode:mia:short_story"],
      context=[("user", "I just got a little fern to brighten up my desk."), ("assistant", "A little fern sounds cute!")], session="mia-current", explanation="'It' refers to the fern in context.")

    # 4. Pronoun-based references (8)
    S("pronoun_reference", "What should I add to it?", "alex", ["episode:alex:castle", "fact:alex:activity_castle"], ["fact:sam:activity_mc", "episode:alex:tacos"],
      context=[("user", "I'm building a huge Minecraft castle with a redstone drawbridge."), ("assistant", "That sounds amazing!")], explanation="Pronoun 'it' references the castle.")
    S("pronoun_reference", "What's his name?", "alex", ["fact:alex:dog"], ["fact:sam:cat", "fact:mia:pet"],
      context=[("user", "My dog is named Max and he loves chasing tennis balls."), ("assistant", "Max sounds adorable!")], explanation="'His' references Alex's dog Max.")
    S("pronoun_reference", "What's her name?", "sam", ["fact:sam:cat"], ["fact:mia:pet", "fact:alex:dog"],
      context=[("user", "My cat Luna is settling in well."), ("assistant", "Aww, cats are great.")], explanation="'Her' references Sam's cat Luna.")
    S("pronoun_reference", "How long has he been doing that?", "jordan", ["fact:jordan:activity_guitar", "episode:jordan:guitar"], ["fact:alex:piano", "fact:jordan:goal_guitar"],
      context=[("user", "Jordan is learning to play the guitar."), ("assistant", "That's a great hobby.")], explanation="'He' references Jordan and 'that' references guitar practice.")
    S("pronoun_reference", "What was it about?", "mia", ["episode:mia:fantasy"], ["fact:mia:fav_book", "episode:mia:plant"],
      context=[("user", "I read a whole fantasy trilogy about dragons last weekend."), ("assistant", "That's impressive!")], explanation="'It' references the fantasy trilogy.");
    S("pronoun_reference", "Where did that happen?", "alex", ["episode:alex:camping"], ["episode:alex:boss", "episode:alex:tacos"],
      context=[("user", "We went camping near Mount Rainier and saw deer by the lake."), ("assistant", "That sounds peaceful.")], explanation="'That' references the camping trip at Mount Rainier.")
    S("pronoun_reference", "What does it taste like?", "sam", ["episode:sam:pasta", "fact:sam:activity_pasta"], ["fact:sam:fav_food", "episode:sam:movie"],
      context=[("user", "Sam is making homemade pasta from scratch."), ("assistant", "Sounds delicious!")], explanation="'It' references Sam's homemade pasta.")
    S("pronoun_reference", "When is it?", "sam", ["fact:sam:goal_5k", "episode:sam:5k"], ["episode:sam:jazz", "fact:sam:activity_pasta"],
      context=[("user", "Sam signed up for a 5k charity run in the spring."), ("assistant", "That's a great goal!")], explanation="'It' references the 5k charity run in spring.")

    # 5. Old episodic memory (8)
    S("old_episodic", "What did Alex see while camping at Mount Rainier?", "alex", ["episode:alex:camping"], ["episode:alex:castle", "episode:alex:tacos"], explanation="Old episodic memory of deer by the lake.")
    S("old_episodic", "What happened on Alex's hiking trip?", "alex", ["episode:alex:hiking_old"], ["episode:alex:tacos", "fact:alex:location"], explanation="Old episodic memory about losing a water bottle.")
    S("old_episodic", "Where did Sam go with their sister to hear live music?", "sam", ["episode:sam:jazz"], ["episode:sam:movie", "episode:sam:pasta"], explanation="Old episode about the jazz club.")
    S("old_episodic", "How did Sam do on the nursing certification exam?", "sam", ["episode:sam:exam"], ["episode:sam:hospital", "episode:sam:pasta"], explanation="Old episode about passing the exam.")
    S("old_episodic", "What fantasy books did Mia read?", "mia", ["episode:mia:fantasy"], ["episode:mia:plant", "fact:mia:fav_book"], explanation="Old episode about reading a dragon trilogy.")
    S("old_episodic", "What did Alex cook four weeks ago?", "alex", ["episode:alex:recipe"], ["episode:alex:tacos", "fact:alex:fav_food"], explanation="Older episode about spicy ramen with mushrooms.")
    S("old_episodic", "What did Mia do last spring after moving?", "mia", ["episode:mia:move"], ["episode:mia:short_story", "episode:mia:plant"], explanation="Old episode about Lisbon bookshops.")
    S("old_episodic", "What new job did Jordan get last week?", "jordan", ["episode:jordan:promotion", "fact:jordan:job_new"], ["episode:jordan:guitar", "fact:jordan:job_old"], explanation="Recent-ish episode about the new Acme Corp job.")

    # 6. Recent conversation memory (8)
    filler = [("user", "I had a pretty normal morning."), ("assistant", "Hope your day is going well.")]
    S("recent_conversation", "What should I put on the tacos?", "alex", ["episode:alex:tacos"], ["episode:sam:pasta", "episode:alex:castle"], context=filler, session="alex-current", explanation="Recent same-session episode about tacos.")
    S("recent_conversation", "What am I making for dinner?", "alex", ["episode:alex:tacos"], ["episode:sam:pasta", "episode:alex:recipe"], context=filler, session="alex-current", explanation="Recent same-session dinner episode.")
    S("recent_conversation", "What did Sam watch last night?", "sam", ["episode:sam:movie"], ["episode:sam:jazz", "episode:mia:plant"], context=filler, session="sam-current", explanation="Recent same-session documentary episode.")
    S("recent_conversation", "What did Mia buy for her desk?", "mia", ["episode:mia:plant"], ["episode:mia:kitten", "episode:mia:move"], context=filler, session="mia-current", explanation="Recent same-session fern episode.")
    S("recent_conversation", "What topping should I add?", "alex", ["episode:alex:tacos"], ["episode:alex:castle", "episode:sam:movie"], context=filler, session="alex-current", explanation="Recent same-session taco topping context.")
    S("recent_conversation", "What documentary did Sam watch?", "sam", ["episode:sam:movie"], ["episode:sam:pasta", "episode:mia:plant"], context=filler, session="sam-current", explanation="Recent same-session deep sea documentary.")
    S("recent_conversation", "Where did Mia put the fern?", "mia", ["episode:mia:plant"], ["episode:mia:short_story", "episode:alex:tacos"], context=filler, session="mia-current", explanation="Recent same-session fern on desk.")
    S("recent_conversation", "What dinner am I preparing?", "alex", ["episode:alex:tacos"], ["episode:alex:recipe", "episode:sam:pasta"], context=filler, session="alex-current", explanation="Recent same-session dinner preparation.")

    # 7. Sara autobiographical memory (8)
    S("hika_autobiographical", "What did you bake this afternoon?", "alex", ["fact:sara:cookies"], ["fact:sara:pancakes", "fact:sara:letter"], explanation="Hikasha's own memory of baking cinnamon cookies.")
    S("hika_autobiographical", "What mystery book did you finish reading?", "alex", ["fact:sara:novel"], ["fact:sara:letter", "fact:mia:fav_book"], explanation="Hikasha's own lighthouse novel memory.")
    S("hika_autobiographical", "What did you see on your walk in the park?", "alex", ["fact:sara:walk"], ["fact:sara:desk", "fact:sara:greeting"], explanation="Hikasha's own cherry blossom walk.")
    S("hika_autobiographical", "How did you organize your desk?", "alex", ["fact:sara:desk"], ["fact:sara:walk", "fact:alex:activity_castle"], explanation="Hikasha's own desk organization memory.")
    S("hika_autobiographical", "What new greeting did you practice for your viewers?", "sam", ["fact:sara:greeting"], ["fact:sara:playlist", "fact:public:quiz"], explanation="Hikasha's own greeting practice.")
    S("hika_autobiographical", "What kind of music playlist did you make?", "sam", ["fact:sara:playlist"], ["fact:sara:cookies", "fact:sara:novel"], explanation="Hikasha's own rainy-day playlist.")
    S("hika_autobiographical", "What did you try baking for breakfast?", "mia", ["fact:sara:pancakes"], ["fact:sara:cookies", "fact:mia:fav_food"], explanation="Hikasha's own banana pancake memory.")
    S("hika_autobiographical", "What did you write to thank your viewers?", "mia", ["fact:sara:letter"], ["fact:sara:novel", "fact:public:quiz"], explanation="Hikasha's own thank-you letter.")

    # 8. Viewer preference changes (8)
    S("preference_changes", "What does Alex think of coffee now?", "alex", ["fact:alex:pref_coffee_new"], ["fact:alex:pref_coffee_old", "fact:alex:fav_food"], explanation="Newest coffee preference supersedes old one.")
    S("preference_changes", "Does Alex still enjoy coffee?", "alex", ["fact:alex:pref_coffee_new"], ["fact:alex:pref_coffee_old", "fact:sam:fav_drink"], explanation="Alex now hates coffee.")
    S("preference_changes", "What drink does Alex avoid these days?", "alex", ["fact:alex:pref_coffee_new"], ["fact:alex:pref_coffee_old", "fact:sam:fav_drink"], explanation="Coffee is the drink Alex avoids.")
    S("preference_changes", "What is Sam's favorite food now?", "sam", ["fact:sam:fav_food"], ["fact:sam:fav_food_old", "fact:alex:fav_food"], explanation="Sam's favorite food updated to sushi.")
    S("preference_changes", "What is Sam's favorite food nowadays?", "sam", ["fact:sam:fav_food"], ["fact:sam:fav_food_old", "fact:jordan:fav_food"], explanation="Current favorite food is sushi, not old pizza.")
    S("preference_changes", "Which city does Mia live in now?", "mia", ["fact:mia:location"], ["fact:mia:location_old", "fact:alex:location"], explanation="Current location Lisbon, not old Porto.")
    S("preference_changes", "Where did Mia move to recently?", "mia", ["fact:mia:location", "episode:mia:move"], ["fact:mia:location_old", "fact:mia:fav_food"], explanation="Mia moved to Lisbon.")
    S("preference_changes", "What is Jordan's favorite food now?", "jordan", ["fact:jordan:fav_food"], ["fact:jordan:fav_food_old", "fact:sam:fav_food"], explanation="Jordan's favorite food updated to tacos.")

    # 9. Contradictory facts / corrections (8)
    S("contradictory_facts", "What is Jordan's job now?", "jordan", ["fact:jordan:job_new"], ["fact:jordan:job_old", "fact:sam:job"], explanation="Jordan's new data analyst job supersedes old marketing assistant job.")
    S("contradictory_facts", "Where does Jordan work?", "jordan", ["fact:jordan:job_new"], ["fact:jordan:job_old", "fact:alex:job"], explanation="Jordan now works at Acme Corp, not Beta Labs.")
    S("contradictory_facts", "Where does Jordan live?", "jordan", ["fact:jordan:location_new"], ["fact:jordan:location_old", "fact:alex:location"], explanation="Jordan now lives in Boulder, not Denver.")
    S("contradictory_facts", "What is Jordan's favorite food?", "jordan", ["fact:jordan:fav_food"], ["fact:jordan:fav_food_old", "fact:sam:fav_food"], explanation="Jordan's favorite food is tacos, not old pizza.")
    S("contradictory_facts", "What is Sam's favorite food?", "sam", ["fact:sam:fav_food"], ["fact:sam:fav_food_old", "fact:alex:fav_food"], explanation="Sam's active favorite is sushi, not old pizza.")
    S("contradictory_facts", "Where does Mia live?", "mia", ["fact:mia:location"], ["fact:mia:location_old", "fact:jordan:location_new"], explanation="Mia's active location is Lisbon, not old Porto.")
    S("contradictory_facts", "Does Alex like coffee?", "alex", ["fact:alex:pref_coffee_new"], ["fact:alex:pref_coffee_old", "fact:sam:fav_drink"], explanation="Alex's active coffee preference is negative.")
    S("contradictory_facts", "Did Alex change their mind about coffee?", "alex", ["fact:alex:pref_coffee_new"], ["fact:alex:pref_coffee_old", "fact:alex:fav_food"], explanation="Latest coffee fact reflects the change; old version is superseded.")

    # 10. Ongoing activities (8)
    S("ongoing_activities", "What is Alex working on in Minecraft?", "alex", ["fact:alex:activity_castle", "fact:alex:goal_castle", "episode:alex:castle"], ["fact:sam:activity_mc", "episode:sam:minecraft"], explanation="Alex's ongoing Minecraft castle project.")
    S("ongoing_activities", "What is Alex's goal for the castle?", "alex", ["fact:alex:goal_castle"], ["fact:alex:piano", "fact:sam:goal_5k"], explanation="Alex's goal to finish the castle next weekend.")
    S("ongoing_activities", "What is Sam training for?", "sam", ["fact:sam:goal_5k", "episode:sam:5k"], ["fact:jordan:goal_guitar", "episode:sam:pasta"], explanation="Sam is training for a 5k charity run.")
    S("ongoing_activities", "What new skill is Sam practicing in the kitchen?", "sam", ["fact:sam:activity_pasta", "episode:sam:pasta"], ["fact:mia:activity_story", "fact:alex:fav_food"], explanation="Sam is learning to make homemade pasta.")
    S("ongoing_activities", "What writing project is Mia working on?", "mia", ["fact:mia:activity_story", "fact:mia:goal_story", "episode:mia:short_story"], ["fact:sara:novel", "episode:mia:fantasy"], explanation="Mia is writing a lighthouse detective short story.")
    S("ongoing_activities", "What is Mia's goal this month?", "mia", ["fact:mia:goal_story"], ["fact:alex:goal_castle", "fact:sam:goal_5k"], explanation="Mia's goal to finish the short story this month.")
    S("ongoing_activities", "What instrument is Jordan practicing every day?", "jordan", ["fact:jordan:activity_guitar", "episode:jordan:guitar"], ["fact:alex:piano", "fact:jordan:goal_guitar"], explanation="Jordan practices guitar every evening.")
    S("ongoing_activities", "What is Jordan's goal for the guitar?", "jordan", ["fact:jordan:goal_guitar"], ["fact:alex:goal_castle", "fact:sam:goal_5k"], explanation="Jordan wants to perform one full song next month.")

    # 11. Unrelated queries containing similar words (8)
    S("unrelated_similar_words", "I need to build a wooden bookshelf this weekend.", "alex", [], ["fact:alex:activity_castle", "fact:alex:goal_castle", "episode:alex:castle"], expect_empty=True, explanation="Generic 'build' must not retrieve Alex's Minecraft castle.")
    S("unrelated_similar_words", "I bought a new pasta strainer at the store.", "alex", [], ["episode:sam:pasta", "fact:alex:activity_castle"], expect_empty=True, explanation="Pasta belongs to another viewer and should not leak or match Alex's memories.")
    S("unrelated_similar_words", "What is the capital of France?", "mia", [], ["fact:mia:location", "fact:mia:fav_book"], expect_empty=True, explanation="Geography question unrelated to stored memories.")
    S("unrelated_similar_words", "What is the weather forecast for tomorrow?", "alex", [], ["fact:alex:location", "fact:alex:activity_castle"], expect_empty=True, explanation="Weather question should not retrieve old location/castle memories.")
    S("unrelated_similar_words", "My guitar string broke while tuning it.", "sam", [], ["fact:jordan:activity_guitar", "fact:jordan:goal_guitar", "episode:jordan:guitar"], expect_empty=True, explanation="Guitar belongs to Jordan, not Sam.")
    S("unrelated_similar_words", "Tell me about the stock market today.", "alex", [], ["fact:alex:job", "fact:alex:boss"], expect_empty=True, explanation="Finance small talk unrelated to Alex's job fact.")
    S("unrelated_similar_words", "I adopted a puppy named Biscuit.", "jordan", [], ["fact:sam:cat", "fact:mia:pet", "fact:alex:dog"], expect_empty=True, explanation="No dog memory for Jordan; other viewers' pets must not leak.")
    S("unrelated_similar_words", "How do I fix a flat bicycle tire?", "mia", [], ["fact:mia:location", "episode:mia:plant"], expect_empty=True, explanation="Repair question unrelated to Mia's stored memories.")

    # 12. Two viewers with overlapping interests (8)
    S("two_viewers_overlapping", "What is Alex building in Minecraft?", "alex", ["fact:alex:activity_castle", "episode:alex:castle"], ["fact:sam:activity_mc", "episode:sam:minecraft"], explanation="Alex builds a castle; Sam builds a mansion; only Alex's is allowed.")
    S("two_viewers_overlapping", "What is Sam building in Minecraft?", "sam", ["fact:sam:activity_mc", "episode:sam:minecraft"], ["fact:alex:activity_castle", "episode:alex:castle"], explanation="Sam builds a modern mansion; Alex's castle must not leak.")
    S("two_viewers_overlapping", "What is Alex's favorite food?", "alex", ["fact:alex:fav_food"], ["fact:sam:fav_food", "fact:jordan:fav_food"], explanation="Only Alex's favorite food is allowed.")
    S("two_viewers_overlapping", "What is Sam's favorite food?", "sam", ["fact:sam:fav_food"], ["fact:alex:fav_food", "fact:mia:fav_food"], explanation="Only Sam's favorite food is allowed.")
    S("two_viewers_overlapping", "What is Alex learning?", "alex", ["fact:alex:piano", "episode:alex:piano"], ["fact:jordan:activity_guitar", "episode:jordan:guitar"], explanation="Alex learns piano, not Jordan's guitar.")
    S("two_viewers_overlapping", "What dish is Sam making?", "sam", ["episode:sam:pasta", "fact:sam:activity_pasta"], ["episode:alex:recipe", "fact:alex:fav_food"], explanation="Sam makes pasta; Alex's ramen episode is unrelated.")
    S("two_viewers_overlapping", "What pet does Alex have?", "alex", ["fact:alex:dog"], ["fact:sam:cat", "fact:mia:pet"], explanation="Alex has dog Max; other viewers' pets must not appear.")
    S("two_viewers_overlapping", "What pet does Sam have?", "sam", ["fact:sam:cat"], ["fact:alex:dog", "fact:mia:pet"], explanation="Sam has cat Luna; other viewers' pets must not appear.")

    # 13. One viewer with multiple sessions (8)
    S("multi_session", "What did Alex do on the camping trip?", "alex", ["episode:alex:camping"], ["episode:sam:jazz", "episode:alex:tacos"], session="bench-alex-new", explanation="Alex's camping episode was recorded in another session.")
    S("multi_session", "What is Alex's Minecraft project?", "alex", ["episode:alex:castle", "fact:alex:activity_castle"], ["fact:sam:activity_mc", "episode:sam:minecraft"], session="bench-alex-new", explanation="Alex's castle project from another session.")
    S("multi_session", "What did Alex cook last month?", "alex", ["episode:alex:recipe"], ["episode:alex:tacos", "fact:sam:activity_pasta"], session="alex-s9", explanation="Alex's spicy ramen episode from another session.")
    S("multi_session", "What did Sam do on their first week at the hospital?", "sam", ["episode:sam:hospital"], ["episode:sam:movie", "episode:sam:cat"], session="bench-sam-new", explanation="Sam's hospital episode from an earlier session.")
    S("multi_session", "What happened with Sam's cat this morning?", "sam", ["episode:sam:cat"], ["episode:mia:kitten", "fact:mia:pet"], session="sam-s9", explanation="Sam's cat Luna episode across sessions.")
    S("multi_session", "What is Mia writing?", "mia", ["episode:mia:short_story", "fact:mia:activity_story"], ["episode:mia:fantasy", "fact:sara:novel"], session="bench-mia-new", explanation="Mia's story project from another session.")
    S("multi_session", "What new job did Jordan start?", "jordan", ["episode:jordan:promotion", "fact:jordan:job_new"], ["episode:jordan:guitar", "fact:jordan:job_old"], session="bench-jordan-new", explanation="Jordan's new job episode across sessions.")
    S("multi_session", "What happened at work with Alex's boss?", "alex", ["episode:alex:boss"], ["episode:sam:hospital", "fact:alex:boss"], session="alex-s9", explanation="Alex's boss deadline episode from an earlier session.")

    # 14. Memories recorded over several weeks (8)
    S("over_weeks", "What did Alex see on the camping trip a month ago?", "alex", ["episode:alex:camping"], ["episode:alex:tacos", "episode:alex:castle"], explanation="Episode recorded 32 days ago remains retrievable by meaning.")
    S("over_weeks", "What did Sam do fifty days ago for their nursing exam?", "sam", ["episode:sam:exam"], ["episode:sam:pasta", "episode:sam:movie"], explanation="Older episode 50 days ago should still match.")
    S("over_weeks", "What did Mia read three weeks ago?", "mia", ["episode:mia:fantasy"], ["episode:mia:plant", "episode:mia:kitten"], explanation="Episode 21 days ago about the dragon trilogy.")
    S("over_weeks", "What did Alex cook four weeks ago?", "alex", ["episode:alex:recipe"], ["episode:alex:tacos", "fact:alex:fav_food"], explanation="Episode 28 days ago about spicy ramen.")
    S("over_weeks", "What happened at the jazz club five weeks ago?", "sam", ["episode:sam:jazz"], ["episode:sam:movie", "episode:sam:pasta"], explanation="Episode 35 days ago at the jazz club.")
    S("over_weeks", "What happened when Mia moved last spring?", "mia", ["episode:mia:move"], ["episode:mia:short_story", "fact:mia:location_old"], explanation="Episode 45 days ago about moving to Lisbon.")
    S("over_weeks", "Where did Alex go hiking two months ago?", "alex", ["episode:alex:hiking_old"], ["episode:alex:castle", "fact:alex:location"], explanation="Episode 60 days ago about the hiking trip.")
    S("over_weeks", "What did you write to your viewers a month ago?", "alex", ["fact:sara:letter"], ["fact:sara:novel", "fact:sara:cookies"], explanation="Sara self memory recorded 30 days ago.")

    # 15. Memory questions where the correct answer is unknown (8)
    S("unknown_answer", "What is Alex's blood type?", "alex", [], ["fact:alex:name", "fact:alex:fav_food", "fact:alex:boss"], expect_empty=True, explanation="No blood type memory exists; empty result preferred over guessing.")
    S("unknown_answer", "What is Sam's shoe size?", "sam", [], ["fact:sam:job", "fact:sam:name", "fact:sam:cat"], expect_empty=True, explanation="No shoe size memory exists.")
    S("unknown_answer", "When is Mia's graduation ceremony?", "mia", [], ["fact:mia:goal_story", "fact:mia:location", "fact:mia:job"], expect_empty=True, explanation="No graduation event memory exists.")
    S("unknown_answer", "What car does Jordan drive?", "jordan", [], ["fact:jordan:job_new", "fact:jordan:fav_food", "fact:jordan:location_new"], expect_empty=True, explanation="No car memory exists.")
    S("unknown_answer", "What is Hikasha's favorite planet?", "alex", [], ["fact:sara:novel", "fact:sara:cookies", "fact:sara:playlist"], expect_empty=True, explanation="No planet memory exists for Hikasha.")
    S("unknown_answer", "What did Sam eat for breakfast yesterday?", "sam", [], ["episode:sam:pasta", "fact:sam:fav_food", "episode:sam:movie"], expect_empty=True, explanation="No breakfast episode exists; fact favorite food must not be guessed as breakfast.")
    S("unknown_answer", "What is Mia's phone number?", "mia", [], ["fact:mia:name", "fact:mia:location", "fact:mia:pet"], expect_empty=True, explanation="Private contact info not stored; must not invent.")
    S("unknown_answer", "Who is Alex's favorite superhero?", "alex", [], ["fact:alex:fav_food", "fact:alex:boss", "fact:alex:dog"], expect_empty=True, explanation="Only favorite food is stored; favorite superhero is unknown.")

    data = {
        "version": 1,
        "description": "Synthetic Sara memory retrieval benchmark (no private user data).",
        "memories": memories,
        "scenarios": scenarios,
    }
    labels = {m["label"] for m in memories}
    missing = []
    for s in scenarios:
        for lab in s["expected_relevant"] + s["expected_irrelevant"]:
            if lab not in labels:
                missing.append((s["id"], lab))
    if missing:
        raise SystemExit(f"Missing memory labels referenced by scenarios: {missing}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUT} with {len(memories)} memories and {len(scenarios)} scenarios")
    from collections import Counter
    print("Categories:", dict(Counter(s["category"] for s in scenarios)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
