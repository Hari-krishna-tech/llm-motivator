"""Keyword topic classifier used as a conditioning hint for the coach model."""
from __future__ import annotations

TOPIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "bad day": ("bad day", "rough day", "terrible day", "nothing went right", "drained"),
    "tired": ("exhausted", "no energy", "tired", "run down", "sleepy"),
    "unmotivated": ("no motivation", "unmotivated", "cannot find the will", "do not feel like", "pointless"),
    "procrastination": ("procrastinat", "putting off", "avoid", "cannot start", "wasting time"),
    "fear of failure": ("scared", "afraid", "fear", "terrified", "what if i fail", "look stupid"),
    "failure": ("i failed", "failure", "messed up", "ruined", "could not do it"),
    "rejection": ("rejected", "turned down", "no one wants", "getting no", "not hired"),
    "comparison": ("compare", "ahead of me", "behind", "social media", "everyone else"),
    "loneliness": ("lonely", "isolated", "no one to talk", "alone"),
    "overwhelm": ("overwhelm", "too much to do", "piling up", "where to start"),
    "stress": ("stressed", "stress", "pressure", "wound up", "cannot think"),
    "burnout": ("burnout", "burnt out", "nothing left", "numb"),
    "anxiety_future": ("anxious about the future", "worry", "scared of the future", "what is next"),
    "sleep": ("cannot sleep", "insomnia", "racing mind", "wake up"),
    "anger": ("angry", "furious", "rage", "explode", "cannot let this go"),
    "breakup": ("breakup", "broke up", "my ex", "heartbroken", "relationship ended"),
    "confidence": ("no confidence", "believe in myself", "unsure", "self-esteem"),
    "impostor": ("impostor", "do not belong", "find out", "not capable"),
    "not good enough": ("not good enough", "worthless", "do not deserve", "disappointment"),
    "perfectionism": ("perfectionis", "never good enough", "cannot finish", "my work is not"),
    "give up": ("give up", "done trying", "i quit", "no point"),
    "progress": ("no progress", "not seeing progress", "stuck in place", "get nowhere"),
    "streak": ("streak", "relapse", "missed a day", "starting over"),
    "fitness": ("get fit", "stay fit", "fitness", "workout", "gym", "exercise", "muscle", "weight", "lose weight"),
    "learning": ("learn", "course", "code", "coding", "skill", "beginner"),
    "study": ("study", "exam", "exams", "exam next week", "behind in class", "school"),
    "career": ("job", "career", "work", "boss", "promotion", "business", "startup", "my own business", "start a business", "company"),
    "money": ("money", "broke", "debt", "finances", "underpaid", "raise"),
    "goals": ("goal", "direction", "big goal", "follow through", "where to start"),
    "discipline": ("discipline", "willpower", "self-control", "motivation too much"),
    "habits": ("habit", "routine", "make it stick", "old patterns"),
    "morning": ("morning routine", "wake up early", "mornings", "start the day"),
    "no_time": ("no time", "too busy", "busy", "fit anything"),
    "public speaking": ("public speaking", "presentation", "speak in front", "audience"),
    "creative block": ("creative block", "blank page", "writer's block", "stuck on my project"),
    "negative thoughts": ("negative thoughts", "worst case", "pessimis", "overthink"),
    "self-criticism": ("hard on myself", "forgive myself", "beat myself up", "worst critic"),
    "gratitude": ("gratitude", "grateful", "positive", "what is missing"),
    "restart": ("starting over", "restart", "back again", "try again", "another chance"),
    "dream job": ("dream job", "out of reach", "life i want", "proud of"),
    "boring life": ("bored", "boring", "same every day", "need a change"),
    "jealousy": ("jealous", "envious", "want what they have"),
    "focus": ("cannot focus", "distracted", "attention", "finish none"),
    "phone": ("phone", "scrolling", "social media"),
    "patience": ("results now", "tired of waiting", "not fast enough", "impatient"),
    "consistency": ("consistent", "start strong", "keep going", "reliable"),
    "small steps": ("smallest step", "place to start", "too big", "beginning"),
    "one percent": ("one percent", "compound", "steadily", "improve daily"),
    "motivation": ("need motivation", "motivate me", "motivate myself", "inspire me", "something motivating", "i need a push"),
    "greeting": ("hello", "hi ", "hey", "good morning", "good evening"),
    "persona": ("what are you", "who are you", "therapist", "can you motivate"),
    "thanks": ("thanks", "thank you", "helped", "appreciate"),
}
GENERAL = "general"


def classify(text: str) -> str:
    low = " " + text.lower().strip() + " "
    best = GENERAL
    best_score = 0
    for label, keywords in TOPIC_KEYWORDS.items():
        score = 0
        for kw in keywords:
            if kw in low:
                score += len(kw)
        if score > best_score:
            best_score = score
            best = label
    return best


def hint(text: str) -> str:
    return f"[{classify(text)}] {text}"
