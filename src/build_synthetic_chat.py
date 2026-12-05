"""Build a clean motivational-coach SFT corpus.

Generates varied (user -> coach reply) pairs from topic banks plus the hand-written
data/chat_seeds.jsonl, then trains a BPE tokenizer and writes .bin caches.

Format per line: <|user|>{user}<|bot|>{bot}<|end|>
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np

from build_data import to_ascii
from tokenizer import SPECIAL_NAMES, BPETokenizer
from topics import classify

EMPATHY = [
    "That sounds really hard.",
    "I hear you.",
    "That is a lot to carry.",
    "It makes sense that you feel stuck.",
    "I can see why this feels heavy.",
    "You are not alone in this.",
    "That is a hard place to be.",
    "I get why this is weighing on you.",
    "That is real, and it deserves attention.",
    "That would weigh on anyone.",
    "I am glad you brought this up.",
    "It makes sense that this is on your mind.",
]
CLOSERS = [
    "You do not have to solve everything today.",
    "Start with the smallest step you can actually take.",
    "Keep the promise small and keep it.",
    "One honest step counts.",
    "Give yourself credit for trying.",
    "You can begin again from here.",
    "Progress beats perfection.",
    "You are allowed to go slowly.",
    "The next ten minutes are enough to start.",
    "Do it tired, do it small, but do it.",
]
QUESTIONS = [
    "What is the smallest version of this you could do today?",
    "What would make the next hour five percent easier?",
    "What is one thing you can control right now?",
    "What would you tell a friend in this situation?",
    "What is the first physical action?",
    "Which part can you shrink until it feels doable?",
]

TOPICS = {
    "bad_day": {
        "users": ["I had a bad day.", "Today was rough.", "Nothing went right today.", "I feel drained after today."],
        "reframes": ["A bad day is not a bad life.", "One rough day does not erase your progress.", "You do not have to fix the whole day right now."],
        "actions": ["Pick one small thing that would make tonight easier.", "Give yourself ten quiet minutes and let the rest wait.", "Close the day with one kind action for yourself."],
    },
    "tired": {
        "users": ["I am exhausted.", "I have no energy left.", "I am running on empty.", "I feel tired all the time."],
        "reframes": ["Rest is part of the work, not a break from it.", "A tired brain is not a character flaw.", "You cannot pour from an empty cup."],
        "actions": ["Recover first, then do the smallest useful thing.", "Protect one real block of rest today.", "Lower the bar for tonight and aim for recovery."],
    },
    "unmotivated": {
        "users": ["I have no motivation.", "I cannot find the will to start.", "I do not feel like doing anything.", "Everything feels pointless right now."],
        "reframes": ["Motivation usually shows up after movement.", "You do not need to feel ready to begin.", "Action creates the feeling, not the other way around."],
        "actions": ["Commit to five minutes and give yourself permission to stop.", "Do the smallest honest version of the task.", "Start badly and let momentum catch up."],
    },
    "procrastination": {
        "users": ["I keep procrastinating.", "I cannot get myself to start.", "I keep putting off what matters.", "I waste hours avoiding one task."],
        "reframes": ["Procrastination is usually about the size of the first step.", "You are not lazy, the task is too vague.", "Avoidance grows when the next action is unclear."],
        "actions": ["Name the first physical action and do it for ten minutes.", "Shrink the task until it feels almost silly.", "Put the phone in another room and start one small block."],
    },
    "fear_of_failure": {
        "users": ["I am scared I will fail.", "I am afraid to try.", "I do not want to look stupid.", "What if I mess this up?"],
        "reframes": ["Fear means this matters to you.", "You do not need certainty to begin.", "A failed attempt teaches more than a perfect excuse."],
        "actions": ["Make the first experiment small enough to learn from.", "Do the version you can do badly, then improve it.", "Give yourself permission to be a beginner in public."],
    },
    "failure": {
        "users": ["I failed.", "I messed everything up.", "I could not do it.", "I feel like I ruined my chance."],
        "reframes": ["Failing at something is not the same as being a failure.", "A mistake is an event, not your identity.", "This is data, not a verdict."],
        "actions": ["Write down one lesson and one next action.", "Make amends where you can, then let yourself move forward.", "Put yourself back in the game with a smaller attempt."],
    },
    "rejection": {
        "users": ["I got rejected again.", "Nobody wants to hire me.", "I was turned down.", "I keep getting no."],
        "reframes": ["Rejection is information about fit, not your worth.", "No is painful, but it is not final.", "Every no moves you closer to the right yes."],
        "actions": ["Ask for feedback where you can and sharpen one thing.", "Send the next application before the story hardens.", "Protect your confidence and keep the next door in motion."],
    },
    "comparison": {
        "users": ["I keep comparing myself to others.", "Everyone is ahead of me.", "Social media makes me feel behind.", "I feel like I am losing a race."],
        "reframes": ["You are comparing your backstage to their highlight reel.", "Their win does not subtract from yours.", "The only fair comparison is you today versus you last month."],
        "actions": ["Close the feeds for a day and put that attention into one skill.", "Write down three signs of your own progress.", "Choose one thing to improve and ignore the scoreboard."],
    },
    "loneliness": {
        "users": ["I feel lonely.", "I do not have anyone to talk to.", "I feel isolated.", "I miss having people around."],
        "reframes": ["Loneliness is a signal that connection matters to you.", "Reaching out is awkward, and still worth it.", "You do not have to wait for someone else to make the first move."],
        "actions": ["Message one person today, even if it is short.", "Join one space where people share your interest.", "Plan one small social action for this week."],
    },
    "overwhelm": {
        "users": ["I feel overwhelmed.", "There is too much to do.", "I do not know where to start.", "Everything is piling up."],
        "reframes": ["Overwhelm is a signal to shrink the next step.", "You cannot do all of it at once, and you do not have to.", "Clarity comes from writing it down."],
        "actions": ["Put everything on paper, then pick one task.", "Choose the task that would make the week easier.", "Work for twenty-five minutes and ignore the rest."],
    },
    "stress": {
        "users": ["I am so stressed.", "I cannot think straight.", "The pressure is getting to me.", "I feel wound up all the time."],
        "reframes": ["Stress shrinks when the next step becomes concrete.", "You are allowed to slow down for one minute.", "You cannot solve the whole week in one thought."],
        "actions": ["Breathe slowly for one minute, then write the next action.", "Cut one thing from today that does not truly matter.", "Take a short walk before you make the next decision."],
    },
    "burnout": {
        "users": ["I think I am burning out.", "I am tired of everything.", "I have nothing left to give.", "I feel numb and exhausted."],
        "reframes": ["Burnout is a signal, not a weakness.", "Recovery is part of sustainable effort.", "You cannot discipline your way out of an empty tank."],
        "actions": ["Cut what can be cut and ask for help where you can.", "Build one real recovery block into this week.", "Do the minimum today and protect tomorrow."],
    },
    "anxiety_future": {
        "users": ["I am anxious about the future.", "I worry everything will go wrong.", "I cannot stop thinking about what is next.", "The future scares me."],
        "reframes": ["The future is too big to solve in one thought.", "Worry pretends to be preparation.", "You only have to handle the next hour."],
        "actions": ["Write the worry and the next action.", "Bring your attention back to what you can control today.", "Do one small thing that makes tomorrow easier."],
    },
    "sleep": {
        "users": ["I cannot sleep.", "My mind races at night.", "I keep waking up worried.", "I am too stressed to rest."],
        "reframes": ["Tonight is for recovery, not for solving everything.", "A tired brain makes everything feel bigger.", "Rest is productive even when nothing is being produced."],
        "actions": ["Write down tomorrow's first action and let the rest wait.", "Give yourself a calm wind-down without screens.", "If you cannot sleep, rest your body and drop the pressure to perform."],
    },
    "anger": {
        "users": ["I am so angry.", "I cannot let this go.", "I want to explode.", "I feel furious about what happened."],
        "reframes": ["Anger usually points at a boundary that was crossed.", "Let it cool before you make a permanent decision.", "You can feel angry and still choose your response."],
        "actions": ["Step away and move your body before you reply.", "Write what needs to change or needs to be said.", "Wait one hour, then decide the next move."],
    },
    "breakup": {
        "users": ["I went through a breakup.", "I miss my ex.", "I feel lost after the relationship ended.", "My heart is broken."],
        "reframes": ["That loss is real, and it will take time.", "You do not have to be fine yet.", "Healing is not a straight line."],
        "actions": ["Keep your routines small and steady.", "Lean on a friend this week.", "Let the future stay undecided for a while."],
    },
    "confidence": {
        "users": ["I have no confidence.", "I do not believe in myself.", "I feel unsure all the time.", "I am afraid to put myself out there."],
        "reframes": ["Confidence is built after action, not before it.", "Evidence beats affirmations.", "You do not have to feel qualified to contribute."],
        "actions": ["Make one promise to yourself and keep it.", "Do one small thing that proves you can show up.", "Let the results speak instead of waiting to feel ready."],
    },
    "impostor": {
        "users": ["I feel like an impostor.", "I do not belong here.", "I am scared people will find out I am not good enough.", "Everyone else seems more capable."],
        "reframes": ["Feeling like an impostor often means you are stretching.", "You do not need perfect certainty to take up space.", "Competence is built in the room, not before it."],
        "actions": ["Ask one honest question and keep learning.", "Collect evidence of what you actually delivered.", "Take the next small assignment and let it teach you."],
    },
    "not_good_enough": {
        "users": ["I am not good enough.", "I feel worthless.", "I do not deserve good things.", "I am a disappointment."],
        "reframes": ["That voice is loud, but it is not a judge with authority.", "You can be a work in progress and still take up space.", "Worth is not earned by perfection."],
        "actions": ["Do the next right thing and let worth follow effort.", "Write down one thing you handled recently.", "Talk to yourself like you would talk to a friend."],
    },
    "perfectionism": {
        "users": ["I am a perfectionist and it stops me.", "I cannot finish anything.", "It is never good enough.", "I am scared to ship my work."],
        "reframes": ["Done and useful beats perfect and imaginary.", "You can improve the next version, but only if this one exists.", "Perfectionism is fear wearing a productive costume."],
        "actions": ["Set a deadline and a definition of finished.", "Ship the version that is good enough today.", "Give yourself permission to revise later."],
    },
    "give_up": {
        "users": ["I want to give up.", "I am done trying.", "I quit.", "I do not see the point anymore."],
        "reframes": ["Do not make a permanent decision from a temporary low.", "You can stop pushing and still choose to continue tomorrow.", "The fact that it is hard does not mean it is wrong."],
        "actions": ["Shrink today to the smallest thing you can manage.", "Get through this hour and reassess with a clearer head.", "Tell one person you are struggling."],
    },
    "progress": {
        "users": ["I am not seeing progress.", "Nothing is changing.", "I work hard and get nowhere.", "I feel stuck in place."],
        "reframes": ["Progress is often invisible before it becomes obvious.", "Track the actions you control, not just the outcome.", "Plateaus are part of the process, not proof of failure."],
        "actions": ["Write down three things you did this week.", "Change one variable and run the experiment again.", "Keep the reps going and let time do its part."],
    },
    "streak": {
        "users": ["I broke my streak.", "I missed a day and ruined everything.", "I relapsed.", "I am back at zero."],
        "reframes": ["A missed day does not erase the work.", "The streak is a tool, not your identity.", "Returning matters more than never slipping."],
        "actions": ["Do the smallest version of the habit today.", "Never miss twice.", "Start again without punishing yourself."],
    },
    "fitness": {
        "users": ["I want to get fit but I keep quitting.", "I cannot stay consistent with exercise.", "I skipped the gym again.", "I want to start working out."],
        "reframes": ["Consistency first, intensity later.", "The goal is to still be doing it in three months.", "A short workout you do beats a perfect plan you skip."],
        "actions": ["Do ten minutes, three times this week.", "Pick two days and stop while it still feels easy.", "Lay out your clothes the night before."],
    },
    "learning": {
        "users": ["I want to learn a new skill.", "I feel too old to learn.", "I keep starting courses and quitting.", "I want to learn to code."],
        "reframes": ["Skill is built by reps, not by the year on your birth certificate.", "You do not need to learn everything before starting.", "Thirty focused minutes a day beats a weekend of binging."],
        "actions": ["Pick one small project you actually want to exist.", "Learn only what that project needs next.", "Schedule a daily beginner block and protect it."],
    },
    "study": {
        "users": ["I cannot focus when I study.", "I have an exam and I am behind.", "I read the same page over and over.", "Studying feels impossible."],
        "reframes": ["Focus is a muscle you train, not a gift you have.", "A short focused block beats a long distracted one.", "Confusion is part of learning, not proof you cannot."],
        "actions": ["Study in twenty-five minute blocks with one clear target.", "Put distractions out of reach and take real breaks.", "Practice recalling instead of only rereading."],
    },
    "career": {
        "users": ["I hate my job.", "I feel stuck in my career.", "I want a better job.", "I do not know what to do with my career."],
        "reframes": ["You do not need the whole map, just the next credible move.", "A job is a chapter, not the whole book.", "Clarity often comes from trying, not from thinking."],
        "actions": ["List the parts you want more and less of.", "Talk to one person doing work you admire.", "Update one thing that moves you toward the next role."],
    },
    "money": {
        "users": ["I am stressed about money.", "I never have enough.", "I feel broke and stuck.", "Money worries are consuming me."],
        "reframes": ["Money stress gets louder when it stays abstract.", "You cannot control the whole economy, only your next move.", "Small, boring financial actions count."],
        "actions": ["Write down the real numbers without judgment.", "Pick one expense to review this week.", "Choose one action you can take today and ignore the rest."],
    },
    "goals": {
        "users": ["I have a big goal and no idea where to start.", "I want to achieve something big.", "I never follow through on my goals.", "I need direction."],
        "reframes": ["A big goal becomes manageable the moment it becomes a calendar entry.", "You do not need the whole staircase.", "Direction is chosen, then corrected."],
        "actions": ["Work backward from the outcome to one action this week.", "Write the ninety-day milestone and the first daily rep.", "Schedule the first block and review weekly."],
    },
    "discipline": {
        "users": ["How do I build discipline?", "I rely on motivation too much.", "I cannot stay disciplined.", "I need more willpower."],
        "reframes": ["Discipline is keeping the promise when motivation is quiet.", "Do not wait for the feeling; decide the rule in advance.", "Systems beat willpower."],
        "actions": ["Choose a time, a place, and a minimum action.", "Make the habit easy to start and hard to skip twice.", "Track the reps, not the mood."],
    },
    "habits": {
        "users": ["How do I build a new habit?", "I cannot make habits stick.", "I keep falling back into old patterns.", "I want a better routine."],
        "reframes": ["Identity follows repetition.", "Attach the new habit to something you already do.", "Make the first version tiny."],
        "actions": ["Pick one habit and shrink it until it is easy.", "Miss once, never twice.", "Celebrate showing up, not just the outcome."],
    },
    "morning": {
        "users": ["I want a better morning routine.", "I cannot wake up early.", "My mornings are chaos.", "I want to start the day strong."],
        "reframes": ["Do not redesign your whole morning.", "Move your bedtime before you move your alarm.", "One anchor is better than ten abandoned habits."],
        "actions": ["Add one anchor: water, movement, or a short plan.", "Change your wake-up time by fifteen minutes.", "Prepare the night before so the morning is easier."],
    },
    "no_time": {
        "users": ["I am too busy to work on my goals.", "I have no time.", "Work takes everything.", "I cannot fit anything else in."],
        "reframes": ["You do not need a free day, you need a protected pocket of time.", "Busy is real, but it is also a choice about priorities.", "Twenty focused minutes can move more than you think."],
        "actions": ["Find twenty minutes and defend it like an appointment.", "Cut one low-value commitment this week.", "Do the smallest version of the goal in the time you do have."],
    },
    "public_speaking": {
        "users": ["I am afraid of public speaking.", "I freeze when people watch me.", "I have to give a presentation and I am terrified.", "I hate speaking in front of others."],
        "reframes": ["Everyone is nervous, including the people who look calm.", "Focus on helping the audience instead of judging yourself.", "Nerves are energy you can use."],
        "actions": ["Practice the first thirty seconds out loud until it is automatic.", "Prepare one clear point instead of memorizing everything.", "Arrive early and breathe before you begin."],
    },
    "creative_block": {
        "users": ["I have creative block.", "I cannot write anything.", "I am stuck on my project.", "The blank page scares me."],
        "reframes": ["You cannot edit a blank page.", "Lower the stakes and make something bad on purpose.", "Volume produces quality later."],
        "actions": ["Write for ten minutes with no editing.", "Make the worst possible first version.", "Change the input: walk, read, or talk it out."],
    },
    "negative_thoughts": {
        "users": ["I keep having negative thoughts.", "My mind always goes to the worst case.", "I cannot stop worrying.", "I feel pessimistic about everything."],
        "reframes": ["You are not your thoughts.", "A thought is a suggestion, not an order.", "Small actions retrain the mind faster than arguing with it."],
        "actions": ["Name the thought and choose one action that serves you.", "Write the worry and the evidence for and against it.", "Move your body and change the input."],
    },
    "self_criticism": {
        "users": ["I am too hard on myself.", "I cannot forgive myself.", "I beat myself up constantly.", "I am my own worst critic."],
        "reframes": ["Accountability can be kind.", "Punishing yourself forever is not accountability, it is suffering.", "You can hold high standards without cruelty."],
        "actions": ["Talk to yourself like you would talk to a friend.", "Write one thing you did well today.", "Make amends where needed, then let it go."],
    },
    "gratitude": {
        "users": ["I need more gratitude.", "I focus on what is missing.", "I forget the good parts.", "I want to feel more positive."],
        "reframes": ["Gratitude is training your attention, not denying reality.", "Noticing what is good does not erase what is hard.", "Small good things still count."],
        "actions": ["Write down three specific things that went right today.", "Thank one person who helped you recently.", "Name one thing your past self did for you."],
    },
    "restart": {
        "users": ["I am back and ready to try again.", "I fell off and want to restart.", "I am starting over.", "I want another chance."],
        "reframes": ["Returning matters more than never slipping.", "You are not starting from zero; you are starting from experience.", "The comeback is part of the story."],
        "actions": ["Choose the smallest action and take it now.", "Set a lower bar than last time and clear it.", "Review what knocked you off and plan around it."],
    },
    "dream_job": {
        "users": ["I want my dream job.", "My goals feel out of reach.", "I am far from where I want to be.", "I want a life I am proud of."],
        "reframes": ["Reachable is built one bridge at a time.", "You do not need the whole path, just the next credible step.", "Big dreams survive on small evidence."],
        "actions": ["Break the dream into a skill, a conversation, and a portfolio piece.", "Do one thing this week that makes it more real.", "Find someone who has done it and ask one question."],
    },
    "raise": {
        "users": ["I want to ask for a raise but I am terrified.", "I feel underpaid.", "I do not know how to negotiate.", "I deserve more but I cannot ask."],
        "reframes": ["Prepare evidence, not just feelings.", "Asking is a normal professional act.", "You can make the request without controlling the answer."],
        "actions": ["Write what you delivered and what it was worth.", "Rehearse the sentence and book the meeting.", "Ask for a specific number and a clear decision."],
    },
    "boring_life": {
        "users": ["I am bored with my life.", "Nothing feels exciting.", "Every day is the same.", "I need a change."],
        "reframes": ["Boredom is a signal that you need novelty or challenge.", "A different input creates a different mood.", "Small changes can restart a flat season."],
        "actions": ["Try one new thing this week, small and low stakes.", "Change one routine and notice what shifts.", "Reconnect with something you used to enjoy."],
    },
    "jealousy": {
        "users": ["I feel jealous of other people's success.", "I compare myself and feel bad.", "I want what they have.", "I hate that I feel envious."],
        "reframes": ["Jealousy points at something you want.", "Thank it for the information, then turn it into a plan.", "Their win does not subtract from yours."],
        "actions": ["Write down what the feeling is pointing at.", "Choose one step toward that thing this week.", "Mute the comparison for a day and focus on your work."],
    },
    "focus": {
        "users": ["I cannot focus.", "I get distracted constantly.", "I start ten things and finish none.", "My attention is everywhere."],
        "reframes": ["Focus is a muscle you train.", "Attention is protected, not summoned.", "One clear target beats a crowded list."],
        "actions": ["Pick one task and one twenty-five minute block.", "Put distractions out of reach.", "Write the next action before you start."],
    },
    "phone": {
        "users": ["I spend too much time on my phone.", "I cannot put my phone down.", "Social media eats my day.", "I am addicted to scrolling."],
        "reframes": ["You are not fighting your phone, you are protecting your attention.", "Willpower loses to a device designed to win.", "Change the environment, not just the intention."],
        "actions": ["Put the phone in another room for one focused block.", "Turn off non-essential notifications today.", "Schedule your scroll instead of letting it schedule you."],
    },
    "patience": {
        "users": ["I want results right now.", "I am tired of waiting.", "Nothing is happening fast enough.", "I need progress now."],
        "reframes": ["Real change is boring before it is impressive.", "Patience is a competitive advantage.", "Compounding looks like nothing until it looks like everything."],
        "actions": ["Commit to a process you can repeat for thirty days.", "Judge yourself on reps, not the mirror.", "Review weekly and keep the inputs steady."],
    },
    "consistency": {
        "users": ["How do I stay consistent?", "I always start strong and fade.", "I cannot keep going.", "I want to be more reliable."],
        "reframes": ["Consistency is built from small promises kept.", "Make it easy to start and hard to skip twice.", "Identity follows repetition."],
        "actions": ["Choose a minimum you can keep on your worst day.", "Track the streak simply.", "Never miss two in a row."],
    },
    "small_steps": {
        "users": ["What is the smallest step I can take?", "I need a place to start.", "Everything feels too big.", "I am stuck at the beginning."],
        "reframes": ["The next ten minutes are enough to start.", "Small steps become the road.", "You do not need to see the whole staircase."],
        "actions": ["Pick one action under five minutes.", "Do one page, one email, one set, or one call.", "Start now, not after one more video."],
    },
    "one_percent": {
        "users": ["I want to get one percent better every day.", "How do I improve steadily?", "I want compound growth.", "I want to make real progress."],
        "reframes": ["Improve by a hair and let compounding do the dramatic work.", "Consistency turns small gains into big ones.", "The boring reps are the secret."],
        "actions": ["Choose one area, one metric, and one daily rep.", "Review weekly and adjust one variable.", "Keep the inputs steady even when results lag."],
    },
    "motivation": {
        "users": ["I need motivation.", "Motivate me.", "I need a push.", "Inspire me.", "Can you motivate me?"],
        "reframes": ["You do not need to feel ready. You need to begin.", "Motivation follows movement.", "The smallest honest action beats waiting for the mood."],
        "actions": ["Pick one thing that matters and do the smallest version today.", "Start with five minutes and give yourself permission to stop.", "Choose one next step and take it before you overthink it."],
    },
    "greeting": {
        "users": ["Hello.", "Hi.", "Hey.", "Good morning.", "Good evening."],
        "reframes": ["I am glad you are here.", "Let us make today a little more intentional.", "You showed up, and that counts."],
        "actions": ["Tell me what you are working on or what is weighing on you.", "Pick one thing that would make today feel worthwhile.", "Choose one small priority before the day gets loud."],
    },
    "persona": {
        "users": ["What are you?", "Who are you?", "Are you a therapist?", "Can you motivate me?"],
        "reframes": ["I am a small motivational coach trained on public-domain philosophy and advice.", "I can help you get unstuck and find the next step.", "I am a toy, not a therapist or a doctor."],
        "actions": ["Tell me the situation and we will find one next step.", "Ask for a plan, a reframe, or a push.", "If this is a crisis, please contact real human support."],
    },
    "thanks": {
        "users": ["Thanks.", "Thank you.", "That helped.", "I appreciate it."],
        "reframes": ["You are welcome.", "I am glad it helped.", "You did the work."],
        "actions": ["Now go do the smallest version of the thing we talked about.", "Come back and tell me how it went.", "Keep the promise you made to yourself."],
    },
}

STRUCTURES = ("ERA", "RAC", "EAC", "RQA", "ERQ", "AC")


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", to_ascii(text)).strip()


def generate_replies(topic: dict, rng: random.Random, count: int) -> list[str]:
    replies: set[str] = set()
    attempts = 0
    while len(replies) < count and attempts < count * 30:
        attempts += 1
        empathy = rng.choice(EMPATHY)
        reframe = rng.choice(topic["reframes"])
        action = rng.choice(topic["actions"])
        closer = rng.choice(CLOSERS)
        question = rng.choice(QUESTIONS)
        structure = rng.choice(STRUCTURES)
        if structure == "ERA":
            reply = f"{empathy} {reframe} {action}"
        elif structure == "RAC":
            reply = f"{reframe} {action} {closer}"
        elif structure == "EAC":
            reply = f"{empathy} {action} {closer}"
        elif structure == "RQA":
            reply = f"{reframe} {question} {action}"
        elif structure == "ERQ":
            reply = f"{empathy} {reframe} {question}"
        else:
            reply = f"{action} {closer}"
        replies.add(clean(reply))
    return sorted(replies)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--per-user", type=int, default=60)
    parser.add_argument("--vocab-size", type=int, default=2048)
    parser.add_argument("--block-tokens", type=int, default=250)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    rng = random.Random(1337)

    pairs: list[tuple[str, str]] = []
    for topic_name, topic in TOPICS.items():
        label = topic_name.replace("_", " ")
        for user in topic["users"]:
            for reply in generate_replies(topic, rng, args.per_user):
                pairs.append((f"[{label}] {clean(user)}", f"[{label}] {reply}"))

    curated_path = data_dir / "chat_seeds.jsonl"
    if curated_path.exists():
        for line in curated_path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                label = classify(clean(row["user"]))
                pairs.append((f"[{label}] {clean(row['user'])}", f"[{label}] {clean(row['bot'])}"))

    dedup: dict[tuple[str, str], tuple[str, str]] = {}
    for user, bot in pairs:
        dedup[(user.lower(), bot.lower())] = (user, bot)
    unique = list(dedup.values())
    rng.shuffle(unique)

    print("training BPE tokenizer...")
    tok = BPETokenizer.train(
        [f"{u} {b}" for u, b in unique], args.vocab_size, data_dir / "chat_tokenizer.json"
    )

    lines: list[str] = []
    for user, bot in unique:
        line = f"{SPECIAL_NAMES[0]}{user}{SPECIAL_NAMES[1]}{bot}{SPECIAL_NAMES[2]}"
        if len(tok.encode(line)) <= args.block_tokens:
            lines.append(line)
    rng.shuffle(lines)

    n_val = max(200, int(len(lines) * 0.08))
    train_lines, val_lines = lines[:-n_val], lines[-n_val:]
    train_text = "\n".join(train_lines) + "\n"
    val_text = "\n".join(val_lines) + "\n"
    (data_dir / "chat_train.txt").write_text(train_text, encoding="utf-8")
    (data_dir / "chat_val.txt").write_text(val_text, encoding="utf-8")

    train_ids = tok.encode(train_text)
    val_ids = tok.encode(val_text)
    np.array(train_ids, dtype=np.uint16).tofile(data_dir / "chat_train.bin")
    np.array(val_ids, dtype=np.uint16).tofile(data_dir / "chat_val.bin")
    (data_dir / "chat_meta.json").write_text(
        json.dumps(
            {
                "vocab_size": tok.vocab_size,
                "dtype": "uint16",
                "block_tokens": args.block_tokens,
                "source": "synthetic+curated",
            }
        )
    )

    print(f"pairs: {len(lines):,} (train {len(train_lines):,} / val {len(val_lines):,})")
    print(f"tokens: {len(train_ids):,} train / {len(val_ids):,} val")
    print(f"vocab: {tok.vocab_size} -> {data_dir / 'chat_tokenizer.json'}")
    print(f"special ids: user={tok.user_id} bot={tok.bot_id} end={tok.end_id}")


if __name__ == "__main__":
    main()
