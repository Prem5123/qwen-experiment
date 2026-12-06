#!/usr/bin/env python3
"""Deterministic generator of varied, non-memorised English prose for long-context oracle prompts.

usage: python3 gen_prose.py N_PARAGRAPHS SEED > out.txt
Standard library only; output depends only on (N_PARAGRAPHS, SEED) and this file.
"""
import random
import sys

NAMES = ["Mara", "Tobias", "Ines", "Oskar", "Leila", "Henrik", "Priya", "Danilo", "Agnes", "Yusuf", "Clara", "Matteo"]
PLACES = ["the harbour town", "a mountain village", "the old observatory", "a crowded railway station",
          "the river delta", "an abandoned textile mill", "the university library", "a fishing cooperative",
          "the desert research camp", "a small bakery on the corner", "the botanical garden", "the city archive"]
OBJECTS = ["a cracked compass", "a bundle of letters", "a hand-drawn map", "an unfinished violin", "a box of seeds",
           "a broken pocket watch", "a ledger of debts", "a faded photograph", "a jar of copper coins", "a weather diary"]
TIMES = ["Early one autumn morning", "Late in the winter", "On the first warm day of spring", "During the long drought",
         "Just after the festival", "In the week before the elections", "On a foggy Tuesday", "At the end of the harvest"]
FEELINGS = ["uneasy", "curious", "hopeful", "exhausted", "stubbornly cheerful", "quietly furious", "nostalgic", "restless"]
VERBS = ["discovered", "argued about", "carefully repaired", "tried to sell", "hid", "catalogued", "inherited", "lost"]
TOPICS = ["the price of grain", "the new bridge", "a rumour about the mayor", "the migration of the cranes",
          "an old family quarrel", "the flooding of the lower streets", "a missing schoolteacher", "the closing of the mine"]
REFLECT = [
    "Nobody could say for certain why it mattered so much, but everyone agreed that it did.",
    "It was the kind of detail that people forget for years and then remember all at once.",
    "Looking back, the whole affair seemed both smaller and stranger than it had at the time.",
    "Some of the neighbours later claimed they had seen it coming, though none of them had said a word.",
    "The explanation, when it finally came, was disappointingly ordinary.",
    "For a while the conversation drifted to other things, as conversations do.",
    "What surprised them most was how quickly the routine of the place reasserted itself.",
    "There is a particular silence that follows a decision nobody wanted to make.",
]


def sentence(r):
    kind = r.randrange(6)
    a, b = r.sample(NAMES, 2)
    if kind == 0:
        return f"{r.choice(TIMES)}, {a} {r.choice(VERBS)} {r.choice(OBJECTS)} in {r.choice(PLACES)}."
    if kind == 1:
        return f"{a} felt {r.choice(FEELINGS)} when {b} brought up {r.choice(TOPICS)} over dinner."
    if kind == 2:
        n = r.randint(2, 97)
        return f"According to {b}, it had taken {n} days and at least {r.randint(2, 9)} false starts to get that far."
    if kind == 3:
        return f"In {r.choice(PLACES)}, people still talked about {r.choice(TOPICS)}, although the details changed with every telling."
    if kind == 4:
        return f"\"You should not have {r.choice(VERBS)} it,\" {a} said, and {b} did not answer for a long time."
    return r.choice(REFLECT)


def main():
    n_par = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1234
    r = random.Random(seed)
    paras = [" ".join(sentence(r) for _ in range(r.randint(4, 8))) for _ in range(n_par)]
    sys.stdout.write("\n\n".join(paras) + "\n")


if __name__ == "__main__":
    main()
