"""Simulated speech-recognition errors on what the caller said, so the agent (and the transcript) see an ASR-like
version of the caller's words, as on a real call. This is a simulation, not a real ASR system: confusions are
hand-written for common Hinglish/Tanglish phone-line errors."""
from __future__ import annotations

import random
import re

# per-word probabilities: (substitute, drop, insert filler)
LEVELS = {"none": (0.0, 0.0, 0.0), "light": (0.06, 0.03, 0.04), "heavy": (0.16, 0.08, 0.08)}

CONFUSIONS = {
    "nahi": ["nai", "na", "nahin"], "theek": ["tik", "thik", "teek"], "hai": ["he", "hain", "ai"],
    "kal": ["call", "kaal"], "call": ["kal", "cal"], "haan": ["han", "ha", "aan"], "main": ["mein", "may"],
    "hazaar": ["hazar", "hajar"], "hoon": ["hun", "hu"], "baad": ["bad", "baat"], "baat": ["baad", "bat"],
    "subah": ["suba", "soba"], "shaam": ["sham", "same"], "saturday": ["saturn day", "sat"],
    "sunday": ["sun day", "monday"], "monday": ["sunday", "mon day"], "lakh": ["lack", "lag"],
    "ok": ["okay", "o"], "sir": ["sar", "sur"], "illa": ["ila", "illai"], "seri": ["sari", "sri"],
    "aama": ["ama", "amma"], "enna": ["ena", "anna"], "romba": ["rumba", "romb"], "naalaiku": ["nalaiku", "nalaku"],
    "paravaala": ["paravala", "parava"], "vendaam": ["vendam", "venda"], "kaasu": ["kasu", "gaasu"],
    "two": ["to", "too"], "four": ["for"], "eight": ["ate"], "fifty": ["fifteen"], "fifteen": ["fifty"],
    "sixty": ["sixteen"], "thirty": ["thirteen"], "pincode": ["pin code", "pinkod"], "upi": ["you pee", "u p i"],
}
FILLERS = ["umm", "haan", "aa", "matlab", "uh", "hello"]
_WORD = re.compile(r"^(\W*)(\w+)(\W*)$")


def _swap_digit(tok: str, rng: random.Random) -> str:
    i = rng.randrange(len(tok))
    return tok[:i] + str(rng.randrange(10)) + tok[i + 1:]


def corrupt(text: str, rng: random.Random, level: str = "light") -> str:
    p_sub, p_drop, p_fill = LEVELS[level]
    if level == "none":
        return text
    out = []
    for tok in text.split():
        m = _WORD.match(tok)
        r = rng.random()
        if r < p_drop:
            continue
        if r < p_drop + p_sub and m:
            pre, word, post = m.groups()
            low = word.lower()
            if low in CONFUSIONS:
                tok = pre + rng.choice(CONFUSIONS[low]) + post
            elif word.isdigit() and len(word) > 1:
                tok = pre + _swap_digit(word, rng) + post
        out.append(tok)
        if rng.random() < p_fill:
            out.append(rng.choice(FILLERS))
    return " ".join(out) or text
