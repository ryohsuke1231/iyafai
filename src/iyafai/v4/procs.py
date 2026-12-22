"""E-INTERP-NL (2026-12-17, docs/RADICAL_ARCH.md §7): can a core learn to *interpret* natural-language procedures it has never
seen, instead of memorising skills? (MLC, Lake & Baroni 2023, moved from toy grammars to EN/JA instructions.)

A sample: a list of words, then an instruction with 1-k operations in EN or JA, some of them *defined in the prompt* under a
made-up verb ("To zorp a list means to move the first word to the end."), then the result. Steps (notes) = the list after each op.
Every sample uses fresh made-up verbs, so they cannot be memorised; only the definitions can be read.

Splits (train never contains any of these):
  held pairs   ordered op pairs (a then b) listed in HELD_PAIRS never appear adjacent in training
  long         k = 5..6 operations (training k <= 4)
  para         instruction wording style 2 (training uses styles 0, 1)
Families for think.py: proc (train / mixed eval), proc_pair, proc_long, proc_para (test-only variants).
"""
from __future__ import annotations

import json
import os
import random
import zlib

WORDS = {"en": ["cat", "dog", "sun", "map", "pen", "cup", "hat", "box", "egg", "ice", "owl", "ant", "bee", "fig", "jar", "kit",
                "log", "net", "oak", "pig", "rug", "toy", "van", "web", "yak", "zip", "arm", "bus", "car", "elm"],
         "ja": ["ねこ", "いぬ", "そら", "うみ", "やま", "かわ", "はな", "とり", "くも", "ほし", "つき", "かぜ", "あめ", "ゆき", "もり",
                "いし", "みち", "まど", "いえ", "くつ", "かさ", "ふね", "すな", "たね", "ぬの", "えだ", "なべ", "はこ", "かぎ", "しお"]}

# op: (function(list, rng-free args), EN phrasings x3, JA phrasings x3); phrasing 2 is held out (para test)
OPS = {
    "rev": (lambda l: l[::-1],
            ["reverse the list", "put the words in the opposite order", "flip the order of the words"],
            ["リストを逆順にする", "単語の並びを反対にする", "語順をひっくり返す"]),
    "rot": (lambda l: l[1:] + l[:1],
            ["move the first word to the end", "send the first word to the back", "take the front word and append it at the end"],
            ["最初の単語を最後に移す", "先頭の語を末尾へ送る", "いちばん前の単語を後ろにつける"]),
    "rotr": (lambda l: l[-1:] + l[:-1],
             ["move the last word to the front", "bring the last word to the start", "take the final word and put it first"],
             ["最後の単語を先頭に移す", "末尾の語を先頭へ持ってくる", "いちばん後ろの単語を前に置く"]),
    "drop1": (lambda l: l[1:] if len(l) > 2 else l,
              ["remove the first word", "delete the first word", "throw away the word at the front"],
              ["最初の単語を消す", "先頭の語を取り除く", "いちばん前の単語を捨てる"]),
    "dropl": (lambda l: l[:-1] if len(l) > 2 else l,
              ["remove the last word", "delete the last word", "throw away the word at the end"],
              ["最後の単語を消す", "末尾の語を取り除く", "いちばん後ろの単語を捨てる"]),
    "swap": (lambda l: [l[-1]] + l[1:-1] + [l[0]] if len(l) > 1 else l,
             ["swap the first and the last word", "exchange the first word with the last one", "let the first and last words trade places"],
             ["最初と最後の単語を入れ替える", "先頭の語と末尾の語を交換する", "いちばん前と後ろの単語の場所を取り替える"]),
    "dupf": (lambda l: l[:1] + l,
             ["repeat the first word", "write the first word twice", "double the word at the front"],
             ["最初の単語を繰り返す", "先頭の語を二回書く", "いちばん前の単語を二つにする"]),
    "sort": (lambda l: sorted(l),
             ["sort the words alphabetically", "put the words in dictionary order", "arrange the words from A to Z"],
             ["単語を五十音順に並べる", "語を辞書の順に並べ替える", "単語をあいうえお順にそろえる"]),
    "evens": (lambda l: l[::2] if len(l) > 2 else l,
              ["keep every other word, starting with the first", "keep the 1st, 3rd, 5th... words", "drop every second word"],
              ["一つおきに単語を残す（最初から）", "1番目、3番目、5番目…の語を残す", "二つ目ごとの単語を消す"]),
    "mid": (lambda l: l[:len(l) // 2] + l[len(l) // 2 + 1:] if len(l) > 2 else l,
            ["remove the middle word", "delete the word in the middle", "take out the central word"],
            ["真ん中の単語を消す", "中央の語を取り除く", "まんなかの単語を抜く"]),
}
OPN = list(OPS)
# never trained; only ever appears through its definition (new-primitive test). Its wording reuses trained words.
NEW_OPS = {
    "rot2": (lambda l: l[2:] + l[:2],
             ["move the first two words to the end", "send the first two words to the back", "take the two front words and append them at the end"],
             ["最初の二つの単語を最後に移す", "先頭の二語を末尾へ送る", "前の二つの単語を後ろにつける"]),
    "drop2": (lambda l: l[2:] if len(l) > 3 else l,
              ["remove the first two words", "delete the first two words", "throw away the two words at the front"],
              ["最初の二つの単語を消す", "先頭の二語を取り除く", "前の二つの単語を捨てる"]),
}
HELD_PAIRS = {("rev", "rot"), ("sort", "swap"), ("dupf", "evens"), ("rotr", "mid"), ("drop1", "sort"), ("swap", "dupf")}
CONS, VOW = "bdfgklmnprstvz", "aeiou"

# Plan A: many phrasings per op from scripts/para_gen.py (env IYAFAI_PARA = *_verified.json). A fixed hash split keeps
# ~25% of the generated phrasings for testing only (proc_para then draws from those; training never sees them).
PARA = None
if os.environ.get("IYAFAI_PARA"):
    _raw = json.load(open(os.environ["IYAFAI_PARA"]))
    PARA = {op: {lg: {"train": [x for x in v if zlib.crc32(x.encode()) % 4], "test": [x for x in v if not zlib.crc32(x.encode()) % 4]}
                 for lg, v in d.items()} for op, d in _raw.items()}


def phrase_of(rng, table, o, lang, style, split):
    base = table[o][1 if lang == "en" else 2]
    if PARA is None or o not in PARA:
        return base[style]
    pool = PARA[o][lang]["test" if split == "para" else "train"]
    if split == "para":
        return rng.choice(pool + [base[2]]) if pool else base[2]
    return rng.choice(pool + base[:2]) if pool and rng.random() < 0.8 else base[style]
KANA = list("ポロドミザグネヌヘカキクケコサシスセソタチツテトナニ")


def made_up(rng, lang):
    if lang == "en":
        return "".join(rng.choice(CONS) + rng.choice(VOW) for _ in range(2)) + rng.choice(["", "p", "k", "x"])
    return "".join(rng.choice(KANA) for _ in range(3)) + "る"


def show(l, lang):
    return "[" + (", " if lang == "en" else "、").join(l) + "]"


def proc(rng, d, lang, style=0, split="train", p_def=0.5):
    """d = number of operations (training: 1..4). Returns q, steps (list after each op), answer."""
    style = int(style.__index__()) % 3
    if split == "para":
        style = 2
    elif style == 2:
        style = rng.choice([0, 1])
    k = d if split != "long" else max(d, rng.choice([5, 6]))
    ops = []
    while len(ops) < k:
        o = rng.choice(OPN)
        if ops and (ops[-1], o) in HELD_PAIRS and split != "pair":
            continue
        ops.append(o)
    if split == "pair":                                       # put one held pair in the sequence
        a, b = rng.choice(sorted(HELD_PAIRS))
        i = rng.randint(0, max(0, k - 2))
        ops[i:i + 2] = [a, b]
        ops = ops[:max(k, 2)]
    if split == "newop":                                      # one never-trained primitive, always via its definition
        ops[rng.randrange(len(ops))] = rng.choice(list(NEW_OPS))
    table = {**OPS, **NEW_OPS}
    n = rng.randint(4, 7)
    lst = rng.sample(WORDS[lang], n)
    # each op is either built-in (its phrase) or defined in the prompt under a fresh made-up verb (half the time)
    defs, parts, used = [], [], {}
    for o in ops:
        phrase = phrase_of(rng, table, o, lang, style, split)
        if rng.random() < p_def or o in NEW_OPS:
            if o not in used:
                v = made_up(rng, lang)
                used[o] = v
                defs.append(f"To {v} a list means to {phrase}." if lang == "en" else f"リストを{v}とは、{phrase}ことである。")
            v = used[o]
            parts.append(f"{v} it" if lang == "en" else f"{v}")
        else:
            parts.append(phrase)
    steps, cur = [], lst
    for o in ops:
        cur = table[o][0](cur)
        steps.append(show(cur, lang))
    if lang == "en":
        instr = ", then ".join(parts)
        q = " ".join(defs) + (" " if defs else "") + f"Start with {show(lst, lang)}. {instr[0].upper() + instr[1:]}. What is the list?"
    else:
        instr = "。次に".join(parts)
        q = " ".join(defs) + (" " if defs else "") + f"{show(lst, lang)}から始める。{instr}。リストはどうなる？"
    return q, steps, steps[-1]


def proc_pair(rng, d, lang, style=0):
    return proc(rng, max(d, 2), lang, style, split="pair")


def proc_long(rng, d, lang, style=0):
    return proc(rng, d, lang, style, split="long")


def proc_para(rng, d, lang, style=0):
    return proc(rng, d, lang, style, split="para")


def proc_def(rng, d, lang, style=0):
    """control: every op only through a fresh made-up verb's definition (chance level unless the definitions are read)."""
    return proc(rng, d, lang, style, p_def=1.0)


def proc_newop(rng, d, lang, style=0):
    return proc(rng, d, lang, style, split="newop")
