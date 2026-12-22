"""A5 procedurally generated reasoning tasks with written solution steps (teacher CoT) and an exact answer.
Difficulty d (>=1) controls the number of steps; Curriculum raises d per family when accuracy is high
(Reasoning-Gym style). EN and JA surface forms share the same underlying problem.

Families
  chain    variable chain: a=7. b=a+5. c=b*2. ... what is <last>?      steps: "b=12", "c=24", ...
  track    object tracking: who holds the ball after a sequence of passes / swaps
  arith    multi-operand expression evaluated left to right with intermediate results
  word     templated word problems (buy / give / lose / double), EN or JA
"""
from __future__ import annotations

import random

NAMES_EN = ["Ann", "Bob", "Cat", "Dan", "Eve", "Fay", "Gus", "Hal"]
NAMES_JA = ["アキ", "ベン", "チカ", "ダイ", "エミ", "フミ", "ゴロウ", "ハナ"]
VARS = list("abcdefghjkmnpqrstuvwxyz")


# Surface styles: 0, 1 are used in training; 2 is held out (paraphrase test). Same underlying problem in every style.
TRAIN_STYLES = (0, 1)
HELD_STYLE = 2
# Style 3 (para2 test, 2026-12-15): only words of the training styles, but a new sentence structure (question/instruction
# moved to the front or end). Style 2 turned out to be 44% never-trained tokens (add/subtract/...), i.e. a vocabulary test.
PARA2_STYLE = 3
# Novel words learnt from usage (plan 3, 2026-12-15). The operation words (arith) / verbs (word) are made-up words, new in every
# sample; their meaning is never defined, only shown in 1-2 worked usage examples before the problem, so the model has to bind
# the word to its role from context (attention / fast weights), it cannot memorise it. Training words use TRAIN onsets/kana,
# NOVEL_STYLE tests unseen made-up words (never-trained tokens), NOVEL_REAL tests the real words of style 2 (add, 足す, ...).
NOVEL_STYLE, NOVEL_REAL = 4, 5
_ON_TR, _ON_TE = ["bl", "dr", "gl", "kr", "pl", "st", "tr", "z"], ["fn", "qu", "vl", "wh", "sk", "sn", "x", "j"]
_VW, _CODA = ["a", "e", "i", "o", "u"], ["", "k", "m", "p", "x", "nd"]
_KANA_TR, _KANA_TE = list("ポロドミザグネヌヘ"), list("ヴォパペピヅゼヂャ")
REAL_OPS = {"en": {"+": " add", "-": " subtract", "*": " multiply"}, "ja": {"+": "足す", "-": "引く", "*": "掛ける"}}
REAL_VERBS = {"en": {"buy": " picks up", "give": " hands over"}, "ja": {"buy": "手に入れる", "give": "渡す"}}
OPW_EN = {"+": "plus", "-": "minus", "*": "times"}
TRACK_START = False


def _chain_stmt(v, src, op, k, lang, style):
    style = style.__index__()                  # a _MixStyle resolves once per sentence (if-chains below)
    if lang == "en":
        if style == 0:
            return f"{v} = {src} {op} {k}."
        if style == 1:
            return f"{v} is {src} {OPW_EN[op]} {k}."
        return f"Let {v} be {src} {op} {k}."
    if style == 0:
        return f"{v} = {src} {op} {k}。"
    if style == 1:
        return f"{v} は {src} " + {"+": f"に {k} を足した数。", "-": f"から {k} を引いた数。", "*": f"の {k} 倍。"}[op]
    return f"{v} を {src} {op} {k} とする。"


def _chain_init(v, val, lang, style):
    style = style.__index__()                  # a _MixStyle resolves once per sentence (if-chains below)
    if lang == "en":
        return [f"{v} = {val}.", f"{v} is {val}.", f"Let {v} be {val}."][style]
    return [f"{v} = {val}。", f"{v} は {val}。", f"{v} を {val} とする。"][style]


def chain(rng, d, lang, style=0):
    """Variable chain, statements shuffled for d >= 3 (needs a search per hop). Spaced so a variable is the same
    token wherever it appears (the compact "s=d*3." fused the reference into '=d', 2026-12-14)."""
    n = d + 1
    vs = rng.sample(VARS, n)
    val = rng.randint(1, 9)
    stmts, steps = [_chain_init(vs[0], val, lang, style)], []
    for i in range(1, n):
        op = rng.choice(["+", "-", "*"]) if val < 50 else rng.choice(["-", "+"])
        k = rng.randint(2, 9) if op != "*" else rng.randint(2, 3)
        val = val + k if op == "+" else val - k if op == "-" else val * k
        stmts.append(_chain_stmt(vs[i], vs[i - 1], op, k, lang, style))
        steps.append(f"{vs[i]} = {val}")
    order = stmts[:1] + rng.sample(stmts[1:], len(stmts) - 1) if d >= 3 else stmts
    if lang == "en":
        q = [f" What is {vs[-1]}?", f" What is the value of {vs[-1]}?", f" Find {vs[-1]}."][style]
    else:
        q = [f" {vs[-1]} はいくつ？", f" {vs[-1]} の値は？", f" {vs[-1]} を求めよ。"][style]
    return " ".join(order) + q, steps, str(val)


def track(rng, d, lang, style=0):
    """State tracking: people hold distinct objects; d swaps; who holds the asked object? (needs the whole history)"""
    names = NAMES_EN if lang == "en" else NAMES_JA
    objs_en = ["ball", "book", "key", "cup", "hat"]
    objs_ja = ["ボール", "本", "鍵", "カップ", "帽子"]
    n = 3 if d < 4 else 4
    ppl = rng.sample(names, n)
    oi = rng.sample(range(5), n)
    hold = {p: o for p, o in zip(ppl, oi)}
    obj = lambda i: objs_en[i] if lang == "en" else objs_ja[i]
    if lang == "en":
        has = [lambda p, o: f"{p} has the {obj(o)}", lambda p, o: f"{p} holds the {obj(o)}",
               lambda p, o: f"the {obj(o)} is with {p}"][style]
        first = ", ".join(has(p, o) for p, o in hold.items()) + "."
        first = first[0].upper() + first[1:]
    else:
        first = ["、".join(f"{p}は{obj(o)}" for p, o in hold.items()) + "を持っている。",
                 "、".join(f"{p}が{obj(o)}" for p, o in hold.items()) + "を持つ。",
                 "、".join(f"{obj(o)}は{p}のところ" for p, o in hold.items()) + "にある。"][style]
    sents = [first]
    target = rng.choice(oi)
    steps = []
    for _ in range(d):
        a, b = rng.sample(ppl, 2)
        hold[a], hold[b] = hold[b], hold[a]
        if lang == "en":
            sents.append([f"{a} and {b} swap.", f"{a} trades items with {b}.", f"{a} and {b} exchange what they hold."][style])
        else:
            sents.append([f"{a}と{b}が交換する。", f"{a}と{b}が持ち物を取り替える。", f"{a}は{b}と持ち物を交換した。"][style])
        steps.append(next(p for p, o in hold.items() if o == target))
    who = steps[-1]
    if TRACK_START:                                    # E-NOTE: note who holds it at the start (a lookup) first
        steps = [next(p for p, o in zip(ppl, oi) if o == target)] + steps
    if lang == "en":
        q = [f" Who has the {obj(target)}?", f" Who holds the {obj(target)} now?", f" Who ends up with the {obj(target)}?"][style]
    else:
        q = [f" {obj(target)}を持っているのは誰？", f" 今{obj(target)}を持っているのは誰？", f" {obj(target)}は最後に誰の手にある？"][style]
    return " ".join(sents) + q, steps, who


def arith(rng, d, lang, style=0):
    val = rng.randint(2, 20)
    start, expr, words, steps = val, str(val), [], []
    for _ in range(d):
        op = rng.choice(["+", "-", "*"]) if abs(val) < 40 else rng.choice(["+", "-"])
        k = rng.randint(2, 12) if op != "*" else rng.randint(2, 4)
        val = val + k if op == "+" else val - k if op == "-" else val * k
        expr += f" {op} {k}"
        if lang == "en":
            words.append({"+": f"add {k}", "-": f"subtract {k}", "*": f"multiply by {k}"}[op])
        else:
            words.append({"+": f"「{k}を足す」", "-": f"「{k}を引く」", "*": f"「{k}を掛ける」"}[op])
        steps.append(str(val))
    if style == 2:
        q = (f"Start with {start}, " + ", ".join(words) + ". What is the result?" if lang == "en"
             else f"{start}から始めて、順に" + "".join(words) + "。結果は？")
    elif lang == "en":
        q = [f"Compute from left to right: {expr} =", f"Evaluate from the left, one step at a time: {expr} ="][style]
    else:
        q = [f"左から順に計算せよ: {expr} =", f"左から順番に計算すると: {expr} ="][style]
    return q, steps, str(val)


def word(rng, d, lang, style=0, val=None, who=None, item=None):
    names = NAMES_EN if lang == "en" else NAMES_JA
    who = who or rng.choice(names)
    item_en, item_ja = item or rng.choice([("apples", "りんご"), ("coins", "コイン"), ("books", "本"), ("pens", "ペン")])
    start_given = val is not None
    val = val if start_given else rng.randint(2, 15)
    sents = [] if start_given else [
        [f"{who} has {val} {item_en}.", f"{who} owns {val} {item_en}.", f"There are {val} {item_en} that belong to {who}."][style]
        if lang == "en" else
        [f"{who}は{item_ja}を{val}個持っている。", f"{who}の{item_ja}は{val}個ある。", f"{who}のもとに{item_ja}が{val}個ある。"][style]]
    steps = []
    for _ in range(d):
        kind = rng.choice(["buy", "give", "double"] if val < 40 else ["give", "buy"])
        if kind == "buy":
            k = rng.randint(2, 9); val += k
            sents.append([f"Then {who} buys {k} more.", f"{who} gets {k} more.", f"After that, {who} picks up another {k}."][style]
                         if lang == "en" else [f"次に{k}個買う。", f"{k}個もらう。", f"そのあと、さらに{k}個手に入れる。"][style])
        elif kind == "give" and val > 2:
            k = rng.randint(1, val - 1); val -= k
            sents.append([f"Then {who} gives away {k}.", f"{who} loses {k}.", f"Then {k} of them go to a friend."][style]
                         if lang == "en" else [f"次に{k}個あげる。", f"{k}個なくす。", f"そのあと{k}個を友達に渡す。"][style])
        else:
            val *= 2
            sents.append(["Then the number doubles.", f"Then {who} doubles them.", "The amount is then multiplied by two."][style]
                         if lang == "en" else ["次に数が2倍になる。", "それが2倍に増える。", "そのあと個数が倍になる。"][style])
        steps.append(str(val))
    if lang == "en":
        q = [f" How many {item_en} does {who} have now?", f" How many {item_en} now?", f" What is {who}'s total now?"][style]
    else:
        q = [f" {who}は今いくつ持っている？", f" {item_ja}は今何個？", f" {who}の持っている数は最終的にいくつ？"][style]
    return " ".join(sents) + q, steps, str(val)


def combo(rng, d, lang, style=0):
    """Composition (held out from training): a chain defines the starting amount of a word problem.
    d = chain hops + word steps (split about evenly)."""
    dc = max(1, d // 2); dw = max(1, d - dc)
    n = dc + 1
    vs = rng.sample(VARS, n)
    val = rng.randint(1, 9)
    stmts, steps = [_chain_init(vs[0], val, lang, style)], []
    for i in range(1, n):
        op = rng.choice(["+", "*"]) if val < 20 else "+"
        k = rng.randint(2, 6) if op == "+" else 2
        val = val + k if op == "+" else val * k
        stmts.append(_chain_stmt(vs[i], vs[i - 1], op, k, lang, style))
        steps.append(f"{vs[i]} = {val}")
    order = stmts[:1] + rng.sample(stmts[1:], len(stmts) - 1) if dc >= 3 else stmts
    names = NAMES_EN if lang == "en" else NAMES_JA
    who = rng.choice(names)
    item = rng.choice([("apples", "りんご"), ("coins", "コイン"), ("pens", "ペン")])
    intro = (f"{who} has {vs[-1]} {item[0]}." if lang == "en" else f"{who}は{item[1]}を {vs[-1]} 個持っている。")
    wq, wsteps, a = word(rng, dw, lang, style, val=val, who=who, item=item)
    return " ".join(order) + " " + intro + " " + wq.strip(), steps + wsteps, a


FAMILIES = {"chain": chain, "track": track, "arith": arith, "word": word}
TEST_FAMILIES = {"combo": combo}


INV_ITEMS = {"en": ["cup", "key", "pen", "hat", "book", "ball", "coin", "ring", "map", "bell"],
             "ja": ["カップ", "鍵", "ペン", "帽子", "本", "ボール", "コイン", "指輪", "地図", "鈴"]}


def inv(rng, d, lang, style=0):
    """E-NOTE long-horizon state task (2026-12-17): three boxes, d events (move / put in / take out), then
    "what is in box X?". Two kinds of notes: steps = full board after each event ("1: cup key | 2: - | 3: pen"),
    ex["log"] = one change per event ("key 1>3"). Answer = the box's items in a fixed order ("-" if empty)."""
    st = style.__index__() % 2
    names = INV_ITEMS[lang]
    order = {n: i for i, n in enumerate(names)}
    boxes = {"1": [], "2": [], "3": []}
    pool = rng.sample(names, len(names))
    for i, it in enumerate(pool[:5]):
        boxes["123"[i % 3] if i < 3 else rng.choice("123")].append(it)
    spare = pool[5:]
    show = lambda b: " ".join(sorted(boxes[b], key=order.get)) or "-"
    board = lambda: " | ".join(f"{b}: {show(b)}" for b in "123")
    if lang == "en":
        first = " ".join(f"Box {b} has {' and '.join(boxes[b])}." for b in "123")
    else:
        first = " ".join(f"箱{b}には{'と'.join(boxes[b])}がある。" for b in "123")
    sents, steps, log = [first], [], []
    for _ in range(d):
        n_items = sum(len(v) for v in boxes.values())
        kinds = ["move"] * 3 + (["put"] if spare and n_items < 7 else []) + (["take"] if n_items > 3 else [])
        k = rng.choice(kinds)
        if k == "move":
            src = rng.choice([b for b in "123" if boxes[b]])
            dst = rng.choice([b for b in "123" if b != src])
            it = rng.choice(boxes[src]); boxes[src].remove(it); boxes[dst].append(it)
            sents.append([f"Move the {it} from {src} to {dst}.", f"The {it} goes from box {src} to box {dst}."][st] if lang == "en"
                         else [f"{it}を{src}から{dst}へ移す。", f"{it}が箱{src}から箱{dst}へ行く。"][st])
            log.append(f"{it} {src}>{dst}")
        elif k == "put":
            dst = rng.choice("123"); it = spare.pop(); boxes[dst].append(it)
            sents.append([f"Put a {it} in {dst}.", f"A {it} is added to box {dst}."][st] if lang == "en"
                         else [f"{it}を{dst}に入れる。", f"箱{dst}に{it}が加わる。"][st])
            log.append(f"+{it} {dst}")
        else:
            src = rng.choice([b for b in "123" if boxes[b]])
            it = rng.choice(boxes[src]); boxes[src].remove(it); spare.insert(0, it)
            sents.append([f"Take the {it} out of {src}.", f"The {it} is removed from box {src}."][st] if lang == "en"
                         else [f"{it}を{src}から取り出す。", f"箱{src}から{it}がなくなる。"][st])
            log.append(f"-{it} {src}")
        steps.append(board())
    q_box = rng.choice("123")
    q = (f" What is in box {q_box}?" if lang == "en" else f" 箱{q_box}に入っているのは？")
    return " ".join(sents) + q, steps, show(q_box), log


from .procs import proc, proc_pair, proc_long, proc_para, proc_def, proc_newop      # noqa: E402  (E-INTERP-NL)
EXTRA_FAMILIES = {"inv": inv, "proc": proc, "proc_pair": proc_pair, "proc_long": proc_long, "proc_para": proc_para,
                  "proc_def": proc_def, "proc_newop": proc_newop}
from .apis import api, api_held      # noqa: E402  (E-INTERP-API)
from .apis import api_shuf      # noqa: E402
EXTRA_FAMILIES.update({"api": api, "api_held": api_held, "api_shuf": api_shuf})


# Training-time surface variety (2026-12-15, after flex: seen 0.48 vs held-out paraphrase 0.08 = template-bound).
#   mix     every sentence draws its own training style (whole-problem templates can no longer be memorised)
#   filler  probability of one content-free sentence inserted at a random sentence boundary
# Only applies when the style is not given (training); evaluation passes explicit styles and is unchanged.
SURFACE = {"mix": False, "filler": 0.0, "novel": 0.0}
FILLER = {"en": ["Okay.", "Read carefully.", "Here is a problem.", "Look.", "Listen.", "Note this."],
          "ja": ["よし。", "よく読んで。", "問題です。", "さて。", "聞いて。", "次の通り。"]}


class _MixStyle:
    """Stands in for the style index; every use (list index or == test) draws a fresh training style."""

    def __init__(self, rng):
        self.rng = rng

    def __index__(self):
        return self.rng.choice(TRAIN_STYLES)

    def __eq__(self, other):
        return self.rng.choice(TRAIN_STYLES) == other

    __hash__ = object.__hash__


def _add_filler(rng, q, lang):
    import re
    parts = re.split(r"(?<=[.。?？]) ", q)
    i = rng.randrange(len(parts))                            # never after the question (last part)
    parts.insert(i, rng.choice(FILLER[lang]))
    return " ".join(parts)


def _pseudo(rng, lang, held, n):
    out = set()
    while len(out) < n:
        if lang == "en":
            ons = _ON_TE if held else _ON_TR
            out.add(" " + rng.choice(ons) + rng.choice(_VW) + rng.choice(_CODA) + rng.choice(["", rng.choice(_VW)]))
        else:
            ks = _KANA_TE if held else _KANA_TR
            out.add("".join(rng.choice(ks) for _ in range(rng.randint(2, 3))))
    return list(out)


def novel(rng, fam, d, lang, held=False, real=False):
    """arith / word with made-up operation words whose meaning is shown only by 1-2 usage examples."""
    s0 = rng.choice(TRAIN_STYLES)
    end = "." if lang == "en" else "。"
    if fam == "arith":
        ws = REAL_OPS[lang] if real else dict(zip("+-*", _pseudo(rng, lang, held, 3)))
        val = rng.randint(2, 20); expr, steps, used = str(val), [], []
        for _ in range(d):
            op = rng.choice(["+", "-", "*"]) if abs(val) < 40 else rng.choice(["+", "-"])
            k = rng.randint(2, 12) if op != "*" else rng.randint(2, 4)
            val = val + k if op == "+" else val - k if op == "-" else val * k
            expr += f"{ws[op]} {k}" if lang == "en" else f" {ws[op]} {k}"
            steps.append(str(val)); used.append(op)
        ex = []
        for op in dict.fromkeys(used):
            for _ in range(rng.randint(1, 2)):
                a, b = rng.randint(2, 15), (rng.randint(2, 9) if op != "*" else rng.randint(2, 4))
                c = a + b if op == "+" else a - b if op == "-" else a * b
                ex.append(f"{a}{ws[op]} {b} = {c}{end}" if lang == "en" else f"{a} {ws[op]} {b} = {c}{end}")
        rng.shuffle(ex)
        instr = ["Compute from left to right", "Evaluate from the left, one step at a time"][s0] if lang == "en" else \
            ["左から順に計算せよ", "左から順番に計算すると"][s0]
        return " ".join(ex) + " " + instr + ": " + expr + " =", steps, str(val)
    # word: the "buy" / "give" verbs are made up; "double" keeps its trained wording
    names = NAMES_EN if lang == "en" else NAMES_JA
    who, other = rng.sample(names, 2)
    item_en, item_ja = rng.choice([("apples", "りんご"), ("coins", "コイン"), ("books", "本"), ("pens", "ペン")])
    ws = REAL_VERBS[lang] if real else dict(zip(["buy", "give"], _pseudo(rng, lang, held, 2)))
    has = (lambda n, v: f"{n} has {v} {item_en}.") if lang == "en" else (lambda n, v: f"{n}は{item_ja}を{v}個持っている。")
    act = (lambda n, kd, k: f"{n}{ws[kd]} {k}.") if lang == "en" else (lambda n, kd, k: f"{n}は{k}個{ws[kd]}。")
    val = rng.randint(2, 15); sents, steps, used = [has(who, val)], [], []
    for _ in range(d):
        kind = rng.choice(["buy", "give", "double"] if val < 40 else ["give", "buy"])
        if kind == "give" and val <= 2:
            kind = "buy"
        if kind == "buy":
            k = rng.randint(2, 9); val += k; sents.append(act(who, kind, k)); used.append(kind)
        elif kind == "give":
            k = rng.randint(1, val - 1); val -= k; sents.append(act(who, kind, k)); used.append(kind)
        else:
            val *= 2
            sents.append(["Then the number doubles.", f"Then {who} doubles them."][s0] if lang == "en"
                         else ["次に数が2倍になる。", "それが2倍に増える。"][s0])
        steps.append(str(val))
    ex = []
    for kd in dict.fromkeys(used):
        for _ in range(rng.randint(1, 2)):
            a = rng.randint(3, 12); k = rng.randint(1, a - 1) if kd == "give" else rng.randint(2, 9)
            ex.append(" ".join([has(other, a), act(other, kd, k), has(other, a + k if kd == "buy" else a - k)]))
    rng.shuffle(ex)
    q = f" How many {item_en} does {who} have now?" if lang == "en" else f" {who}は今いくつ持っている？"   # named: examples use another person
    return " ".join(ex + sents) + q, steps, str(val)


def _restructure(fam, q, lang):
    """Same words as the training styles, new order: arith puts the instruction after the expression,
    the story families ask the question first."""
    if fam == "arith":
        instr, expr = q.split(": ", 1)
        return f"{expr}\n{instr}" + (":" if lang == "en" else "。")    # " ?"/" Compute" would be never-trained tokens
    cut = q.rfind(". ") if lang == "en" else q.rfind("。 ")
    if cut < 0:
        raise ValueError(f"no question split in {q!r}")
    body, ques = q[:cut + 1], q[cut + 2:]
    return ques + " " + body


def make(rng, fam: str, d: int, lang: str | None = None, style: int | None = None) -> dict:
    lang = lang or rng.choice(["en", "ja"])
    train = style is None
    extra_log = None
    if train and SURFACE["mix"]:
        style = _MixStyle(rng)
    elif train:
        style = rng.choice(TRAIN_STYLES)
    f = FAMILIES.get(fam) or TEST_FAMILIES.get(fam) or EXTRA_FAMILIES[fam]
    if style in (NOVEL_STYLE, NOVEL_REAL) or (train and SURFACE["novel"] > 0 and fam in ("arith", "word")
                                              and rng.random() < SURFACE["novel"]):
        q, steps, a = novel(rng, fam, d, lang, held=style == NOVEL_STYLE, real=style == NOVEL_REAL)
    elif style == PARA2_STYLE:
        q, steps, a = f(rng, d, lang, rng.choice(TRAIN_STYLES))
        q = _restructure(fam, q, lang)
    else:
        out = f(rng, d, lang, style)
        q, steps, a = out[:3]
        if len(out) > 3:
            extra_log = out[3]
    if train and SURFACE["filler"] > 0 and rng.random() < SURFACE["filler"]:
        q = _add_filler(rng, q, lang)
    ex = {"fam": fam, "d": d, "lang": lang, "style": style if isinstance(style, int) else -1, "q": q, "steps": steps, "a": a}
    if extra_log is not None:
        ex["log"] = extra_log
    return ex


class Curriculum:
    """Per-family difficulty; raise when the running accuracy exceeds hi, lower below lo."""

    def __init__(self, fams=tuple(FAMILIES), d0=1, dmax=12, hi=0.85, lo=0.3):
        self.d = {f: d0 for f in fams}
        self.acc = {f: [] for f in fams}
        self.dmax, self.hi, self.lo = dmax, hi, lo

    def sample(self, rng):
        f = rng.choice(list(self.d))
        if rng.random() < 0.5:                                 # half at the frontier, half anywhere easier
            d = max(1, self.d[f] - rng.choice([0, 0, 1, 2]))   # (frontier only made the model forget easy cases)
        else:
            d = rng.randint(1, self.d[f])
        return make(rng, f, d)

    def update(self, fam, correct: bool, window=200):
        a = self.acc[fam]
        a.append(float(correct))
        if len(a) >= window:
            m = sum(a) / len(a)
            if m > self.hi and self.d[fam] < self.dmax:
                self.d[fam] += 1
            elif m < self.lo and self.d[fam] > 1:
                self.d[fam] -= 1
            a.clear()
