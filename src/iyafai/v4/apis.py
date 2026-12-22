"""E-INTERP-API (2026-12-17): read a *real* documentation text and apply it. Each sample shows the Python docstring of one
standard function (PSF licence) under a made-up name, then asks for the result of one call; the answer is computed by
actually running the function. Held-out functions (HELD) never appear in training, so on them the only route to the answer
is reading the documentation. Families: api (train functions), api_held (held-out functions only).
"""
from __future__ import annotations

import inspect
import itertools
import math
import string
import textwrap

W = ["cat", "dog", "sun", "map", "pen", "cup", "hat", "box", "egg", "ice", "owl", "ant", "bee", "fig", "jar"]


def _w(r, n=None):
    return " ".join(r.choice(W) for _ in range(n or r.randint(2, 4)))


def _s(r):
    return "".join(r.choice("abcxyz") for _ in range(r.randint(3, 7)))


def _nums(r, n=None):
    return [r.randint(0, 20) for _ in range(n or r.randint(3, 6))]


# name: (callable, doc source, arg generator -> (call text with NAME placeholder, value))
def _m(meth):
    return lambda s, *a: getattr(s, meth)(*a)


SPECS = {
    "center": (_m("center"), str.center, lambda r: (lambda s, w, c: (f"NAME({s!r}, {w}, {c!r})", (s, w, c)))(_s(r), r.randint(6, 12), r.choice("*-.")),),
    "ljust": (_m("ljust"), str.ljust, lambda r: (lambda s, w, c: (f"NAME({s!r}, {w}, {c!r})", (s, w, c)))(_s(r), r.randint(6, 10), r.choice("*-.")),),
    "rjust": (_m("rjust"), str.rjust, lambda r: (lambda s, w, c: (f"NAME({s!r}, {w}, {c!r})", (s, w, c)))(_s(r), r.randint(6, 10), r.choice("*-.")),),
    "zfill": (_m("zfill"), str.zfill, lambda r: (lambda s, w: (f"NAME({s!r}, {w})", (s, w)))(r.choice(["", "-", "+"]) + str(r.randint(1, 999)), r.randint(3, 7)),),
    "partition": (_m("partition"), str.partition, lambda r: (lambda s, p: (f"NAME({s!r}, {p!r})", (s, p)))(_w(r, 3).replace(" ", r.choice(",;")), r.choice(",;")),),
    "rpartition": (_m("rpartition"), str.rpartition, lambda r: (lambda s, p: (f"NAME({s!r}, {p!r})", (s, p)))(_w(r, 3).replace(" ", r.choice(",;")), r.choice(",;")),),
    "split": (_m("split"), str.split, lambda r: (lambda s, n: (f"NAME({s!r}, ' ', {n})", (s, " ", n)))(_w(r, 4), r.randint(1, 2)),),
    "rsplit": (_m("rsplit"), str.rsplit, lambda r: (lambda s, n: (f"NAME({s!r}, ' ', {n})", (s, " ", n)))(_w(r, 4), r.randint(1, 2)),),
    "strip": (_m("strip"), str.strip, lambda r: (lambda s, c: (f"NAME({s!r}, {c!r})", (s, c)))(r.choice("xy") * r.randint(1, 3) + _w(r, 2) + r.choice("xy") * r.randint(1, 3), "xy"),),
    "lstrip": (_m("lstrip"), str.lstrip, lambda r: (lambda s, c: (f"NAME({s!r}, {c!r})", (s, c)))(r.choice("xy") * r.randint(1, 3) + _w(r, 2) + r.choice("xy") * r.randint(1, 3), "xy"),),
    "rstrip": (_m("rstrip"), str.rstrip, lambda r: (lambda s, c: (f"NAME({s!r}, {c!r})", (s, c)))(r.choice("xy") * r.randint(1, 3) + _w(r, 2) + r.choice("xy") * r.randint(1, 3), "xy"),),
    "replace": (_m("replace"), str.replace, lambda r: (lambda s, a, b, n: (f"NAME({s!r}, {a!r}, {b!r}, {n})", (s, a, b, n)))(_w(r, 4), r.choice(W[:5]), r.choice(W[5:10]), r.choice([-1, 1])),),
    "count": (_m("count"), str.count, lambda r: (lambda s, a: (f"NAME({s!r}, {a!r})", (s, a)))(_s(r) * 2, r.choice("abcxyz")),),
    "find": (_m("find"), str.find, lambda r: (lambda s, a: (f"NAME({s!r}, {a!r})", (s, a)))(_s(r), r.choice("abcxyz")),),
    "rfind": (_m("rfind"), str.rfind, lambda r: (lambda s, a: (f"NAME({s!r}, {a!r})", (s, a)))(_s(r), r.choice("abcxyz")),),
    "title": (_m("title"), str.title, lambda r: (lambda s: (f"NAME({s!r})", (s,)))(_w(r)),),
    "capitalize": (_m("capitalize"), str.capitalize, lambda r: (lambda s: (f"NAME({s!r})", (s,)))(_w(r).upper() if r.random() < .5 else _w(r)),),
    "swapcase": (_m("swapcase"), str.swapcase, lambda r: (lambda s: (f"NAME({s!r})", (s,)))("".join(c.upper() if r.random() < .5 else c for c in _w(r, 2))),),
    "removeprefix": (_m("removeprefix"), str.removeprefix, lambda r: (lambda s, p: (f"NAME({s!r}, {p!r})", (s, p)))(_w(r, 3), r.choice(W[:6])),),
    "removesuffix": (_m("removesuffix"), str.removesuffix, lambda r: (lambda s, p: (f"NAME({s!r}, {p!r})", (s, p)))(_w(r, 3), r.choice(W[:6])),),
    "startswith": (_m("startswith"), str.startswith, lambda r: (lambda s, p: (f"NAME({s!r}, {p!r})", (s, p)))(_w(r, 2), r.choice(W[:4])),),
    "endswith": (_m("endswith"), str.endswith, lambda r: (lambda s, p: (f"NAME({s!r}, {p!r})", (s, p)))(_w(r, 2), r.choice(W[:4])),),
    "isdigit": (_m("isdigit"), str.isdigit, lambda r: (lambda s: (f"NAME({s!r})", (s,)))(r.choice([str(r.randint(0, 999)), _s(r), str(r.randint(0, 9)) + _s(r)])),),
    "upper": (_m("upper"), str.upper, lambda r: (lambda s: (f"NAME({s!r})", (s,)))(_w(r, 2)),),
    "join": (lambda s, it: s.join(it), str.join, lambda r: (lambda s, l: (f"NAME({s!r}, {l!r})", (s, l)))(r.choice(["-", ", ", "+"]), r.sample(W, 3)),),
    "shorten": (lambda t, w: textwrap.shorten(t, w), textwrap.shorten, lambda r: (lambda t, w: (f"NAME({t!r}, width={w})", (t, w)))(_w(r, 6), r.randint(10, 20)),),
    "wrap": (lambda t, w: textwrap.wrap(t, w), textwrap.wrap, lambda r: (lambda t, w: (f"NAME({t!r}, width={w})", (t, w)))(_w(r, 5), r.randint(7, 12)),),
    "capwords": (lambda s, sep: string.capwords(s, sep), string.capwords, lambda r: (lambda s, sep: (f"NAME({s!r}, {sep!r})", (s, sep)))(_w(r, 3).replace(" ", "-"), "-"),),
    "gcd": (math.gcd, math.gcd, lambda r: (lambda a, b: (f"NAME({a}, {b})", (a, b)))(r.randint(2, 60), r.randint(2, 60)),),
    "lcm": (math.lcm, math.lcm, lambda r: (lambda a, b: (f"NAME({a}, {b})", (a, b)))(r.randint(2, 15), r.randint(2, 15)),),
    "comb": (math.comb, math.comb, lambda r: (lambda n, k: (f"NAME({n}, {k})", (n, k)))(r.randint(2, 9), r.randint(0, 4)),),
    "perm": (math.perm, math.perm, lambda r: (lambda n, k: (f"NAME({n}, {k})", (n, k)))(r.randint(2, 7), r.randint(0, 3)),),
    "isqrt": (math.isqrt, math.isqrt, lambda r: (lambda n: (f"NAME({n})", (n,)))(r.randint(0, 200)),),
    "accumulate": (lambda l: list(itertools.accumulate(l)), itertools.accumulate, lambda r: (lambda l: (f"list(NAME({l}))", (l,)))(_nums(r)),),
    "pairwise": (lambda l: list(itertools.pairwise(l)), itertools.pairwise, lambda r: (lambda l: (f"list(NAME({l}))", (l,)))(_nums(r, r.randint(3, 4))),),
    "islice": (lambda l, a, b: list(itertools.islice(l, a, b)), itertools.islice, lambda r: (lambda l, a, b: (f"list(NAME({l}, {a}, {b}))", (l, a, b)))(_nums(r, 6), r.randint(0, 2), r.randint(3, 6)),),
    "compress": (lambda l, s: list(itertools.compress(l, s)), itertools.compress, lambda r: (lambda l, s: (f"list(NAME({l}, {s}))", (l, s)))(r.sample(W, 4), [r.randint(0, 1) for _ in range(4)]),),
    "sorted_rev": (lambda l: sorted(l, reverse=True), sorted, lambda r: (lambda l: (f"NAME({l}, reverse=True)", (l,)))(_nums(r)),),
    "divmod": (divmod, divmod, lambda r: (lambda a, b: (f"NAME({a}, {b})", (a, b)))(r.randint(0, 99), r.randint(1, 9)),),
    "abs": (abs, abs, lambda r: (lambda a: (f"NAME({a})", (a,)))(r.randint(-50, 50)),),
}
HELD = ["rjust", "rpartition", "rstrip", "removesuffix", "endswith", "lcm", "perm", "pairwise", "compress", "wrap"]
TRAIN = [k for k in SPECS if k not in HELD]
CONS, VOW = "bdfgklmnprstvz", "aeiou"


def _doc(obj, name, fresh):
    d = inspect.getdoc(obj) or ""
    d = "\n".join(l for l in d.split("\n") if l.strip())[:600]
    for n in {name, getattr(obj, "__name__", name)}:
        d = d.replace(n + "(", fresh + "(")
    return d


def _api(r, pool, lang):
    name = r.choice(pool)
    fn, docobj, gen = SPECS[name]
    fresh = "".join(r.choice(CONS) + r.choice(VOW) for _ in range(3))
    call, args = gen(r)
    ans = repr(fn(*args))
    if getattr(docobj, "__qualname__", "").startswith("str."):          # method style: 'abc'.fresh(...)
        call = f"{args[0]!r}.{fresh}(" + ", ".join(repr(a) for a in args[1:]) + ")"
    else:
        call = call.replace("NAME", fresh)
    doc = _doc(docobj, name, fresh)
    q = (f"Documentation of {fresh}:\n{doc}\nWhat does {call} return?" if lang == "en"
         else f"{fresh} の説明書:\n{doc}\n{call} は何を返す？")
    return q, [ans], ans


def api(rng, d, lang, style=0):
    return _api(rng, TRAIN, lang)


def api_held(rng, d, lang, style=0):
    return _api(rng, HELD, lang)


def api_shuf(rng, d, lang, style=0):
    """control: held-out call, but the documentation shown is of a different held-out function (reading must not help)."""
    name = rng.choice(HELD)
    other = rng.choice([h for h in HELD if h != name])
    fn, _, gen = SPECS[name]
    q, steps, ans = _api(rng, [name], lang)
    fresh = q.split(":")[0].split()[-1] if lang == "en" else q.split(" ")[0]
    wrong = _doc(SPECS[other][1], other, fresh)
    head, rest = q.split("\n", 1)
    rest = rest.rsplit("\n", 1)
    return head + "\n" + wrong + "\n" + rest[-1], steps, ans
