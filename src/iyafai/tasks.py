"""Synthetic multi-hop reasoning: resolve a shuffled chain of variable definitions.

    "   b=a+3;q=7;a=5;c=b-1;r=q+2;" + " ?c=" + "7   " + " ?b=" + "8   " ...

Hop count of a query = position of the variable in its chain.  A fixed-depth
network can follow at most ~one hop per layer; a recurrent core that keeps
iterating its internal state can follow more hops by thinking longer.  This is
the test bed for "Think = settling".

Each query and each answer occupies exactly one patch, so a sample carries
several supervised answers.  Evaluation uses only the first query (no shortcut
through previously revealed answers).
"""
from __future__ import annotations

import random
import string

import torch

NAMES2 = [a + b for a in string.ascii_lowercase for b in string.ascii_lowercase]
NAMES = NAMES2   # set to list(string.ascii_lowercase) for one-byte names (SHORT)


ARITH = False   # True: each hop also adds/subtracts a digit (mod 10)


def chain_problem(depth: int, distract: int, rng: random.Random, mod: int = 10):
    """Return (statements, {name: (value, hops)}, target_name).

    The main chain has `depth` hops; `distract` is the number of extra chains
    (random lengths 0..6).  Every chain starts from a different digit, so
    guessing one of the literal digits in the prompt gives ~1/(distract+1).
    """
    lens = [depth] + [rng.randint(0, 4 if len(NAMES) < 100 else 6) for _ in range(distract)]
    while sum(n + 1 for n in lens) > len(NAMES) and len(lens) > 1:
        lens.pop()                     # not enough names: drop distractor chains
    names = rng.sample(NAMES, sum(n + 1 for n in lens))
    starts = rng.sample(range(mod), len(lens))
    stmts: list[str] = []
    info: dict[str, tuple[int, int]] = {}
    pos = 0
    for ci, n in enumerate(lens):
        ns = names[pos: pos + n + 1]
        pos += n + 1
        v = starts[ci]
        stmts.append(f"{ns[0]}={v}")
        info[ns[0]] = (v, 0)
        for k in range(1, n + 1):
            if ARITH:
                op = rng.choice("+-")
                c = rng.randrange(1, mod)
                v = (v + c) % mod if op == "+" else (v - c) % mod
                stmts.append(f"{ns[k]}={ns[k-1]}{op}{c}")
            else:
                stmts.append(f"{ns[k]}={ns[k-1]}")
            info[ns[k]] = (v, k)
    rng.shuffle(stmts)
    return stmts, info, names[depth]


def chain_example(depth: int, distract: int, rng: random.Random, mod: int = 10):
    stmts, info, tgt = chain_problem(depth, distract, rng, mod)
    return ";".join(stmts) + f";?{tgt}=", str(info[tgt][0])


ALIGNED = False  # True: every statement occupies exactly one patch (needs patch >= 6)


def make_batch(n: int, depths, patch: int, rng: random.Random, queries: int = 1,
               distract: tuple[int, int] = (2, 4)):
    """Return x (n, T) bytes, mask (n, T) on answer bytes, hop count of the first query.

    Layout: [left-padded statements;][query patch][answer patch][query patch]...
    The first query asks the end of the main chain (hops = depth); extra queries
    ask random other variables.
    """
    assert patch >= 4, "a query '?xx=' must fit in one patch"
    rows, ds = [], []
    for _ in range(n):
        d = rng.choice(list(depths))
        stmts, info, tgt = chain_problem(d, rng.randint(*distract), rng)
        others = [k for k in info if k != tgt]
        rng.shuffle(others)
        qs = [tgt] + others[: queries - 1]
        if ALIGNED:
            body = "".join((st + ";").ljust(patch) for st in stmts)
        else:
            body = ";".join(stmts) + ";"
        rows.append((body, [(q, str(info[q][0])) for q in qs]))
        ds.append(d)
    need = max(len(s) for s, _ in rows)
    np_ = -(-need // patch)
    nq = max(len(q) for _, q in rows)
    T = (np_ + 2 * nq) * patch
    x = torch.full((n, T), 32, dtype=torch.long)
    m = torch.zeros((n, T), dtype=torch.bool)
    for i, (s, qa) in enumerate(rows):
        sb = s.encode()
        x[i, np_ * patch - len(sb): np_ * patch] = torch.tensor(list(sb))
        pos = np_ * patch
        for q, a in qa:
            qb = f"?{q}=".encode().rjust(patch)
            x[i, pos: pos + patch] = torch.tensor(list(qb))
            pos += patch
            x[i, pos] = ord(a)
            m[i, pos] = True
            pos += patch
    return x, m, ds
