"""Training mix for the bash agent (docs/DESIGN_BASH3.md §9): public trajectories (capped per family, <= R rows per episode, first and
final turns always kept) + X-BASH3 generated episodes. Output rows {kind, prompt, target} for x_code_edit train --kinds bash."""
import argparse, collections, json, random
ap = argparse.ArgumentParser(); ap.add_argument("--pub"); ap.add_argument("--gen"); ap.add_argument("--out")
ap.add_argument("--rows-per-ep", type=int, default=6); ap.add_argument("--cap", default="capture:3000,inferredbugs:1500")
a = ap.parse_args(); rng = random.Random(0); cap = {k: int(v) for k, v in (x.split(":") for x in a.cap.split(","))}
eps = collections.OrderedDict()
for l in open(a.pub):
    r = json.loads(l); eps.setdefault(r["ep"], []).append(r)
by = collections.defaultdict(list)
for k, rows in eps.items():
    by[rows[0]["fam"]].append(rows)
out = []; st = {}
for fam, L in by.items():
    rng.shuffle(L); L = L[: cap.get(fam, len(L))]; n = 0
    for rows in L:
        keep = rows if len(rows) <= a.rows_per_ep else [rows[0]] + sorted(rng.sample(rows[1:-1], a.rows_per_ep - 2), key=rows.index) + [rows[-1]]
        out += [dict(kind="bash", prompt=r["prompt"], target=r["target"]) for r in keep]; n += len(keep)
    st[fam] = (len(L), n)
g = [json.loads(l) for l in open(a.gen)]; out += g; st["bash3_gen"] = (None, len(g))
rng.shuffle(out)
with open(a.out, "w") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("episodes,rows per family", st, "total rows", len(out))
