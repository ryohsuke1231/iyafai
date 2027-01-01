"""Hard-reasoning data for the think core (INTEGRATION §12, 12-30): Reasoning Gym (Apache-2.0) procedural tasks with verifiers.

Answer-only supervision: the row's answer is the task's final answer (no worked solution) -> the think core must find the way itself.
Each task: train rows (fresh seed) and eval rows (other seed); difficulty from the task's default config (some tasks get an easy level too).
Runs in its own venv (untrusted package):  ~/venvs/rg/bin/python -I scripts/v9/rg_make.py make --out data/data/reasoning/rg_v1
Scoring (any valid answer counts, e.g. countdown): ~/venvs/rg/bin/python -I scripts/v9/rg_make.py score --gens gens.jsonl
  gens.jsonl rows: {"task", "seed", "idx", "size", "pred"} (as written by make: the row keys plus "pred") -> per-task accuracy.
"""
import argparse, json, os, sys, time, signal

# (task, why) -- picked for: answer fits in ~150 tokens, verifier exists; groups = what the user asked for (12-30)
SEARCH = ["countdown", "puzzle24", "mini_sudoku", "n_queens", "futoshiki", "kakurasu", "survo", "cryptarithm", "jugs", "maze", "shortest_path",
          "word_ladder", "tower_of_hanoi", "graph_color", "course_schedule", "knight_swap", "rotten_oranges", "largest_island"]
CHAIN = ["chain_sum", "decimal_chain_sum", "basic_arithmetic", "gsm_symbolic", "family_relationships", "bf", "circuit_logic", "game_of_life",
         "self_reference", "calendar_arithmetic", "time_intervals", "base_conversion", "prime_factorization", "gcd", "lcm", "fraction_simplification",
         "polynomial_multiplication", "simple_equations", "bitwise_arithmetic", "number_sequence", "dice", "leg_counting"]
MANY = ["zebra_puzzles", "knights_knaves", "propositional_logic", "syllogism", "arc_1d", "list_functions", "binary_matrix", "spiral_matrix",
        "rotate_matrix", "manipulate_matrix", "number_sorting", "word_sorting", "letter_counting", "string_manipulation", "string_insertion",
        "sentence_reordering", "group_anagrams", "isomorphic_strings", "palindrome_generation", "ransom_note", "count_primes", "pool_matrix"]
GROUP = {t: g for g, ts in (("search", SEARCH), ("chain", CHAIN), ("many", MANY)) for t in ts}


class Timeout(Exception):
    pass


def _alarm(*_):
    raise Timeout()


def make(a):
    import reasoning_gym as rg
    os.makedirs(a.out, exist_ok=True); signal.signal(signal.SIGALRM, _alarm)
    tasks = a.tasks.split(",") if a.tasks else list(GROUP)
    for split, seed0, n in (("train", 1000, a.n_train), ("eval", 9000, a.n_eval)):
        fn = os.path.join(a.out, f"{split}.jsonl"); done = set()
        if os.path.exists(fn):
            for l in open(fn):
                try: done.add(json.loads(l)["task"])
                except Exception: pass
        with open(fn, "a") as f:
            for t in tasks:
                if t in done:
                    continue
                t0 = time.time(); kept = 0; skipped = 0
                try:
                    signal.alarm(a.task_sec)
                    ds = rg.create_dataset(t, seed=seed0, size=n)
                    for i in range(n):
                        e = ds[i]; ans = str(e["answer"])
                        if len(ans) > a.max_ans_chars or len(e["question"]) > a.max_q_chars:
                            skipped += 1; continue
                        f.write(json.dumps({"task": t, "group": GROUP.get(t, "?"), "seed": seed0, "size": n, "idx": i,
                                            "q": e["question"], "a": ans, "gold": ans}, ensure_ascii=False) + "\n"); kept += 1
                    signal.alarm(0)
                except Timeout:
                    print(f"{split} {t}: timeout after {kept} rows", flush=True)
                except Exception as ex:
                    signal.alarm(0); print(f"{split} {t}: ERROR {type(ex).__name__} {str(ex)[:100]}", flush=True); continue
                f.flush(); print(f"{split} {t}: {kept} rows ({skipped} too long) {time.time() - t0:.1f}s", flush=True)


def score(a):
    import reasoning_gym as rg
    rows = [json.loads(l) for l in open(a.gens)]; cache = {}; acc = {}
    for r in rows:
        key = (r["task"], r["seed"], r["size"])
        if key not in cache:
            cache[key] = rg.create_dataset(r["task"], seed=r["seed"], size=r["size"])
        ds = cache[key]; e = ds[r["idx"]]
        try: s = float(ds.score_answer(r["pred"], e))
        except Exception: s = 0.0
        r["score"] = s; acc.setdefault(r["task"], []).append(s)
    out = {t: round(sum(v) / len(v), 4) for t, v in sorted(acc.items())}
    grp = {}
    for t, v in acc.items(): grp.setdefault(GROUP.get(t, "?"), []).extend(v)
    out["_groups"] = {g: round(sum(v) / len(v), 4) for g, v in grp.items()}; out["_all"] = round(sum(r["score"] for r in rows) / max(1, len(rows)), 4)
    print(json.dumps(out, indent=1)); return out


def test(a):
    """exactness of the round trip: rows rebuilt from (task, seed, size, idx) give back the same question, gold scores 1, garbage scores < 1"""
    import tempfile
    d = tempfile.mkdtemp()
    ns = argparse.Namespace(out=d, tasks="chain_sum,countdown,knights_knaves,mini_sudoku", n_train=5, n_eval=3, max_ans_chars=600, max_q_chars=4000, task_sec=60)
    make(ns)
    import reasoning_gym as rg
    rows = [json.loads(l) for l in open(os.path.join(d, "eval.jsonl"))]
    assert {r["task"] for r in rows} == set(ns.tasks.split(",")), rows
    for r in rows:
        assert rg.create_dataset(r["task"], seed=r["seed"], size=r["size"])[r["idx"]]["question"] == r["q"]
    g = os.path.join(d, "g.jsonl")
    with open(g, "w") as f:
        for r in rows: f.write(json.dumps(dict(r, pred=r["gold"])) + "\n")
    assert score(argparse.Namespace(gens=g))["_all"] == 1.0
    with open(g, "w") as f:
        for r in rows: f.write(json.dumps(dict(r, pred="no idea")) + "\n")
    assert score(argparse.Namespace(gens=g))["_all"] < 0.5
    print("rg_make test ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["make", "score", "test"])
    ap.add_argument("--out"); ap.add_argument("--tasks"); ap.add_argument("--n-train", type=int, default=2000); ap.add_argument("--n-eval", type=int, default=50)
    ap.add_argument("--max-ans-chars", type=int, default=400); ap.add_argument("--max-q-chars", type=int, default=3000)
    ap.add_argument("--task-sec", type=int, default=300); ap.add_argument("--gens")
    a = ap.parse_args(); {"make": make, "score": score, "test": test}[a.cmd](a)
