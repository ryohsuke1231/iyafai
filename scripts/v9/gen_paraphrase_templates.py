"""Generate many phrasings (templates with placeholders) of the X-THINK-PRE register operations with our own open-weight
teacher (Qwen4-35B-A3B via local llama-server). Templates that equal / nearly equal the held-out NOVEL set are dropped.

  python scripts/v9/gen_paraphrase_templates.py --url http://127.0.0.1:8081 --out artifacts/v9/xtp_templates.json
"""
import argparse
import json
import re
import sys
import os
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from x_think_pre import NOVEL, T  # noqa: E402

DESC = {
    "set": ("set register {r} to the number {c}", "{r} と {c}"),
    "add": ("add the number {c} to register {r}", "{r} と {c}"),
    "sub": ("subtract the number {c} from register {r}", "{r} と {c}"),
    "mul": ("multiply register {r} by the number {c}", "{r} と {c}"),
    "copy": ("copy the value of register {s} into register {d}", "{s} と {d}"),
    "addv": ("add the value of register {d} to register {r} (r changes, d does not)", "{r} と {d}"),
}
PH = {"set": ("r", "c"), "add": ("r", "c"), "sub": ("r", "c"), "mul": ("r", "c"), "copy": ("s", "d"), "addv": ("r", "d")}


def ask(url, prompt):
    body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0.9, "max_tokens": 900,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=1800).read())["choices"][0]["message"]["content"]


def norm(s):
    return re.sub(r"[\s、。.,!]", "", s.lower())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8081"); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    banned = set()
    for op, langs in NOVEL.items():
        for lang, fs in langs.items():
            a1, a2 = PH[op]
            for f in fs:
                banned.add(norm(f("{" + a1 + "}", "{" + a2 + "}")))
    res = {}
    for op in T:
        a1, a2 = PH[op]
        for lang in ("en", "ja"):
            if lang == "en":
                p = (f"Write {a.n} different short English instructions that all mean: {DESC[op][0]}. "
                     f"Use the placeholders {{{a1}}} and {{{a2}}} exactly once each (they stand for register names x/y/z"
                     f"{' and a digit' if a2 == 'c' else ''}). Vary wording and word order; imperative, statement and terse styles. "
                     "One per line, no numbering, no explanations.")
            else:
                p = (f"次の操作を表す短い日本語の指示文を{a.n}通り書いてください: {DESC[op][0]}。"
                     f"プレースホルダ {{{a1}}} と {{{a2}}} をそれぞれ 1 回ずつそのまま使ってください（レジスタ名 x/y/z"
                     f"{'と数字' if a2 == 'c' else ''}を表します）。言い回しや語順を変え、命令形・説明文・簡潔な書き方を混ぜてください。"
                     "1 行に 1 つ、番号や説明は付けないでください。")
            out = ask(a.url, p)
            keep = []
            for line in out.splitlines():
                t = line.strip().strip("-•*").strip()
                if t.count("{" + a1 + "}") != 1 or t.count("{" + a2 + "}") != 1 or len(t) > 60:
                    continue
                if re.search(r"\{(?!" + a1 + r"\}|" + a2 + r"\})[a-z]+\}", t):
                    continue
                if norm(t) in banned or t in keep:
                    continue
                keep.append(t)
            res.setdefault(op, {})[lang] = keep
            print(op, lang, len(keep), keep[:3], flush=True)
            json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
