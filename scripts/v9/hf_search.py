import json, sys, itertools
from huggingface_hub import HfApi
api = HfApi()
Q = []  # (angle, kwargs)
def q(angle, **kw): Q.append((angle, kw))
# 1 Japanese
for s in ["japanese", "ja", "日本語", "jp"]:
    q("ja", search=s, sort="downloads", limit=80)
q("ja", filter=["language:ja", "task_categories:text-generation"], sort="downloads", limit=150)
q("ja", filter=["language:ja", "task_categories:question-answering"], sort="downloads", limit=60)
q("ja", filter=["language:ja"], sort="trending_score", limit=100)
q("ja", filter=["language:ja"], sort="created_at", limit=100)
for a in ["llm-jp","tokyotech-llm","kanhatakeyama","Aratako","hpprc","sbintuitions","cyberagent","elyza","team-hatakeyama-phase2","Kendamarron","DeL-TaiseiOzaki","weblab-GENIAC","SakanaAI","pfnet","stockmark","retrieva-jp","globis-university","kunishou","izumi-lab","shi3z","nvidia","Manual-Dataset-Creation-Project","HachiML","hotchpotch","neody","U23-lab","fujiki","zenless-lab","cl-nagoya","nu-dialogue","YANS-official","Rakuten","swallow-llm","sarashina"]:
    q("ja-org:"+a, author=a, sort="downloads", limit=60)
# 2 real user prompts
for s in ["wildchat","user prompts","real user","chatbot arena","sharegpt","lmsys","human prompts","conversations"]:
    q("prompts", search=s, sort="downloads", limit=40)
# 3 reasoning from open-weight models
for s in ["reasoning","distill","openthoughts","r1","qwen3","kimi","gpt-oss","deepseek-v3","nemotron","think","long cot","math reasoning"]:
    q("reason", search=s, sort="downloads", limit=40)
# 4 code
for s in ["code instruct","opencoder","swe","code execution","execution trace","program trace","python trace","code reasoning","leetcode","codeforces","unit test","repo"]:
    q("code", search=s, sort="downloads", limit=40)
# 5 math
for s in ["math","numina","gsm8k","mgsm","olympiad","deepmath"]:
    q("math", search=s, sort="downloads", limit=40)
# 6 long context
for s in ["long context","longbench","long-context sft","longwriter","needle","book"]:
    q("long", search=s, sort="downloads", limit=40)
# 7 tool/agent
for s in ["function calling","tool use","tool call","agent trajectories","toolace","apigen","agentic"]:
    q("tool", search=s, sort="downloads", limit=40)
# 8 pretraining
for s in ["fineweb","finepdfs","cosmopedia","smollm","corpus","web text","textbook","wikipedia","aozora"]:
    q("pretrain", search=s, sort="downloads", limit=40)
# 9 knowledge QA
for s in ["trivia","natural questions","wikidata","knowledge","facts","jaqket","squad"]:
    q("knowledge", search=s, sort="downloads", limit=30)
# 10 RL verifiable
for s in ["rlvr","verifiable","rl data","grpo","reward"]:
    q("rl", search=s, sort="downloads", limit=30)
# 11 long dialogue memory
for s in ["multi-session","long-term memory","locomo","longmemeval","persona chat","multi-turn"]:
    q("memory", search=s, sort="downloads", limit=30)
# 12 parallel ja-en
for s in ["translation ja en","parallel corpus","en-ja","ja-en","tatoeba","wikimatrix"]:
    q("parallel", search=s, sort="downloads", limit=30)
# trending overall text-gen
q("trend", filter=["task_categories:text-generation"], sort="trending_score", limit=200)
q("trend", filter=["task_categories:text-generation"], sort="created_at", limit=100)

seen = {}
for angle, kw in Q:
    try:
        it = api.list_datasets(expand=["downloads","likes","tags","gated","lastModified","description"], **kw)
        for d in it:
            r = seen.setdefault(d.id, {"id": d.id, "angles": set(), "dl": d.downloads or 0, "likes": d.likes or 0,
                "gated": d.gated, "mod": str(d.last_modified)[:10],
                "lic": [t[8:] for t in (d.tags or []) if t.startswith("license:")],
                "lang": [t[9:] for t in (d.tags or []) if t.startswith("language:")][:6],
                "size": [t[15:] for t in (d.tags or []) if t.startswith("size_categories:")],
                "desc": (d.description or "")[:160].replace("\n"," ")})
            r["angles"].add(angle)
    except Exception as e:
        print("ERR", angle, kw, e, file=sys.stderr)
out = sorted(seen.values(), key=lambda r: -r["dl"])
with open(sys.argv[1], "w") as f:
    for r in out:
        r["angles"] = sorted(r["angles"]); f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(out))
