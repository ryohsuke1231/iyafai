# Task: write scripts/v9/bench.py (unified benchmark, single file, Python 3, no new deps)
Repo: ~/Projects/iyafai. Run with `.venv/bin/python` (has torch, datasets 5.0.1, numpy, requests may be missing -> use urllib).
Purpose: compare under identical prompts (a) an OpenAI-compatible chat server (llama.cpp llama-server, http://127.0.0.1:8081/v1/chat/completions)
and (b) our own checkpoints (src/iyafai/v4). Same item set, same seed, deterministic (temperature 0) except where stated.

CLI: bench.py --backend {openai,v4} [--url URL] [--ckpt PATH] --suite s1,s2,... --n N (items per suite, default 40, fixed seed 0 subset)
     --out results.jsonl (one line per item: suite, id, prompt, output, correct(bool|None), latency_s, n_out_tokens) and print a summary table
     --max-new 512 --resume (skip ids already in --out)
Backend v4: reuse generation code from scripts/eval_skills.py (functions enc_messages, gen; load like eval_skills.main does; read it).
  Messages are encoded via enc_messages(voc, msgs). Use temperature 0 greedy, rep_pen 1.0 for scoring suites.
Backend openai: POST {"messages":[...],"temperature":0,"max_tokens":max_new}; Qwen3.6 is a thinking model: send
  "chat_template_kwargs":{"enable_thinking":false} by default, flag --think enables it; strip any <think>...</think> from the output.
Suites (load from HF datasets cache, offline: set HF_DATASETS_OFFLINE=1; check cache dirs under ~/.cache/huggingface; parquet copies in data/data/bench/):
  mgsm_ja  (juletxara/mgsm 'ja' test): prompt "次の問題を解き、最後の行に「答え: 数値」と書いてください。\n{q}"; score = last number == answer.
  gsm8k    (openai/gsm8k main test): English equivalent prompt "...Finish with a line 'Answer: <number>'".
  humaneval (openai/openai_humaneval test): ask to complete the function; extract the first ```python block or raw code; run prompt+completion
            (if completion lacks def, prepend prompt) + test + f"check({entry_point})" in a subprocess with timeout 10 s; correct = exit 0.
  mbpp     (mbpp test, parquet): give text + first test as example; run all test_list asserts, timeout 10 s.
  mmlu     (cais/mmlu all test): 4-choice, answer letter; parse first A-D letter.
  jcqa     (sbintuitions/JCommonsenseQA validation): 5-choice, answer number 0-4 (or choice text) – parse.
  facts2   (artifacts/v7/eval_skills/facts_eval2.json — read its format) substring match of answer.
  longdlg  (artifacts/v7/eval_skills/dialog_eval_long3.json — read format and scoring from scripts/eval_skills.py score_dialog) .
  chat     (12 fixed natural prompts JA/EN written inline: greetings, explain a concept, advice, short story request, summarise a paragraph,
            code explanation) correct=None; outputs saved for later pairwise judging.
Write clean code with a dict SUITES name->(load_items(n,seed), make_messages(item), score(item, output)).
Add --list to print suites and counts. Test it quickly yourself with --backend v4 --ckpt artifacts/v7/interp_long_a0.75_ckpt.pt
 --suite mgsm_ja,humaneval,jcqa --n 3 (needs env V4_DATA=data/data/mix_v1_k64 PYTHONPATH=src). Do not run anything long; do not touch other files.
