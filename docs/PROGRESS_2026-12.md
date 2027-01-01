# Progress after the v4 snapshot (2026-12-18 → 2026-12-24)

This note summarises what happened after the v4 public snapshot. Numbers are from our own evaluation scripts
(`scripts/eval_skills.py`, `scripts/eval_code_tasks.py`, `scripts/v9/bench.py`); they are small-scale research
measurements, not leaderboard results. Negative results are kept on purpose.

Compute in this period: the K6 laptop (Ryzen 7 7840HS, Radeon 780M, 12 GB usable RAM), one RTX 4060 Ti 8 GB worker,
laptop CPUs. The MI300X credit ended on 2026-12-18.

## 1. Small from-scratch core, made useful (v7/v8)

A ~60M-parameter v4 core (fast-weight recurrent layers + a few attention layers) was trained with:

- **Codec from a teacher**: frozen teacher token embeddings (PCA to 512) + untied head. At 10M tokens: val 5.008 → 4.904 nats.
- **Knowledge distillation** from Qwen3.5-4B top-k logits (codec + KD at 150M tokens: val 3.357 vs 3.549 for plain CE).
- **Skill data** (synthetic multi-turn dialogue, step-by-step arithmetic, long-range recall) mixed with KD replay.

Best overall checkpoint (an interpolation of two fine-tunes, "a75"):

| eval | score |
|---|---|
| multi-turn dialogue consistency (396 probes) | 84.7% |
| hard dialogue (updates, negatives) | 100% |
| step arithmetic (45) | 91.1% |
| long-range recall ~880 / ~1450 tokens | 91.7% / 66.7% |
| small code tasks (12, executed) | 10/12; 12/12 with a self-repair loop (run → error → regenerate, no external model) |
| world-fact QA (30) | 10% (a 4B pretrained model gets 96.7%) |

On a unified benchmark (`scripts/v9/bench.py`, 40 items each) the same model is weak: MGSM-ja 1/40, GSM8K 0/40,
HumanEval 2/40, MBPP 1/40, MMLU 3/40, JCommonsenseQA 7/40. Skills that synthetic data teaches are learnable at this size;
world knowledge and open-ended reasoning are not.

Lessons: plain CE fine-tuning without KD makes chat worse; synthetic assistant-only CE overfits templates (natural chat
regressed into "name templates"); math and code trade off unless mixed with replay (their gradients are nearly orthogonal,
cos ≈ 0.0001, so it is a mixing problem, not a conflict).

## 2. Mechanisms that work on synthetic tasks

| mechanism | file | result |
|---|---|---|
| **PKRA** pair-key relational attention (keys = adjacent token pairs) | `scripts/experiments/x_rel_pair*.py`, `src/iyafai/v4/pairmem.py` | multi-relation graph task: seen .887 / unseen-size .73 / two-hop .87 vs MHA .35/.23/.41; window 2 for non-adjacent pairs. In a real LM it degenerates to generic attention (gate .10 / .03) — not yet useful there |
| **Erasable slot notepad** (recurrent state + write/erase slots) | `scripts/experiments/x_notepad_dialogue3.py`, `src/iyafai/v4/slotmem.py` | multi-turn fact tracking 100% at all lengths (MHA .16–.56), 93k params |
| **Register workbench** (line tape + pointer + fixed slots) | `scripts/experiments/x_latops_reg.py` | latent multi-step execution trained on L≤8 generalises to L=64 at .70 (text-recurrent core: .32 at L=24) |
| **ThinkLang** latent interpreter for EN/JA instructions | `scripts/experiments/x_think_lang*.py` | 2 registers: 1.00 for L=2…64 with exact halting at L+1; 3 registers + paraphrases + mixed languages: L8 .956, L16 .756, L64 .41 |
| **Ouro-style exit gate** (entropy-regularised halting) | `scripts/experiments/x_ouro_gate.py` | β=.05, 6000 steps: argmax accuracy .9995, mean depth grows monotonically with the needed hops (5.1 → 8.0) |
| Weight-free register machine | `scripts/experiments/x_reg_machine.py` | char n-gram features + ridge + analytic registers: 100% for L=2…64, 0.4 s fit, no gradients |

Things that did not help: per-token "think slots" inside the LM (gate shrank to 0.009), latent recurrence r=8 in the LM
(r=2 best, no extrapolation), hard-token selection, small MoE (tiny gain, slower), post-hoc ternarisation (collapse), kNN-LM
(−0.32 nats on Wikipedia QA text but no QA accuracy gain).

## 3. v9 direction (2026-12-22): open-weight pieces + own reasoning mechanisms

The project owner now allows reusing pieces of open-weight models inside the system, with a strict split:
**knowledge** may come from transplanted, frozen parts (n-gram tables, embeddings, experts on the SSD);
**reasoning** must be done by our own mechanisms (looped/latent think, workbench, notepad, exit gate). A conventional LLM
is still not used as-is as the generator. Target to beat on K6: Qwen4-35B-A3B. The decode speed floor was raised to
**100 tokens/s** on K6.

Measured on K6 (CPU-only llama.cpp):

| model | prefill | decode |
|---|---|---|
| Qwen3.6-35B-A3B UD-Q4_K_XL | 16 tok/s | 4.7 tok/s |
| Qwen4-35B-A3B UD-Q3_K_XL | 23 tok/s | 6.1 tok/s |
| Qwen3.5-0.8B Q4_K_M (CPU / iGPU Vulkan) | 822 / 1234 tok/s at 256 tokens | 41 / 38 tok/s |

Per-token reads of Qwen4-35B-A3B (from the GGUF): attention/DeltaNet 1.39 GB, hyper-connection streams 0.36 GB,
shared expert 0.14 GB, head 0.42 GB, 8 of 256 routed experts 0.52 GB → ~2.8 GB/token, a ceiling of ~21 tok/s on K6's
memory bandwidth (measured 6.1, compute-bound). Even its always-active skeleton cannot reach 100 tok/s, so the v9 generator
must be an own core with ≤~1B active parameters per token, plus frozen knowledge tables, with Qwen4 as teacher and baseline.
Parallel decoding (block refinement) is the main lever because K6 has ~10–20× headroom when many tokens share one weight pass.

### 3.1 Qwen4's n-gram table (Engram / "PLE"), reimplemented (`scripts/v9/eng4.py`)

- One table at layer 1: 2-gram and 3-gram hashes × 8 heads = **16 rows of 128 dims per token**, IQ4_NL, 160M rows (10.7 GB).
- Hash: `mixed = t0·m0 XOR t1·m1 (XOR t2·m2)`, per head modulo a prime (~10M) + offset; context cut at EOS.
- Our Python reimplementation matches llama.cpp's `ple_embd` values exactly.
- Rows depend only on the two previous tokens → the next 16 rows can be prefetched from the SSD one token ahead.
- Parallel `pread` from NVMe: 57k rows/s (enough for featurising training data; inference needs 16 rows per token).

Experiment X-ENG4 (`scripts/v9/x_eng4_lm.py`): a small causal transformer (d512 × 6) on frozen Qwen4 embeddings, 12M training
tokens, 2800 steps, validation cross-entropy:

| arm | val CE |
|---|---|
| no table | 5.421 |
| trainable hashed table (same hashes) | 5.293 |
| **frozen Qwen4 table** (PCA-256 of the projected rows, gated) | **5.215** |
| frozen + trainable | 5.218 |

The frozen open-weight table helps more than a table we train ourselves, and the gap grows with steps. Adding a trainable
table on top gives nothing extra. Next step: the v9 core v0 (`scripts/v9/core0.py`, d768 × 12, Qwen4 codec + frozen table
at two blocks + top-32 distillation from Qwen3.5-4B, which shares the vocabulary) on a 200M-token Qwen-token mix
(`scripts/v9/make_qwen_mix.py`; the old corpus is mapped exactly through the vocabulary table, no re-tokenisation).

### 3.2 Other v9 experiments

- **Looped upper stack on a frozen 4B** (`scripts/v9/upper_loop.py`): v2 (zero-init gate, output fed back) stayed inert —
  gate 0.009, accuracy identical for r = 1…16. v3 with input injection (`h_k + B·A·norm(h_t)`, B zero-init) was also inert
(injection weight 0.002, same accuracy for every r). Conclusion: looping layers of a pretrained LM does not give latent
thinking; the workbench (explicit registers read from the LM's states) does.
- **X-JACOBI** (`scripts/v9/jacobi_block.py`): Jacobi block decoding + consistency LoRA on Qwen3.5-0.8B; untrained baseline
  1.07 tokens/pass lossless. After 3000 steps: **1.91 tokens/pass lossless** (agreement with greedy 0.95); the LoRA also
  lowers normal LM loss on this data (val 4.03 → 3.88). Block-size sweep (8/32) running.
- **Latent interpreter on pretrained hidden states** (`scripts/v9/x_think_pre.py`): the ThinkLang workbench reads program
  lines through a frozen LM; tests phrasings never seen in training (the v4/v5 interpreter failed on new phrasings).
  Programs of L operations on 3 registers, 6000 steps:

  | reader | train L8 | held-out phrasing L2/L4/L8 | novel phrasing L2/L4/L8 |
  |---|---|---|---|
  | characters (no LM) | .98 | .40/.20/.18 | .19/.16/.09 |
  | frozen Qwen3.5-0.8B states, 2 train phrasings | .91 | .90/.76/.61 | .55/.29/.26 |
  | same, 3 train phrasings | .92 | (in training) | **.80/.45/.30** |

  Pretrained states carry meaning across phrasings, and more training phrasings help directly. Next: many phrasings
  generated by our own open-weight teacher (`scripts/v9/gen_paraphrase_templates.py`).
- **Episodic memory across sessions** (`scripts/v9/episodic.py`): past turns are stored on the SSD (char n-gram TF-IDF keys),
  replayed as earlier turns in a new session, and deleted on request. With the a75 core: recall questions in a new session
  0% → 75% (same as keeping the whole old conversation in context), back to 0% after deletion. Updated facts are still
  a weak point (the latest value is retrieved only 25% of the time with k=3). With multilingual-e5-small keys added
  (k=6): overall 0.708 (char keys 0.583), updated facts 0.25 → 1.00. A terminal chat with this memory is in
  `scripts/v9/chat_mem.py`; the weak point is now the small generator itself (it still invents names).

### 3.3 2026-12-23: measured premises, core v0, workbench at scale, more open-weight absorption

- **Measured hardware premise** (all other jobs stopped): the target laptop has a single DDR5-5600 SO-DIMM (single channel).
  STREAM read 25.7 GB/s (triad 22); llama.cpp CPU decode of a 0.5 GB Q4 model runs at 43 tok/s = 22 GB/s, i.e. at the
  limit. CPU bf16 compute with cache-resident weights is 1.85 TFLOP/s, so batch-1 autoregressive decoding uses < 5% of
  the compute (72 FLOP per byte available). The design consequence: reuse each weight byte (parallel/segment decoding,
  a small cache-resident looped core for thinking, knowledge in tables), instead of a bigger per-token model.
- **Core v0** (`scripts/v9/core0.py`, d768 x 12, frozen Qwen4 codec, 40M tokens): val CE 4.270 with the frozen Qwen4
  Engram table + 4B top-32 distillation; without the table 4.526 (table -0.256); without distillation 4.482 (-0.212).
  The table's gain grows with training (0.10 at 4M tokens -> 0.26 at 40M).
- **Workbench inside the generator, larger core** (`scripts/v9/x_core_wb.py`, 3000 steps, L2/L4/L8 accuracy):

  | arm | train | held-out phrasing | novel phrasing |
  |---|---|---|---|
  | no workbench | .38/.17/.22 | .34/.27/.22 | .28/.16/.22 |
  | same auxiliary targets, no read-back | .23/.14/.27 | .22/.28/.19 | .33/.14/.22 |
  | **workbench + read-back** | **.72/.36/.33** | **.59/.42/.38** | **.50/.33/.25** |

  Only the read-back helps; giving the same intermediate targets to a probe does not.
- **A second frozen table: DeepSeek-V4.1-Flash Engram, partially** (`scripts/v9/ds_engram_fetch.py`, `ds_featurize.py`):
  head 0 of each n-gram order of layer 1 (12.7 GB of the ~100 GB layer, fetched with HTTP Range; the hash is checked
  against the reference implementation), aligned from Qwen tokens to DeepSeek tokens by byte offsets. Same setting as
  §3.1 (12M tokens): no table 5.421, DeepSeek 3/24 rows 5.330, Qwen4 5.215, **Qwen4 + DeepSeek 5.200**. The two tables
  overlap heavily (both are 2-4-gram local memories), so more local tables give little; knowledge has to come from
  teacher outputs and context-dependent memories instead.
- **X-MEMO: can stored examples replace a block of a pretrained LM?** (`scripts/v9/x_memo.py`): run Qwen3.5-0.8B once
  over 600k tokens, store the hidden states, and replace a block of layers by ridge regression + a kNN table over the
  residual (PCA-128 keys). Fraction of the loss gap closed (N = 30k / 100k / 300k / 600k stored tokens):

  | replaced block | skip-block CE | ridge | kNN | ridge + kNN |
  |---|---|---|---|---|
  | layers 8-16 | 5.66 (full 4.42) | .69/.72/.73/.73 | .40/.53/.62/.66 | .72/.77/.80/**.81** |
  | layers 12-20 | 9.93 | .84/.85/.85/.86 | .75/.80/.83/.85 | .86/.88/.90/**.91** |
  | layers 4-20 | 10.02 | .76/.77/.78/.78 | .67/.73/.77/.79 | .77/.80/.82/**.83** |

  The stored examples keep helping as N grows, but slowly, and small learned correctors (MLP or one attention layer
  trained on the residual) add nothing. In absolute terms the replaced model is still 0.24-0.93 nats worse, so this is a
  cheap approximation / training signal, not a drop-in replacement.
- **Teacher outputs that others already computed** (cost of running the teacher: zero): Japanese math/code/STEM from
  Nemotron-SFT-Multilingual-v2 (CC-BY-4.0/CC-BY-SA-4.0), Dolci-Instruct-SFT (ODC-BY), llm-jp magpie (Apache-2.0),
  tokenised with assistant-token loss masks and step markers (`scripts/v9/make_t0.py`). Core v1 (`scripts/v9/core1.py`)
  continues core v0 on this mixture with the Engram features computed on the fly (`scripts/v9/eng_online.py`, exact
  match with the precomputed features).


### 3.4 2026-12-24: latent Python traces and a working-graph memory

- **X-TRACE** (`scripts/v9/x_trace.py`): a workbench reads a short Python program (assignments and arithmetic) and keeps
  variable values in latent slots, step by step, supervised with the execution trace. The answer is read out without writing any steps.
  With the identifier read from its characters and **random identifiers** in training, 60k steps give
  held-out L2/4/8/12/16 = .95/.88/.71/.66/.56 and unseen names .92/.88/.71/.70/.56. A frozen 4B body answering directly gives
  .98/.59/.33/.34/.17. Runs stopped at 30k steps had looked much worse (.81/.56/.44/.39/.35): the improvement comes as a
  phase transition after 3k–10k steps, and its timing varies with the seed. Half random / half fixed names also works (.94/.85/.77/.66/.61).
  Grokfast (λ=2) delayed the transition instead of shortening it.
- **X-WGM-1** (`scripts/v9/x_wgm.py`): a "working graph" memory. Statements `name attr value` are written in one forward pass
  into an edge memory keyed by (fixed identity code of the name, attribute); later writes overwrite earlier ones. Queries follow 1–3 links.
  WG (query walk given) reaches 90% at step 250 and ends at train .99 / unseen names .99 / 12 objects .99 / 3 hops .94 / overwrite .98.
  A version that also learns how to walk the query (WGL) is at .70/.65/.61/.39/.63 after 4k steps, and longer runs are going.
  A 4-layer attention model (605k params) and pair-key relational attention (917k) stay at chance (.06–.08) after 4k steps.
  Reading: learning is fast when binding and lookup are built in and keyed by surface identity; facts then cost one write, not many gradient steps.
- Runner for free GPU notebooks: `scripts/v9/modelscope_run.sh` (resumable steps, synthetic data only).


### 3.5 2026-12-25/26: tool calls, learning from own attempts, a provenance signal, GSM8K workbench

- **X-BASH-AGENT** (`scripts/v9/x_bash_agent.py`): the model calls bash itself through native tool tokens (call / observation
  tokens plus a source embedding), reads the result and answers. Commands run only after a whitelist check inside a
  bubblewrap sandbox (temp dir, no network); the simulator used in training matches real bash on 100/100 checks.
  Trained on oracle trajectories: same name pool 1.0, unseen names .02 (it had memorised names). With random names in
  every training sample: unseen names **.66**.
- **X-BASH-1** (`scripts/v9/x_bash_lm.py`): predict the output of a bash script. Writing an execution trace first
  (trace arm, 8k steps): known names L4/8/12/16/24 = .94/.97/.91/.81/.63; unseen names .47–.63 (copying names is the shared weak point).
- **X-DREAM-1** (`scripts/v9/x_dream.py`): can the agent acquire composed tasks it was never shown, by trying and learning from
  its own verified successes? After imitation on base tasks the composed tasks are at 0%. Imitation-only stays at 0–4%;
  **try + reward reaches 10–22% in all 5 runs** (3 small, 2 full-size). A recombination ("dream") arm and a
  learning-progress curiosity arm sometimes match or beat it, but not reliably. All arms hit the same ceiling, set by a weak
  base skill (searching for a file), so the next step is practising weak base skills.
- **X-BWM-1** (`scripts/v9/x_bwm.py`): a mixed toy LM task (attribute facts in 3 phrasings, small programs, dialogues) with
  unseen names, overwrites and 3-hop questions. A **provenance self-supervision** loss (when the next token appeared earlier,
  attend to where it appeared) helps over a plain Transformer (bind layer + loss: attr .17/.115/.13 vs .07–.13 over 4 seeds),
  but the same loss on plain attention did not replicate (.165/.06/.12). *Correction (12-27): an earlier version of this
  note said the gain came from the loss alone; more seeds do not support that.*
- **X-COPY** (`x_bwm.py --arm copy`, `x_bash_agent.py --copy`, `core0.py --copy`): a pointer-mixture output,
  p(y) = g·p_gen(y) + (1−g)·Σ_s a_ts[x_s = y], trained by the ordinary LM loss only (no provenance labels).
  - X-BWM: attr .185/.205/.20 and 3-hop .20/.205/.15 (3 seeds) vs plain .07–.13 / .03–.08; adding the provenance loss gives nothing more.
  - X-EDIT (agent with `write_file` / `str_replace` tools, unseen file names): success .667/.833/.767/.733 vs .367/.333/.35/.233 (4 seeds).
  - Real LM (own 137M core, 20M tokens of a JA/EN/code mix): validation CE 3.843 vs 4.526 without it (−0.68 nats), and less
    repetition when generating. On a pretrained 0.8B body editing real code files (MBPP bug fix / create / add function,
    tests run in a bwrap sandbox) the head adds nothing (40.8% vs 40.2%): the body already copies exactly.
  - Negative: in X-DREAM (composing new command sequences) the copy head drops composed-task success to 0 (vs .145/.20).
- **X-GSM-WB** (`scripts/v9/x_gsm_wb.py`): GSM8K solved in a latent workbench over a frozen Qwen3.5 body: each step chooses an
  operation and two operands (question number / earlier result / constant), an exact calculator executes, and a stop head ends.
  No text steps are written. Best test accuracy 19.3% with the 4B body (17.5% with 0.8B); the same bodies writing chain-of-thought
  get 77.6% / 33.9%. Teacher-forced diagnosis: operation .70, **operands .46**, stop .87; train accuracy .85 → the workbench
  memorises and fails to point at the right quantities. Surface rewrites from our own open teacher (`gsm_rewrite.py`, checked
  by number multiset) help a little; a 5x larger body does not.

### 3.6 2026-12-27 → 2027-01-01: one integrated model, selective thinking, own core ×3 + copy, source channel

**Integration (v1)**: one checkpoint on a Qwen3.5-0.8B body, with parts added one at a time behind exactness tests
(`scripts/v9/iyafai.py`, `bin/iyafai`): native tool-call LoRA, a think core at layer 12, the body's own MTP layer as a draft head,
span copying for tool arguments, and per-session memory.
- **Tools**: X-BASH2 SFT (0.8B LoRA on 22k bash turns, closed loop in a bwrap sandbox) solves 264/264 episodes of trained task types,
  but only .028 of new types. X-BASH3 (new combinations of trained operations) 200/200. X-CODE-EDIT (write_file / str_replace on MBPP):
  SFT 40.2% → expert iteration on own successes 42.8% → larger SFT 43.8% (base 8.0%).
- **HSPAN** (pick start/end of a span to copy, no soft copy): novel-file edit success .883 vs soft copy .722 vs none .32 (3 seeds).
- **X-SESSION** (continual memory): one fresh LoRA delta per teaching session holds its facts (.592 vs .108 for one sequentially
  fine-tuned LoRA → interference, not capacity). Routing by the mean state at layer 2 after subtracting the per-language mean
  reaches .879 route accuracy (cross-language .833; plain cosine gets 0.000 across languages) and .567 end-to-end (oracle .592).
- **Draft head**: the body's official MTP layer (discarded by HF, loaded by us) matches the body's top-1 at .71 (1 step) / .26 (2 steps).

**Thinking only where it helps (X-PAUSE → I3)**:
- Toy (harder chains, shallow body): no thinking .533, thinking 4 passes at every position .836, a learned gain head that thinks at
  only its top 10% of positions .795. A decode-exact form (the core's keys/values are the fixed lower-layer context) loses nothing.
- Real body (0.8B, GSM8K, 100 test): base .37, thinking everywhere .23 (free generation degrades), gain policy top-10% / 30% .40.
  That equals a same-size LoRA control (.40), so no thinking-specific gain is shown yet on GSM8K at this scale.
- Probe of the trained core (`scripts/v9/think_probe.py`): the gain head ranks positions well (corr .65 with the true per-position
  effect; its top 10% give 5.4× the effect of random positions). It prefers format positions (spaces). On bash tool calls the
  math-trained core hurts (−0.43 nats) → think cores need their domain's data. While reading the problem the core does nothing useful
  (effect concentrated within 8 tokens of the answer) → next: thinking while reading (`--gain-read`) and a latent self-explanation
  target: distill the body's behaviour after reading a teacher-written gist (no answer), using only gists measured to help (41%).

**Own core (recurrent depth)**: X-LOOPC v3 = prelude 2 → shared core of 4 blocks run ×r → coda 2, with step embeddings and
re-injection (d512, 8 layers of parameters, 30M tokens). Validation CE:

| model | val CE |
|---|---|
| plain 8 layers | 3.877 |
| core ×3 | 3.767 (gain grows with data: −0.05 at 10M, −0.11 at 30M) |
| core ×3 + X-COPY pointer mixture | **3.104** |
| same + LM loss on one sampled intermediate depth (w 0.3) | 3.117 at ×3, 3.217 when stopping after ×1 (usable early exit) |

**X-SOURCE (toy, 3 seeds)**: segments from user / tool / self / other people, with injected instructions inside tool and other-person text.
When the role marker is far away (long segments), marker-only attribution (as in today's chat templates) breaks down (who said it .40–.60,
follows injected instructions 45–76%), while a per-token source embedding keeps it (.81–.88, follows injections 7.5–11%).
Adopted: a zero-init per-token source embedding (system / user / self / tool) in the real body (`think_body.py --src-emb`, exact at init),
and a likelihood-only prompt-injection eval on held-out tool conversations (`scripts/v9/inject_eval.py`).

**Other results**: K6 RAM is now dual-channel (read ~56 GB/s); Qwen4-35B-A3B Q3 decodes at 13.5 tok/s on the K6 CPU (was 6.1).
ELYZA-tasks-100 yardstick (DeepSeek judge): Qwen3.5-4B 2.86, our from-scratch core1 1.00. Negative: a learned value mixer for
self-practice (X-DREAM-V) does not beat fixed weights; auxiliary code-structure heads do not help code editing; loop re-running
without a coda was worse than plain (fixed by v3).

## 4. Engineering notes

- Kaggle GPU kernels need `--accelerator NvidiaTeslaT4` on push (without it they queue forever). The T4 has no fast bf16: use fp16 + GradScaler.
- On the Radeon 780M, a bf16 `Linear(d, 1)` under autocast segfaults inside rocBLAS; run 1-column heads in fp32.

- **Radeon 780M (gfx1103) training hang fixed**: multi-step ROCm training always ended in a GPU reset. Kernel log:
  `MES failed to respond to msg=REMOVE_QUEUE` → `Failed to evict process queues` → MODE2 reset (it also resets the display).
  Cause: queue eviction with compute-wave save/restore. Fix: kernel parameter `amdgpu.cwsr_enable=0`
  (`scripts/v9/igpu_cwsr_off.sh`). After it, training loops run stably next to CPU jobs (ROCm 6.4, torch 2.8).
  See ROCm/TheRock issues #9217, #9253, #9285.
- Full-vocabulary logits (248k vocab) dominate memory on 8 GB GPUs; compute logits only at the positions that carry loss.
