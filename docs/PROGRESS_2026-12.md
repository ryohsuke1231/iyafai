# Progress after the v4 snapshot (2026-12-18 → 2026-12-23)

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

## 4. Engineering notes

- **Radeon 780M (gfx1103) training hang fixed**: multi-step ROCm training always ended in a GPU reset. Kernel log:
  `MES failed to respond to msg=REMOVE_QUEUE` → `Failed to evict process queues` → MODE2 reset (it also resets the display).
  Cause: queue eviction with compute-wave save/restore. Fix: kernel parameter `amdgpu.cwsr_enable=0`
  (`scripts/v9/igpu_cwsr_off.sh`). After it, training loops run stably next to CPU jobs (ROCm 6.4, torch 2.8).
  See ROCm/TheRock issues #9217, #9253, #9285.
- Full-vocabulary logits (248k vocab) dominate memory on 8 GB GPUs; compute logits only at the positions that carry loss.
