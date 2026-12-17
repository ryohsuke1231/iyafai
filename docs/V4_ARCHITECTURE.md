# iyafai v4 Architecture Overview (as of 2026-12-14)

The original design specification is `docs/V4_SPEC.md` (2026-12-13), and the experimental numbers are in `docs/V4_REPORT.md`. This document compares the two and summarizes "what we currently think."
Each component is labeled with a **status**: ✅ Confirmed by experiment / 🔶 Implemented, under validation / 📋 Design only / ❌ Tried and rejected.

---

## 1. Goals and Constraints

- **Run inference on K6** (Ryzen 7 7840HS, approx. 8GB usable RAM, NVMe SSD). Japanese-English conversation, code, long-running work. 30–200 tokens per second.
- Owner's rules:
  - Do not use an existing LLM (such as Qwen) as the generator during inference. It may be used as a training teacher.
  - Transplanting Qwen weights into the core is not allowed (2026-12-13). Initializing the embedding table and distillation using the teacher's output distribution are allowed.
  - Output is the model's own free generation. No question classification, no per-task switching, and no post-hoc correction by a program.
  - Think is performed in internal state, not as a token chain of thought.
  - Brain mechanisms are used for inference, not for memory. SSD is used as part of the design (5–30GB).
- **Outlook (honest assessment)**: Opus-class training compute is approx. 10^25–10^26 FLOPs. Ours is approx. 3×10^19 per AMD run.
  Therefore, the goal is to demonstrate future potential with "a small core + SSD memory + a mechanism that becomes smarter with thinking time."
  What can be expected after the main training run is short responses, simple code, answers retrieved from memory, and tasks with fixed procedures.

## 2. Approach: Divide Intelligence into Four Axes

| Axis | Source | Resources | Current status |
|---|---|---|---|
| ① Breadth of knowledge | SSD memory (built by reading) | SSD, forward computation only | Works for a single document. Linking multiple documents is an open issue |
| ② Language and skills | Small in-house core | Training budget (AMD) | Core structure and training method are settled. Awaiting the main training run |
| ③ Depth of reasoning | Core recurrence, latent Think, branching and self-checking | Inference-time computation | **Not achieved. Being worked on as the top priority** |
| ④ Personalized intelligence | Write to memory on every use, consolidate during sleep | K6 idle time | Components implemented, validation pending |

## 3. Overall Architecture

```
 User input (CLI: bin/iyafai4 chat, sessions are saved)
        │
        ▼
 ┌─ Vocabulary 65,535 (a pruned version of the Qwen3.5 vocabulary. Embeddings are initialized via PCA from Qwen3.5-4B)
 │
 │  Cortical core (in-house. Not a Transformer)
 │   prelude:  D D D A          D = Gated DeltaNet (fast weights)
 │   core:     D D D A  × r times   A = attention layer (1/4 of all layers)
 │             └ Re-inject the prelude output at each iteration (mix the concatenation with a learned linear transform)
 │   coda:     D D D A
 │   FFN of each layer = SwiGLU + dendritic gate (distal branches = top-down context)
 │   Weights = trained in bf16, then ternarized (−1/0/+1) in the final 20%
 │        │
 │        ├─→ Output (next token using the same embedding table)
 │        │
 │  Thinking (③): recurrence r, latent Think (CODI), parallel branches, self-checking, confidence head → thinking level low / medium / high
 │
 │  Hippocampus (SSD, memstore): the fast-weight state after reading a document (snapshot, low-rank compression)
 │                          + raw-text cards. Read them grouped by topic and reuse them in RAM
 │  Thalamus-type gate: select which memories to pass        Metacognition: say "I don't know," think more
 │  Sleep: create its own problems and solve them without memory, learn from mistakes. Roll back if skills degrade
 └─
```

## 4. Details and Status of Each Component

### 4.1 Cortical Core — `src/iyafai/v4/core.py`, `layers.py`

| Item | Contents | Status |
|---|---|---|
| Fast-weight layer (D) | Gated DeltaNet. Rewrites a matrix state for each input (corresponds to short-term synaptic plasticity). Uses fla's Triton kernels on CUDA; chunk-parallel and sequential forms on CPU | ✅ Test confirmed sequential form = parallel form |
| Attention layer (A) | Softmax attention with RoPE in only 1/4 of the layers (assists exact recall) | ✅ |
| Fast-weight and attention mixture vs Transformer | At the same size (d768, 500 million tokens), the current core (H8) has a validation loss of 2.725, while the Transformer (T8) has 2.732. On associative recall, the current core is stronger at 0.63 vs. 0.33. Copying is comparable (0.41 vs. 0.505). DeltaNet alone (D8) is weak at 3.27 | ✅ Adopted |
| Shared core recurrence | Run the middle 4 layers r times (during training, r is chosen randomly from 1–3; during inference, 2). Re-inject the prelude output at each iteration | 🔶 R8 comparison incomplete due to budget exhaustion |
| Ternary weights | Ternary from the start (H8t) has a loss of +0.136; ternary only in the final 20% (H8tl) has +0.07 | 🔶 Adopted bf16 → ternary only at the end |
| Dendritic gate | Gate using top-down context (plans) from the distal branches. Enabled with `d_ap` | 📋 Unused in the main training run (d_ap=0) |
| Binding by role (candidate 2) | Add a slow "role" state to DeltaNet and apply it to keys and queries (layer type R) | ❌ The ceiling is the same even when trained from the start |
| Next-state prediction (candidate 3) | Auxiliary objective to predict the average of its own states over the next 16 tokens | ❌ Loss +0.036 |
| Size (main training run) | M500: d=1536, 12 layers (4 of which are shared and recurrent), 467 million parameters (366 million excluding embeddings) | 📋 Adjusted to fit the budget |

### 4.2 Training Techniques (Option A) — `lm.py`, `optim.py`

| Technique | Effect (difference from H8, validation loss) | Status |
|---|---|---|
| Initialize embeddings via PCA from Qwen3.5-4B (`--emb-init`) | −0.041 | ✅ |
| Muon (`--opt muon`) | −0.033 | ✅ |
| Combination of the above two (H8em) | **−0.056 (2.669)** | ✅ Default for the main training run |
| bf16 → ternary only in the final 20% (`--ternary-from 0.8`) | Better than ternary from the start | ✅ Default for the main training run |
| Learning-rate decay over the final 20% (WSD, `--sched wsd`) | Allows shifting toward task data in the final stage | ✅ Default for the main training run |
| Distillation from the teacher's top 8 candidates (`--kd`, Qwen3.5-4B; since the vocabulary is the same, it can be copied directly) | Not measured | 🔶 Teacher-data generation is behind other jobs in the secondary machine's GPU queue |
| "Read-and-remember" objective (`--mem-frac 0.25`) | Pass only the first half of a document as state and have the model predict the second half | 🔶 Already incorporated into the main training run |

### 4.3 Hippocampus: SSD Memory — `memstore.py`, `cart.py`, `memnet.py`

> The review of SSD usage (2026-12-14) is in `docs/V4_SSD_PLAN.md`: the n-gram table (S1) is back as the first candidate, and snapshots are used as a cache for re-reading long material.

| Method | Result | Status |
|---|---|---|
| State snapshot (save the fast weights after reading a document and load them later) | 1 document: 1.00. 0.86 even without training | ✅ Adopted |
| Same, with low-rank compression | 1.00 at rank 16 (224KB), 0.87–0.94 at rank 4 (56KB) | ✅ |
| Cross-lingual (read in Japanese, ask in English) | 0.85–1.00 | ✅ |
| Memory-creation network (Doc-to-LoRA type) | 0.03 (same as without a document) | ❌ |
| Memory-creation network that directly outputs state (memstate) | 0.028 (same as without a document) | ❌ |
| Linking multiple documents (selecting whose document it is) | Even when placed in context, 0.30 with 4 documents. Almost the same as guessing | **Unresolved** |
| Thalamus-type gate (selecting memories) | 0.30 with 4 documents, 0.22 with 8 documents. Ineffective until binding is solved | 🔶 |
| Raw-text cards, n-gram table | Implemented (cards) | 📋 |

Cause of the binding problem (2026-12-14): A Transformer with attention in all layers also failed in the same way. Even a version with names inserted into each sentence remained at 0.73 / 0.57.
The cause is not the type of core; it is that training a small model only briefly does not develop the ability to "find the same name and copy what follows" (induction).
The countermeasures are to start memory training from a language model capable of copying and recall (the core from the main training run) and to increase the amount of training.

### 4.4 Thinking (③ Depth of Reasoning) — `loop.py`, `think.py`, `scripts/v4_levels.py`

**The most important part right now.** We have not yet demonstrated even once that "more thinking time lets it solve more problems."

| What we tried | Result |
|---|---|
| Core recurrence (E1, C1: v1–v3) | Converges to a single point in about 5 iterations and does not go deeper |
| CODI-style latent Think (E-THINK) | With K=0/6/12 latent thoughts, 0.448 / 0.445 / 0.423. It is not being used |
| Two-stage loop (candidate 1: hrm / trm / flat / flatds) | None of them change even when test-time iterations are increased |
| **Cause identified (2026-12-14)** | In the recurrence experiment code, the input magnitude (RMS approx. 21) was about 20 times that of the state (RMS 1), so the state was ignored. It converged on the first iteration, and even with 16 branches with added noise, not a single answer changed. → Fix to normalize the input (`--xnorm`). The conclusion for candidate 1 has been retracted, and the work is being redone |
| Training-method fix | Teaching the final answer at every iteration results in learning that produces the entire answer on the first iteration. → **Teach the intermediate value of the n-th step at the n-th iteration** (`--stepsup`). If 1 iteration = 1 step, then increasing the number of iterations should allow solving deeper problems |

Under validation (vast and the secondary machine's GPU):
- Comparison of the fixed flatds (1 iteration = 1 step) with the old method
- Fixed two-stage loop (hrm)
- Check whether training on up to 6 steps allows solving 8–12 steps

Four task types (`ptasks.py`, Japanese and English): chain (variable chains, in scrambled order), track (tracking swaps), arith (left-to-right calculation), word (word problems).
Currently, chain and track cannot get past 2 steps. arith and word can be solved without recurrence because they can hold intermediate values while reading.

**Thinking levels (low / medium / high)** — 🔶 Evaluation script exists (`scripts/v4_levels.py`). A method unique to this core:
Because the state is a fixed-size matrix, copying the entire in-progress state to create branches is cheap (in a Transformer, the KV cache grows).
On K6, computing 8 branches together is almost as fast as computing 1.

| Control | low | medium | high |
|---|---|---|---|
| Number of iterations | Stop if the answer does not change for 2 consecutive iterations (max 4) | Max 16 | Max 32 (stop if the same for 3 consecutive iterations) |
| Parallel branches (split by adding noise to the initial state) | 1 | 4, majority vote | 16 |
| Self-checking (re-read the problem and its own answer and score it) | None | None | Yes. Take the highest-scoring branch |
| Memory retrieval | Top 1 | Top 4 | Top 16 |

During training, the plan is to randomly select a level and mix it into the input, so that the same weights support the three levels. Branching and self-checking do not depend on depth, so they may work even before recurrence becomes effective.
The memory-count control will be tested after binding is solved.

### 4.5 Metacognition, Sleep, Skills — `cart.py --unk-frac`, `sleep.py`, `cart_data.py skill`

| Component | Contents | Status |
|---|---|---|
| Metacognition (A3) | Mix in questions with no answer and make it say "I don't know". Vary the number of thinking passes with a confidence head | 🔶 Queue on the sub-machine's GPU (v4_meta) |
| Sleep (A6, A9) | Using memories read during the day, it creates its own problems at night and solves them without the memory, learning from its misses. It replays the day's tasks to prevent forgetting, and reverts when a skill degrades | 🔶 Implemented and running at small scale. Queue (v4_sleep) |
| Skills (I2) | Read and use definitions of random operations (procedural memory) | 🔶 Queue (v4_skill) |
| Memory compression | Train with low rank (`--train-lowrank`) | 🔶 Queue (v4_compress) |
| Global workspace (A7), basal ganglia, cerebellum, latent trial (I11) | Design only | 📋 After main training |

### 4.6 Inference and CLI — `chat.py`, `bin/iyafai4`

- `bin/iyafai4 chat --session name`: Saves the conversation state (fast weights + recent attention window) to `artifacts/v4/sessions/<name>/state.pt` and resumes from there next time. ✅ (resume confirmed over 2 turns)
- Writes a snapshot to the memory store (memstore) on every turn. Latent Think via `--think K`.
- Speed on K6: for ternary models of 500 million to 3 billion parameters, practical speed is expected with our own CPU kernels (even with 10× the training, inference cost is determined by parameter count). 📋 Kernels not yet written

## 5. Training flow (main training) — `scripts/vast/v4_main.sh`

| Stage | Contents |
|---|---|
| 1 Pretraining | `lm.py`, M500, mix_v1 (3 billion tokens, 16 types), embedding initialization + Muon + bf16 → ternary + WSD in the last 20% + "read and memorize" objective 25%. If distillation data exists, add it with `KD=` |
| 2 Memory | `cart.py --lm`: bios → skills. Snapshot + gate + "I don't know" |
| 3 Thinking | `think.py --lm`: procedural tasks + actual word problems. **Plan to add "one turn = one move" and thinking-level learning here** |
| 4 Sleep | `sleep.py`: verify consolidation via self-testing |

- Everything can be resumed from the middle, and completed stages are skipped. A small-scale end-to-end test (`SMOKE=1`, CPU) has confirmed that stages 1–2 pass. Stage 3 stopped short because the arithmetic data for the test was left in the wrong place (not a script problem).
- Scale guideline: 40 hours on MI300X ≈ 3×10^19 FLOPs → 350 million parameters × about 14 billion tokens.

## 6. How compute resources are used

| Resource | Role | Status |
|---|---|---|
| K6 (CPU) | Small diagnostics, evaluation, inference, CLI | Strictly keep within 8GB RAM |
| Sub-machine (RTX 4060 Ti 8GB) | Queue of medium-scale experiments (resume-capable) | Running: fixed version of recurrence → v4_meta → v4_sleep → v4_skill → v4_compress → teacher data |
| vast.ai | Short comparison experiments (5090) | Almost finished |
| AMD Developer Cloud (MI300X 192GB, $100 ≈ 40–50 hours, 30 days from deposit) | Plan: data creation 8–10 hours (distillation data and conversation/code data with a large teacher), operation check and short trial 4 hours, main training 30 hours | Claim after the results of the recurrence fix come in |
| Nebius ($25 applied for, H100 spot about 15 hours) | Teacher data creation (without shrinking 9B), or confirming the fixed version of recurrence at a larger scale. Since it is NVIDIA, the code runs as is | Waiting for reply |

## 7. Open problems (in priority order)

1. **That thinking is effective**: With recurrence and latent Think, the more thinking time is increased, the deeper the problems that can be solved. Waiting on the results of the fix (`--xnorm` + `--stepsup`).
   If it works, put the same teaching method into the recurrence in the core (core.py) and into think.py, and move on to thinking-level learning.
2. **Linking multiple documents**: Check in stage 2 of main training whether memory learning started from the pretrained core can solve it.
3. **Size of memory**: A snapshot is 56–448KB per document. That is 100–1000 times larger than a raw-text card. It depends on the results of compression (v4_compress).
4. **Inference kernel for K6**: A CPU kernel for ternary weights. After main training.

## 8. What was decided and what was dropped (summary)

- Adopted: the core with fast weights + attention 1/4, embedding initialization, Muon, bf16 → ternary only at the end, WSD, memory via state snapshots (low rank), sleep self-testing, branching of thinking that leverages fixed-size state.
- Not adopted: transplanting Qwen weights (owner's decision), a memory-creation network (both LoRA type and state type), linking by role, predicting the next state, ternary from the start, a form that shows past solution methods at inference time (I7).
- On hold: the two-stage loop (re-evaluate after fixing the defect), the effect of recurrence in the shared core (R8), dendritic gates, the global workspace.

