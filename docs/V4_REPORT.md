# iyafai v4 Experiment Report (2026-12-13–)

The spec is `docs/V4_SPEC.md`. The code is in `src/iyafai/v4/`. Results of each experiment are appended to the table below.

## 0. Foundations (what we built)

| File | Contents |
|---|---|
| `v4/layers.py` | Chunk-parallel and sequential forms of Gated DeltaNet (fast weights) (PyTorch; fla's Triton kernels on CUDA), attention layer (RoPE, padding support), ternary weights (BitNet b1.58 style, STE), LoRA insertion, SwiGLU with dendritic gates |
| `v4/core.py` | The core: prelude → repeat the shared core r times → coda. State save/restore (snapshot), low-rank compression, composition, incremental decoding, chunked CE (no memory blowup even with a 65k vocab) |
| `v4/memnet.py` | Memory-creation net (Doc-to-LoRA style: reads a document with a Perceiver and emits low-rank weights), thalamus-type gate (A8) |
| `v4/memstore.py` | The SSD hippocampus: keys (RAM) + fp16 contents (SSD, appended contiguously per topic) + raw-text cards. Retrieval, summary reads |
| `v4/cart.py`, `cart_data.py` | E-CART: fictional people's biographies (Japanese/English, with cross-lingual questions) and definitions of random arithmetic operations (E-SKILL). Modes: no document / context / snapshot / memory-creation net. Gate, "unknown" when there is no answer (A3), resume support |
| `v4/lm.py`, `data.py`, `evals.py` | Core pretraining (mix_v1, vocab 65,535, uint16). E-CORE presets (T8/D8/H8/H8t/R8), candidates for the main run (M500/M1B). The "read and memorize" objective (`--mem-frac`: the first half is passed only as fast-weight state, the second half is predicted). Accuracy evaluation that works at small scale (recall, biography reading comprehension, addition, GSM8K, MGSM, MMLU, JCSQA) |
| `v4/ptasks.py`, `think.py` | E-THINK: procedure-generation tasks (4 kinds, Japanese/English, automatic difficulty adjustment) and CODI-style latent Think (teacher = think by writing, student = latent, align each layer's hidden states with L1). Changes the number of thinking steps via a confidence head (A3) |
| `v4/sleep.py` | E-SLEEP2: put memories read during the day into SSD; at night, generate its own problems and solve them without memory, learning from misses. Prevent forgetting by replaying the day's tasks, and roll back if skills degrade (A9) |
| `scripts/v4_vocab.py`, `v4_subset.py` | Restrict mix_v1 to 65,535 words (99.66% of occurrences) and make it uint16. A subset for transfer |
| `tests/test_v4.py` | chunk form = sequential form, left padding is exact, state continuation = a single continuous computation, chunked CE = ordinary CE, memory-store round trip |

Note when training on the K6's CPU: the ROCm build of torch, when a GPU is visible, initializes HIP on the first backward and uses about 1GB and 15 seconds. Add `HIP_VISIBLE_DEVICES=-1`.

## 1. E-CART (making memory by reading)

Task: biographies of fictional people (7 attributes, Japanese/English). Every person is new, so the questions cannot be answered without reading the document. Accuracy = exact match.
Core: d=512, DDD-AD-DDD (7 DeltaNet layers + 1 attention layer, 27.6M non-embedding). On the sub machine's 4060 Ti.

**Training lesson**: training context, snapshot, and memory-creation net simultaneously from the start left everything at the level of guessing (not reading the document) even at 4,000 steps. First building reading ability with context only (k=1) breaks through in 2,000–3,000 steps (Stage A). The same holds in a small CPU diagnostic (d=128): the Transformer type (AAAA) reaches 100% at 4,000 and the DeltaNet hybrid type (DADA) reaches 100% at 4,000 (its ramp-up is a little slower).

**Stage A results (trained with context only, 9,961 steps, 400 evaluation questions)**

| Mode | Accuracy | Size per document |
|---|---|---|
| No document | 0.022 | — |
| Document in context | 1.000 | the text itself (about 400 bytes) |
| Snapshot (fast-weight state only; attention layers do not see the document) | **0.858** | 448KB (fp16) |
| Same, SVD rank 16 | 0.858 | 224KB |
| Same, SVD rank 4 | 0.372 | 56KB |

- The snapshot mode scores 86% despite **never having been trained**. The fast-weight state holds the document's contents and can be used once loaded later (the "stage 1 → stage 2" of the four stages of memory holds).
- The same across languages (Japanese→English 0.85, English→Japanese 0.88).
- Weakness: size. As a memory of key points it is 100–1000× larger than a raw-text card. Compression (training at low rank, quantization, limiting which layers are stored) and the memory-creation net's fixed-length weights (about 90KB, tuned by rank) are the next challenges. For exact recall of facts, cards (raw text) are cheaper.

**Stage B (snapshot and memory-creation net also trained, k=1,2,4), at 3,000 steps**

| | No document | Context | Snapshot | Rank 16 | Rank 4 | Memory-creation net (LoRA) |
|---|---|---|---|---|---|---|
| 1 document | 0.03 | 1.00 | **1.00** | 1.00 | **0.87** | 0.03 |
| 4 documents | 0.04 | 0.27 | 0.27 | 0.26 | 0.25 | 0.04 |

- With 1 document the snapshot becomes perfect, and even rank 4 (56KB) rose from 0.37 to 0.87 (training makes it robust to compression).
- With 4 documents, even with context it is about 1/4 = it confuses "which person's document" (binding between person and document is untrained). Training continues.
- The LoRA-style memory-creation net learned nothing → we put a memstate type that emits the state directly into the next experiment.

**v4_bind (60 min extra training on multiple documents only, k=2,4,8)**: 1 document 1.00, 2 documents 0.59, 4 documents 0.29, 8 documents 0.18 (with context). Snapshots are nearly the same. All are at the level of "picking one person at random" (1/k + α) and do not improve from 2,000 to 6,000 steps. With a core that has only one attention layer, the two-step lookup of "find the question's name in the document, then take the attribute near it" is not happening. The fast-weight keys are "attribute type" and are not bound to names, so even a sum of states has k people overlapping and one wins at random. → Binding is not a matter of training amount but of mechanism (supports the motivation for candidate 2).

**v4_bindR (candidate 2: add a role pathway and train 60 min under the same conditions)**: 1 document 1.00, 2 documents 0.60, 4 documents 0.29, 8 documents 0.22 (snapshot 0.61 / 0.31 / 0.20). Almost the same as v4_bind, no effect. A zero-initialized pathway may fail to take off on top of an already-trained model. → Compare by training from scratch on a small task that tests only binding (`--data bind`: a few people × 3 common attributes) (K6: base / role / attn).

## 2. E-CORE (the fast-weight core vs Transformer)

(results to be appended)

## 3. E-THINK (CODI-style latent Think)

Task: procedure generation (chain = chains of variables, track = tracking swaps of objects, arith = computing left to right, word = word problems), Japanese/English, with difficulty d (number of steps) automatically adjusted by the student's accuracy. Core d=384 (DD-AD-DD) without pretraining. RTX A4000 on vast. Comparisons: codi (teacher = think by writing, student = K latent thoughts, align hidden states, K chosen each time from 0–6) / nocot (direct answer) / cot (think by writing).

Bugs found in the first run (stopped at 3,000 steps): (1) track could be solved just by answering "the person passed last" → changed to tracking swaps of objects. (2) CoT evaluation was picking up the last "A:" (because generation continues after the answer) → fixed to the first "A:". The content of the CoT was correct.
After the fixes we reran the three (70 min each, d=384, no pretraining). Final accuracy (average over 4 kinds × difficulty 2/4/6/8):

| | Average | chain 2/4/6/8 | track | arith 2/4/6/8 | word 2/4/6/8 | Difficulty at end of training |
|---|---|---|---|---|---|---|
| Direct answer (nocot) | **0.514** | 1.0/.23/0/0 | ~0.3 | .65/.75/.85/.65 | .55/.55/.78/.95 | chain 3, track 1, arith 9, word 10 |
| CODI latent K=0 / 6 / 12 | 0.448 / 0.445 / 0.423 | 1.0/.1/0/0 | ~0.25 | .95/.8/.38/.03 | .85/.95/.65/.4 | — |
| CoT (think by writing) | 0.262 | 0/0/0/1.0 | ~0.25 | 0/.15/0/1.0 | 0/0/.05/1.0 | all 10 |

- **Increasing the number of latent thoughts K makes no difference** (0.448 → 0.445 → 0.423). Latent thoughts are not yet being used (the same "iteration does not make it deeper" problem as E1 / C1). → investigate with candidate 1.
- For the "compute left to right" type (arith, word), a recurrent core can hold intermediate values while reading, so even direct answering solves long problems (0.95 at word8).
- chain (chains of variables, in scrambled order) and track (tracking swaps) do not get past 2 steps under any method. Problems where the reading order and the computation order differ are the wall.
- Bug: automatic difficulty adjustment only produced "current difficulty ±2" and forgot easy problems (CoT: 100% at 8 steps, 0% at 2 steps). Fixed so that half are drawn from the easy side.

## 4. E-GATE / E-META / E-SKILL / E-SLEEP2

(results to be appended)

## 5. Main training plan (not yet executed; budget awaiting the owner's decision)

Script: `scripts/vast/v4_main.sh` (each stage can be resumed, and finished stages are skipped. guard.sh prevents idle billing).
1. Pretraining (`lm.py`): our own core (prelude DDDA + shared core DDDA repeated r=1–3 times + coda DDDA, attention 1/4, ternary). mix_v1 (65k vocab).
   Mix in the "read and memorize" objective from the start (`--mem-frac 0.25`: the first half is passed only as fast-weight state, the second half is predicted).
2. Memory (`cart.py --lm`): snapshots and the memory-creation net, the gate, "unknown", and the ability to write questions oneself. Biographies and procedures (E-SKILL).
3. Think (`think.py --lm`): CODI style, procedure-generation tasks + GSM8K and OpenMath intermediate steps from mix_v1, varying K by confidence.
4. Sleep (`sleep.py`): consolidation through self-testing, and confirming that skills do not degrade.

Cost estimate (a single 5090. Measured: 88.6k tokens/s with d=768 H8 ≈ 59 TFLOPS effective; assume 70–80 for larger cores):

| Plan | Core | Pretraining tokens | Compute | Time | Cost ($0.5/h) |
|---|---|---|---|---|---|
| M1B | d=2048, 12 unique blocks (about 0.65B + 0.13B embeddings), 16 effective blocks | 10B | about 6×10^19 | about 210 hours | about $105 |
| M500 | d=1536, same configuration (about 0.37B + 0.1B) | 10B | about 3.5×10^19 | about 140 hours | about $70 |
| M500 small | same as above | 6B | about 2×10^19 | about 85 hours | about $42 |

Add $15–30 for the memory, Think, and sleep stages. mix_v1 is 3B tokens, so 10B tokens is about 3.3 epochs (there are reports that degradation is small up to 4 epochs). If the missing data is to be generated with open models we run ourselves, that is another $30–80.

## 6. Searching for What Is Missing (Evening of 2026-12-13, Discussion with the Owner) and Plan A

Clues: (1) Even when the core is iterated, it converges to a single point in about 5 iterations and does not gain depth (E1, C1). (2) If intermediate steps are not taught, it does not use the latent workspace.
(3) When there are four documents, it cannot bind "whose document it is" (E-CART stage B: 0.30 even with context for four documents).

| Candidate | Content | Experiment | Location |
|---|---|---|---|
| 1 Two-stage loop | Fast module L converges → slow module H takes 1 step (HRM/TRM style); teacher at each cycle; gradient for 1 step. Comparison: flat (current core) / flatds / hrm / trm | `v4/loop.py`; procedural task; whether depth increases with 1–32 test-time cycles | vast2 (A4000) |
| 2 Binding by role | Add a slow "role" state to DeltaNet (switches when there is a new person), and multiply it into the keys and queries (layer type R; starts from the same point as D via zero initialization) | `cart.py --role`; 4 and 8 documents under the same conditions as v4_bind | Sub-machine GPU |
| 3 Prediction of the next state | Auxiliary objective to predict the average of its own state over the next 16 tokens (JEPA style) | `lm.py --jepa 0.1` (H8j) | vast 5090 |

Plan A (efficiency): PCA-initialize the embeddings from Qwen3.5-4B (`--emb-init`, H8e); Muon (`--opt muon`, H8mu); bf16 and ternary (H8t); offline KD (`scripts/v4_teacher_topk.py` → `lm.py --kd`, top 8 candidates from Qwen3.5-4B; since the vocabulary is the same, they can be transferred directly).
Porting (putting Qwen's weights into the core) is not permitted by the owner's decision. Initialization of the embedding table is permitted.

### 6.1 Results (Early Morning of 2026-12-14)

**Candidate 2 (role)**: Retrofitting it to a pretrained model (v4_bindR) has no effect (k4 0.29 = v4_bind). In a minimal probe trained from scratch (K6, d128, 75 min, `artifacts/v4/bind/`), role learned faster in the early stage (1,500 steps), at k4 0.415 vs. base 0.295 / attn 0.315, but at the end base 0.407/0.435, role 0.438/0.435, and attn 0.412/0.407 (with context/snapshot) were almost the same. **It only learns faster; the ceiling does not change**.
The four-document barrier does not move with the type of core (DeltaNet / role / more attention) → suspect the cause lies in the data or task design (the number of names is 16, causing overlap).

**Candidate 1 (two-stage loop)**: procedural task, 60 min. Final accuracy (cycles 1→32): hrm 0.460→0.455, flat 0.454→0.455.
**Increasing the number of cycles at test time does not improve it; it is the same as flat**. State normalization stopped divergence, but depth did not emerge.
Final (c1→c32): flatds 0.493→0.498 (best; simply adding a teacher at each iteration works better), trm 0.437→0.432. **The two-stage loop is not adopted**; deep supervision is kept for the Think stage.

**Plan A / Candidate 3 (E-CORE Part 2, d768, 500 million tokens, val_loss)**:

| Configuration | 8,000 steps | Final | Notes |
|---|---|---|---|
| H8 (baseline, bf16) | 2.921 | 2.725 | |
| T8 (Transformer) | — | 2.732 | |
| H8e embedding PCA initialization | 2.888 | **2.683** | −0.041. Adopted |
| H8mu Muon | 2.888 | **2.692** | −0.033. Adopted (combination with H8e not verified) |
| H8t ternary | 3.044 | 2.861 | +0.136. Main training is bf16 → ternary only for the final 20% (being checked with H8tl) |
| H8j next-state prediction (Candidate 3) | | 2.761 | +0.036. Not adopted (copy improved to 0.62, but recall dropped to 0.55) |
| H8em embedding + Muon | | **2.669** | −0.056. Adopted (default for main training) |
| H8tl bf16→ternary (0.8), WSD | | 2.797 | +0.07 (better than +0.136 for ternary from the start). Adopted |
| R8 shared iterative core | | — | Stopped due to out of memory because an iteration experiment was placed on the same GPU. Unfinished |

**Copy and associative recall (re-evaluation, `scripts/v4_ecore_eval.py`)**: recall_plain / copy = H8 0.63/0.41, H8t 0.715/0.505, T8 0.325/0.505, D8 0.215/0.055.
Associative recall is stronger with the current core (DeltaNet + 2 attention layers) than with Transformer, and copy is comparable. At 500 million tokens, both can do only about half.

**Investigation into the cause of binding (K6, d128, 75 min, `artifacts/v4/bind2/`)**: Since there are 8 possible values, choosing a document at random gives k2 0.56 / k4 0.34.
The pronoun version's scores (k2 0.57, k4 0.43) are **almost chance**. All-layer attention (tfm) is also the same at k2 0.56 / k4 0.45 (snapshots are attention-only and therefore not possible).
The version with the name in each sentence (requiring only one reference) scores k2 0.73 / k4 0.57 with the current core and 0.63 / 0.46 with the core with more attention.

→ **This is not a problem of the core type: simply training a small model for a short time does not develop the ability itself to "find the same name and copy what follows" (induction)**. Two-stage reference with pronouns is even more difficult. The remedy lies not so much in modifying the core as in starting from pretraining (an LM capable of copy and recall) and in the amount of training.

### 6.2 Why Iteration Did Not Work (2026-12-14)

In `loop.py`, the input (encoder output, RMS about 21) was about 20 times the state (post-norm, RMS 1), so the state was ignored. It converged in the first iteration (the change from the second iteration onward was 4e-4 → 1e-7), and even with a random initial state, the difference after one iteration was 0.001. Even with 16 branches, the answer does not change.
→ `--xnorm` (RMSNorm the input). Retract the conclusion for Candidate 1 and rerun the experiment. Also `--stepsup` (teach the n-th iteration the intermediate value at the n-th step).
The core (`core.py`) reinjects through concatenation + a learned linear transformation, so it does not have this defect. The overall picture is in `docs/V4_ARCHITECTURE.md`.

### 6.3 Iteration After the Fix (xnorm): For the First Time, "More Iterations Improve Performance" (Morning of 2026-12-14, vast 5090, d256, 60 min)

| Number of iterations (at test time) | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| xstep (1 iteration = teach 1 step) | 0.091 | 0.213 | 0.291 | 0.391 | 0.446 | 0.450 |
| xbase (teach the final answer every time) | 0.459 | 0.477 | 0.478 | 0.481 | 0.477 | 0.479 |

By step count (4/8/16/32 iterations):
- arith d10 (unseen number of steps): xstep 0.02 / 0.02 / 0.31 / 0.33, d12: 0 / 0 / 0.21 / 0.21. word d10: 0.04 / 0.08 / 0.40 / 0.42. **The deeper the problem, the more it can be solved only with more iterations** ("thinking time = depth" appeared for the first time).
- However, the overall score is comparable to xbase (0.45 vs. 0.48). xbase solves arith / word by carrying intermediate values while reading (word d8 0.85 vs. xstep 0.63). xstep has a higher cost per step and completes half the number of steps in the same time (16.5k vs. 31.9k).
- Neither chain nor track can be solved (chain only up to 2 steps; track at chance level). It still lacks the ability to find the next single step among sentences in arbitrary order.
- Thinking level (`scripts/v4_levels.py`): majority voting over 16 branches, confidence, and self-checking are all the same as no branching (0.39–0.40 vs. 0.39).
  The automatic stopping mechanism (stop when the answer is the same twice in a row) stops too early when the intermediate values remain in the same digit for consecutive iterations (adapt16 0.34 vs. c16 0.45).
  → The stopping decision needs to be based not on agreement of answers but on the magnitude of state change, or made by a head that predicts when to stop.

### 6.4 Toward Flexible Thinking (Afternoon of 2026-12-14, Running on the Sub-machine's GPU)

Why chain and tracking cannot be solved (code analysis):
1. Tokenization: in "s=d*3.", the defined variable ('Ġs') and the referenced variable ('=d') became different tokens → changed to a notation with spaces.
2. Causal direction: every layer in the iteration is causal, so sentences before the question cannot know "what was asked" no matter how many times they are iterated → `--bcast` (broadcast the state at the end of the question to all positions at each iteration; zero initialization).
3. The way intermediate steps are taught for a chain is "s = 3" (include the name of the variable to follow next). For tracking, intermediate steps are not taught (removing the need to count "the n-th swap").

Changes for flexibility:
- `ptasks.py`: three phrasings per task (0 and 1 for training, 2 for evaluation only) and a combination task combo (a word problem starting from a number determined by a chain; evaluation only). The vocabulary is built including the evaluation phrasings as well (so that they do not become <unk>).
- `loop.py --fade A,B`: gradually remove the intermediate teaching between A and B of training, leaving only the answer at the end (backpropagation through all iterations; recomputation per iteration keeps it within 1.2GB. Without recomputation, 1.2GB per iteration exceeds 8GB and spills into WSL shared memory, making it 50 times slower).
- `scripts/v4_flex.py`: trained phrasings / evaluation-only phrasings / Japanese vs. English / combinations, and internal readout (whether "the current variable" and "the current value" can be read linearly from the state at each iteration).

Queue: v4_loopb_step (with broadcast) → v4_loopn_step (without) → v4_loopf_step (broadcast + remove teaching) → flex → levels.
Result for the two-stage loop (hrm, xnorm): 0.078→0.445 for 1→12 iterations. This is the same as flatds (0.091→0.446); there is no advantage to using two stages.

### 6.5 Analysis of the Mechanisms Behind the Failure to Learn (Afternoon of 2026-12-14)

- v4_loopb_step (with broadcast, 75 min): overall c16 0.411. Chain 4 steps 0.21 / 6 steps 0.19; tracking is chance. Broadcast alone is not enough to solve it.
- **Tracking: DeltaNet's write strength beta is in [0,1]** (`sigmoid`). In this case, the eigenvalues of the transition I − βkkᵀ are in [0,1], and it cannot represent a reflection (inversion).
  Swapping two people's belongings is exactly the reflection I − 2kkᵀ, so no matter how it is trained, it cannot track the swap (Grazzi et al. 2024: setting β∈[0,2] enables tracking of parity and permutations). → `V4_NEG_EIG=1` / `loop.py --neg-eig` sets β∈[0,2]. Even with the fla kernel, the parallel form matches the sequential form (relative error 0.17%, comparable to 0.12% for β≤1).
- **Chain: the gradient inside an iteration covers only one step** (HRM style; the first T steps of each iteration have no gradient). Exploration requires creating at the end of the sentence "a key from the right-hand-side variable and contents combining the left-hand side and the operation," but the gradient does not reach the intermediate steps that create it. → `--inner-grad` (gradient to all steps within an iteration; cut between iterations).
- **Magnitude of the latent Think input**: latent thinking uses the LayerNorm output (RMS about 1) directly as input, which was about 50 times that of the token embedding (RMS about 0.02).
  This is consistent with the slight degradation when the number of latents K was increased (0.448 → 0.423). → In `think.py`, a learnable scale factor (`lat_scale`) that matches the embedding RMS.
- Queue (after loopn): four diagnostic runs (chain only: one-step gradient / all steps; tracking only: β≤1 / β≤2; 30 min each) → loopf (broadcast + β≤2 + remove teaching) → flex / levels → rerun E-THINK (codi / nocot).

### 6.6 Scrutiny of defects before the main training run (2026-12-14 afternoon)

- **Final RMSNorm applied twice on the KD path in lm.py**: `core.hidden` is already normalized at the end, yet `kd_loss` applied `core.norm` once more. The KD batch and ordinary batches/inference differ in how outputs are produced (the teacher signal that should be effective in the KD version of the main training gets distorted). → Fixed.
- **Teacher top-K (v4_teacher_topk.py)**: Whether `hidden_states[-1]` comes after the final normalization can change with the transformers version. Added a self-check that compares head(hidden) with the model's own logits on the first batch and stops if they diverge.
- Tokens in the tracking task: A name becomes a different token at the start of a sentence (no space) and mid-sentence (with a space). For English this affects 1–2% and for Japanese 20–30% of the problems, and the answer token (" name") does not appear in the problem statement in the same form. It affects both sides of the running experiment (β≤1 vs β≤2) equally, so the current queue is left unchanged and it will be fixed in the next version.
- No problem (confirmed): the core's re-injection (identity initialization, matching scale), DeltaNet's pad handling, agreement between fla and the sequential form, Ternary's STE, WSD, Muon's targets, data separators (`<|endoftext|>`) and the loss mask, the train/val split, the teacher/student tap positions for Think, the flow of the sleep self-test, and pad handling when loading memory.
- **(Found in a DeepSeek review, reproduced and confirmed) Resuming with Muon fixes the learning rate**: `Combo.param_groups` is the list from initialization time, and `load_state_dict` replaces the group dictionaries, so after resuming, writes to the learning rate never reach the optimizer and it stays fixed at the learning rate from the time of saving. The main training assumes saving and resuming every 15 minutes, so every resume would have disabled both warmup and decay. → Fixed by making it a property; confirmed that the learning rate reaches the optimizer after resuming. Past Muon experiments (H8em) did not resume midway (steps are continuous), so their results remain valid.
- Gradients flow from the tied head into the pad row (id 0) and it becomes nonzero → reset to 0 after every step.
- Remaining (minor, unfixed): `--mem-frac` keeps all states from the first half and wastes memory; the loss mask and clipping of JEPA (not adopted); Muon applied to ShortConv weights.

### 6.7 Improvement of adaptive stopping (thinking level) (2026-12-14, K6 CPU, v4_loopb_step)

| Setting | Accuracy | Average number of iterations |
|---|---|---|
| c16 (always 16) | 0.413 | 16 |
| adapt16 (first answer token the same twice) | 0.326 | 4.3 |
| kl16 (output-distribution KL < 0.02 twice) | 0.358 | 4.8 |
| kl16s (KL < 0.005 three times) | 0.392 | 6.3 |
| **st16 (state change at the answer position < 5% twice)** | **0.408** | **7.5** |
| **st16s (state change < 2% three times)** | **0.413** | **9.8** |

- Stopping on the output (argmax, distribution) is too early: since intermediate iterations are trained to emit intermediate values, the output appears to pause temporarily.
- **Stopping when the internal state settles (fixed point) achieves the same accuracy as 16 iterations with about half to 60% of the computation.** Changed the thinking levels LOW/MEDIUM/HIGH to "cap of 8/16/32 iterations + strictness of state settling" (branching, voting, and self-check had no effect, so they were removed).

### 6.8 Revisiting "no effect at the current scale" (prospects when scaled up)

| Item | Current result | Hypothesis for why it did not work | When scaled up |
|---|---|---|---|
| Parallel thinking + voting | No effect | Errors are systematic (insufficient capability) and do not differ across branches. Noise in the initial state is absorbed into the same fixed point, so diversity does not emerge | Likely to work (LLM self-consistency works at moderate accuracy). A source of diversity is needed. Kept as the `MAX` level |
| Self-check | No effect | Verification power does not exceed generation power | Verification and generation diverge with scale, so it is expected to work |
| Linking multiple documents | Even the Transformer guesses | Induction capability does not emerge at small scale (a capability that emerges as a phase transition) | Definitely retest on the main-training core |
| memnet (document→LoRA) | 0.028 | If the underlying representation is weak, the generator cannot learn | Retest on top of a strong core |
| Ternary weights (from the start) | 2.861 vs 2.725 | Smaller models suffer a larger accuracy loss | The gap shrinks (as reported for BitNet). The main training uses bf16→ternary for the last 20% |
| JEPA | 2.761 vs 2.725 (worse) | With few tokens, the auxiliary loss takes capacity | Unknown. A candidate for retesting with a small weight in the main training |
| Topic-wise packs (BTX) | Loses to a single dense one | With little computation, specialization does not pay off | It may reverse as computation increases |
| SSD's PKM | No difference | With 35MB of training data, it cannot learn how to use it | Reports on memory layers say it works with scale |
| CODI latent Think | No difference | Input was 50× bug (fixed, awaiting re-experiment) | First look at the fixed version's results |
| HRM | Same as flat | — | Low priority |

Policy: Do not discard based on a single small-scale point; separate "broken (impossible by design)" from "depends on scale". For the scale-dependent ones, keep them as flags and either observe the trend of the difference at two or three sizes, or retest them on the main-training core.

## 7. Review (2026-12-16, improvements to completed experiments and code scrutiny)

**Common cause**: The roughly 1/k accuracy on multiple documents (v4_bind, v4_gate also k4 0.30), "unknown" being determined solely by the presence or absence of documents (v4_meta: it answers when another person's document is present), and the thinking-by-writing teacher scoring 0.2 on chain4 (to write the step "s = 3" it must find "s = d * 3" and "d = 1" in the text)—all of these come down to the failure to develop the reference (induction) of "find the name in the text and copy what follows it" (the same conclusion as bind2 in §6.1). → The fix is not to modify the core but to start from a pretrained core (H8em, 500M tokens, recall 0.63 / copy 0.41).

**memnet (LoRA-type memory-creation net)**: Investigated with the core frozen (diagnostics under `/tmp`, smallB). With a single fixed batch it memorizes down to 0.96 → 0.001 in 100 steps (the LoRA path is normal), but with new batches it does not decrease in 300 steps → not a bug but weak training signal (only the CE of the few answer tokens). → `cart.py --mn-kd`: take the KL between the snapshot path's next-token distribution at all positions of the question and the answer (the snapshot is 1.00 at k=1).

**CODI**: Because automatic difficulty adjustment was determined by the student's correct answers and stopped at d=4–5, the teacher (thinking by writing) could not learn difficult problems either (cot/arith6 0.1). → `think.py --teacher-min` (initially train only the teacher), `--cur-teacher` (raise difficulty based on the teacher's correct answers), `--kd-ok` (align hidden states only on examples where the teacher is correct), `--max-steps` (match the step count with nocot). For cot-mode difficulty, stop doing "+1 every 500 steps" and adjust by exact match under teacher forcing (= same as the result of greedy generation).

**Control**: Add `biosn` to `cart_data` (names throughout the text, no pronouns). At the same size as v4_bind, separate whether the obstacle is two-hop reference via pronouns or reference itself.

**X-TAB1 speed**: On the sub-machine's GPU, 8.4k tokens/s with 0–65% GPU utilization (waiting for data). Even the baseline (--tab none) was reading 91 GB of features every time. → Do not read unused features + 4-thread prefetching (since the random numbers are determined by the seed per batch, the same order regardless of thread count or resumption) + save every 5 minutes. After resuming, about 20k tokens/s, GPU 100%. xtab1_base resumed from step 3,050 with the new loading (the batch sampling changed from before, but the distribution is the same).

**Other scrutiny notes**: The self-test in sleep.py uses the "card (original text)" as the teacher, and the snapshot memory stored in the SSD is not used during sleep (if going brain-like, one idea is to make the one answering from memory the teacher). pytest tests/test_v4.py passes 5/5.

**Sub-machine GPU schedule**: The three X-TAB1 runs → `jobs/v4_fix1216.sh` (E-CART from the F1 pretrained core: pronouns, k 1/2/4, "unknown" when another person's document is present, gating, memnet KD 90 min, F2 biosn control 50 min, F3 CODI fixed version 90 min, F4 direct answer same step count) → KD teacher data. Insertion is via K6's `scripts/gpu_remote/insert_after_xtab1.sh`.

**lap1 novel_N (learning made-up words from usage examples, --novel 0.5)**: Accuracy on known problems 0.159 (A_fixed 0.203), paraphrases 0.015 (0.014). Tests on made-up words (novel_held / novel_real) are being evaluated with lap1.

## 8. Work to fully use the MI300X (2026-12-16 afternoon, owner requests 1–4)

**Main-training memory**: batch 32×accum 1 actually required about 120 GB (`--mem-cap 0.55` = 105 GB gave OOM). → With batch 16×accum 2 (same number of tokens per step), the peak is 61–68 GB. The freed HBM is redirected to the memory layers and parallel experiments. Added logging of `lm.py --mem-cap` (allocation cap) and `gpu_gb` (peak).

**Missed cases in torch.compile**: The inner `run()` of `Core.hidden` was guarded by block name, and the combination of (number of blocks × iterations × call pattern) exceeded the recompilation limit of 64, so the remaining layers ran in eager mode (a warning in the main-training log). Raised the limit to 512 / cumulative 4096 (effective from the 06:02 restart).

**Request 4: fused DeltaNet path** (`layers.py`, `V4_FUSED=1`): Passing q/k/v to fla in fp32 as (B,H,T,D) involved many transposed copies and dtype conversions. → Keep bf16 and use (B,T,H,D), do L2 normalization, the decay gate, and the sigmoid of β inside fla's chunk kernel, use fla's Triton causal_conv1d(+silu) for the short convolution, and use fla's fused RMSNorm×silu(gate) for the output. Parameter names are the same (existing checkpoints load as-is). `scripts/amd/test_fused.py`: outputs, states, and all gradients match the reference path within bf16 error (relative 0.3–1.9%). One layer (B4,T2048,d1536) 15.7→11.8 ms (eager), whole model (compile, B16, under load) 19.1k→20.6k (+8%). The main training uses fused from 06:02 UTC.

**Request 1: large memory layer** (`src/iyafai/v4/memlayer.py`): product-key memory (Memory+ style: 4 heads × top-32, the value table shared across all layers, output Wo zero-initialized = adding it to a trained checkpoint initially does nothing). The value table is not an nn.Parameter but a bf16 array on HBM. Gradients record only (row, weight, output gradient), and after the optimizer, updates are done per row with AdaGrad + stochastic rounding. Saving is raw files (`mem/values.bf16.npy`, `acc.f32.npy`, mmap so they can be read directly from the SSD). Three Triton kernels (weighted aggregation, gradient inner product, row update).
- The first version grouped rows with `torch.sort / unique / cumsum` → **while the GPU was shared by 4–5 processes, all processes stalled** (05:46–06:00; resuming when the measurement process was killed). Judged to be the same type as hipBLASLt (rocprim's decoupled look-back = inter-block waiting), and rewrote it as atomic counting + a 3-stage scan with no waiting + atomic placement + per-row kernel. It hit HIP's per-launch limit (N=16.7M programs × 256 threads), so 16 rows per program.
- Speed (16.7M rows × 1536 = 52 GB, 33k tokens, under load): forward 34–38 ms, backward 37 ms, update 34 ms. embedding_bag (61 ms) has been replaced with Triton. In the main training (2 layers), about +30% per step is expected.

**Request 2: long context**: `data.Mix.batch(long_frac=)` = the fraction of rows that take a window from inside a single long document. With the existing data, documents of 8k or more amount to 500M tokens (openthoughts 400M, fineweb 50M, fineweb2_ja 20M) and are biased toward English reasoning logs, so books were added (`scripts/v4_long_prep.py`): PG19 (emozilla/pg19, Apache-2.0, 8/23 shards) 948M tokens, 9,674 books; Aozora Bunko (globis-university/aozorabunko-clean, CC BY 4.0) 143M tokens, 7,851 works → `data/mix_v1_k64/long/` (not included in random windows; only rows of long documents; weights pg19 0.5 / aozora 2.0). Evaluation `scripts/v4_longeval.py` (loss by position on held-out long documents, feeding 4k at a time while carrying the state).
- Baseline (main training step 9k, T=16k, 12 documents): 0-512 5.05, 512-1k 4.75, 1-2k 4.59, 2-4k 4.58, 4-8k 4.59, 8-16k 4.60 → **it uses context only up to the training length of 2k** (and it does not collapse).
- Note: M500 has cfg.ternary=True, and lm.py trains with full precision switched on up to 80%. When reading a checkpoint with another script, toggle Lin.ternary according to the step (otherwise val 6.2; correctly ~2.5). v4_longeval.py already handles this. The same applies when reading the main-training core with cart.py / chat.py etc.

**PKM A/B (H8 d768, 300M tokens, layers p2,p5, table lr 1e-2, same data order)** validation loss:

| Tokens | None | 16.7M rows (25 GB) | 1M rows |
|---|---|---|---|
| 82M | 3.4031 | 3.4018 | 3.4074 |
| 164M | 3.1540 | 3.1413 | (stopped at 2,850 steps) |
| 246M | 3.0060 | 2.9999 | |
| 300M | 2.9667 | 2.9583 | |

Final per-domain: ja 3.078→3.057, en 3.561→3.557, code 1.519→1.558 (worse), math 1.795→1.808 (worse). copy 0.55→0.57, recall_plain 0.33→0.37. → A small improvement (-0.008 to -0.013), and the gap narrowed at the end of the learning-rate decay. The language (knowledge) side improved, while code and math got slightly worse. All rows of the table were used (rows_used 1.0). At this scale and token count, "the table works but is small". The main training (M500, 5B tokens) continues with a 52 GB table (main_pkm, from 07:23 UTC, init from main_lm step 11149). Speed is about 60k tok/s including PKM (the fused path and the compile fix recovered the PKM cost).

**Long-context A/B** (ab_none = H8 d768 300M tokens, window 1k, 60M additional tokens, `scripts/amd/lc_ab.sh`). Held-out 20 long books (PG19 + Aozora Bunko), loss by position:

| Position | ab_none | lc_short (window 1k) | lc_long (window 8k, 50% long documents) |
|---|---|---|---|
| 0-512 | 5.26 | 5.24 | 4.52 |
| 1-2k | 4.82 | 4.79 | 4.13 |
| 2-4k | 4.93 | 4.90 | 4.16 |
| 4-8k | 4.92 | 4.88 | 4.08 |
| 8-16k | 5.01 | 4.97 | 4.06 |

The window-1k model's loss rises beyond 2k (it cannot use distant context and collapses). Window 8k keeps decreasing up to 16k (it can use up to twice the training length). The level difference (-0.7) is mainly due to having touched the book data (the difference in shape is the real difference). Cost: normal val 2.938→2.979, copy 0.49→0.37 (because half the training was spent on books). → The main training will use a 16k window and 30% long documents only for the last ~10%.

## 9. Verification of Learning Efficiency (2026-12-16–17) → `docs/EFFICIENCY_PLAN.md`

Analysis and verification of the owner's question (10^6–10^8× efficiency). Reading knowledge from SSD text (RIC): ineffective for loss on ordinary text, but
on Japanese Wikipedia QA, BM25 retrieval corresponds to roughly 30× the learning tokens, and with learning from an open book, exact matches on unseen questions are about 2× with the same computation (a closed book gets worse).
Engram-type table (`engram.py`, from scratch): val −0.042 (about 1.2–1.3×), 5× the effect of PKM. Results: `artifacts/v4/ric/`.

## 10. Results of Re-experiments F1–F4 with the Revised Version (MI300X, finished on the night of 12-16, aggregated on 12-17)

| Experiment | Result | Judgment |
|---|---|---|
| F1 E-CART (from H8em, pronouns, "unknown" for other people's documents, gates, memnet KD) | Putting documents in context: **0.975** (Japanese→English 0.955, English→Japanese 0.923, false abstention on unanswerable questions 0.5%). State snapshots / memnet: 0.47 (answer "unknown" for almost all, false abstention 0.885). No documents 0.50 (all abstain) | The pretrained core **can read context text across languages**. Methods that save the read state and use it later (snapshots, memnet) do not work even with this core → knowledge is consolidated into "retrieve SSD text and read it in context" |
| F2 biosn (d512 from scratch, named persons) | All methods 0.04 (cannot learn) | A small core from scratch cannot link persons and attributes (same conclusion as §7) |
| F3 CODI revised version (teacher first for 30 minutes, distill only where the teacher is correct, difficulty matched to the teacher) | A teacher that writes and thinks **0.817** (chain / arith / word are 1.0 / 1.0 / 0.975 at difficulty 8), latent student 0.045–0.067 (does not improve even when K is increased), adaptive stopping 0.05 | Latent Think collapses at this scale. **If the intermediate steps are written in words, even 8-step calculations can be solved** → move to notebook-type Think (`docs/OWNER_IDEAS_2026-12-17.md`) |
| F4 Direct answer (same number of steps) | 0.364 (0.9 or above at difficulty 2, 0–0.2 at 8) | What can be held by internal state alone is 1–2 steps |

track (tracking of belongings) was around 0.3 even in the writing version. Because it fails at the step of searching the text for the first owner, E-NOTE writes the first owner first (`--track-start`).

