# How Many Orders of Magnitude Can We Gain in Training Efficiency? (2026-12-16, Answer to the Owner's Question and Verification Plan)

Question: To aim for Opus 5.5 class, do we need to make training efficiency 10^6–10^8 times higher? The rough breakdown is 10^3 from compute cost, 10^2 from architecture, and 10^2 from source quality and quantity. Inference is fixed at K6 (memory can be expanded to 32GB). Training uses the MI300X and the secondary machine.

## 1. Estimating the Required Multiplier

| Item | Value | Basis |
|---|---|---|
| Frontier-class training compute | 10^25.5–10^26.5 FLOPs | Public estimates (GPT-4 at about 2×10^25; 2025–26 frontiers are several to several tens of times that) |
| Compute available to us | About 10^20 FLOPs (per month) | MI300X delivers about 260 TFLOPS effective (20% of theoretical) × about 35 remaining hours ≈ 3×10^19. The secondary machine's 4060 Ti delivers about 15 TFLOPS effective × 1 month ≈ 4×10^19 |
| Gap | **10^5.5–10^6.5** | Roughly matches the owner's estimate (10^6–10^8) |

## 2. What We Considered

### 2.1 The Brain Does Not Use "Less Compute" — It Uses "Less Data"

The brain performs about 10^15 synaptic operations per second, which over 20 years amounts to about 10^24 operations — the same order as frontier training compute.
What lets humans get by with less is the **amount of data** (language is 10^8–10^9 words), not the amount of compute.
So there is no basis for expecting that "making it brain-like reduces compute by 10^3." What the brain's design can plausibly offer is data efficiency.

As far as we can tell, there are only two ways to reduce compute by orders of magnitude:
1. **Borrow compute that someone has already paid for** (teacher outputs or synthetic data; weight transplantation was rejected in v4).
2. **Avoid training altogether** (store what needs to be memorized without learning it via gradients).

### 2.2 Most of an LLM's Compute Is Spent on "Knowledge"

- Storing a single fact stably in the weights requires about 100–1000 exposures (Allen-Zhu & Li, Physics of LMs 3.3:
  1000 exposures yield about 2 bits/parameter; 100 exposures yield about 1 bit/parameter).
- What improves as models get larger is mainly knowledge-type evaluations. Much of the parameter count is used to store knowledge.
- Moving knowledge outside the model via retrieval greatly reduces the required parameters: RETRO (7.5B + retrieval ≈ equivalent to 175B, 25×),
  Atlas (11B + retrieval surpasses 540B PaLM on NaturalQuestions 64-shot, about 50×).
- **An easily overlooked point**: PKM, MoE, and hash tables (C3, X-TAB) learn their contents **via gradients**. They reduce FLOPs per token,
  but they do not reduce "100–1000 exposures per fact." In fact, PKM's A/B was −0.01 and X-TAB1 was −0.044 nats (roughly 1.1–1.5×).
- **If we place raw text on an SSD and load it into context when needed**, writing costs one exposure and no gradients.
  This matches the hippocampus (record once, return to working memory on recall) and also makes the SSD a first-class component.
  The core then learns only "reading, reasoning, and language," and the breadth of knowledge is determined not by training compute but by SSD capacity.

→ Among the structural multipliers available within the rules, this is the largest candidate (estimated 10–100× on the knowledge portion).
However, there is a precondition. The core needs "reading ability" (in-context search-and-copy reference). In §7 we see that this ability is weak in small cores.

### 2.3 For Skills (Reasoning, Code), Borrow the Teacher's Compute

Skills cannot be replaced by retrieval (owner decision I7: retrieval of past solutions was rejected). Here we borrow the teacher's compute:
- Top-k logit KD: the literature reports 2–4× token efficiency. The infrastructure (`v4_teacher_topk.py`, `lm.py --kd`) is already implemented.
- Synthetic textbooks and explanatory data: Phi and TinyStories show 10–100× efficiency in narrow domains. The teacher is an open-weight model run locally
  (on the MI300X, a 30B-class model under vLLM at tens of thousands of tok/s). TokenRouter output cannot be used under the terms of service.

### 2.4 Breakdown of the Multipliers (Realistic Outlook)

| Lever | Mechanism | Literature guideline | Current state in this project | Outlook |
|---|---|---|---|---|
| A. Take knowledge out of gradients (retrieve and read text from SSD) | One exposure, no gradients | RETRO 25×, Atlas about 50× (parameters) | **Verified this time (RIC)** | 10–100 (knowledge portion) |
| B. Borrow teacher compute (KD, synthetic data) | Increase information per token | KD 2–4×; synthetic textbooks 10–100× in narrow domains | KD infrastructure exists; data not yet created | 3–30 |
| C. Sparse parameters (PKM / MoE) | Less compute per token, more capacity | MoE 3–7× | PKM −0.01 (small) | 2–5 |
| D. Data selection | Focus compute on learnable tokens | FineWeb-Edu, DCLM 2–5×; Rho-1 5–10× on math | Weighting only | 2–5 |
| E. How the hardware is used | GPU utilization 20%→40–50%, FP8 | — | +8% with fused DeltaNet | 2–3 |
| F. Compute at inference time (Think) | Replace training compute with inference-time iteration | Recursive depth (Huginn) | Stopping at a fixed point is implemented | 2–10 on the inference side |

Multiplying these out gives 10^3–10^4 realistically, and 10^5 if things go well. Relative to the owner's breakdown (compute 10^3, architecture 10^2, data 10^2),
there is no known method to reduce "compute itself" by 10^3. Instead, the main thrust should be to **reduce the amount that must be trained, via A (store without training) and B (borrow)**.
The remaining gap (10^1–10^2) is closed by narrowing the goal: "leave the breadth of knowledge to the SSD, and ask the core only for the depth of Opus's reasoning that K6 can run."

## 3. Verification: RIC (Retrieval In Context — train with retrieved text placed in front)

### 3.1 Hypothesis H1
A core trained with relevant chunks retrieved by BM25 from a corpus on SSD placed in front of the context will reach
**the same loss with less training compute** than a core trained without them (effective compute multiplier ECM = compute the baseline needs to reach the same loss ÷ compute actually used).
Furthermore, the difference widens as the corpus grows (training compute does not increase), and it is larger in knowledge-heavy domains.

### 3.2 Design (`scripts/ric_build.py`, `scripts/ric_eval.py`, `lm.py --ric --fresh`)
- Corpus: the 3 billion training tokens of mix_v1_k64 split into 128-token chunks, giving 23.5 million chunks (the val portion is excluded).
  The index is BM25 over token IDs, and terms with an occurrence rate of 0.2% or higher are not used. It is small enough to run from SSD on K6.
- Window: [4 chunks (128 each + separator)][1,024-token body]. The first 128 tokens of the body are used to retrieve chunks, and loss is measured from token 128 onward (causal).
  Chunks from documents the body touches are excluded, and so are chunks whose 8-gram overlap with the body is 20% or more (near duplicates).
- **The LM loss is also applied to the chunks**, so compute per token is the same as the baseline (the baseline is a random window of the same length, 1,540).
- The starting point is H8em (d768, trained on 500M tokens, recall 0.63). Training continues with a new learning rate schedule.
- Baseline: 100M / 200M / 400M tokens (for the curve). RIC: 100M tokens (200M if there is headroom).
- Four evaluation modes (same val windows, loss from token 128 of the body onward): plain (body only), ric (with retrieval), shuf (chunks from a different window = format only),
  prev (the preceding text of the same document = just a longer context). Add a per-domain breakdown to these.
  Also include a control that measures the baseline model in ric mode (can it read without training) and a control that measures the RIC model in plain mode (does it degrade without reading).

### 3.3 Caveats Raised in Advance (Including DeepSeek's Review)
- Duplicate leakage (e.g., alternative solutions to the same problem existing in the corpus) → split by domain and report knowledge-type (fineweb, wikiqa) and synthetic-type separately. Also vary the strength of duplicate removal.
- Confusion with "the effect of a long context" → compare against prev mode.
- The effect is hard to see in a core with weak reading ability (depends on scale) → if no effect appears, retest with the M500 core.
- Prediction (DeepSeek): 2–4× in knowledge-type domains, small on overall val.

### 3.4 Results (Interim, Night of 2026-12-16)

Val loss (2,000 windows, from token 128 of the body onward; shuf−ric = the effect of the retrieved content being relevant):

| Model | plain | ric | shuf | prev | shuf−ric |
|---|---|---|---|---|---|
| H8em (starting point) | 2.581 | 2.583 | 2.588 | 2.534 | +0.005 |
| base_100M | 2.513 | 2.514 | 2.519 | 2.461 | +0.005 |
| ric_100M (trained with retrieval) | **4.196** | 2.538 | 2.544 | 2.547 | +0.006 |
| base_200M | 2.477 | — | — | 2.425 | — |
| M500 (the main training run's core, evaluated without training) | 2.396 | 2.397 | 2.402 | 2.341 | +0.004 |
| No duplicate removal (H8em / base / ric / M500) | | | | | around +0.006 |

- **Retrieval has almost no effect on ordinary text loss** (the effect of relevant content is 0.005 nats). It does not change with the size of the core (M500), training with retrieval,
  presence or absence of duplicate removal, or the addition of Wikipedia. The preceding text of the same document (prev) helps by 0.05, so the problem is not "it cannot read," but that
  **a different document retrieved by BM25 contains almost no information for predicting the next token** (the same as Wang et al. 2023's finding that "much of the effect of retrieval comes from duplication").
- Training with retrieval severely breaks the no-retrieval input (plain) (4.20). It memorized the window shape (4 chunks at the front). It needs to be trained with a mixture.
  Because one third of the training tokens are used for chunks, even with retrieval it is worse than base (2.538 vs. 2.513).

Japanese Wikipedia QA (500 held-out ja_wikiqa questions; retrieval targets = training corpus + Wikipedia Japanese/English 3.4 billion tokens).
Answer loss / exact match. The rate at which the answer string enters the context under BM25 retrieval is 14%; with oracle (prioritizing chunks containing the answer among BM25's top 200), 35%:

| Model | No retrieval | BM25 retrieval | oracle retrieval | Chunks from another question |
|---|---|---|---|---|
| H8em | 4.941 / 0.008 | 4.659 / 0.012 | 4.187 / 0.034 | 4.961 |
| base_100M | 4.828 / 0.010 | 4.579 / 0.016 | 4.096 / 0.046 | 4.848 |
| base_200M | 4.778 / 0.010 | 4.515 / 0.012 | — | 4.793 |
| base_400M | 4.720 / 0.008 | 4.453 / 0.014 | 3.981 / 0.042 | 4.725 |
| ric_100M | 4.891 / 0.006 | 4.540 / 0.016 | 4.029 / 0.048 | 4.880 |
| M500 (mid-training, evaluated without training) | 4.729 / 0.002 | 4.673 / 0.006 | 4.151 / 0.018 | 5.003 |

- **Effective compute multiplier for knowledge**: The no-retrieval answer loss falls only about −0.054 nats each time training tokens are doubled (100M→200M→400M).
  Producing the BM25 retrieval effect (−0.267 for base_400M) through training alone would require about 2^4.9 ≈ **30×** the tokens. The oracle retrieval effect (−0.74) is
  about 14 doublings of training (an extrapolation, so only an order-of-magnitude guide). **The better the retrieval quality, the larger the multiplier.**
- If the answer is in the context, every core reads it (no effect with chunks from another question). However, exact match is 5% or less, and the ability to "output what was read as the answer" is weak.

**Open-book / closed-book training** (from base_100M, same compute of 40M tokens, half QA windows and half ordinary text. 120k training QA questions; evaluation on held-out unseen questions):

| Training | No retrieval | BM25 retrieval | oracle retrieval |
|---|---|---|---|
| None (base_100M) | 4.828 / 0.010 | 4.574 / 0.016 | 4.103 / 0.044 |
| Closed book (memorize Q→A, about 5 epochs) | **5.591** / 0.010 | 4.816 / 0.010 | 4.392 / 0.016 |
| Open book (retrieved chunks + Q→A) | 4.864 / 0.008 | **4.445 / 0.030** | **3.854 / 0.084** |

- Making it memorize facts in closed-book mode **worsens performance on unseen questions** (4.83 → 5.59). Memorized facts do not transfer to new facts.
- Teaching it to "read and answer" in open-book mode, with the same compute, **roughly doubles exact match on unseen questions** (BM25 1.6% → 3.0%, oracle 4.4% → 8.4%).
  Reading skill can be learned with little compute, and the amount of knowledge can be increased on the SSD side. H1's "knowledge portion" was supported.

Engram-type layers (hashed 2/3-gram, table of 540M parameters, blocks p1/p4, continued training from H8em for 100M tokens): val 2.5099 (base_100M 2.5129),
difference −0.003 (ECM about 1.06). Like PKM (−0.01), it is small. When added after the fact to a pretrained core, the effect is hard to obtain because the earlier layers have already memorized n-grams.
Retested with the paper's setup (included from the start): **training from the start (H8 d768, 300M tokens, same setup as ab_none) gave val 2.9248 vs. 2.9667 (−0.042)**,
about 5× the effect of PKM with 16.7M rows (2.9583, −0.008). Intermediate evaluations were also consistent at −0.035 to −0.041. In token terms, about 1.2–1.3×.
By domain: Japanese −0.053, math −0.013, English +0.005, code +0.023 (Japanese words split into multiple tokens, so the n-gram table is effective).
recall_plain 0.33 → 0.42. Rather than adding it later, it is a candidate to include in the next version of the main training run as **a component included from the start**.
Issue: the current implementation applies dense gradients and AdamW to the table (540M parameters), so one step is heavy (about 25% slower during continued training under contention).
Making it a per-row sparse update like PKM would make the compute increment nearly zero.
- Note: nn.Embedding's backward pass uses rocprim's sort, which stalled everything with multiple processes on the MI300X (around 12-16 23:30, the main training run stalled for about 35 minutes).
  It was replaced with index_add_ (`_Gather` in `engram.py`).

### 3.5 Conclusions and Next Steps (2026-12-17)

| Lever | Measured multiplier | Verdict |
|---|---|---|
| Retrieval from another document on ordinary-text loss | About 1× (effect of relevant content 0.005) | No effect (the information is not contained) |
| Retrieval of SSD text for knowledge QA (BM25) | Equivalent to about 30× the training tokens | **Works.** Improves with retrieval quality (extrapolates beyond 10^3 with an oracle) |
| Open-book training (reading skill) | Exact match on unseen questions about 2× at the same compute | **Works.** Closed-book degrades on unseen questions |
| Engram-style tables (from the start) | About 1.2–1.3× (−0.042) | Works. With sparse updates, the added compute is nearly zero |
| Engram-style tables (added later) | About 1.06–1.16× | Small, but grows with training |

Next steps (largest first):
1. **Retriever** (currently 14% → even with an oracle at 35%, the effect is 2.8×). Rather than BM25 over token IDs, use dense retrieval over the core's own hidden states, or train a small embedding model.
   Confirm with the owner whether an embedding model may be used at inference time.
2. **Read-and-answer skill**: exact match stalls at 8%. Do open-book training on the main-training core (M500) and observe the scaling trend.
3. **Include Engram in the next version of the main training from the start** (per-row sparse updates, tables prefetched from SSD).
4. Do not always prepend retrieval for ordinary text (the model rote-memorizes the format and breaks). Make retrieval something the core pulls itself when knowledge is needed (a metacognitive gate).

## 3.6 Reducing the Compute of Reading (Owner Request 2026-12-17: 10^2–10^3×)

Split "reading" into two. **Reading as knowledge** (no need to memorize) merely requires putting it into an index and is already about 10^6× cheaper
(a BM25 index of 3 billion tokens takes about 2 minutes on CPU, while training on the same amount costs about 10^19 FLOPs). Cut three sources of waste from **reading as skill** (changing the weights):

| Waste | Countermeasure (implementation) | Experiment | Expected |
|---|---|---|---|
| 1. Backpropagating through everything, including what is already known | Rho-1: learn only on tokens where the model lags behind a reference model (the previous generation) (`lm.py --rho-ref --rho-keep`) | Compare rho_100M (from H8em, top 60%, reference = base_400M) against the base 100/200/400M curves | 2–5× |
| 2. The large core reads one token at a time | 8 tokens → 1 latent; the core sees only latents, with a small local decoder (`patchlm.py`) | Run patch_k8 at the same training FLOPs as ab_none (700M tokens, since the FLOPs per token are 1/2.33) | At this scale the output layer is half the compute, so at most 2.3×; the larger the core, the closer it gets to K× |
| 3. Backpropagating through the read-only portion too | Forward-only for the first 75% of the window (carrying the state over), training only the last 25% (`lm.py --nograd-frac`) | Long context (8k window): same FLOPs as lc_long (ng_eqflop) and same tokens (ng_eqtok), per-position loss | About 2× on long context |

In parallel, the retriever (multilingual-e5-small, 26.5 million Wikipedia chunks) and Engram's sparse updates (`--eng-sparse`, ab_engs) are also under evaluation.

### 3.7 Results (Morning of 2026-12-17)

**Retriever (dense retrieval, e5-small, `ric_dense.py`)**: the rate at which the answer string is included in the context goes from 14% (BM25) to **42.6%** (exceeding BM25's oracle of 34%).

| Model | No retrieval | BM25 | Dense retrieval |
|---|---|---|---|
| base_100M | 4.828 / 0.010 | 4.574 / 0.016 | 3.958 / 0.032 |
| base_400M | 4.720 / 0.008 | 4.453 / 0.014 | 3.865 / 0.034 |
| Open-book training (qa_open) | 4.864 / 0.008 | 4.445 / 0.030 | **3.545 / 0.092** |

(answer loss / exact match) With dense retrieval plus read training, exact match is about 11× that of no retrieval. The effect of retrieval on base_400M (−0.86 nats), if produced by training alone, would be about 16 doublings (an extrapolation, so the order of magnitude is uncertain, around 10^4). **The largest multiplier in this round of evaluation.**

**Waste 3 (forward-only reading): no effect.** Per-position loss on long context (8-16k): lc_long 4.060, ng_eqflop with the same FLOPs 4.277, ng_eqtok with the same tokens 4.370.
This is because the number of tokens receiving gradients is halved. The improvement from short to long context is large (1-2k → 8-16k: −0.14 vs. −0.07), so
we keep it as a candidate for use only in ultra-long contexts (32k and beyond) where backpropagating through everything is not possible.

**Waste 1 (Rho-1): net zero at this scale.** rho_100M val 2.5015 (base_100M 2.5129, −0.011, about 1.24× in token terms).
Including the reference model's forward pass (+33%) brings it to about 1×. Using a more-trained model (base_400M) as the reference is also a small effect.

**Engram sparse updates (per-row AdaGrad)**: ab_engs 2.9577 (dense AdamW 2.9248, none 2.9667). Only about 20% of the effect remained
(AdaGrad's step size shrinks as 1/√t). Retesting with per-row RMSprop (`--eng-opt rmsprop`, ab_engs2).
- Note: applying `torch.topk` to several million columns stalls all MI300X processes (radix select, 12-17 00:00, the main training run stalled for about 36 minutes).
  Dense retrieval's top-k is done on CPU.

## 5. Would Incorporating All of This Session's Improvements Reach Opus 5.5 Class? (2026-12-17 Analysis)

**Conclusion: No. In overall capability we are still short by another 10^2–10^3×.** Factual knowledge alone shrinks substantially with retrieval, but reasoning, coding, and long-horizon task ability do not shrink.

### 5.1 The Amount Needed
- Opus 5.5's training compute is undisclosed. Assume 10^26–10^27 FLOPs (pretraining + large-scale reinforcement learning + human data).
- Available compute: about 10^21 for one month on the MI300X (effective 4×10^14 FLOP/s). However, the credits end today.
  Going forward, the sub-machine's 4060 Ti plus rented cloud GPUs gives 10^20.5–10^21.5 per year. → **The gap is 10^4.5–10^6.5**.

### 5.2 Multipliers Measured to Date (ratio of training needed for the same loss/accuracy)

| Improvement | Measurement | Multiplier | Scope of effect |
|---|---|---|---|
| Dense retrieval + read training | QA answer loss −0.86 to −1.3 nats, exact match 0.8%→9.2% | Extrapolates to ~10^4 (uncertain) | **Factual knowledge only** |
| Engram (dense updates) | −0.042 from scratch, continued ECM 1.16 | 1.2–1.5 | General (especially Japanese) |
| Waste 1 Rho-1 | −0.011, ≈1 including the reference's compute | 1.0 | General |
| Waste 2 latent chunks | Running | At most 2.3 (at this scale) | General |
| Waste 3 forward-only | Worse | <1 | — |
| Architecture swaps (xLSTM/Mamba/RWKV, separating erase/write) | Literature + ab_wgate running | 1.1–1.5 | General |
| Data quality and distillation (not measured, literature) | FineWeb-Edu/DCLM filtering 2–10, logit distillation 2–10 | 3–30 | General |

Product of the generally applicable parts: even optimistically 1.5 × 2.3 × 1.5 × 30 ≈ **10^2.2**; realistically 10^1.3–10^1.8.
Compared with the owner's allocation (compute 10^3, architecture 10^2, data 10^2), the "compute-reduction tricks" yield only about 10^0.3.
The only thing that gained an order of magnitude was "read without memorizing (retrieval)," and that affects only the knowledge portion.

### 5.3 What Is Reached in Terms of Effective Compute
- Effective = 10^21 (per year) × 10^1.5–10^2.2 ≈ 10^22.5–10^23.2 Transformer-equivalent.
  This corresponds to the training compute of 1–7B-class open models from 2023–24 (e.g., Llama-2-7B about 8×10^22).
- In addition, with retrieval, its ability to answer facts may be stronger than models of that scale (e.g., answers with citations).
- Reasoning, coding, and tasks spanning dozens of steps are reasonably expected to be on par with an ordinary LLM of this scale. There is a large gap versus Opus 5.5.

### 5.4 The Inference-Side Ceiling (Separate from Training Compute)
- The bandwidth of K6 (upgraded to 32 GB) is about 90 GB/s. To achieve 30 tok/s or more, the weights read per token must be 3 GB or less.
  → With ternary weights, about 10B effective; with 4 bit, about 5B is the upper limit (with MoE, up to about 30B total).
- No model of this size with Opus 5.5-class reasoning ability exists in the world today. The capability density of small models is increasing severalfold per year
  (the "Densing Law" report says about 2× every 3 months), but that is the product of large-scale compute worldwide, and our own training alone cannot keep up.

### 5.5 Candidates for Closing the Remaining Gap (in Expected Order of Effect)
1. **Borrow someone else's compute (distillation)**: Generate and learn from large amounts of logits and reasoning traces from a large open-weight teacher (run in-house).
   The teacher's ~10^25-scale compute is compressed into the student. This is the only "training-side" means that can plausibly yield 10^1–10^2. The bottleneck is the compute to run the teacher.
2. **Compensate at inference time without training**: retrieval (knowledge), code execution and verification (code), latent Think iteration and self-verification (reasoning).
   These are the areas where spending more time on K6 raises capability. However, we have not yet shown that latent Think "gets deeper the more it is run" (E1).
3. **Reinforcement learning on verifiable tasks**: self-play with answer verification in math and code. It works even for small models, but requires generation compute.
4. **Increase compute**: more local or rented GPUs. But even 10× only gives 10^1.

### 5.6 What Goal Is Realistic
- Opus 5.5 class overall: not reachable as things stand (short by 10^2–10^3, plus the model-size ceiling on K6).
- A realistic and meaningful goal: "On K6, using retrieval + tools + internal thinking, produce answers close to a large model's in specific domains (Japanese knowledge QA, local code)."
  Here, today's retrieval results (11× exact match) apply directly.

### 3.8 Results (Noon of 2026-12-17)
- **Waste 2 (latent chunks, patch_k8): rejected.** With the same forward FLOPs as ab_none (6.7e16), val 3.343 (ab_none 2.967).
  Even after reading 700M tokens it loses by a wide margin. The cause is either that the local decoder (2 layers, d512) is too weak or that information loss from collapsing 8 tokens into 1 latent.
  The advantage of running the core only 1/K as often at inference remains, so retrying with K=2–4 plus a stronger local decoder is a candidate (lower priority).
- **Engram sparse updates, per-row RMSprop (ab_engs2, lr 5e-3): 2.9354** (dense AdamW 2.9248, AdaGrad 2.9577, none 2.9667) → about 75% of the effect remains.
  Because the tables can be moved outside the optimizer (no need for memory for 2× the AdamW state; they can live on SSD), the next main training run will use this.
  Speed cannot be compared because the number of concurrent runs differs.
- **① Separating erase/write (simplified version: per-value-channel write gate, `V4_WGATE=1`, ab_wgate): no effect.** val 2.9691 (ab_none 2.9667),
  and intermediate evaluations are consistently slightly worse. Splitting only the write amount while keeping the same key is insufficient. The original paper's form—"separate erase keys and write keys"—requires a dedicated kernel
  (not possible with fla's standard kernels), so it is deferred.

## 6. Letting the model decide for itself when to call search (owner proposal 2026-12-17, `scripts/tool_build.py`, `tool_eval.py`, `scripts/amd/tool_ab.sh`)

Always putting search results up front interferes with free generation (ric_100M collapsed to 4.20 without search; the effect on ordinary prose was 0.005), so we changed it so that a dense search runs only when the model emits `<tool_call>search query</tool_call>`, and the result is returned as `<|object_ref_start|>…<|object_ref_end|>`.
- The teacher signal is Toolformer-style self-labeling: "does searching at that position lower the loss on the following 64 tokens by 0.1 nats or more?"
  The original model did not know the format and got worse at every position, so we made the judgment with warm_400M (50 million tokens), which had been habituated to the format through forced calls.
  Judgment results: 2.9% of positions in ordinary prose, 99.8% in QA (however, since warm has already trained on the same QA, the QA gain is overstated. Next time we will separate out the judgment set).
  Twenty percent of the results are irrelevant documents (practice at ignoring them). The search queries are currently copies of the immediately preceding sentence or question.
- tool_400M = warm_400M + half judgment data and half ordinary prose, 100 million tokens. ctrl_400M = base_400M + 150 million tokens of ordinary prose (the same re-warmup).

| Model | QA self-judgment (EM / call rate) | QA search forbidden | QA forced | ordinary prose val | p(call) in prose | calls in 20 free generations |
|---|---|---|---|---|---|---|
| base_400M | 0.003 / 0% | 0.003 | 0.000 | 2.7705 | 0 | 0 |
| ctrl_400M | 0.003 / 0% | 0.003 | 0.000 | 2.8264 | 0 | 0 |
| warm_400M | 0.093 / 100% | 0.003 | 0.093 | 2.8890 | 8e-4 | 0 |
| **tool_400M** | **0.117 / 100%** | 0.000 | 0.113 | 2.8428 | 3e-5 | 0 |

(QA is 300 questions not used for training, greedy 16 tokens. base's val is low because it is immediately after the learning rate was fully lowered. The comparison should be against ctrl.)
- **On QA it calls search by itself every time, with an exact match rate of 11.7% (0% when search is forbidden). On ordinary prose it almost never calls it (0 calls in 20 free generations).**
- The loss on ordinary prose is +0.016 worse than ctrl (we believe this is because half of the training is QA and search data). Repetition in free generation (distinct-8) is ctrl 0.41 / tool 0.46, with no degradation.
- Weaknesses: the search query has only learned to copy the question (it cannot paraphrase or split it). "Call only when it doesn't know" has not yet been measured
  (this QA consists almost entirely of questions it does not know). Reading off the answer stalls at EM 12%.
- Next: separate the judgment set from the training set, evaluation with known questions mixed in (whether it can be correct without calling), learning to write search queries (reinforcement learning that rewards search queries leading to the answer), multiple calls, and extending the same form to other tools (calculation, code execution).

