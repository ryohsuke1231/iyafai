# iyafai v4 Specification (2026-12-13 edition; new sessions start reading here)

The full history, investigations, and references so far are in `docs/NEW_ARCH_V4.md` (§0–§11). This document is the definitive version that organizes that content.
For v3 and earlier, see `docs/NEW_ARCH_PLAN.md` (§1–§16). The owner's decisions are also in the memory `v4-design-decisions.md`.

---

## 1. Goals and Assumptions

- **Goal**: Run inference on K6 (Ryzen 7 7840HS, Radeon 780M, 12GB RAM [about 8–9GB usable], NVMe SSD) and approach Opus 5.5-level task-solving ability. Day-to-day English/Japanese conversation, code, and long bash-driven work. An external GPU is optional (the design works without one).
- **Evaluation is by task accuracy** (not bpb): GSM8K, MGSM Japanese (answer directly with only the number), JCommonsenseQA and MMLU (symbols), HumanEval (execute and check pass/fail). `scripts/taskeval.py`.
- **Owner's policy**:
  - Build the core (the central network) in-house as well. However, this does not mean keeping the existing structure, replacing the core with self-training, and spending a huge training budget.
  - Do not stick to Transformer.
  - Keep the brain-inspired design (v2/v3). There is no obligation to imitate the brain.
  - Think is performed in internal state, not as a token chain of thought.
  - Output is general-purpose free generation. No question classification, per-task switching, or programmatic post-hoc correction.
- **Baselines** (K6, Qwen3.5 instruct Q4, 100 questions each):

| | GSM8K direct | GSM8K CoT | MGSM-ja direct | MGSM-ja CoT | JCSQA | MMLU | HumanEval |
|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | 0.02 | 0.48 | 0.01 | 0.16 | 0.33 | 0.46 | 0.35 |
| Qwen3.5-4B | 0.10 | 0.94 | 0.09 | 0.73 | 0.87 | 0.72 | 0.89 |

## 2. Central Idea: Split Intelligence into Four Axes

Current LLMs treat intelligence as "knowledge and skills packed into weights," determined by training compute (about 10^26 FLOPs for Opus-class, about 10^20 for us). v4 splits intelligence into four axes and grows each with resources other than training compute.

| Axis | Source in v4 | Required resources |
|---|---|---|
| ① Breadth of knowledge | **Read and use memory on SSD** (increase it by "reading," not training) | SSD 50–100GB. Forward computation only |
| ② Language and skills | **Small self-built core** (it can be small because it holds no knowledge) | Training $150–250 |
| ③ Depth of reasoning | **Internal loops, working memory, latent search and verification** (K6 has compute to spare) | Inference-time compute |
| ④ Intelligence specific to you | **Write to memory each time it is used, and consolidate during sleep** | K6 idle time |

Precedents: a small model combined with retrieval rivals a huge model (RETRO, Atlas). A small model acquires skills from high-quality data alone (Phi-1, TinyStories). Allocating inference-time compute beats a larger model (Snell 2024). Memory updates during inference (Titans).

## 3. Overall Architecture

```
              ┌──── Global workspace (goal, plan, and focus slots: 4–8; broadcast to all components) ────┐
              │  Prefrontal cortex: working-memory slots + slow loop (planning) + metacognition (confidence) │
Input → language area (in) → cortical core: fast-weight recurrent net + dendritic units + a few hippocampal attention layers → language area (out) → action
                       ↑ iterate until settled (stop on prediction error), plan and trial in latent space        (say / bash / edit /
       thalamus-type gate: select which memories to pass, prefetch the next topic                          search / think / load)
       hippocampus (SSD): low-rank weights made by the memory-creation net, state snapshots, raw-text cards, n-gram tables
       basal ganglia: choose the next action (reinforcement learning)   cerebellum: predict tool results   procedural memory: skills (SSD) → habits (core)
       sleep: NREM-type (replay and consolidation, self-testing) and REM-type (combining distant memories), shrinking, dreams
```

## 4. Component Details

### 4.1 Cortical Core (Self-Built, Not a Transformer)
- Each layer: **Gated DeltaNet-style fast weights** (rewrite a matrix of synaptic state with each input; corresponds to short-term synaptic plasticity in the brain) + **dendritic units** (basal branches receive bottom-up input, apical branches receive gating from the plan; use plateaus as a signal for writing to memory).
- **A1 A small number of hippocampal attention layers**: only fewer than 1/4 of all layers attend to cards and recent context (compensating for the weakness in exact recall; hybrid research shows that ratios below 3:1 help recall). Where exact copying is required, copy from the cards.
- **Iteration**: share the central layers and loop until settled (fast loop). The number of iterations is determined by prediction error (predictive-coding loop). Train with iteration from the start (adding iteration later did not work).
- **A4 Ternary weights** (−1, 0, +1; BitNet b1.58 style): about 2.5× the parameters of 4-bit at the same read volume. Train as ternary from the start.
- **I9 Vary computation depth per token** (shallower where easy).
- **Sparse firing** (sparsifying activations).
- Size: 300M–1B parameters. It fits comfortably in K6 RAM, with an expected throughput of 50–100+ tokens per second.
- Separate the language areas (I/O) from thinking (the core), and add contrastive learning that aligns core states across Japanese–English translation pairs (a language-independent core).
- Vocabulary: the Qwen3.5 tokenizer (248k, `artifacts/c1/data/tokenizer.json`). The process for trimming it to 60k for K6 is in `scripts/c1_tokenize.py`.

### 4.2 Hippocampus: SSD Memory (v4's Biggest Bet, "Learn by Reading")
- How memories are created (decided with E-CART):
  - (a) **State snapshots**: compress the fast-weight state from when a document was read into the core to low rank and store it.
  - (b) **A2 memory-creation net**: train a network that, after a single reading of a document, creates small low-rank weights (LoRA) to add to the core (the same mechanism as Doc-to-LoRA and SHINE). Multiple memories are merged into one in latent space (Latent Merger). Each memory has a strength knob; when it conflicts with existing knowledge, make it act strongly.
- Three kinds of memory: ① (a)/(b) above (the gist), ② raw-text cards (exact recall), ③ n-gram tables (phrasing; effective in v2's C3).
- Writes use only forward computation (no gradients; BTSP-style one-shot writes). Adding knowledge requires no training budget.
- Read memories from SSD in bulk only when the topic changes, and reuse them in RAM (the v3 principle; do not read every token). Place memories on the same topic next to each other on SSD.
- Addressing: word addresses (which can be prefetched) + semantic addresses (the core state as a sparse code; pattern separation).
- Core training exercises only the "ability to create memories" and the "ability to use memories," not knowledge itself.
- **Tolerance to confusing memories**: similar but irrelevant information lowers accuracy the most (GSM-IC, GSM-DC). During training, deliberately mix in confusing memories and let metacognition decide whether to use them. **We stopped the approach of showing past solution methods at inference time (I7).**

### 4.3 Prefrontal Cortex: Think, Working Memory, Metacognition, and the Global Workspace
- **Working-memory slots**: retain intermediate results (v3's C1-interm confirmed that the model uses them when intermediate results are taught). Introduce a representation that separates structure and content (cognitive maps, TEM / MapFormer).
- **Latent Think**: think in internal state without emitting tokens. Training is mainly **I1 CODI-style self-distillation**. The same model acts as both the "teacher that thinks by writing" and the "student that thinks latently," aligning the hidden state immediately before the answer. Coconut-style (gradually replacing written reasoning with latent states, `src/iyafai/latent.py`) is for comparison.
- **I11 latent trial**: run predictions of tool results and evaluations of candidate actions on latent states without words (MuZero / Dreamer-style planning in latent space).
- **I5 cortical column voting**: place multiple small heads with different hypotheses, exchange evidence, and vote (Thousand Brains theory). Almost free on K6.
- **A3 metacognition**: read confidence from internal state and use it to choose among "answer / retrieve memory / think more / verify with a tool / say I don't know."
- **A7 global workspace**: hold the goal, plan, and current focus in a few slots and broadcast them to all components. Do not erase them until judged unnecessary (a countermeasure to the weakness of fading from a fixed-length state). Write the work log to the hippocampus and reread it when resuming.
- The slow loop (planning) updates at each boundary and sends its output to the apical gates of the dendrites. It is also used to predict the next topic.

### 4.4 Thalamus-Type Gate, Basal Ganglia, Cerebellum, and Procedural Memory
- **A8 thalamus-type gate**: maintain the current context, pass only relevant memories to the cortex, and suppress irrelevant ones. Predict the next topic and prefetch.
- **Basal ganglia**: choose the next action (speak, bash, edit, read memory, think more). A learned gate (reinforcement learning), not classification rules.
- **Cerebellum**: predict tool results before execution and use misses as a learning signal.
- **I2 procedural memory and habituation**: store successful tool usage as skills on SSD, and burn frequently used ones into the core during sleep (the striatum's shift from goal-directed action to habit; this also includes chunking action sequences). Create skills also from the work logs of the teacher (large model).

### 4.5 Sleep and the Mechanism for Continued Learning
- **Sleep** (effect confirmed in v2 §10): self-distillation in which the self with memory teaches the self without memory; shrinking unused memories; dreams (self-generated) to prevent forgetting.
- **A6 self-testing during sleep**: create questions about read memories, solve them without looking at the memories, and check the answers. NREM-type replays and consolidates today's memories; REM-type poses questions that combine distant memories.
- **A9 Does not break under continued learning**: write new knowledge first to SSD memory, and change the core only slightly during sleep. Add new units (neurogenesis). Make important weights resistant to change (EWC-style). Replay mixed with old memories. Measure accuracy on a test set before and after the change, and revert if it drops.
- **I6 learn the plasticity rule itself** (meta-learning): optimize how fast weights are rewritten.
- **I4 read out of curiosity**: read documents in fields where metacognition has identified "I don't know," choosing them according to learning progress.
- Learn per topic and mix during sleep (v2 §9).

### 4.6 Output
- Plan → block-by-block drafts → iterative refinement before outputting. Predict multiple tokens at once (MTP).
- Generate multiple candidates from leftover computation and select with an evaluator.
- Use memorized usage examples (n-gram tables and raw text) to produce natural phrasing.

## 5. How to Proceed with Training

| Stage | Content | Rough Scale / Cost |
|---|---|---|
| Data | `mix_v1` (16 types, 3 billion tokens, `docs/DATA_SOURCES.md`). For any shortfall, generate it with open models you run yourself (do not use tokenrouter's output) | $30–80 if generating |
| Core pretraining | 1 billion parameters on 10 billion tokens (ternary, including repetition, with hippocampal attention layers) | About 170 hours on a 5090, $80–100 |
| Training to create and use memory | Tasks that answer questions about documents that were read (solvable with memory, unsolvable without memory). Mix in confusable memories | Included above |
| Think | CODI-style self-distillation → procedural generation tasks (A5, Reasoning Gym style, difficulty auto-adjusts) → reinforcement learning via self-play (I3, done during training. Verified by problem posing, solving, and code execution) | $20–40 |
| Memory writing | Wikipedia Japanese/English, code materials, etc. (forward computation only) | $10–20 |
| Sleep | During training, alternate between an awake stage and a sleeping stage | About 20% of training time |

Total $150–250.

## 6. Order of Experiments (after waiting for the owner's "start")

1. **E-CART (most important)**: With a small, fast-weight core (100–300 million parameters, sub-machine GPU), create document memory in two ways: (a) state snapshots, (b) a memory-creation network. Compare against "no document" and "put the document in context." The metric is the accuracy rate on questions about the document. If it does not work, shift knowledge to raw-text cards and tables.
2. **E-CORE**: Compare a fast-weight core + hippocampal attention layer (A1) + ternary (A4) against a Transformer with the same computational cost, by accuracy rate.
3. **E-THINK**: Train a CODI-style latent Think on procedural generation tasks (A5). Use the Coconut-style results at 0.8B (running, §8) as a reference.
4. E-META (A3), E-SLEEP2 (A6), E-SKILL (I2), E-GATE (A8).
5. Main training of the 1-billion core (rented cloud GPU).

## 7. Hardware Decision
- The v4 core is small, so inference runs on the K6 alone. An external GPU is not mandatory.
- K6 caution: **Do not load models exceeding 6GB with the K6's Vulkan build of llama.cpp** (on 2026-12-13 it crashed with an OOM, taking the user's session with it. See CLAUDE.md).

## 8. Current Assets and Experiment Status (2026-12-13 17:00)

| Item | Location | Status |
|---|---|---|
| Training data mix_v1 (tokenized, 3 billion tokens, 220,000 math intermediate-step problems) | `data/mix_v1_tok/` (original jsonl is `mix_v1/`) | Complete |
| Task evaluation | `scripts/taskeval.py`, `artifacts/taskeval/` | Complete. Queries an OpenAI-compatible server |
| 0.8B latent Think comparison (Coconut style, GSM8K, direct answer / latent / thinking by writing) | Sub-machine GPU, `scripts/gpu_remote/jobs/latent08.sh`, `src/iyafai/latent.py`, results in the sub-machine's `runs/lat08_*/log.jsonl` | Running (stage 1, 1.3 questions/sec). Stage 0 (one epoch of learning to think by writing) gave 0.443. About 14 hours total |
| v3-series code (main line with Qwen as the core) | `src/iyafai/main.py` (not executed), `large.py`, `retro.py`, `packs.py` | On hold. Components (HashTable, Plan, ApicalMLP, chunked loss) can be reused in v4 |
| Small iyafai (v1) code | `src/iyafai/model.py` and others | Serves as a reference for the fast-weight core (`delta_layers`) |
| Qwen3.5 GGUF (0.8B/4B/9B/35B-A3B) | `models/` | Do not load 35B-A3B (22GB) on the K6 |

