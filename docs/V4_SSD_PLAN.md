# Revisiting how v4 uses the SSD (2026-12-14)

Owner's request (2026-12-14): Think a bit more about how the current architecture (v4) uses the SSD. Up to several hundred GB of capacity may be used (not mandatory). Multiple proposals are fine.
What was read: all documents in `docs/` (the v4 series, NEW_ARCH_PLAN, the iyafai series, SSD.md, the key points of the older-generation CRE/SOMA), and `src/iyafai/v4/memstore.py`.
DeepSeek's opinion (tokenrouter, used only for generating proposals; not used as training data) is in §6.

---

## 0. Conclusions (first)

1. **The SSD in the current plan holds only "state snapshots + cards of raw text", and moreover snapshots are ill-suited to remembering facts**
   (56–448KB for a 400-byte document, and linking across multiple documents is unresolved). The SSD's capacity is not being used.
2. **The core is too small, so most of the RAM and bandwidth are left over**. M500 is ternary with about 0.07GB of weights + about 0.1GB of embeddings.
   At K6's effective 35GB/s and 30 tokens/s, of the roughly 1GB budget readable per token, only 0.2GB is being used. About 7GB of RAM is also free.
   → There is ample room to read "a little every token" and "in batches at boundaries" from the SSD and reuse it via a RAM cache.
3. The proposal has 4 layers (with different read frequencies). Capacity allocation totals about 200GB:

| Layer | Contents | Read frequency | Capacity | Strength of evidence |
|---|---|---|---|---|
| **S1 Table of phrasing and knowledge** (Engram / ∞-gram type) | A table whose address is determined by the token sequence. The contents are "statistics of the token that came next" and "the average of teacher hidden states" | Every token (the address is determined only by the input, so one step ahead can be prefetched) | 100–150GB | **Strong** (in C3, −0.07 to −0.12 bpb; the only success built without gradients) |
| **S2 Document index and body text** (RETRO type) | Body text with documents split into 64-token chunks, plus an index. The core's attention layers attend to the retrieved chunks | Per chunk (once every 16–64 tokens); when the topic changes, read a bundle of chunks at once | 40–60GB | Medium (strong external precedent; unverified here. Assumes the ability to link) |
| **S3 State store** (snapshots) | The fast-weight state after reading something long (a repository, a manual, a conversation session) | When switching tasks or topics | 10–30GB | Strong (1.00 for a single document, 0.85–1.00 even across languages) |
| **S4 Record of experience** (episodes + sleep) | Conversations, tool results, records of successes and failures, skills | During sleep, when resuming work | A few GB or more | Medium (sleep has been confirmed effective) |

4. **What to stop or change**: The idea of expanding snapshots to all of Wikipedia as "memory of one fact at a time" (100,000 topics × 1MB) is
   deferred until the linking experiment (§3) passes. Snapshots are used to store "long things that take time to re-read" (instead of re-reading = a preprocessing cache).
5. **The idea of placing weights on the SSD (a homegrown MoE, topic packs) is not pursued for now**. With ternary, about 40 billion parameters fit in 8GB of RAM, so
   there is no reason to put weights on the SSD until the training budget (3×10^19 FLOPs ≈ 350 million parameters × 14 billion tokens) becomes the wall (in C2 too, packs lost to dense).

---

## 1. Baseline numbers

| Item | Value | Source |
|---|---|---|
| SSD random reads (O_DIRECT, 32 parallel) | 16KB: 1.2GB/s, 128KB: 4.0GB/s, 1MB: 4.5GB/s | NEW_ARCH_PLAN §1 |
| One patch of 32 rows from a cold 12.9GB table | 118–2,929 patches/s | IYAFAI_REPORT E3 |
| Effective RAM bandwidth | About 35GB/s | K1 |
| Free capacity | two partitions, 152GB + 87GB (about 240GB total) | 2026-12-14 `df` |
| M500 | d=1536, 8 heads, 467 million parameters, ternary | V4_ARCHITECTURE §4.1 |
| M500 fast-weight state | 1 layer 8×192×192 = about 0.6MB (fp16), 12 places in the D layer (r=2) gives about 7MB, rank 8 gives about 0.6MB | Calculation |

To use several hundred GB, the current free space (about 240GB) may not be enough. If S1 is to be 100GB or more, a decision is needed on cleaning up old artifacts (such as old run directories, 23GB) or adding capacity.

---

## 2. Details of each proposal

### S1 Table of phrasing and knowledge (Engram / ∞-gram type) — first candidate

**Why first**: Of all the SSD experiments so far, this is the only one that improved training quality (C3: a table that looks up the average of teacher hidden states by a hash of the preceding K bytes. −0.07 to −0.12 bpb at 2GB).
Because it can be built without gradients, it addresses the biggest weakness: a small training budget. Because the address is determined solely by the input tokens, one step ahead can be prefetched without waiting for hidden states, so SSD latency is invisible.
E2 (training a PKM on the SSD with gradients) did not work because each row was read only 140 times and never matured. Filling the contents from the start without gradients avoids this problem.

**Contents (2 kinds, same address)**
- **S1a Statistics of the next token (unsupervised, can be produced in bulk for free)**: For each n-gram (n = 2–5 tokens): the mean of the embeddings of the tokens that came next, the top-8 candidates with their counts, and the entropy of the distribution.
  The source is mix_v1 (3 billion tokens) + the full Japanese and English Wikipedia + code (up to tens of billions of tokens, just counting on K6's CPU). It is "learning by reading", done in the form of a table.
- **S1b Teacher hidden states** (same as C3): The average of the teacher's (Qwen3.5-4B/9B) intermediate-layer hidden states reduced to 256 dimensions by PCA.
  **These can be obtained in the same single forward pass that computes the teacher's top-8 candidates for KD in the main training (`v4_teacher_topk.py`)**, so the only additional cost is storage and aggregation.

**Why C3 did not improve (confirmed by measurement, 2026-12-14)**: We counted the number of distinct n-grams in token sequences taken from the 4 mix_v1 sources (fineweb_edu / fineweb2_ja / openthoughts / smoltalk) (`scripts/v4_ngram_count.py`).

| Source tokens | 2-grams (occurring 2+ times) | 3-grams | 4-grams | 5-grams |
|---|---|---|---|---|
| 10 million | 2.1M (0.8M) | 5.1M (1.0M) | 7.1M (0.9M) | 8.1M (0.7M) |
| 40 million | 5.4M (2.2M) | 16.7M (3.7M) | 25.6M (3.5M) | 30.8M (2.9M) |
| 120 million | 10.8M (4.7M) | 40.4M (10.0M) | 67.6M (10.4M) | 85.0M (9.0M) |
| Share of all positions held by those occurring 2+ times (120 million) | 0.95 | 0.75 | 0.52 | 0.37 |

C3's table had 2^22 = 4.2 million rows, while there were tens of millions of distinct contexts. **Each row contained the average of a dozen to several dozen unrelated contexts**, which is why adding more source documents did not help (DeepSeek made the same point).
Furthermore, C3 used byte-level contexts (5 bytes of Japanese is about 1.7 characters). v4 builds addresses at the token level.

**Format and size**: Store only the n-grams that occurred 2+ times, with no collisions (open addressing + an 8-byte check fingerprint per row; rows with a different context are not used).
Extrapolating from the growth above, at 3 billion tokens (all of mix_v1) the 2- to 4-grams occurring 2+ times total about 400–500 million types. At 256 bytes per row (256-dim int8 + scale + fingerprint), that is **about 100–130GB**.
Scaling to tens of billions of tokens would exceed 1 billion types, in which case restrict to 3+ occurrences or reduce the dimension to 128. The size fits a budget of several hundred GB well.

**Layout on the SSD (adopting DeepSeek's proposal)**: The page for an address is determined by the hash of the "preceding 2 tokens", and the rows of the 3- and 4-grams ending in those 2 tokens are placed together on the same page (16KB, the QLC read unit).
**One 16KB random read per token** gathers all orders. For writes, sort by hash on the training machine and then write sequentially (random writes to QLC are slow and shorten its lifespan).

**How it is read**: At 100 tokens/s, that is 100 reads/s and 1.6MB/s. Less than 1% of the SSD's capability.
Frequent n-grams (Zipf) are placed in a 256MB–2GB resident table in RAM, and only the rest goes to the SSD. Because addresses are determined only by confirmed tokens, one token ahead can be prefetched even during generation.

**Teacher cost (correction to DeepSeek's estimate)**: DeepSeek counted the cost of one teacher token as 6N (including backpropagation) and concluded that "teacher computation alone would use up the budget", but the teacher is forward-only (2N).
In measurements too, a 9B bf16 model on a 5090 does 7,600–8,000 tokens/s (about 35 hours and about $19 for 1 billion tokens), and a 4B model is about twice that. Producing S1b for 1–3 billion tokens costs $10–60, the same computation as building KD data.

**How the core uses it**: As in C3, the looked-up value is passed through a learned gate and added to the input (or after the prelude). The output is zero-initialized, so initially it is the same as the core without the table.
We do not mix it into the output distribution with a fixed formula (kNN-LM interpolation), because that looks like the program correcting the output. The core learns how to mix.

**Combination with sleep**: As confirmed in E-SLEEP, including self-distillation from the "self with the table" to the "self without the table" in training prevents overdependence on the table (quality does not drop even when the table is removed).

**Risks**: ① As the core becomes larger and stronger, the table's added benefit shrinks (in C3 too, the gap shrank from 0.12 to 0.07 as training progressed). ② The table is "statistics of phrasing" and does not increase reasoning ability. ③ It is unconfirmed whether it helps when evaluation is done by accuracy rather than bpb.
**Cheap falsification experiments (X-TAB, K6 CPU, free)**:
- X-TAB0 (a few hours): From the existing C3 teacher data (9B hidden states, 280MB), rebuild the K=5 table at 2^22 / 2^26 / 2^28 rows (with fingerprints), train only the gate, and compare bpb.
  If 2^28 is not at least 0.03 better than 2^22, collisions are not the main cause (the ceiling is the data) → drop the 100GB version and stop at a few GB.
- X-TAB1 (1–2 days): With a v4 core of d256–512, train ① no table, ② S1a (token-level, unsupervised), ③ S1a + S1b for the same amount of time. Metrics are val loss and `evals.py`'s recall, personal history, and JCSQA.

### X-TAB0 results (2026-12-14, K6, `scripts/v4_xtab0.py`, `artifacts/v4/xtab0/`)

Method (changed from the plan): Instead of rebuilding the old C3 (byte-level), we measured directly with the current vocabulary and core. We mix the predictions of H8em (d768, 500 million tokens) with the “next-token statistics” table built from the training split of mix_v1 (unsupervised, S1a) using a small learned gate, and observe the decrease in loss over 1,024 segments (520,000 tokens) not used for training. The table counts only the contexts that appear in the evaluation segments (it gives the same values as a table built from everything). The gate is trained on half the segments and measured on the remaining half. **The mixing method is a proxy for measurement**; in production, it is added to the core’s input (no fixed interpolation).

Loss reduction (nats/token, same orders (2/3/4/6), core only = 2.807):

| Table | 0.11B | 0.33B | 1B | 3B |
|---|---|---|---|---|
| No collisions (with fingerprints) | 0.183 | 0.214 | 0.263 | **0.340** |
| 2^26 rows | 0.168 | 0.188 | 0.213 | 0.253 |
| 2^22 rows (C3 size) | 0.149 | 0.158 | 0.172 | 0.188 |
| No collisions, orders 1–16 | 0.200 | 0.231 | 0.284 | **0.376** |

Strictly deduplicated version (discard segments in which 5% or more of the 16-token contexts are found in the original data; 716 segments remain. Core only = 3.171):

| Table | 0.11B | 0.33B | 1B | 3B |
|---|---|---|---|---|
| No collisions | 0.106 | 0.131 | 0.175 | **0.232** |
| 2^26 rows | 0.097 | 0.114 | 0.143 | 0.169 |
| 2^22 rows | 0.087 | 0.096 | 0.110 | 0.124 |

- **Collisions are the main cause**: With 2^22 rows, even scaling the original text by 27× improves by only +0.04 (reproducing C3’s “scaling does not help”). No collisions continues to improve through 3B, and at 3B is 0.11 (with deduplication) to 0.15 better than 2^22 rows. This greatly exceeds the criterion (0.03) → **S1 should proceed with no collisions and a larger version**.
- It also works on natural text (deduplicated): at 3B with no collisions, fineweb2_ja −0.18, fineweb_edu −0.18, openthoughts −0.09. ja_wikiqa (−2.4), opc_edu, opencodeinstruct, and smoltalk contain many boilerplate passages and duplicates, so the effect is much too large.
- Points to discount: (1) H8em has seen only 500 million tokens. With a core trained on 3 billion tokens, part of the difference would be learned by the core itself. However, even the 0.11B table (1/5 of the core’s training volume) yields 0.11–0.18, so not all of it is a “difference in data volume.” (2) The mixing method is a proxy. Whether it is effective when added to the production input will be verified in X-TAB1.
- Even if the counted contexts are restricted to “discard contexts that appeared only once,” the result barely changes (0.376 → 0.357 at 3B). Capacity can be reduced to less than half.

### S2 Document index and body text (RETRO-style, read with attention layers) — Second candidate

**Goal**: Breadth of knowledge (axis ①) and accurate recall (W1: quotations, numerical values, lines of code). A concrete realization of v4’s “raw-text cards.” There are precedents in RETRO (7.5B + retrieval reaching the 175B class) and Atlas. Because the fast-weight core is not good at copying exactly, the copying work is left to the attention layers.

**Format**: Split documents (English and Japanese Wikipedia, code, technical documents, and the owner’s repositories) into 64-token chunks. Body text is compressed with zstd (reusing the CRC-framed format in SSD.md).
- 50GB of body text ≈ 12 billion tokens ≈ 190 million chunks.
- Index: chunk address vectors (64 dimensions produced from the core state, 16 bytes using PQ). Only 65,000 centroids (16MB) are kept in RAM; chunk codes are stored adjacent to one another on SSD by cluster (about 3,000 chunks per cluster × 16B = 48KB).
- One search reads 8 clusters = about 0.4MB sequentially + 8–16 body chunks (4KB each). Because this happens per chunk (once every 16–64 tokens), it is several times per second and several MB/s.

**How the core uses it**: At chunk boundaries, create a query from the current state and retrieve the top 8–16 chunks. The retrieved chunk tokens pass only through the prelude (one-third of the core) and become additional keys and values for the coda attention layers (A). While the topic remains unchanged, reuse the retrieved bundle of chunks while keeping it in RAM (v3’s “read in batches” principle). If the query is rebuilt on each iteration (Think), this becomes multi-stage retrieval that reads and then asks again (a hippocampal–cortical loop).

**Training**: Training with retrieval must start in the latter half of pretraining (RETRO-fitting was reported to require only a few million sequences). The address-producing head is trained contrastively so that “question → chunk containing its answer” become close. Confusing chunks are mixed in so that the core learns to decide whether to use them (V4_SPEC §4.2).

**Risks**: ① If binding (induction) has not developed, retrieved items cannot be used even when retrieved (the same cause as the current small-scale failure). It can be tried for the first time with the core from the main training run. ② Relationship to the owner’s policy that “memory is not rote memorization”: the body text is for quotations and numerical values, and is not made the sole source of answers (the core may ignore it).
**Falsification experiment (X-RET)**: Using E-CORE’s H8em (d768, 500 million tokens) or a checkpoint from the middle of the main training run, compare the biography task (k=8–64 people, documents on SSD) with retrieval / all in context / no documents.

### S3 State store (snapshots) — changing the use case

**Change**: From “memory of facts” to “saving the results of reading long material.”
- Keeping the 400 bytes of facts from one document in a 0.6–7MB state does not pay off (as body text it is 400 bytes, and rereading takes less than 1 second).
- On the other hand, rereading a 100,000-token repository takes about 100 TFLOP (several minutes on K6’s CPU). As a state, 7MB can be read in 2ms. **Buying rereading time with SSD capacity** is the true strength of snapshots.
- Uses: the owner’s repositories and working folders, long manuals and specifications, conversation sessions (generalizing the current `bin/iyafai4 chat --session`), and long documents for evaluating the main training run.
- Size: 0.6–7MB each × several thousand = several GB to 30GB.

**Per-topic state library (Wikipedia scale)**: The idea of holding states obtained by reading tens to hundreds of documents per topic, for 100,000 topics × about 1MB = 100GB, is on hold until we know how many facts fit in one state (the capacity curve). At present it already confuses two documents (binding remains unsolved), so it cannot be used as is. There is also a structural limit (pointed out by DeepSeek): because DeltaNet’s state is a linear associative memory, the number of pairs that one head can hold without interference is roughly the head dimension (192). With 8 heads per layer, that is around one thousand items, comparable to the number of facts in one Wikipedia article, and cannot hold an entire topic. Strengthening the core does not change this limit.
**Falsification experiment (X-SNAP)**: With the core from the main training run (or H8em),
① the accuracy curve when k (1–256) biographies are read into one state,
② **state retention (half-life)**: after loading a state, continue an unrelated conversation for 0 / 500 / 2,000 / 8,000 tokens, then ask again. Because DeltaNet overwrites old associations with new input, if the value falls below 0.5 at 2,000 tokens, snapshots can only be used as a “preamble read at the start of a conversation” (the design of loading them mid-task must be reconsidered).
States are kept in fp16 during inference (only the weights are made ternary).

### S4 Recording experience and sleep (axis ④)

- Append conversations, tool (bash) results, records of failures and successes, and skills (I2) to SSD. Per turn, a state (rank 8) + a body-text card (the current `chat.py` method).
- During sleep (K6 idle time), create self-test (A6) problems, solve them without memory, and learn from misses. When resuming work, read the S3 state.
- **Writable table (DeepSeek’s idea)**: Write new n-grams that appear during work (project function names, the owner’s phrasing) to a small append log, and during sleep fold them into S1’s resident table and SSD table. In agent work, what is difficult is not world knowledge but “the names in the current project,” so this may be effective.
- Several GB. In a form that lets the owner inspect, delete, and stop the contents (always leave human-readable body text; the point in §11 I10).

### SSD on the training side (reference; not K6 but the training machine)

- Precompute and store the teacher’s top 8 candidates + hidden states (PCA 64–256, int8), and reuse them for multiple epochs. About 100–300GB for 3 billion tokens.
- The S1b table can be built simply by aggregating from this storage (no additional teacher computation).
- A replay box for segments selected by surprise (for sleep).

---

## 3. Priorities and approach

| Priority | Experiment | Location / cost | Decision |
|---|---|---|---|
| 1 | **X-TAB0**: With the existing C3 teacher data, increase only the table row count from 2^22 → 2^28 (are collisions the main cause?) / **X-TAB1**: Train the core with a token-level table | K6 CPU, free, several hours to 2 days | S1 size (stop at several GB or go to 100GB) |
| 2 | Piggyback S1b on KD data creation (add hidden-state PCA to `v4_teacher_topk.py`) | Included in main training data creation | Two uses from a single teacher computation |
| 3 | **X-SNAP**: Number of facts that fit in one state, and state half-life | After the main-training core is ready (with H8em, possible on K6 even now) | Whether to proceed to the topic library (S3 extension) |
| 4 | **X-RET**: Chunk retrieval + attention layers | Incorporate into stage 2 of the main training run | Whether to fully adopt S2 |
| 5 | S4 extends the current implementation (`chat.py`, `sleep.py`) | — | — |

Capacity estimate: S1 100–150GB (depending on X-TAB results) + S2 40–60GB + S3 10–30GB + S4 several GB ≈ 150–240GB.

---

## 4. Points to confirm with the owner

1. Is it acceptable to treat S1b (putting the average of the teacher’s hidden states into the table) as a kind of “distillation using the teacher’s outputs,” rather than weight transplantation (the same as C3)?
2. May we use an external small embedding model (not a generator) for S2 body-text retrieval? If not, addresses will be produced from our own core’s state (which will come after the main training run).
3. If capacity exceeds 150GB, we will need to either delete old artifacts or add SSDs.

---

## 5. Correspondence with existing results

| Result | Support / oppose |
|---|---|
| C3 table −0.07 to −0.12 bpb (no gradients) | Supports S1 |
| C3 with original documents 120 → 280MB still shows no additional gain | Collision countermeasures and X-TAB are needed before enlarging S1 |
| E2 PKM (trained with gradients) shows no effect | Opposes SSD tables whose contents are grown with gradients. Does not apply to S1, which is filled without gradients |
| E3 is sufficiently fast with 12.9GB cooled | Supports S1’s per-token read |
| Sleep maintains quality even without a table | Supports S1 + sleep |
| Snapshot: 1 document 1.00 / multiple documents are guesswork | S3 supports the “one task, one state” usage and opposes the topic library (for now) |
| Memory-creation network (LoRA-type / state-type) 0.03 | The idea of relying on a network that “creates” memories is on hold |
| C2 topic packs lost badly in the dense setting | The idea of placing weights on SSD is not pursued for now |
| K1: batching 8 tokens takes the same time | The computation for passing S2’s chunks through the prelude is essentially free in terms of bandwidth |

## 6. Cross-checking against DeepSeek's opinions (full text: `docs/arch_ideas/deepseek_ssd_2026-12-14.md`)

| DeepSeek's point | Assessment |
|---|---|
| Priority order: ① collision-free n-gram tables ② chunk retrieval + attention ③ teacher-data storage during training ④ demote snapshots ⑤ writable tables + select by surprise | Nearly the same conclusion. Incorporated into S1–S4 of this document |
| In the C3 table, about 35 contexts were averaged into a single row (collisions) | The same holds in my own measurements (the table in §2 S1). Adopted |
| Build addresses from tokens rather than bytes | Adopted |
| Pack all degrees into a 16KB page, one read per token. Writes are sorted in hash order and issued sequentially | Adopted |
| Snapshots are not memory but a "cache of computation". Treat the main text as the source of truth, manage state by (document, model version), and make it disposable | Adopted (S3). Also agree that retraining the core makes the state unusable |
| State capacity is on the order of the head dimension; a library of topics is structurally impossible | Adopted. To be confirmed in ① of X-SNAP |
| Nobody has measured the half-life of state | Adopted (② of X-SNAP) |
| With chunk retrieval + attention, there is no need to link multiple documents within the state | Adopted. This is why S2 is placed second |
| The budget is exhausted by teacher computation alone | **Incorrect** (counting including backpropagation). In practice, about $19 (9B) for 1 billion tokens |
| Select by surprise: store the teacher's distribution only at positions where the student is uncertain (96GB → 24GB) | Kept as a candidate for how to select KD data during training (priority is medium because "write by surprise" in v2 had little effect) |
| Ternary quantization at the end tends to break fast weight updates and the copy path | State stays in fp16. Always include linking/recall evaluation after ternarization |
| Before chunk retrieval, measure with a frozen embedding model whether "the answer falls within the top 5 chunks" (no training, 2 hours on CPU) | A good pre-check. However, whether to use an external embedding model at inference time is the owner's decision (§4, item 2) |

