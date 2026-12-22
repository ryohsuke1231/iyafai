# iyafai v4: a small, brain-inspired language model for one laptop

iyafai is an independent research project: build a language model that runs **locally on a small AMD laptop**
(Ryzen 7 7840HS + Radeon 780M iGPU, 12–32 GB RAM, NVMe SSD) at 30–200 tokens/s, and see how far a
**non-Transformer, brain-inspired core** plus **knowledge kept on the SSD** can go in Japanese and English
text, code and multi-step tasks. No pretrained LLM is used as-is as the generator. Up to v8 the core was trained from scratch
(with teacher distillation); since v9 (2026-12-22) frozen *knowledge* pieces of open-weight models (n-gram tables, embeddings)
may be plugged in, while reasoning stays with our own mechanisms. Latest progress: **`docs/PROGRESS_2026-12.md`**.

The target laptop is called **K6** in the docs. Training runs on AMD Instinct MI300X (AMD Developer Cloud), a consumer RTX 4060 Ti, and laptop CPUs.
Design notes and reports are in `docs/` (translated from the Japanese originals; some code comments are still in Japanese).

## How this project is made: written largely with AI assistants

Most of the code, the experiment scripts, the analysis and the documents in this repository were written by
**Claude (Anthropic), mainly Claude Opus, working as a coding agent in Claude Code**, under the direction of the
project owner, who sets the goals and rules, makes the decisions and reviews the results.
DeepSeek models were also used as a helper for idea reviews and for translating the docs from Japanese to English.
No outputs of these assistants were used as training data for the models in this project.

## Architecture (`src/iyafai/v4/`)

| Part | File | What it is |
|---|---|---|
| Core | `core.py`, `layers.py` | Fast-weight recurrent layers (gated DeltaNet via `fla`, fused path for ROCm) with a few attention layers; prelude → shared core iterated r times ("Think" as recurrent settling) → coda; ternary weights late in training |
| Large memory layer | `memlayer.py` | Product-key memory with a 16.8M × 1536 bf16 value table (52 GB in HBM), row-wise sparse AdaGrad, custom Triton kernels that avoid sort/scan (multi-process deadlocks on ROCm) |
| Engram-style tables | `engram.py` | Hashed n-gram embedding tables, row-sparse updates; designed to be served from SSD |
| Pretraining | `lm.py`, `data.py`, `optim.py` | Muon (batched), WSD schedule, `torch.compile`, long-context stage (16k windows), retrieval-in-context and tool-call training flags |
| Latent / written Think | `think.py`, `ptasks.py` | Procedurally generated multi-step tasks (EN/JA), CODI-style latent thoughts, and "notepad" mode (write every m-th step, the rest happens in the internal state) |
| Reading documents into memory | `cart.py`, `memnet.py` | State snapshots vs. memory networks vs. in-context reading |
| Retrieval & tools | `scripts/ric_*.py`, `scripts/tool_*.py` | BM25 / dense retrieval over 3.4B tokens; the model decides itself when to emit `<tool_call>` |

## Findings so far (details: `docs/V4_REPORT.md`, `docs/EFFICIENCY_PLAN.md`)

- **Knowledge out of the weights**: on held-out Japanese Wikipedia QA, dense retrieval over SSD text plus
  "open-book" training raised exact match ~11× over closed-book at equal training compute; closed-book fact
  training made unseen questions *worse*. Retrieval on ordinary text loss gives ~0 (the retrieved text has little next-token information).
- **Self-invoked retrieval**: a 0.4B-scale core learned to call the retriever on ~100% of QA prompts and ~0% of free text.
- **Engram-style tables from scratch**: −0.042 nats val (≈1.2–1.3× token efficiency), larger in Japanese; product-key memory −0.008.
- **Negative results** (kept on purpose): latent CODI thoughts collapsed below direct answering at this scale; 8-token latent patches,
  forward-only reading and Rho-1 token selection gave no net gain.
- **ROCm engineering notes**: hipBLASLt stream-K GEMMs, rocprim sort/scan/top-k, and `nn.Embedding` backward deadlock when several
  processes share one MI300X; rocBLAS (`TORCH_BLAS_PREFER_HIPBLASLT=0`) and atomic/scan Triton kernels avoid it.

## Running

```bash
pip install torch fla-core==0.6.1 numpy
PYTHONPATH=src python -m pytest -q tests/test_v4.py
PYTHONPATH=src python -m iyafai.v4.think --out runs/note --mode note --minutes 30 --device cuda
```

Data preparation scripts are in `scripts/` (`v4_*.py`); datasets are not included (see the licences of the sources).
Paths are relative to the repository (`data/`, `runs/`); the cloud scripts in `scripts/amd/` use a work directory `$WS`
(default `/workspace`, the AMD Developer Cloud container path).

## Status

Work in progress, research code. Experiments are logged in `docs/` with dates.

- 2026-12-22: v9 direction — target Qwen4-35B-A3B on K6 at ≥100 tok/s decode; own core ≤1B active per token + frozen
  Qwen4 n-gram table (reimplemented, `scripts/v9/eng4.py`) + own latent-think / notepad / workbench mechanisms;
  episodic cross-session memory; iGPU (780M) training fixed with `amdgpu.cwsr_enable=0`. See `docs/PROGRESS_2026-12.md`.
- Newer modules: `src/iyafai/v4/pairmem.py` (pair-key relational attention), `slotmem.py` (erasable slot notepad),
  `thinkslots.py`; synthetic-mechanism experiments in `scripts/experiments/`; v9 experiments in `scripts/v9/`.
