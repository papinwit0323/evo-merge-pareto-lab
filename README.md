# Evo-L2S Multi-Objective Evolutionary Merging Lab (`evo-merge-pareto-lab`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/papinwit0323/evo-merge-pareto-lab/blob/main/notebooks/colab_evo_merge.ipynb)

> **Status:** Codebase, pure-NumPy NSGA-II engine, 4 diagnostic plots, Thai guide, and turnkey Colab notebook are complete and CPU-tested. Live GSM8K benchmark numbers are pending; all cells below are marked `TBD`.

A **gradient-free weight-space optimization lab** adapting **[Evo-L2S (arXiv:2604.06465)](https://arxiv.org/abs/2604.06465)** to fuse **Fast-Thinking** (`Qwen/Qwen2.5-1.5B-Instruct`) × **Slow-Thinking** (`deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`, shared `28 layers / 1,536 hidden / 151,936 vocab`) **in-memory on a single Colab GPU** (zero disk writes vs MergeKit!) with **entropy-guided subset fitness** and **NSGA-II Pareto optimization** comparing **Linear, SLERP, TIES, DARE, and Evo-L2S**.

---

## Architecture

```mermaid
flowchart LR
    A["Fast (Qwen2.5-1.5B-Instruct)\nSlow (R1-Distill-Qwen-1.5B)\nBase (Qwen2.5-1.5B)"] --> B["In-Memory GPU Weight Merge\n(tensor-by-tensor, zero disk writes)"]
    C["GSM8K Train (120)\nEntropy-Guided Subset (40)"] --> D["NSGA-II Optimizer\n8-Gene Layer-Wise Genome"]
    B --> D
    D --> E["Pareto Front\n(Accuracy vs Output Tokens)"]
    E --> F["Held-Out GSM8K Test (200)\n+ 4 Diagnostic PNGs"]
```

Deep-dive Thai learning guide: [docs/LEARN_EVO_MERGE.md](docs/LEARN_EVO_MERGE.md).

---

## Results (Placeholder — Pending Live Colab Run)

| Model / Merge | Kind | GSM8K Acc (%) | Mean Tokens | Savings vs Slow |
| --- | --- | --- | --- | --- |
| `slow_native` (`R1-Distill-Qwen-1.5B`) | endpoint | TBD | TBD | 0% |
| `fast_native` (`Qwen2.5-1.5B-Instruct`) | endpoint | TBD | TBD | TBD |
| `linear_0.5` | static | TBD | TBD | TBD |
| `slerp_0.5` / `slerp_0.7` | static | TBD | TBD | TBD |
| `ties_0.6` (`density=0.5`) | static | TBD | TBD | TBD |
| `dare_0.6` (`drop=0.3`) | static | TBD | TBD | TBD |
| **`evo_best_acc`** | **Evo-L2S Pareto** | **TBD** | **TBD** | **TBD** |
| **`evo_balanced`** | **Evo-L2S Pareto** | **TBD** | **TBD** | **TBD** |
| **`evo_shortest`** | **Evo-L2S Pareto** | **TBD** | **TBD** | **TBD** |

---

## AI Engineer Portfolio (11 Projects)

1. [text2sql-rlvr-lab](https://github.com/papinwit0323/text2sql-rlvr-lab) — LLM Reasoning RLVR (`GRPO` / `Dr. GRPO` / `GSPO`, SQLite)
2. [vlm-chart-rlvr-lab](https://github.com/papinwit0323/vlm-chart-rlvr-lab) — Multimodal VLM RLVR (`Qwen3-VL-8B` + `ChartQA`)
3. [thai-whisper-asr-lab](https://github.com/papinwit0323/thai-whisper-asr-lab) — Speech / Audio AI (`whisper-large-v3-turbo` Thai LoRA)
4. [rag-matryoshka-lab](https://github.com/papinwit0323/rag-matryoshka-lab) — RAG Vector Search (`MatryoshkaLoss`, 12× RAM)
5. [prompt-guardrail-lab](https://github.com/papinwit0323/prompt-guardrail-lab) — AI Safety Firewall *(real **+0.207 OOD AUC** measured on Colab)*
6. [tool-calling-dpo-lab](https://github.com/papinwit0323/tool-calling-dpo-lab) — AI Agent Function Calling (`SFT → DPO`)
7. [llm-distill-speedup-lab](https://github.com/papinwit0323/llm-distill-speedup-lab) — LLM Compression (`Qwen2.5-3B → 0.5B` Logit KD)
8. [code-rlvr-sandbox-lab](https://github.com/papinwit0323/code-rlvr-sandbox-lab) — Autonomous Code RLVR (`Qwen2.5-Coder-7B` bf16, Sandbox, `pass@k`)
9. [eg-sdpo-lab](https://github.com/papinwit0323/eg-sdpo-lab) — Research Fusion (`OPSD` + `SDPO` + `80/20 Rule`)
10. [visual-rag-colpali-lab](https://github.com/papinwit0323/visual-rag-colpali-lab) — OCR-Free Visual Document RAG (`ColQwen2` × `Light-ColPali`, 1-bit, Thai Demo)
11. **`evo-merge-pareto-lab`** — Multi-Objective Evolutionary Merging (`Evo-L2S` NSGA-II, Linear/SLERP/TIES/DARE)
