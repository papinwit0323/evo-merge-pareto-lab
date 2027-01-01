# Evo-L2S Multi-Objective Evolutionary Merging (`evo-merge-pareto-lab`) — Design Spec

**Date:** 2027-01-01  
**Target Hardware:** Single Google Colab A100, L4, or T4 (16GB+)  
**Repository:** `github.com/papinwit0323/evo-merge-pareto-lab` | `HF_REPO_ID = 'papinwit/evo-merge-pareto-lab'`

## 1. Research Grounding
Adapts **Evo-L2S — *Multi-objective Evolutionary Merging Enables Efficient Reasoning Models*** ([arXiv:2604.06465](https://arxiv.org/abs/2604.06465)) into a fast, zero-backprop, in-memory GPU laboratory fusing two 1:1 tensor-compatible models (`28 layers`, `1,536 hidden`, `12Q/2KV`, `151,936 vocab`):
- **Fast-Thinking Model:** `Qwen/Qwen2.5-1.5B-Instruct`
- **Slow-Thinking Model:** `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`
- **Shared Ancestor (for TIES / DARE task vectors):** `Qwen/Qwen2.5-1.5B` (configurable to `Qwen/Qwen2.5-Math-1.5B`)

## 2. Feasibility Adaptations (Cluster → 1× Colab GPU)
1. **In-Memory Weight Swapping:** Keep `fast`, `slow`, and `base` CPU state dicts (shared tied storage preserved) and merge **tensor-by-tensor in PyTorch `float32` on GPU** directly into **one live GPU model** (zero disk writes vs MergeKit, safe inside 12.7 GB free Colab T4 RAM!).
2. **Compact 8-Gene Layer-Wise Genome:** `[0, 1]^8` = 1 `embed/norm` weight + 7 transformer layer-block weights (4 layers per block across 28 layers), enabling meaningful NSGA-II convergence in ~24–40 genome evaluations!
3. **Entropy-Guided Fitness Subset:** Score a calibration pool (`120` GSM8K `train` items) by `slow` model token-level predictive entropy, then select `40` stratified informative items across entropy bins for fast NSGA-II fitness evaluation.
4. **Cross-Template Fairness & Multi-EOS Safety:** Evaluate `fast_native` and `slow_native` as reference ceilings using their own chat templates, and evaluate ALL merged models (`linear`, `slerp`, `ties`, `dare`, `evo_l2s`) under **one unified prompt template** (`<｜User｜>...<｜Assistant｜><think>`) with multi-EOS stopping (`[151643, 151645, tokenizer.eos_token_id]`) so neither merged endpoint loops infinitely.
5. **Pure-NumPy NSGA-II:** Fast non-dominated sorting, crowding distance, binary tournament selection, SBX crossover, polynomial mutation, elitist `(μ + λ)` survival, and exact 2D Pareto **Hypervolume** tracking — zero `pymoo` dependency.
6. **Per-Stage Auto-Backup:** `backup_now()` commits lightweight `results/` JSON/PNGs to GitHub (`git diff --cached --name-only` guard + token masking) and uploads `results/` + best merged weights (optional toggle) to `papinwit/evo-merge-pareto-lab`.

## 3. Outputs & Verification
- **4 Diagnostic PNGs:** `pareto_front.png`, `layer_weight_genome.png`, `evolution_hypervolume.png`, `subset_entropy_dist.png`.
- **Verified Math Extraction:** Exact GSM8K numerical extractor handling `\boxed{...}`, `#### N`, last-number fallback, commas, `$`, and `%`, strictly avoiding false substring matches.
- **Honest `README.md`:** Zero fabricated metrics (`TBD` until Colab runs).
- **CPU-only `pytest -v -W error`:** Tests Linear, SLERP (degenerate collinear & orthogonal!), TIES (trim + sign election + disjoint mean), DARE (rescaling), layer-wise genome merge, NSGA-II non-dominated sorting/crowding/hypervolume, entropy subset stratification, GSM8K verifier, all 4 PNGs, and notebook validity.
