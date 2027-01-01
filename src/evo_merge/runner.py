"""In-memory GPU Evo-L2S merging, calibration, NSGA-II search, and held-out evaluation."""

from __future__ import annotations

import json
import math
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from evo_merge.config import EvoMergeConfig, config_to_dict, validate_config
from evo_merge.math_eval import extract_gsm8k_gold, is_math_correct
from evo_merge.merge_ops import map_key_to_gene_idx
from evo_merge.nsga2 import (
    EvaluatedIndividual,
    compute_hypervolume_2d,
    pick_pareto_representatives,
    polynomial_mutation,
    sbx_crossover,
    select_entropy_subset,
    select_next_generation,
    tournament_select,
)

# Unified prompt template for all merged models (fair cross-merge comparison)
R1_EOS_ID = 151643
QWEN_IM_END_ID = 151645


def format_unified_math_prompt(question: str) -> str:
    return (
        f"<｜User｜>{question.strip()}\n"
        "Please reason step by step, and put your final numerical answer within \\boxed{}.<｜Assistant｜><think>\n"
    )


def _load_causal_lm(auto_model_cls: Any, model_name: str, model_dtype: Any) -> Any:
    try:
        return auto_model_cls.from_pretrained(model_name, dtype=model_dtype)
    except TypeError as exc:
        if "dtype" not in str(exc):
            raise
        return auto_model_cls.from_pretrained(model_name, torch_dtype=model_dtype)


def _merge_tensor_torch(
    name: str,
    f_t: Any,
    s_t: Any,
    b_t: Any | None,
    *,
    method: str,
    cfg: EvoMergeConfig,
    genome: np.ndarray | None,
    weight_slow: float,
    device: Any,
) -> Any:
    """Memory-safe tensor-by-tensor merge in PyTorch float32 on ``device`` (avoids 20+ GB CPU NumPy spikes)."""
    import torch

    f = f_t.to(device=device, dtype=torch.float32)
    s = s_t.to(device=device, dtype=torch.float32)

    if method == "fast":
        return f
    if method == "slow":
        return s

    def _slerp(v0: Any, v1: Any, t: float) -> Any:
        if t <= 0.0:
            return v0
        if t >= 1.0:
            return v1
        n0 = torch.linalg.norm(v0)
        n1 = torch.linalg.norm(v1)
        if float(n0.item()) < 1e-12 or float(n1.item()) < 1e-12:
            return (1.0 - t) * v0 + t * v1
        u0 = v0 / n0
        u1 = v1 / n1
        dot = float(torch.clamp(torch.sum(u0 * u1), -1.0, 1.0).item())
        if abs(dot) > 0.9995:
            return (1.0 - t) * v0 + t * v1
        theta_0 = math.acos(dot)
        sin_t0 = math.sin(theta_0)
        if abs(sin_t0) < 1e-8:
            return (1.0 - t) * v0 + t * v1
        w0 = math.sin(theta_0 * (1.0 - t)) / sin_t0
        w1 = math.sin(theta_0 * t) / sin_t0
        m_dir = w0 * u0 + w1 * u1
        m_norm = torch.linalg.norm(m_dir)
        if float(m_norm.item()) < 1e-12:
            return (1.0 - t) * v0 + t * v1
        return m_dir * (((1.0 - t) * n0 + t * n1) / m_norm)

    if method == "linear":
        t = float(weight_slow)
        return (1.0 - t) * f + t * s
    if method == "slerp":
        return _slerp(f, s, float(weight_slow))
    if method == "evo_l2s":
        assert genome is not None
        g_idx = map_key_to_gene_idx(name, num_layers=cfg.num_layers, num_blocks=cfg.num_layer_blocks)
        t = max(0.0, min(1.0, float(genome[g_idx])))
        return _slerp(f, s, t)
    if method == "ties":
        if b_t is None:
            raise ValueError("base_sd required for TIES merging.")
        b = b_t.to(device=device, dtype=torch.float32)
        ws = float(weight_slow)
        wf = 1.0 - ws

        def _trim(tau: Any) -> Any:
            if cfg.ties_density >= 1.0:
                return tau
            if cfg.ties_density <= 0.0:
                return torch.zeros_like(tau)
            flat = tau.abs().reshape(-1)
            k = max(1, int(math.ceil(flat.numel() * cfg.ties_density)))
            if k >= flat.numel():
                return tau
            thresh = torch.kthvalue(flat, flat.numel() - k + 1).values
            return torch.where(tau.abs() >= thresh, tau, torch.zeros_like(tau))

        tf = _trim(f - b)
        ts = _trim(s - b)
        elected = torch.sign(wf * tf + ws * ts)
        agree_f = (torch.sign(tf) == elected) & (tf != 0.0)
        agree_s = (torch.sign(ts) == elected) & (ts != 0.0)
        num = torch.where(agree_f, wf * tf, torch.zeros_like(tf)) + torch.where(agree_s, ws * ts, torch.zeros_like(ts))
        den = torch.where(agree_f, wf, 0.0) + torch.where(agree_s, ws, 0.0)
        return b + torch.where(den > 0.0, num / torch.clamp(den, min=1e-12), torch.zeros_like(num))
    if method == "dare":
        if b_t is None:
            raise ValueError("base_sd required for DARE merging.")
        b = b_t.to(device=device, dtype=torch.float32)
        ws = float(weight_slow)
        p = float(cfg.dare_drop_rate)
        scale = 1.0 / (1.0 - p) if p > 0.0 else 1.0
        gen = torch.Generator(device=device)
        gen.manual_seed(cfg.seed + (zlib.crc32(name.encode("utf-8")) & 0xFFFF))
        keep_f = (torch.rand(f.shape, generator=gen, device=device, dtype=torch.float32) >= p).to(torch.float32)
        keep_s = (torch.rand(s.shape, generator=gen, device=device, dtype=torch.float32) >= p).to(torch.float32)
        return b + (1.0 - ws) * ((f - b) * keep_f * scale) + ws * ((s - b) * keep_s * scale)
    raise ValueError(f"Unknown merge method: {method!r}")


def _apply_merged_state_to_model(
    model: Any,
    fast_sd: dict[str, Any],
    slow_sd: dict[str, Any],
    base_sd: dict[str, Any] | None,
    *,
    method: str,
    cfg: EvoMergeConfig,
    genome: np.ndarray | None = None,
    weight_slow: float = 0.5,
) -> None:
    """Copy merged weights directly into live GPU model parameters (zero disk writes, low RAM)."""
    import torch

    with torch.no_grad():
        for name, param in model.named_parameters():
            if name not in fast_sd or name not in slow_sd:
                continue
            b_t = base_sd.get(name) if base_sd is not None else None
            merged = _merge_tensor_torch(
                name,
                fast_sd[name],
                slow_sd[name],
                b_t,
                method=method,
                cfg=cfg,
                genome=genome,
                weight_slow=weight_slow,
                device=param.device,
            )
            param.copy_(merged.to(device=param.device, dtype=param.dtype))
            del merged
        if hasattr(model, "tie_weights") and getattr(getattr(model, "config", None), "tie_word_embeddings", False):
            model.tie_weights()


def _evaluate_prompts(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    golds: list[float | None],
    *,
    eos_ids: list[int],
    max_new_tokens: int,
    batch_size: int,
    temperature: float,
    device: Any,
    add_special_tokens: bool = True,
) -> tuple[float, float, list[int]]:
    import torch

    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    correct = 0
    lengths: list[int] = []
    do_sample = temperature > 0.0
    gen_kw: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "eos_token_id": eos_ids,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if do_sample:
        gen_kw["temperature"] = temperature
        gen_kw["top_p"] = 0.95
    else:
        # Clear sampling flags inherited from R1-Distill generation_config.json
        gen_kw["temperature"] = None
        gen_kw["top_p"] = None

    model.eval()
    with torch.no_grad():
        for start in range(0, len(prompts), batch_size):
            batch_p = prompts[start : start + batch_size]
            batch_g = golds[start : start + batch_size]
            enc = tokenizer(
                batch_p,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=768,
                add_special_tokens=add_special_tokens,
            ).to(device)
            p_len = enc["input_ids"].shape[1]
            outs = model.generate(**enc, **gen_kw)
            for row, gold in zip(outs, batch_g):
                gen_ids = row[p_len:].tolist()
                # Count actual generated tokens up to (and including) first EOS
                tok_len = len(gen_ids)
                for ti, tid in enumerate(gen_ids):
                    if tid in eos_ids:
                        tok_len = ti + 1
                        break
                lengths.append(tok_len)
                text = tokenizer.decode(gen_ids[:tok_len], skip_special_tokens=True)
                if is_math_correct(text, gold):
                    correct += 1

    acc = correct / max(len(prompts), 1)
    mean_tok = float(np.mean(lengths)) if lengths else 0.0
    return acc, mean_tok, lengths


def _score_calibration_entropies(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    device: Any,
) -> list[float]:
    """Estimate per-question predictive entropy from the slow model's first-token distribution."""
    import torch

    entropies: list[float] = []
    model.eval()
    with torch.no_grad():
        for p in prompts:
            enc = tokenizer(p, return_tensors="pt", truncation=True, max_length=768).to(device)
            logits = model(**enc, use_cache=False).logits[0, -1].float()
            log_probs = torch.log_softmax(logits, dim=-1)
            probs = log_probs.exp()
            ent = float(-torch.nan_to_num(probs * log_probs, nan=0.0).sum().item())
            entropies.append(ent)
    return entropies


def run_evo_merge_experiment(cfg: EvoMergeConfig) -> dict[str, Any]:
    """Execute full Evo-L2S NSGA-II search + static baselines + held-out GSM8K evaluation."""
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    validate_config(cfg)
    t0 = time.monotonic()
    res_dir = Path(cfg.results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        model_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        device = torch.device("cpu")
        model_dtype = torch.float32

    print(f"[init] Loading datasets ({cfg.dataset_name})...", flush=True)
    train_ds = load_dataset(cfg.dataset_name, cfg.dataset_config, split="train")
    test_ds = load_dataset(cfg.dataset_name, cfg.dataset_config, split="test")

    train_idx = rng.choice(len(train_ds), size=min(cfg.calib_pool_size, len(train_ds)), replace=False).tolist()
    test_idx = rng.choice(len(test_ds), size=min(cfg.eval_test_size, len(test_ds)), replace=False).tolist()

    calib_q = [train_ds[i]["question"] for i in train_idx]
    calib_prompts = [format_unified_math_prompt(q) for q in calib_q]
    calib_golds = [extract_gsm8k_gold(train_ds[i]["answer"]) for i in train_idx]

    test_q = [test_ds[i]["question"] for i in test_idx]
    test_prompts_unified = [format_unified_math_prompt(q) for q in test_q]
    test_golds = [extract_gsm8k_gold(test_ds[i]["answer"]) for i in test_idx]

    print("[init] Evaluating native fast_model ceiling with its own RoPE/config, then offloading...", flush=True)
    tok_slow = AutoTokenizer.from_pretrained(cfg.slow_model_name)
    tok_fast = AutoTokenizer.from_pretrained(cfg.fast_model_name)
    merged_eos_set = {R1_EOS_ID, QWEN_IM_END_ID}
    for tok in (tok_slow, tok_fast):
        if tok.eos_token_id is not None:
            merged_eos_set.add(int(tok.eos_token_id))
    eos_ids = sorted(merged_eos_set)

    def _native_prompts(tok: Any, qs: list[str]) -> list[str]:
        out = []
        for q in qs:
            txt = tok.apply_chat_template(
                [{"role": "user", "content": f"{q.strip()}\nPlease reason step by step, and put your final numerical answer within \\boxed{{}}."}],
                tokenize=False,
                add_generation_prompt=True,
            )
            out.append(txt if isinstance(txt, str) else str(txt))
        return out

    baseline_test: list[dict[str, Any]] = []

    # Evaluate fast_native on its OWN model instance (preserves rope_theta=1e6 & tie_word_embeddings=True!)
    fast_model = _load_causal_lm(AutoModelForCausalLM, cfg.fast_model_name, model_dtype).to(device).eval()
    fast_eos = [int(tok_fast.eos_token_id)] if tok_fast.eos_token_id is not None else [QWEN_IM_END_ID]
    f_prompts = _native_prompts(tok_fast, test_q)
    f_acc, f_tok, f_lens = _evaluate_prompts(
        fast_model, tok_fast, f_prompts, test_golds,
        eos_ids=fast_eos, max_new_tokens=cfg.max_new_tokens, batch_size=cfg.eval_batch_size,
        temperature=cfg.temperature, device=device, add_special_tokens=False,
    )
    baseline_test.append({"name": "fast_native", "kind": "endpoint", "accuracy": round(f_acc, 5), "mean_tokens": round(f_tok, 2), "lengths": f_lens})
    print(f"[test] fast_native    acc={f_acc*100:5.1f}%  tokens={f_tok:6.1f}", flush=True)
    # Move off GPU without extra .clone() duplication; preserve shared tied storage if present
    fast_sd = {k: v.detach().cpu() for k, v in fast_model.cpu().state_dict().items()}
    del fast_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    base_model_cpu = _load_causal_lm(AutoModelForCausalLM, cfg.base_model_name, model_dtype)
    base_sd = {k: v.detach().cpu() for k, v in base_model_cpu.state_dict().items()}
    del base_model_cpu

    # Keep slow model live on GPU (untied R1-Distill ensures lm_head.weight is yielded by named_parameters!)
    gpu_model = _load_causal_lm(AutoModelForCausalLM, cfg.slow_model_name, model_dtype).to(device).eval()
    if getattr(getattr(gpu_model, "config", None), "tie_word_embeddings", False) and (
        "lm_head.weight" in fast_sd or "lm_head.weight" in base_sd
    ):
        print("[warn] Live gpu_model ties lm_head; untied source lm_head weights will share embed_tokens.", flush=True)
    slow_sd = {k: v.detach().cpu().clone() for k, v in gpu_model.state_dict().items()}

    # 1. Entropy-guided fitness subset selection (using slow model)
    print(f"[calib] Scoring predictive entropy on {len(calib_prompts)} train questions...", flush=True)
    calib_entropies = _score_calibration_entropies(gpu_model, tok_slow, calib_prompts, device)
    sel_idx = select_entropy_subset(calib_entropies, cfg.fitness_subset_size, seed=cfg.seed)
    fit_prompts = [calib_prompts[i] for i in sel_idx]
    fit_golds = [calib_golds[i] for i in sel_idx]
    (res_dir / "entropy_subset.json").write_text(
        json.dumps({"entropies": [round(e, 4) for e in calib_entropies], "selected_indices": sel_idx}, indent=2),
        encoding="utf-8",
    )

    # 2. Slow native ceiling with its own template + EOS (add_special_tokens=False prevents double BOS)
    slow_eos = [int(tok_slow.eos_token_id)] if tok_slow.eos_token_id is not None else [R1_EOS_ID]
    s_prompts = _native_prompts(tok_slow, test_q)
    s_acc, s_tok, s_lens = _evaluate_prompts(
        gpu_model, tok_slow, s_prompts, test_golds,
        eos_ids=slow_eos, max_new_tokens=cfg.max_new_tokens, batch_size=cfg.eval_batch_size,
        temperature=cfg.temperature, device=device, add_special_tokens=False,
    )
    baseline_test.insert(0, {"name": "slow_native", "kind": "endpoint", "accuracy": round(s_acc, 5), "mean_tokens": round(s_tok, 2), "lengths": s_lens})
    print(f"[test] slow_native    acc={s_acc*100:5.1f}%  tokens={s_tok:6.1f}", flush=True)

    # Static merge baselines under identical unified prompt + multi-EOS loop guard
    static_specs = [
        ("linear_0.5", "linear", 0.5),
        ("slerp_0.5", "slerp", 0.5),
        ("slerp_0.7", "slerp", 0.7),
        ("ties_0.6", "ties", 0.6),
        ("dare_0.6", "dare", 0.6),
    ]
    for label, method, w_slow in static_specs:
        _apply_merged_state_to_model(gpu_model, fast_sd, slow_sd, base_sd, method=method, cfg=cfg, weight_slow=w_slow)
        acc, tok, _lens = _evaluate_prompts(
            gpu_model, tok_slow, test_prompts_unified, test_golds,
            eos_ids=eos_ids, max_new_tokens=cfg.max_new_tokens, batch_size=cfg.eval_batch_size, temperature=cfg.temperature, device=device,
        )
        baseline_test.append({"name": label, "kind": "static_merge", "accuracy": round(acc, 5), "mean_tokens": round(tok, 2)})
        print(f"[test] {label:<14s} acc={acc*100:5.1f}%  tokens={tok:6.1f}", flush=True)

    # 3. NSGA-II Multi-Objective Evolutionary Search (Evo-L2S-Mini)
    g_dim = cfg.num_layer_blocks + 1
    ref_point = (0.0, -float(cfg.max_new_tokens))
    all_evaluated: list[EvaluatedIndividual] = []
    gen_history: list[dict[str, Any]] = []

    def _eval_genome(genome: np.ndarray, gen: int) -> EvaluatedIndividual:
        _apply_merged_state_to_model(gpu_model, fast_sd, slow_sd, base_sd, method="evo_l2s", cfg=cfg, genome=genome)
        acc, tok, _ = _evaluate_prompts(
            gpu_model, tok_slow, fit_prompts, fit_golds,
            eos_ids=eos_ids, max_new_tokens=cfg.max_new_tokens, batch_size=cfg.eval_batch_size, temperature=cfg.temperature, device=device,
        )
        ind = EvaluatedIndividual(genome=genome.copy(), accuracy=round(acc, 5), mean_tokens=round(tok, 2), generation=gen)
        all_evaluated.append(ind)
        return ind

    # Seed Gen 0 with uniform anchors (0.25, 0.5, 0.75) + random genomes
    init_genomes: list[np.ndarray] = [
        np.full(g_dim, 0.25, dtype=np.float64),
        np.full(g_dim, 0.50, dtype=np.float64),
        np.full(g_dim, 0.75, dtype=np.float64),
    ]
    while len(init_genomes) < cfg.pop_size:
        init_genomes.append(rng.uniform(0.1, 0.95, size=g_dim))

    pop = [_eval_genome(g, 0) for g in init_genomes[: cfg.pop_size]]
    for gen in range(cfg.generations):
        hv = compute_hypervolume_2d([p.objectives_max for p in all_evaluated], ref_point=ref_point)
        best_a = max(p.accuracy for p in pop)
        min_t = min(p.mean_tokens for p in pop)
        gen_history.append({"generation": gen, "hypervolume": hv, "best_acc": round(best_a, 5), "min_tokens": round(min_t, 2)})
        print(f"[evo gen {gen}] HV={hv:.2f}  best_acc={best_a*100:5.1f}%  min_tokens={min_t:6.1f}", flush=True)

        if gen == cfg.generations - 1:
            break

        offspring_genomes: list[np.ndarray] = []
        while len(offspring_genomes) < cfg.pop_size:
            p1 = tournament_select(pop, rng)
            p2 = tournament_select(pop, rng)
            c1, c2 = sbx_crossover(p1.genome, p2.genome, rng, prob=cfg.crossover_prob)
            offspring_genomes.append(polynomial_mutation(c1, rng, prob=cfg.mutation_prob))
            if len(offspring_genomes) < cfg.pop_size:
                offspring_genomes.append(polynomial_mutation(c2, rng, prob=cfg.mutation_prob))

        offspring = [_eval_genome(g, gen + 1) for g in offspring_genomes]
        pop = select_next_generation(pop + offspring, cfg.pop_size)

    # 4. Held-out test evaluation of Pareto representatives (deduplicated if front_0 < 3)
    reps = pick_pareto_representatives(all_evaluated, max_tokens_scale=float(cfg.max_new_tokens))
    eval_cache: dict[tuple[float, ...], tuple[float, float, list[int]]] = {}
    evo_test: list[dict[str, Any]] = []
    for rep_name, ind in reps.items():
        g_key = tuple(round(float(x), 6) for x in ind.genome.tolist())
        if g_key in eval_cache:
            acc, tok, lens = eval_cache[g_key]
        else:
            _apply_merged_state_to_model(gpu_model, fast_sd, slow_sd, base_sd, method="evo_l2s", cfg=cfg, genome=ind.genome)
            acc, tok, lens = _evaluate_prompts(
                gpu_model, tok_slow, test_prompts_unified, test_golds,
                eos_ids=eos_ids, max_new_tokens=cfg.max_new_tokens, batch_size=cfg.eval_batch_size, temperature=cfg.temperature, device=device,
            )
            eval_cache[g_key] = (acc, tok, lens)
        tok_savings = round((1.0 - tok / max(s_tok, 1e-6)) * 100.0, 2)
        rec = {
            "name": rep_name,
            "kind": "evo_pareto",
            "accuracy": round(acc, 5),
            "mean_tokens": round(tok, 2),
            "token_savings_vs_slow_pct": tok_savings,
            "genome": [round(float(x), 4) for x in ind.genome.tolist()],
        }
        if rep_name == "evo_balanced":
            rec["lengths"] = lens
        evo_test.append(rec)
        print(f"[test] {rep_name:<14s} acc={acc*100:5.1f}%  tokens={tok:6.1f}  savings={tok_savings:+.1f}%", flush=True)

        if cfg.save_best_model and rep_name == "evo_balanced":
            save_dir = Path(cfg.output_dir) / "evo_balanced"
            save_dir.mkdir(parents=True, exist_ok=True)
            gpu_model.save_pretrained(str(save_dir))
            tok_slow.save_pretrained(str(save_dir))

    summary = {
        "run_name": cfg.run_name,
        "config": config_to_dict(cfg),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "baselines_test": baseline_test,
        "evo_test": evo_test,
        "gen_history": gen_history,
        "all_individuals": [
            {"genome": [round(float(x), 4) for x in ind.genome.tolist()], "accuracy": ind.accuracy, "mean_tokens": ind.mean_tokens, "generation": ind.generation}
            for ind in all_evaluated
        ],
    }
    (res_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
