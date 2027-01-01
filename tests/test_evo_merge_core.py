import ast
import math
from pathlib import Path

import numpy as np
import pytest

from evo_merge.config import load_config, validate_config
from evo_merge.math_eval import extract_gsm8k_gold, extract_predicted_number, is_math_correct
from evo_merge.merge_ops import (
    apply_genome_layer_weights,
    dare_merge_array,
    linear_merge_array,
    map_key_to_gene_idx,
    slerp_merge_array,
    ties_merge_array,
)
from evo_merge.nsga2 import (
    EvaluatedIndividual,
    compute_hypervolume_2d,
    crowding_distance,
    fast_non_dominated_sort,
    pick_pareto_representatives,
    polynomial_mutation,
    sbx_crossover,
    select_entropy_subset,
    select_next_generation,
)

ROOT = Path(__file__).resolve().parent.parent


def test_configs_and_lazy_imports():
    d = load_config(ROOT / "configs" / "default.yaml")
    s = load_config(ROOT / "configs" / "smoke.yaml")
    assert d.num_layers == 28 and d.num_layer_blocks == 7
    assert s.results_dir == "results/smoke"
    s.pop_size = 1
    with pytest.raises(ValueError, match="pop_size"):
        validate_config(s)

    tree = ast.parse((ROOT / "src" / "evo_merge" / "runner.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in {"torch", "transformers", "datasets"}
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in {"torch", "transformers", "datasets"}


def test_math_eval_exact_extraction():
    assert extract_gsm8k_gold("Step 1\n#### $1,250.5") == 1250.5
    assert extract_gsm8k_gold("Step 1\n#### 1234") == 1234.0
    assert extract_predicted_number(r"\boxed{1000}") == 1000.0
    assert extract_predicted_number(r"\boxed{2500.5}") == 2500.5
    assert extract_predicted_number(r"\boxed{-\frac{3}{2}}") == -1.5
    assert extract_predicted_number("<think>999 wrong draft</think>\nFinal answer is \\boxed{42}.") == 42.0
    assert extract_predicted_number("Result: \\boxed{\\frac{3}{2}}") == 1.5
    assert is_math_correct("<think>guess 100</think>\\boxed{18}", 18.0) is True
    assert is_math_correct("There are 180 items.", 18.0) is False
    assert is_math_correct("no numbers here", 18.0) is False


def test_merge_operators_and_gene_mapping():
    assert map_key_to_gene_idx("model.embed_tokens.weight", 28, 7) == 0
    assert map_key_to_gene_idx("model.norm.weight", 28, 7) == 0
    assert map_key_to_gene_idx("model.layers.0.self_attn.q_proj.weight", 28, 7) == 1
    assert map_key_to_gene_idx("model.layers.3.mlp.down_proj.weight", 28, 7) == 1
    assert map_key_to_gene_idx("model.layers.4.mlp.down_proj.weight", 28, 7) == 2
    assert map_key_to_gene_idx("model.layers.27.mlp.down_proj.weight", 28, 7) == 7

    a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    assert np.allclose(linear_merge_array(a, b, 0.25), [0.75, 0.25, 0.0])

    # Orthogonal SLERP at 0.5 stays on unit circle: [sqrt(2)/2, sqrt(2)/2, 0]
    s = slerp_merge_array(a, b, 0.5)
    assert np.allclose(s, [math.sqrt(0.5), math.sqrt(0.5), 0.0], atol=1e-5)
    # Collinear & zero-norm fallback must be finite!
    assert np.allclose(slerp_merge_array(a, a * 2.0, 0.5), a * 1.5, atol=1e-5)
    assert np.allclose(slerp_merge_array(np.zeros(3, dtype=np.float32), b, 0.5), [0.0, 0.5, 0.0])

    # TIES: opposite signs elect weighted majority (slow=0.7 > fast=0.3)
    base = np.zeros(4, dtype=np.float32)
    fast = np.array([1.0, 2.0, -0.1, 0.5], dtype=np.float32)
    slow = np.array([-2.0, 4.0, 0.2, 0.0], dtype=np.float32)
    ties = ties_merge_array(base, fast, slow, weight_slow=0.7, density=0.5)
    assert ties[0] < 0.0  # slow sign elected
    assert ties[1] > 0.0  # agreeing positive weights blended

    # DARE deterministic & finite
    d1 = dare_merge_array(base, fast, slow, weight_slow=0.6, drop_rate=0.3, seed=7)
    d2 = dare_merge_array(base, fast, slow, weight_slow=0.6, drop_rate=0.3, seed=7)
    assert np.array_equal(d1, d2) and np.all(np.isfinite(d1))

    # Genome merge
    genome = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5]
    assert np.allclose(apply_genome_layer_weights("model.layers.0.mlp.weight", a, b, genome, mode="slerp"), b)
    assert np.allclose(apply_genome_layer_weights("model.embed_tokens.weight", a, b, genome, mode="linear"), a)


def test_nsga2_hypervolume_and_entropy_subset():
    objs = [(0.8, -400.0), (0.7, -200.0), (0.6, -500.0)]  # index 2 is dominated by both 0 and 1!
    fronts = fast_non_dominated_sort(objs)
    assert fronts == [[0, 1], [2]]
    cd = crowding_distance(objs, fronts[0])
    assert math.isinf(cd[0]) and math.isinf(cd[1])

    hv = compute_hypervolume_2d(objs, ref_point=(0.0, -600.0))
    # Union area: 0.7*(600-200) + (0.8-0.7)*(600-400) = 280 + 20 = 300
    assert math.isclose(hv, 300.0, abs_tol=1e-4)

    rng = np.random.default_rng(0)
    c1, c2 = sbx_crossover(np.full(8, 0.2), np.full(8, 0.8), rng, prob=1.0)
    m = polynomial_mutation(c1, rng, prob=1.0)
    assert np.all((c1 >= 0.0) & (c1 <= 1.0)) and np.all((c2 >= 0.0) & (c2 <= 1.0))
    assert np.all((m >= 0.0) & (m <= 1.0))

    pop = [
        EvaluatedIndividual(np.full(8, 0.2), 0.70, 200.0, 0),
        EvaluatedIndividual(np.full(8, 0.5), 0.78, 320.0, 0),
        EvaluatedIndividual(np.full(8, 0.8), 0.82, 500.0, 0),
        EvaluatedIndividual(np.full(8, 0.1), 0.60, 550.0, 0),  # dominated
    ]
    next_p = select_next_generation(pop, 3)
    assert len(next_p) == 3 and all(p.accuracy >= 0.70 for p in next_p)
    reps = pick_pareto_representatives(pop, max_tokens_scale=600.0)
    assert reps["evo_best_acc"].accuracy == 0.82
    assert reps["evo_shortest"].mean_tokens == 200.0

    # Entropy subset: upper quartile gets highest share (40% Q4 vs 10% Q1)
    ents = list(np.linspace(0.1, 4.0, 40))
    sel = select_entropy_subset(ents, 20, seed=42)
    assert len(sel) == 20 and len(set(sel)) == 20
    q4_picked = sum(1 for idx in sel if idx >= 30)
    q1_picked = sum(1 for idx in sel if idx < 10)
    assert q4_picked > q1_picked
