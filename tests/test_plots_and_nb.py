import ast
import json
from pathlib import Path

from evo_merge.plot import generate_evo_merge_plots

ROOT = Path(__file__).resolve().parent.parent
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_all_four_plots_render(tmp_path: Path):
    summary = {
        "baselines_test": [
            {"name": "slow_native", "kind": "endpoint", "accuracy": 0.78, "mean_tokens": 580.0, "lengths": [520, 610, 600, 590]},
            {"name": "fast_native", "kind": "endpoint", "accuracy": 0.62, "mean_tokens": 210.0, "lengths": [180, 220, 240, 200]},
            {"name": "linear_0.5", "kind": "static_merge", "accuracy": 0.71, "mean_tokens": 410.0},
            {"name": "slerp_0.5", "kind": "static_merge", "accuracy": 0.72, "mean_tokens": 395.0},
            {"name": "ties_0.6", "kind": "static_merge", "accuracy": 0.74, "mean_tokens": 420.0},
        ],
        "evo_test": [
            {"name": "evo_best_acc", "kind": "evo_pareto", "accuracy": 0.79, "mean_tokens": 430.0, "genome": [0.4, 0.5, 0.6, 0.8, 0.9, 0.85, 0.7, 0.6]},
            {"name": "evo_balanced", "kind": "evo_pareto", "accuracy": 0.77, "mean_tokens": 310.0, "genome": [0.3, 0.4, 0.5, 0.7, 0.75, 0.6, 0.5, 0.4], "lengths": [280, 320, 310, 330]},
            {"name": "evo_shortest", "kind": "evo_pareto", "accuracy": 0.71, "mean_tokens": 225.0, "genome": [0.2, 0.2, 0.3, 0.5, 0.5, 0.3, 0.2, 0.2]},
        ],
        "gen_history": [
            {"generation": 0, "hypervolume": 280.0, "best_acc": 0.74, "min_tokens": 280.0},
            {"generation": 1, "hypervolume": 325.0, "best_acc": 0.77, "min_tokens": 240.0},
            {"generation": 2, "hypervolume": 360.0, "best_acc": 0.79, "min_tokens": 225.0},
        ],
        "all_individuals": [
            {"accuracy": 0.70, "mean_tokens": 350.0},
            {"accuracy": 0.76, "mean_tokens": 320.0},
            {"accuracy": 0.79, "mean_tokens": 430.0},
        ],
    }
    (tmp_path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (tmp_path / "entropy_subset.json").write_text(
        json.dumps({"entropies": [0.4 + 0.1 * i for i in range(40)], "selected_indices": list(range(20, 40))}),
        encoding="utf-8",
    )
    created = generate_evo_merge_plots(tmp_path)
    assert {p.name for p in created} == {
        "pareto_front.png",
        "layer_weight_genome.png",
        "evolution_hypervolume.png",
        "subset_entropy_dist.png",
    }
    for p in created:
        assert p.read_bytes().startswith(PNG_MAGIC)


def test_colab_notebook_valid():
    nb = json.loads((ROOT / "notebooks" / "colab_evo_merge.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    full = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "HF_REPO_ID = 'papinwit/evo-merge-pareto-lab'" in full
    assert "'diff', '--cached', '--name-only'" in full
    assert "pytest" in full
    first_code = next(c for c in nb["cells"] if c["cell_type"] == "code")
    first_src = "".join(first_code["source"])
    assert first_src.index("pip install") < first_src.index("import torch")
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        lines = [
            (l[: len(l) - len(l.lstrip())] + "pass") if l.lstrip().startswith(("!", "%")) else l
            for l in "".join(cell["source"]).splitlines()
        ]
        ast.parse("\n".join(lines), filename=f"cell_{idx}.py")
