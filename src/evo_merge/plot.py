"""Generate all 4 diagnostic PNG figures for evo-merge-pareto-lab."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

if "matplotlib.pyplot" not in sys.modules:
    import matplotlib

    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evo_merge.nsga2 import fast_non_dominated_sort


def _plot_pareto_front(summary: dict[str, Any], out_dir: Path) -> Path | None:
    baselines = summary.get("baselines_test", [])
    evo_test = summary.get("evo_test", [])
    if not baselines and not evo_test:
        return None
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    try:
        # Plot search-subset cloud subtly in background
        cloud = summary.get("all_individuals", [])
        if cloud:
            ax.scatter(
                [c["mean_tokens"] for c in cloud],
                [c["accuracy"] * 100.0 for c in cloud],
                s=22, alpha=0.28, color="#999999", label="NSGA-II Search Cloud (fitness subset)",
            )

        ep_pts = [r for r in baselines if r["kind"] == "endpoint"]
        st_pts = [r for r in baselines if r["kind"] == "static_merge"]
        if ep_pts:
            ax.scatter([r["mean_tokens"] for r in ep_pts], [r["accuracy"] * 100.0 for r in ep_pts], s=95, color="#111111", marker="s", zorder=4, label="Native Endpoints")
        if st_pts:
            ax.scatter([r["mean_tokens"] for r in st_pts], [r["accuracy"] * 100.0 for r in st_pts], s=85, color="#0072B2", marker="o", zorder=4, label="Static Merges")
        for rec in baselines:
            ax.annotate(rec["name"], (rec["mean_tokens"], rec["accuracy"] * 100.0), textcoords="offset points", xytext=(6, 5), fontsize=7.8)

        if evo_test:
            objs = [(r["accuracy"], -r["mean_tokens"]) for r in evo_test]
            front_idx = fast_non_dominated_sort(objs)[0]
            front_pts = sorted([evo_test[i] for i in front_idx], key=lambda x: x["mean_tokens"])
            ax.plot(
                [p["mean_tokens"] for p in front_pts],
                [p["accuracy"] * 100.0 for p in front_pts],
                color="#009E73", linewidth=2.4, linestyle="-", marker="*", markersize=14,
                label="Evo-L2S Pareto Frontier (held-out test)", zorder=5,
            )
            for p in evo_test:
                ax.annotate(p["name"], (p["mean_tokens"], p["accuracy"] * 100.0), textcoords="offset points", xytext=(6, -12), fontsize=8.2, fontweight="bold", color="#00664B")

        ax.set_xlabel("Mean Output Tokens ↓ (cheaper / faster)")
        ax.set_ylabel("GSM8K Accuracy (%) ↑")
        ax.set_title("Evo-L2S Pareto Front: Fast vs Slow Thinking Merge", fontsize=12, fontweight="bold", pad=26)
        ax.grid(True, alpha=0.25)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=2, fontsize=8.5)
        fig.tight_layout()
        out = out_dir / "pareto_front.png"
        fig.savefig(out, dpi=160, bbox_inches="tight")
        return out
    finally:
        plt.close(fig)


def _plot_layer_genome(summary: dict[str, Any], out_dir: Path) -> Path | None:
    evo_test = [r for r in summary.get("evo_test", []) if r.get("genome")]
    if not evo_test:
        return None
    mat = np.asarray([r["genome"] for r in evo_test], dtype=np.float32)
    n_genes = mat.shape[1]
    n_blocks = max(1, n_genes - 1)
    n_layers = int(summary.get("config", {}).get("num_layers", n_blocks * 4))
    block_labels = []
    for i in range(n_blocks):
        l0 = (i * n_layers) // n_blocks
        l1 = ((i + 1) * n_layers) // n_blocks - 1
        block_labels.append(f"Blk {i}\n(L{l0}-{l1})")
    x_labels = ["embed/norm"] + block_labels
    y_labels = [r["name"] for r in evo_test]

    fig, ax = plt.subplots(figsize=(9.6, 3.6))
    try:
        im = ax.imshow(mat, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
        ax.set_xticks(np.arange(n_genes))
        ax.set_xticklabels(x_labels, fontsize=8.5)
        ax.set_yticks(np.arange(len(y_labels)))
        ax.set_yticklabels(y_labels, fontsize=9.5, fontweight="bold")
        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                val = mat[r, c]
                ax.text(c, r, f"{val:.2f}", ha="center", va="center", color="white" if val < 0.55 else "black", fontsize=8.5)
        cbar = fig.colorbar(im, ax=ax, shrink=0.9)
        cbar.set_label("Slow-Model Weight (0=Fast, 1=Slow)")
        ax.set_title("Learned Layer-Wise Merge Genomes (Evo-L2S Pareto)", fontsize=12, fontweight="bold", pad=12)
        fig.tight_layout()
        out = out_dir / "layer_weight_genome.png"
        fig.savefig(out, dpi=160, bbox_inches="tight")
        return out
    finally:
        plt.close(fig)


def _plot_hypervolume(summary: dict[str, Any], out_dir: Path) -> Path | None:
    hist = summary.get("gen_history", [])
    if not hist:
        return None
    gens = [h["generation"] for h in hist]
    hv = [h["hypervolume"] for h in hist]
    b_acc = [h["best_acc"] * 100.0 for h in hist]
    min_t = [h["min_tokens"] for h in hist]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    try:
        ax1.plot(gens, hv, marker="o", linewidth=2.2, color="#009E73")
        ax1.set_xticks(gens)
        ax1.set_xlabel("NSGA-II Generation")
        ax1.set_ylabel("2D Pareto Hypervolume ↑")
        ax1.set_title("Evolutionary Convergence", fontsize=11.5, fontweight="bold")
        ax1.grid(True, alpha=0.25)

        ax2.plot(gens, b_acc, marker="o", linewidth=2.0, color="#0072B2", label="Best Accuracy (%)")
        ax2.set_xticks(gens)
        ax2.set_xlabel("NSGA-II Generation")
        ax2.set_ylabel("Best Accuracy (%) ↑", color="#0072B2")
        ax2.grid(True, alpha=0.25)
        ax2b = ax2.twinx()
        ax2b.plot(gens, min_t, marker="^", linewidth=2.0, color="#D55E00", linestyle="--", label="Min Tokens ↓")
        ax2b.set_ylabel("Min Mean Tokens ↓", color="#D55E00")
        ax2.set_title("Accuracy vs Token Compression by Gen", fontsize=11.5, fontweight="bold", pad=18)
        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2b.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=2, fontsize=8.5)

        fig.tight_layout()
        out = out_dir / "evolution_hypervolume.png"
        fig.savefig(out, dpi=160, bbox_inches="tight")
        return out
    finally:
        plt.close(fig)


def _plot_entropy_and_lengths(res_dir: Path, summary: dict[str, Any], out_dir: Path) -> Path | None:
    ent_path = res_dir / "entropy_subset.json"
    if not ent_path.exists():
        return None
    ent_data = json.loads(ent_path.read_text(encoding="utf-8"))
    ents = ent_data.get("entropies", [])
    if not ents:
        return None
    sel = set(ent_data.get("selected_indices", []))
    sel_ents = [e for i, e in enumerate(ents) if i in sel]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    try:
        ax1.hist(ents, bins=18, alpha=0.55, color="#999999", label=f"Full Pool (n={len(ents)})")
        ax1.hist(sel_ents, bins=18, alpha=0.80, color="#0072B2", label=f"Selected Subset (n={len(sel_ents)})")
        ax1.set_xlabel("Slow-Model First-Token Entropy (nats)")
        ax1.set_ylabel("Question Count")
        ax1.set_title("Entropy-Guided Calibration Subset", fontsize=11.5, fontweight="bold")
        ax1.legend(frameon=False)
        ax1.grid(axis="y", alpha=0.25)

        length_series: list[tuple[str, list[int], str]] = []
        for rec in summary.get("baselines_test", []):
            if rec.get("lengths"):
                color = "#D55E00" if "slow" in rec["name"] else "#6c757d"
                length_series.append((rec["name"], rec["lengths"], color))
        for rec in summary.get("evo_test", []):
            if rec.get("lengths"):
                length_series.append((rec["name"], rec["lengths"], "#009E73"))
        if length_series:
            all_lens = [x for _, ls, _ in length_series for x in ls]
            bins = np.histogram_bin_edges(all_lens, bins=16)
            for lbl, lens, color in length_series:
                ax2.hist(lens, bins=bins, alpha=0.45, color=color, label=f"{lbl} (μ={np.mean(lens):.0f})")
            ax2.set_xlabel("Generated Tokens per Problem ↓")
            ax2.set_ylabel("Problem Count")
            ax2.set_title("Output Length Distribution", fontsize=11.5, fontweight="bold")
            ax2.legend(frameon=False, fontsize=8.5)
            ax2.grid(axis="y", alpha=0.25)
        else:
            ax2.axis("off")

        fig.tight_layout()
        out = out_dir / "subset_entropy_dist.png"
        fig.savefig(out, dpi=160, bbox_inches="tight")
        return out
    finally:
        plt.close(fig)


def generate_evo_merge_plots(results_dir: str | Path, out_dir: str | Path | None = None) -> list[Path]:
    res_dir = Path(results_dir)
    summary_path = res_dir / "summary.json"
    if not summary_path.exists():
        return []
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    target = Path(out_dir) if out_dir is not None else res_dir / "figures"
    target.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    for p in (
        _plot_pareto_front(summary, target),
        _plot_layer_genome(summary, target),
        _plot_hypervolume(summary, target),
        _plot_entropy_and_lengths(res_dir, summary, target),
    ):
        if p is not None:
            created.append(p)
    return created
