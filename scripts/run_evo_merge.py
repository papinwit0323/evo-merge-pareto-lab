from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from evo_merge.config import load_config, validate_config  # noqa: E402
from evo_merge.runner import run_evo_merge_experiment  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Run Evo-L2S multi-objective evolutionary merging experiment.")
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--pop-size", type=int, default=None)
    p.add_argument("--generations", type=int, default=None)
    p.add_argument("--test-size", type=int, default=None)
    p.add_argument("--save-best-model", action="store_true")
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.pop_size is not None:
        cfg.pop_size = args.pop_size
    if args.generations is not None:
        cfg.generations = args.generations
    if args.test_size is not None:
        cfg.eval_test_size = args.test_size
    if args.save_best_model:
        cfg.save_best_model = True
    validate_config(cfg)

    res = run_evo_merge_experiment(cfg)
    print(f"Finished {res['run_name']} in {res['elapsed_sec']:.1f}s -> {cfg.results_dir}/summary.json")


if __name__ == "__main__":
    main()
