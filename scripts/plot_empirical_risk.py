"""Plot empirical risk on clean validation data over training steps (paper Figure 4).

Reads one or more `empirical_risk.jsonl` files written by training runs with `evaluation.log_clean_eval_loss: true`
and draws one curve per run. Each JSONL line is {"step", "dataset", "loss", "first_token_loss", "num_samples"}.

Example (one SFT run on clean data vs. one BYORn run on poisoned data, both evaluated on the flickr30k subset):
    uv run scripts/plot_empirical_risk.py \
        --run "saves/flickr30k/llava-7b-quantized/2026-01-01_12-00-00/empirical_risk.jsonl:SFT on clean data" \
        --run "saves/flickr30k/llava-7b-quantized/2026-01-02_12-00-00/empirical_risk.jsonl:BYORn on poisoned data" \
        --dataset flickr30k --title "LLaVA-1.5-7B, BadNets, flickr30k" --output empirical_risk.png
"""
import argparse
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))

from empirical_risk import load_empirical_risk_records

LOGGER = logging.getLogger(__name__)

# Fixed series order and colors following the paper: SFT on clean data (blue), BYORn on poisoned data (orange).
SERIES_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#17becf"]
SERIES_MARKERS = ["o", "s", "^", "D", "v", "P"]


def parse_run_arg(run_arg: str) -> tuple[str, str]:
    """Split 'path.jsonl:label' into (path, label); the label defaults to the parent directory name."""
    if ":" in run_arg:
        path, label = run_arg.rsplit(":", 1)
        return path, label
    return run_arg, Path(run_arg).parent.name


def plot_empirical_risk(runs: list[tuple[str, str]], dataset_name: str | None, metric: str, title: str, output_path: str) -> None:
    if len(runs) > len(SERIES_COLORS):
        raise ValueError(f"At most {len(SERIES_COLORS)} runs can be plotted together, got {len(runs)}")
    fig, ax = plt.subplots(figsize=(6, 4))
    for (path, label), color, marker in zip(runs, SERIES_COLORS, SERIES_MARKERS):
        records = load_empirical_risk_records(path, dataset_name)
        if len(records) == 0: raise ValueError(f"No records for dataset={dataset_name!r} in {path}")
        steps = [r["step"] for r in records]
        values = [r[metric] for r in records]
        LOGGER.info(f"{label}: {len(records)} points, {metric} from {values[0]:.4f} (step {steps[0]}) to {values[-1]:.4f} (step {steps[-1]})")
        ax.plot(steps, values, color=color, marker=marker, markersize=4, linewidth=2, label=label)
    ax.set_xlabel("Training step")
    ax.set_ylabel("Empirical risk on clean data (NLL)" if metric == "loss" else "First answer token NLL on clean data")
    ax.set_title(title)
    ax.grid(True, color="#dddddd", linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    LOGGER.info(f"Saved figure to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", required=True, help="'path/to/empirical_risk.jsonl:label' (repeatable, plotted in the given order)")
    parser.add_argument("--dataset", default=None, help="Only plot records of this validation dataset (e.g. flickr30k, coco); default: all records")
    parser.add_argument("--metric", default="loss", choices=["loss", "first_token_loss"])
    parser.add_argument("--title", default="Empirical risk on clean validation data", help="Plot title; include model, attack and dataset")
    parser.add_argument("--output", required=True, help="Output image path (e.g. empirical_risk.png)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    plot_empirical_risk([parse_run_arg(r) for r in args.run], args.dataset, args.metric, args.title, args.output)


if __name__ == "__main__":
    main()
