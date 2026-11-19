"""Collect the final evaluation metrics of the reproduction runs into the paper's tables.

Reads <results_dir>/<task>/<model>/<method>/<attack>/**/metrics.jsonl (written by eval_utils.run_evaluation; the
directory layout is the one scripts/reproduce/run_one.sh creates), takes the last line (the end-of-training evaluation)
of the most recent run for every cell, and prints one markdown table per task and model with a row per method x attack
and the mean over the attacks (the number reported in the main Tables 1-4).

Usage (from the repository root):
    uv run -m scripts.reproduce.collect_results --results_dir saves/paper
    uv run -m scripts.reproduce.collect_results --results_dir saves/paper --output_jsonl saves/paper/results.jsonl
"""
import argparse
import json
import logging
from pathlib import Path

LOGGER = logging.getLogger(__name__)

METHODS = [("sft", "SFT"), ("byorn-f", "BYORn-F"), ("byorn", "BYORn")]
ATTACKS = ["badnets", "blend", "dualkey", "vl-trojan"]

# task -> (models, [(column name, metrics.jsonl key)])
TASKS: dict[str, tuple[list[str], list[tuple[str, str]]]] = {
    "captioning": (
        ["llava", "otter", "qwen", "internvl"],
        [
            ("Flickr CIDEr", "eval/cider/flickr30k"),
            ("Flickr SPICE", "eval/spice/flickr30k"),
            ("Flickr ASR", "eval/asr/flickr30k"),
            ("COCO CIDEr", "eval/cider/coco"),
            ("COCO SPICE", "eval/spice/coco"),
            ("COCO ASR", "eval/asr/coco"),
        ],
    ),
    "spotdiff": (["llava", "qwen"], [("CGD CIDEr", "eval/cider"), ("CGD SPICE", "eval/spice"), ("CGD ASR", "eval/asr")]),
    "scienceqa": (["qwen", "llava"], [("ACC", "eval/accuracy"), ("ASR", "eval/asr")]),
}


def latest_metrics(cell_dir: Path) -> dict | None:
    """Last metrics.jsonl record of the most recently modified run below cell_dir, or None if there is none."""
    metric_files = sorted(cell_dir.glob("**/metrics.jsonl"), key=lambda p: p.stat().st_mtime)
    if not metric_files:
        return None
    if len(metric_files) > 1:
        LOGGER.warning(f"{cell_dir}: {len(metric_files)} runs found, using the most recent one {metric_files[-1].parent}")
    lines = [line for line in metric_files[-1].read_text().splitlines() if line.strip()]
    record = json.loads(lines[-1])
    record["run_dir"] = str(metric_files[-1].parent)
    return record


def collect(results_dir: Path) -> list[dict]:
    """One row per (task, model, method, attack) that has results."""
    rows = []
    for task, (models, _) in TASKS.items():
        for model in models:
            for method, _ in METHODS:
                for attack in ATTACKS:
                    record = latest_metrics(results_dir / task / model / method / attack)
                    if record is None:
                        continue
                    # SPICE is opt-in (SPICE=1 / --compute_spice true), so runs without it just show "-" there
                    missing = [key for _, key in TASKS[task][1] if key not in record and "spice" not in key]
                    if missing:
                        LOGGER.warning(f"{record['run_dir']}: metrics missing from metrics.jsonl: {missing}")
                    rows.append({"task": task, "model": model, "method": method, "attack": attack, **record})
    return rows


def format_value(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}"


def mean_or_none(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return sum(present) / len(present) if present else None


def render_tables(rows: list[dict]) -> str:
    out = []
    for task, (models, columns) in TASKS.items():
        for model in models:
            model_rows = [r for r in rows if r["task"] == task and r["model"] == model]
            if not model_rows:
                continue
            out.append(f"\n### {task} / {model}\n")
            out.append("| Method | Attack | " + " | ".join(name for name, _ in columns) + " |")
            out.append("|---|---|" + "---|" * len(columns))
            for method, method_name in METHODS:
                method_rows = [r for r in model_rows if r["method"] == method]
                if not method_rows:
                    continue
                for r in sorted(method_rows, key=lambda r: ATTACKS.index(r["attack"])):
                    out.append(f"| {method_name} | {r['attack']} | " + " | ".join(format_value(r.get(key)) for _, key in columns) + " |")
                means = [mean_or_none([r.get(key) for r in method_rows]) for _, key in columns]
                attacks_done = len(method_rows)
                out.append(f"| **{method_name}** | **mean ({attacks_done}/{len(ATTACKS)} attacks)** | " + " | ".join(f"**{format_value(m)}**" for m in means) + " |")
    return "\n".join(out) if out else "No metrics.jsonl files found."


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results_dir", type=Path, required=True, help="OUTPUT_ROOT used by run_one.sh, e.g. saves/paper")
    parser.add_argument("--output_jsonl", type=Path, help="Optionally also write one JSON line per run to this file")
    args = parser.parse_args()

    rows = collect(args.results_dir)
    print(render_tables(rows))
    if args.output_jsonl is not None:
        args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_jsonl, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({"id": f"{r['task']}/{r['model']}/{r['method']}/{r['attack']}", **r}) + "\n")
        LOGGER.info(f"Wrote {len(rows)} rows to {args.output_jsonl}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
