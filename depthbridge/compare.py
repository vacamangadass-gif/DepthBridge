"""Compare paired continued-pretraining runs at common token and time budgets."""

import argparse
from bisect import bisect_left
import json
import math
from pathlib import Path


def load_run(directory, architecture):
    config = json.loads((directory / "run.json").read_text())
    if config.pop("arch") != architecture:
        raise ValueError(f"{directory} is not a {architecture} run")
    # Paths can differ between verified copies of a run. Compare their hashes below.
    config.pop("data")
    config.pop("model")
    metrics = [
        json.loads(line)
        for line in (directory / "metrics.jsonl").read_text().splitlines()
        if line.strip()
    ]
    points = [point for point in metrics if point["event"] == "eval"]
    if not points or points[0]["effective_tokens"] or points[0]["train_seconds"]:
        raise ValueError(f"{directory} has no initial evaluation")
    for metric in ("effective_tokens", "train_seconds"):
        if any(b[metric] <= a[metric] for a, b in zip(points, points[1:])):
            raise ValueError(f"{directory} has a non-increasing {metric} curve")
    for point in points:
        if not all(math.isfinite(point[name]) for name in ("math_nll", "general_nll")):
            raise ValueError(f"{directory} contains non-finite holdout NLL")
    return config, points


def at_budget(points, key, budget):
    index = bisect_left([point[key] for point in points], budget)
    right = points[index]
    left = right if right[key] == budget else points[index - 1]
    weight = 0.0 if left is right else (budget - left[key]) / (right[key] - left[key])
    return {
        "math_nll": left["math_nll"] + weight * (right["math_nll"] - left["math_nll"]),
        "general_nll": left["general_nll"]
        + weight * (right["general_nll"] - left["general_nll"]),
        "evaluation_bracket": [left[key], right[key]],
    }


def compare_at(baseline, dca, key):
    budget = min(baseline[-1][key], dca[-1][key])
    first, second = at_budget(baseline, key, budget), at_budget(dca, key, budget)
    return {
        key: budget,
        "baseline": first,
        "dca": second,
        "dca_minus_baseline": {
            metric: second[metric] - first[metric]
            for metric in ("math_nll", "general_nll")
        },
    }


def compare(baseline_dir, dca_dir):
    base_config, baseline = load_run(baseline_dir, "baseline")
    dca_config, dca = load_run(dca_dir, "dca")
    if base_config != dca_config:
        differences = sorted(
            key
            for key in base_config.keys() | dca_config.keys()
            if base_config.get(key) != dca_config.get(key)
        )
        raise ValueError(f"Incompatible paired settings: {', '.join(differences)}")
    for key in ("validation_math_tokens", "validation_general_tokens"):
        if len({point[key] for point in baseline + dca}) != 1:
            raise ValueError(f"Paired evaluations used different {key}")
    return {
        "seed": base_config["seed"],
        "zero_step": {"baseline": baseline[0], "dca": dca[0]},
        "final": {"baseline": baseline[-1], "dca": dca[-1]},
        "same_tokens": compare_at(baseline, dca, "effective_tokens"),
        "same_training_time": compare_at(baseline, dca, "train_seconds"),
        "interpolation": "Linear between the reported evaluation brackets",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--dca", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.baseline, args.dca), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
