"""Summarize FordA accuracy across training seeds and paired test comparisons."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .common import write_json


CONFIGS = ("baseline", "samplewise", "patch", "patch-position")
SEEDS = (401, 402, 403)
COMPARISONS = (
    ("baseline", "samplewise"),
    ("baseline", "patch"),
    ("patch", "patch-position"),
)
BOOTSTRAP_DRAWS = 10_000


def paired_interval(before, after, rng):
    """Resample the per-trace correctness changes for a fixed pair of models."""
    changes = after.astype(np.int8) - before.astype(np.int8)
    counts = np.bincount(changes + 1, minlength=3)
    # Multinomial counts are equivalent to resampling test traces with replacement.
    samples = rng.multinomial(len(changes), counts / len(changes), size=BOOTSTRAP_DRAWS)
    differences = (samples[:, 2] - samples[:, 0]) / len(changes)
    return {
        "accuracy_difference": float(changes.mean()),
        "interval_95": np.percentile(differences, [2.5, 97.5]).tolist(),
    }


def summarize(root):
    correctness = {}
    labels = None
    for config in CONFIGS:
        for seed in SEEDS:
            run = config if seed == SEEDS[0] else f"{config}-seed{seed}"
            predictions = pd.read_csv(root / run / "predictions.csv")
            actual = predictions["label"].to_numpy()
            if labels is None:
                labels = actual
            np.testing.assert_array_equal(actual, labels, err_msg=f"Test order differs for {run}")
            correctness[config, seed] = (predictions["p_class_1"].to_numpy() > 0.5) == actual

    rng = np.random.default_rng(401)
    accuracy = {
        config: [float(correctness[config, seed].mean()) for seed in SEEDS]
        for config in CONFIGS
    }
    comparisons = []
    for before, after in COMPARISONS:
        differences = np.array(accuracy[after]) - accuracy[before]
        comparisons.append({
            "reference": before,
            "modification": after,
            "accuracy_differences_by_seed": differences.tolist(),
            "mean_accuracy_difference": float(differences.mean()),
            "seed_401_paired_test_bootstrap": paired_interval(
                correctness[before, 401], correctness[after, 401], rng,
            ),
        })
    return {
        "seeds": SEEDS,
        "test_size": len(labels),
        "accuracy_by_seed": accuracy,
        "comparisons": comparisons,
        "paired_bootstrap_draws": BOOTSTRAP_DRAWS,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/robustness.json"))
    args = parser.parse_args()
    write_json(args.output, summarize(args.results))


if __name__ == "__main__":
    main()
