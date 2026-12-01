"""Render plots and paired sequence-bootstrap summaries from saved results."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def axis_style(ax, ylabel):
    ax.set_ylabel(ylabel)
    ax.grid(alpha=.25)


def save(fig, output, name):
    fig.tight_layout()
    fig.savefig(output / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def macro(matrix):
    denom = matrix.sum(0) + matrix.sum(1)
    return np.divide(2 * matrix.diagonal(), denom, out=np.zeros(4), where=denom > 0).mean()


def bootstrap(rows, rng):
    groups = sorted({row["frame"].rsplit("_frame", 1)[0] for row in rows})
    matrices = np.zeros((len(groups), 2, 4, 4), dtype=int)
    for row in rows:
        g = groups.index(row["frame"].rsplit("_frame", 1)[0])
        target = int(row["target"])
        matrices[g, 0, target, int(row["prediction"])] += 1
        matrices[g, 1, target, int(row["equal_prediction"])] += 1
    differences = []
    for _ in range(2000):
        pair = matrices[rng.integers(len(groups), size=len(groups))].sum(0)
        differences.append(macro(pair[0]) - macro(pair[1]))
    return {"test_sequences": len(groups), "bootstrap_95_percent": np.quantile(differences, [.025, .975]).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, default=Path("plots"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results = json.loads((args.run / "results.json").read_text())
    with (args.run / "diagnostics.csv").open(newline="") as file:
        diagnostics = list(csv.DictReader(file))
    by_key = {(r["scenario"], r["level"], r["method"]): r for r in results}
    examples = list(dict.fromkeys((r["scenario"], r["level"]) for r in results
                                  if r["level"] in (0, 3) and "macro_f1" in r
                                  and "unavailable" not in r["scenario"]))
    labels = [name.replace("_", " ") for name, _ in examples]
    methods = ("equal", "fixed", "learned_gate", "original_adaptive", "refined_adaptive")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for method in methods:
        ax.plot(labels, [by_key[name, level, method]["macro_f1"] for name, level in examples],
                marker="o", label=method.replace("_", " "))
    ax.tick_params(axis="x", labelrotation=35)
    axis_style(ax, "Macro-F1")
    ax.legend(ncol=3)
    save(fig, args.output, "fusion_comparison")

    families = sorted({r["scenario"] for r in results if r["level"] == 1})
    if families:
        fig, axes = plt.subplots(2, 4, figsize=(12, 6), sharex=True, sharey=True)
        for name, ax in zip(families, axes.flat):
            for method in ("equal", "learned_gate", "refined_adaptive"):
                ax.plot(range(1, 4), [by_key[name, n, method]["macro_f1"] for n in range(1, 4)],
                        marker="o", label=method.replace("_", " "))
            ax.set(title=name.replace("_", " "), xlabel="Severity", xticks=(1, 2, 3))
            axis_style(ax, "Macro-F1")
        for ax in list(axes.flat)[len(families):]:
            ax.axis("off")
        fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="lower right")
        save(fig, args.output, "severity")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, methods in zip(axes, (("thermal_cnn", "thermal_haar", "refined_no_haar", "refined_adaptive"),
                                  ("quality_only", "uncertainty_only", "combined_unweighted_prior",
                                   "refined_adaptive"))):
        for method in methods:
            ax.plot(labels, [by_key[name, level, method]["macro_f1"] for name, level in examples],
                    marker="o", label=method.replace("_", " "))
        ax.tick_params(axis="x", labelrotation=50)
        axis_style(ax, "Macro-F1")
        ax.legend(fontsize=8)
    save(fig, args.output, "ablations")

    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
    groups = [[row for row in diagnostics if (row["scenario"], int(row["level"])) == case]
              for case in examples]
    for ax, suffix in zip(axes[0], ("reliability", "weight")):
        for sensor in ("rgb", "thermal"):
            ax.plot(labels, [np.mean([float(row[f"{sensor}_{suffix}"]) for row in subset])
                             for subset in groups], marker="o", label=sensor.upper())
        ax.tick_params(axis="x", labelrotation=45)
        axis_style(ax, f"Mean {suffix}")
        ax.legend()
    comparisons = (("clean", 0), ("rgb_defocus", 3), ("simultaneous", 3))
    for case in comparisons:
        subset = [row for row in diagnostics if (row["scenario"], int(row["level"])) == case]
        correct = np.array([r["prediction"] == r["target"] for r in subset])
        confidence = np.array([float(r["confidence"]) for r in subset])
        bins = np.minimum((confidence * 10).astype(int), 9)
        axes[1, 0].plot([confidence[bins == i].mean() for i in np.unique(bins)],
                        [correct[bins == i].mean() for i in np.unique(bins)],
                        marker="o", label=case[0].replace("_", " "))
        confidence = np.array([max(float(r["rgb_reliability"]), float(r["thermal_reliability"]))
                               for r in subset])
        order = np.argsort(-confidence)
        risks = np.cumsum(correct[order]) / np.arange(1, len(order) + 1)
        ends = np.r_[np.flatnonzero(np.diff(confidence[order])) + 1, len(order)]
        axes[1, 1].plot(ends / len(order), risks[ends-1], label=case[0].replace("_", " "))
    axes[1, 0].plot([0, 1], [0, 1], ":", color="0.5")
    axes[1, 0].set_xlabel("Confidence")
    axes[1, 1].set_xlabel("Coverage")
    for ax in axes[1]:
        axis_style(ax, "Accuracy")
        ax.legend()
    save(fig, args.output, "reliability_and_calibration")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for ax, case in zip(axes, comparisons[:2]):
        cm = np.array(by_key[*case, "refined_adaptive"]["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        for i, j in np.ndindex(cm.shape):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max()/2 else "black")
        classes = ("Extinguisher", "Backpack", "Hand drill", "Survivor")
        ax.set(title=case[0].replace("_", " "), xlabel="Predicted", ylabel="Target",
               xticks=range(4), yticks=range(4), xticklabels=classes, yticklabels=classes)
        ax.tick_params(axis="x", labelrotation=45)
    fig.savefig(args.output / "confusion_matrices.png", dpi=150)
    plt.close(fig)

    rng = np.random.default_rng(42)
    summary = {name: bootstrap([r for r in diagnostics
                                if (r["scenario"], int(r["level"])) == (name, level)], rng)
               for name, level in comparisons}
    (args.output / "bootstrap.json").write_text(json.dumps(summary, indent=2))
    if (args.run / "latency.json").exists():
        data = json.loads((args.run / "latency.json").read_text())["median_latency_ms"]
        names = ("extraction", "classification_and_uncertainty", "fusion", "total")
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.barh(("Extraction", "Classification + MC", "Fusion", "End to end"), [data[n] for n in names])
        ax.set_xlabel("Median milliseconds per paired crop")
        save(fig, args.output, "latency")


if __name__ == "__main__":
    main()
