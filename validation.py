"""Controlled PST900 fusion experiments using the existing ThermaFusion models."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from data import CLASSES, LEVELS, frame_splits, frames, prepare
from model import (REFINED_CUES, Encoder, combine, encode, head, normalize,
                   sample_logits, statistics, weights)
from thermafusion import fit_gate, fit_head, gate_input

FAMILIES = {
    "rgb_dark": (0, "dark"), "rgb_gaussian_noise": (0, "noise"),
    "rgb_defocus": (0, "blur"), "rgb_motion": (0, "motion"),
    "thermal_contrast": (1, "flat"), "thermal_gaussian_noise": (1, "noise"),
    "thermal_stripes": (1, "stripes"),
}
GRID = np.linspace(0.1, 0.9, 17)
BASE_CUES = (0, 1, 2, 3)


def raw_crops(rows, sensor):
    mode = ("RGB", "L")[sensor]
    images = []
    previous = None
    for row in rows:
        if row[sensor] != previous:
            with Image.open(row[sensor]) as source:
                image = source.convert(mode)
            previous = row[sensor]
        images.append(np.asarray(image.crop(row[2]), dtype=np.uint8))
    return images


def features(raw, sensor, effect, level, seed, encoder, device, cache):
    key = f"{sensor}-{effect}-{level}-{seed}.npz"
    target = cache / key
    if target.exists():
        with np.load(target) as saved:
            return saved["features"], saved["quality"]
    images, cues = prepare(raw, sensor, effect, level, seed)
    matrix = np.concatenate([encode(encoder, images[i:i+32], sensor == 1, device)
                             for i in range(0, len(images), 32)])
    cache.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(".tmp.npz")
    np.savez_compressed(temp, features=matrix, quality=cues)
    temp.replace(target)
    return matrix, cues


def temperature(draws, labels):
    targets = torch.as_tensor(labels)
    grid = np.geomspace(0.5, 4, 25)
    losses = []
    for temp in grid:
        scores = (draws / temp).softmax(dim=-1).mean(0)
        losses.append(-scores[torch.arange(len(labels)), targets].clamp_min(1e-8).log().mean().item())
    return float(grid[np.argmin(losses)])


def reference(cues):
    floor = np.array([0.01, 0.005, 0.01, 0.0001, 0.001, 0.01, 0.01])
    return cues.mean(0), np.maximum(cues.std(0), floor)


def nll(probabilities, labels):
    return -np.log(probabilities[np.arange(len(labels)), labels].clip(1e-8)).mean()


def choose_prior(examples, adaptive):
    return float(min(GRID, key=lambda alpha: np.mean([
        nll(combine(p, r if adaptive else a, (alpha, 1-alpha))[0], y)
        for p, r, a, y in examples
    ])))


def report(scores, labels, accepted):
    predicted = scores.argmax(1)
    valid = scores.sum(1) > 0
    if valid.any() and not valid.all():
        raise ValueError("Ordinary metrics expect a complete scenario or no predictions")
    p, r, f, count = precision_recall_fscore_support(
        labels, predicted, labels=np.arange(len(CLASSES)), zero_division=0)
    coverage = float(accepted.mean())
    summary = {"coverage": coverage, "rejected_fraction": 1 - coverage,
               "selective_accuracy": float((predicted[accepted] == labels[accepted]).mean()) if accepted.any() else None}
    if not valid.any():
        return summary
    confidence = scores.max(1)
    correct = predicted == labels
    bins = np.minimum((confidence * 10).astype(int), 9)
    ece = sum((bins == i).mean() * abs(correct[bins == i].mean() - confidence[bins == i].mean())
              for i in np.unique(bins))
    summary.update(accuracy=float(correct.mean()), macro_f1=float(f.mean()),
                   balanced_accuracy=float(r[count > 0].mean()), ece=float(ece),
                   brier=float(((scores - np.eye(len(CLASSES))[labels]) ** 2).sum(1).mean()),
                   confusion_matrix=confusion_matrix(labels, predicted, labels=np.arange(len(CLASSES))).tolist(),
                   per_class=dict(zip(CLASSES, np.stack((p, r, f, count), axis=1).tolist())))
    return summary


def fit_classifier(x, labels, epochs, seed):
    torch.manual_seed(seed)
    net = head(x.shape[1])
    fit_head(net, x.numpy(), labels, epochs)
    return net


def evaluate_heads(nets, x, data, temperatures, passes, seed):
    samples = [sample_logits(net, value, passes, seed + i)
               for i, (net, value) in enumerate(zip(nets[:2], x))]
    base = [statistics(*pair) for pair in samples]
    refined = [statistics(*pair, temp) for pair, temp in zip(samples, temperatures[:2])]
    rgb_thermal = np.stack([p for p, _ in refined], axis=1)
    base_p = np.stack([p for p, _ in base], axis=1)
    base_cues = [np.column_stack((q, u)) for (_, q), (_, u) in zip(data, base)]
    cues = [np.column_stack((q, u)) for (_, q), (_, u) in zip(data, refined)]
    thermal_draws = sample_logits(nets[2], x[1][:, :-6], passes, seed+1)
    thermal_p, thermal_u = statistics(*thermal_draws, temperatures[2])
    thermal_cue = np.column_stack((data[1][1], thermal_u))
    with torch.inference_mode():
        static = nets[3](torch.cat(x, 1)).softmax(1).numpy()
    return rgb_thermal, cues, base_p, base_cues, thermal_p, thermal_cue, static


def audit_split(partitions, root):
    def group(path):
        return path.stem.rsplit("_frame", 1)[0]

    official = {split: frames(root, split) for split in ("train", "test")}
    if {group(p) for p in official["train"]} & {group(p) for p in official["test"]}:
        raise ValueError("A sequence appears in both official partitions")
    groups = [{group(row[0]) for row in rows} for rows in partitions]
    if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
        raise ValueError("A sequence crosses experimental partitions")
    return {name: {"crops": len(rows), "groups": sorted(group_set),
                   "frames": sorted({row[0].name for row in rows})}
            for name, rows, group_set in zip(("fit", "validation", "test"), partitions, groups)}


def dataset_key(rows):
    digester = hashlib.sha256()
    for rgb, thermal, box, target in rows:
        identity = [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in (rgb, thermal)]
        digester.update(repr((identity, box, target)).encode())
    return digester.hexdigest()[:16]


def scenarios(expanded):
    yield "clean", (None, None), 0, "clean"
    for name, (sensor, effect) in FAMILIES.items():
        effects = (effect, None) if sensor == 0 else (None, effect)
        exposure = "development_family" if effect in ("dark", "flat") else "held_out_family"
        for level in ((1, 2, 3) if expanded else (3,)):
            yield name, effects, level, exposure
    yield "simultaneous", ("dark", "stripes"), 3, "mixed"
    yield "rgb_unavailable", ("missing", None), 0, "held_out_family"
    yield "thermal_unavailable", (None, "missing"), 0, "held_out_family"
    yield "both_unavailable", ("missing", "missing"), 0, "held_out_family"


def run(args):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    partitions = frame_splits(args.dataset, args.seed)
    split = audit_split(partitions, args.dataset)
    encoder = Encoder().to(device)

    def load(rows):
        return [raw_crops(rows, sensor) for sensor in range(2)], args.cache / dataset_key(rows) / device

    def get(raw, cache, effects, level, seed):
        return [features(raw[i], i, effect, level if effect else 0, seed, encoder, device, cache)
                for i, effect in enumerate(effects)]

    fit, val, test = partitions
    raw, cache = load(fit)
    train = get(raw, cache, (None, None), 0, args.seed)
    del raw
    y_fit = np.array([row[-1] for row in fit])
    state = [(matrix.mean(0), matrix.std(0).clip(1e-3)) for matrix, _ in train]
    x = normalize(train, state)
    nets = [fit_classifier(matrix, y_fit, args.epochs, args.seed + offset)
            for matrix, offset in zip([*x, x[1][:, :-6], torch.cat(x, 1)], (0, 1, 1, 2))]

    raw, cache = load(val)
    y_val = np.array([row[-1] for row in val])
    clean = get(raw, cache, (None, None), 0, args.seed)
    x = normalize(clean, state)
    temps = [temperature(sample_logits(net, matrix, args.passes, args.seed+i)[0], y_val)
             for net, matrix, i in zip(nets, [*x, x[1][:, :-6]], (0, 1, 1))]
    clean_pred = evaluate_heads(nets, x, clean, temps, args.passes, args.seed)
    refs = [reference(c) for c in clean_pred[1]]
    base_refs = [reference(c) for c in clean_pred[3]]
    no_haar_refs = [refs[0], reference(clean_pred[5])]
    development = [clean_pred]
    for effects in (("dark", None), (None, "flat")):
        data = get(raw, cache, effects, 3, args.seed)
        development.append(evaluate_heads(nets, normalize(data, state), data, temps, args.passes, args.seed))
    del raw
    available = np.ones((len(val), 2))
    aggregation = min(("max", "mean"), key=lambda mode: np.mean([
        nll(combine(p, weights(c, refs, available, REFINED_CUES, mode))[0], y_val)
        for p, c, *_ in development
    ]))
    examples = [(p, weights(c, refs, available, REFINED_CUES, aggregation), available, y_val)
                for p, c, *_ in development]
    fixed = choose_prior(examples, False)
    prior = choose_prior(examples, True)
    no_haar_prior = choose_prior([
        (np.stack((p[:, 0], thermal_p), 1),
         weights([c[0], thermal_cue], no_haar_refs, available, REFINED_CUES, aggregation), available, y_val)
        for p, c, _, _, thermal_p, thermal_cue, _ in development
    ], True)
    threshold = float(np.quantile(np.concatenate([r.max(1) for _, r, _, _ in examples]), 0.10))
    gate_examples = [(gate_input([c[:, :4] for c in base_c], [(a[:4], b[:4]) for a, b in base_refs]),
                      base_p, y_val)
                     for _, _, base_p, base_c, *_ in development]
    torch.manual_seed(args.seed)
    gate = head(8, 2)
    fit_gate(gate, gate_examples, args.epochs)
    metadata = {"seed": args.seed, "epochs": args.epochs, "passes": args.passes,
                "device": device, "temperatures": temps, "fixed_rgb_prior": fixed,
                "adaptive_rgb_prior": prior, "no_haar_rgb_prior": no_haar_prior,
                "aggregation": aggregation, "warning_threshold": threshold,
                "split": split, "corruption_levels": LEVELS,
                "parameter_counts": {"frozen_encoder": sum(p.numel() for p in encoder.parameters()),
                                     **{name: sum(p.numel() for p in net.parameters())
                                        for name, net in zip(("rgb", "thermal_haar", "thermal_cnn",
                                                              "static", "gate"), [*nets, gate])}}}
    torch.save({"heads": [net.state_dict() for net in nets[:2]], "passes": args.passes,
                "state": [[torch.from_numpy(v) for v in pair] for pair in state],
                "calibration": [[torch.from_numpy(v) for v in pair] for pair in refs],
                "temperature": temps[:2], "prior": prior, "fixed_prior": fixed, "threshold": threshold,
                "aggregation": aggregation, "seed": args.seed}, output / "refined.pt")

    raw, cache = load(test)
    y_test = np.array([row[-1] for row in test])
    results, diagnostics = [], []
    for scenario, effects, level, exposure in scenarios(args.expanded):
        data = get(raw, cache, effects, level, args.seed)
        available = np.broadcast_to([effect != "missing" for effect in effects], (len(test), 2))
        p, cues, base, base_cues, no_haar, thermal_cue, static = evaluate_heads(
            nets, normalize(data, state), data, temps, args.passes, args.seed)
        refined = weights(cues, refs, available, REFINED_CUES, aggregation)
        adaptive, norm = combine(p, refined, (prior, 1-prior))
        active = available.any(1)
        accepted = active & (refined.max(1) >= threshold)
        with torch.inference_mode():
            inputs = gate_input([c[:, :4] for c in base_cues], [(a[:4], b[:4]) for a, b in base_refs])
            learned = gate(torch.from_numpy(inputs).float()).softmax(1).numpy()
        methods = {
            "rgb_only": p[:, 0] * available[:, :1],
            "thermal_cnn": no_haar * available[:, 1:],
            "thermal_haar": p[:, 1] * available[:, 1:],
            "static": static * active[:, None],
            "equal": combine(p, available)[0],
            "fixed": combine(p, available, (fixed, 1-fixed))[0],
            "learned_gate": combine(base, learned * available)[0],
            "original_adaptive": combine(base, weights(base_cues, base_refs, available, BASE_CUES))[0],
            "prior_only": combine(base, weights(base_cues, base_refs, available, BASE_CUES), (prior, 1-prior))[0],
            "refined_adaptive": adaptive,
            "uncalibrated_refined": combine(base, weights(base_cues, base_refs, available, REFINED_CUES, aggregation),
                                           (prior, 1-prior))[0],
            "refined_no_haar": combine(np.stack((p[:, 0], no_haar), axis=1),
                                      weights([cues[0], thermal_cue], no_haar_refs, available, REFINED_CUES, aggregation),
                                      (no_haar_prior, 1-no_haar_prior))[0],
        }
        variants = {"quality_only": (0, 1), "uncertainty_only": (4, 5),
                    "confidence_only": (5,), "entropy_only": (2,), "variance_only": (3,),
                    "mi_only": (4,), "combined_unweighted_prior": REFINED_CUES}
        for method, indexes in variants.items():
            alpha = 0.5 if method == "combined_unweighted_prior" else prior
            methods[method] = combine(p, weights(cues, refs, available, indexes, aggregation),
                                      (alpha, 1-alpha))[0]
        for method, scores in methods.items():
            valid = scores.sum(1) > 0
            np.testing.assert_allclose(scores.sum(1), valid.astype(float), atol=1e-6)
            selected = accepted if method == "refined_adaptive" else valid
            results.append({"scenario": scenario, "level": level, "exposure": exposure,
                            "method": method, "support": len(test), **report(scores, y_test, selected)})
        for index, row in enumerate(test):
            diagnostics.append((scenario, level, row[0].name, int(y_test[index]),
                                *refined[index], *norm[index], bool(accepted[index]),
                                int(adaptive[index].argmax()) if active[index] else -1,
                                float(adaptive[index].max()), int(methods["equal"][index].argmax())))
        print(f"Scored {scenario} level {level}", flush=True)

    metadata["total_seconds"] = time.perf_counter() - start
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    (output / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    keys = ["scenario", "level", "exposure", "method", "support", "accuracy", "macro_f1",
            "balanced_accuracy", "ece", "brier", "coverage", "rejected_fraction", "selective_accuracy"]
    with (output / "metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, keys, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    with (output / "diagnostics.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("scenario", "level", "frame", "target", "rgb_reliability", "thermal_reliability",
                         "rgb_weight", "thermal_weight", "accepted", "prediction", "confidence", "equal_prediction"))
        writer.writerows(diagnostics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/refined"))
    parser.add_argument("--cache", type=Path, default=Path("runs/features-v1"))
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--passes", type=int, default=12)
    parser.add_argument("--expanded", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.passes < 2:
        parser.error("Expected positive epochs and at least two dropout passes")
    run(args)


if __name__ == "__main__":
    main()
