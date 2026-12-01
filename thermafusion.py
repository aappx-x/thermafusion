"""Train, benchmark and predict with ThermaFusion."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch import nn

from data import CLASSES, SCENARIOS, degrade, frame_splits, quality, read_crop
from model import Encoder, encode, fuse, head, normalize, probabilities, reliability


def features(rows, scenario, encoder, device, seed):
    effects = SCENARIOS[scenario]
    rng = np.random.default_rng(seed)
    output = []
    for modality, mode in enumerate(("RGB", "L")):
        images = [degrade(read_crop(row[modality], mode, row[2]), effects[modality], rng)
                  for row in rows]
        chunks = [encode(encoder, np.stack(images[i:i + 32]), modality == 1, device)
                  for i in range(0, len(images), 32)]
        output.append((np.concatenate(chunks),
                       np.asarray([quality(img, modality == 1) for img in images])))
    return output


def fit_head(network, inputs, labels, epochs, weighted=True):
    x = torch.as_tensor(inputs, dtype=torch.float32)
    y = torch.as_tensor(labels, dtype=torch.long)
    weights = None
    if weighted:
        counts = torch.bincount(y, minlength=len(CLASSES)).float()
        weights = len(y) / (len(CLASSES) * counts)
    loss = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(network.parameters(), lr=0.001)
    network.train()
    for _ in range(epochs):
        for batch in torch.randperm(len(y)).split(64):
            optimizer.zero_grad()
            loss(network(x[batch]), y[batch]).backward()
            optimizer.step()
    network.eval()


def sensor_outputs(heads, matrices, items, passes):
    probs, cues = [], []
    for network, matrix, (_, signal) in zip(heads, matrices, items):
        average, uncertainty = probabilities(network, matrix, passes)
        probs.append(average)
        cues.append(np.column_stack((signal, uncertainty)))
    return probs, cues


def decision_weights(cues, calibration, effects):
    return [reliability(values, center, scale,
                        np.full(len(values), effect != "missing", dtype=float))
            for values, (center, scale), effect in zip(cues, calibration, effects)]


def gate_input(cues, calibration):
    return np.concatenate([(values - center) / scale
                           for values, (center, scale) in zip(cues, calibration)], axis=1)


def fit_gate(network, examples, epochs):
    optimizer = torch.optim.AdamW(network.parameters(), lr=0.001)
    x = torch.from_numpy(np.concatenate([x for x, _, _ in examples]).astype(np.float32))
    p = torch.from_numpy(np.concatenate([p for _, p, _ in examples]))
    y = torch.from_numpy(np.concatenate([y for _, _, y in examples]))
    for _ in range(epochs):
        for batch in torch.randperm(len(y)).split(64):
            optimizer.zero_grad()
            weights = network(x[batch]).softmax(dim=1)
            mixture = (weights[:, :, None] * p[batch]).sum(dim=1)
            nn.functional.nll_loss(mixture.clamp_min(1e-8).log(), y[batch]).backward()
            optimizer.step()
    network.eval()


def train(args, device):
    torch.manual_seed(args.seed)
    fit, val, test = frame_splits(args.dataset, args.seed)
    for name, rows in zip(("train", "validation", "test"), (fit, val, test)):
        counts = np.bincount([row[-1] for row in rows], minlength=len(CLASSES))
        print(f"{name}: {len(rows)} crops, class counts {counts.tolist()}", flush=True)
    encoder = Encoder().to(device)
    fit_items = features(fit, "clean", encoder, device, args.seed)
    state = [(matrix.mean(axis=0), matrix.std(axis=0).clip(1e-3))
             for matrix, _ in fit_items]
    matrices = normalize(fit_items, state)
    heads = [head(x.shape[1]) for x in matrices]
    static = head(sum(x.shape[1] for x in matrices))
    labels = np.array([row[-1] for row in fit])
    for network, x in zip([*heads, static], [*matrices, torch.cat(matrices, dim=1)]):
        fit_head(network, x.numpy(), labels, args.epochs)

    val_items = features(val, "clean", encoder, device, args.seed)
    val_matrices = normalize(val_items, state)
    val_p, val_cues = sensor_outputs(heads, val_matrices, val_items, args.passes)
    calibration = [(cue.mean(axis=0), np.maximum(cue.std(axis=0), [0.01, 0.005, 0.01, 0.0001]))
                   for cue in val_cues]
    val_labels = np.array([row[-1] for row in val])
    examples = [(gate_input(val_cues, calibration), np.stack(val_p, axis=1), val_labels)]
    # Give the learned gate two development corruptions. The other cases are held out.
    for scenario in ("rgb_dark", "thermal_flat"):
        items = features(val, scenario, encoder, device, args.seed + 1)
        p, cues = sensor_outputs(heads, normalize(items, state), items, args.passes)
        examples.append((gate_input(cues, calibration), np.stack(p, axis=1), val_labels))
    gate = head(examples[0][0].shape[1], 2)
    fit_gate(gate, examples, args.epochs)

    args.output.mkdir(parents=True, exist_ok=True)
    torch.save({"heads": [net.state_dict() for net in heads], "passes": args.passes,
                "state": [[torch.from_numpy(v) for v in pair] for pair in state],
                "calibration": [[torch.from_numpy(v) for v in pair] for pair in calibration]},
               args.output / "model.pt")
    labels = np.array([row[-1] for row in test])
    with (args.output / "metrics.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["scenario", "method", "accuracy", "macro_f1", "support", "confusion_matrix"])
        for scenario, effects in SCENARIOS.items():
            torch.manual_seed(args.seed)
            items = features(test, scenario, encoder, device, args.seed)
            matrices = normalize(items, state)
            p, cues = sensor_outputs(heads, matrices, items, args.passes)
            weights = decision_weights(cues, calibration, effects)
            available = [np.full(len(test), effect != "missing", dtype=float) for effect in effects]
            with torch.inference_mode():
                learned = gate(torch.from_numpy(gate_input(cues, calibration)).float()).softmax(1).numpy()
            predictions = {
                "rgb_only": p[0], "thermal_only": p[1],
                "static_features": probabilities(static, torch.cat(matrices, dim=1), 1)[0],
                "equal": fuse(*p, *available),
                "learned_gate": fuse(*p, learned[:, 0] * available[0], learned[:, 1] * available[1]),
                "adaptive": fuse(*p, *weights),
            }
            for method, scores in predictions.items():
                predicted = scores.argmax(axis=1)
                classes = range(len(CLASSES))
                matrix = confusion_matrix(labels, predicted, labels=list(classes))
                writer.writerow([scenario, method, accuracy_score(labels, predicted),
                                 f1_score(labels, predicted, labels=list(classes),
                                          average="macro", zero_division=0),
                                 len(labels), matrix.tolist()])
            file.flush()
            print(f"Scored {scenario}", flush=True)


def predict(args, device):
    if args.rgb is None and args.thermal is None:
        raise ValueError("Supply at least one already cropped image")
    saved = torch.load(args.model, map_location="cpu", weights_only=True)
    state = [[v.numpy() for v in pair] for pair in saved["state"]]
    calibration = [[v.numpy() for v in pair] for pair in saved["calibration"]]
    encoder = Encoder().to(device)
    scores, weights = [], []
    for i, (name, path, mode) in enumerate(zip(("RGB", "Thermal"), (args.rgb, args.thermal), ("RGB", "L"))):
        if path is None:
            scores.append(np.zeros((1, len(CLASSES))))
            weights.append(np.zeros(1))
            print(f"{name}: missing")
            continue
        image = read_crop(path, mode)
        matrix = encode(encoder, image[None], i == 1, device)
        signal = np.asarray([quality(image, i == 1)])
        x = normalize([(matrix, signal)], [state[i]])[0]
        network = head(x.shape[1])
        network.load_state_dict(saved["heads"][i])
        torch.manual_seed(42 + i)
        (p,), (cue,) = sensor_outputs([network], [x], [(matrix, signal)], saved["passes"])
        weight = reliability(cue, *calibration[i], np.ones(1))
        print(f"{name}: {CLASSES[p.argmax()]} (reliability {weight[0]:.3f})")
        scores.append(p)
        weights.append(weight)
    result = fuse(*scores, *weights)[0]
    for name, score in sorted(zip(CLASSES, result), key=lambda pair: -pair[1]):
        print(f"{name:20} {score:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train")
    train_parser.add_argument("dataset", type=Path)
    train_parser.add_argument("--output", type=Path, default=Path("runs/default"))
    train_parser.add_argument("--epochs", type=int, default=20)
    train_parser.add_argument("--passes", type=int, default=12)
    train_parser.add_argument("--seed", type=int, default=42)
    predict_parser = commands.add_parser("predict")
    predict_parser.add_argument("model", type=Path)
    predict_parser.add_argument("--rgb", type=Path)
    predict_parser.add_argument("--thermal", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if args.command == "train":
        if args.epochs < 1 or args.passes < 2:
            parser.error("Training needs at least one epoch and two dropout passes")
        train(args, device)
    else:
        if args.rgb is None and args.thermal is None:
            parser.error("Predict needs --rgb, --thermal, or both")
        predict(args, device)


if __name__ == "__main__":
    main()
