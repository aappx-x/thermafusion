"""Inspect predictions, reliability and timing for one or two aligned object crops."""
import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image

from data import CLASSES, prepare
from model import (REFINED_CUES, Encoder, combine, encode, haar_bands, head, normalize,
                   sample_logits, statistics, weights)


class Predictor:
    def __init__(self, checkpoint, device):
        self.device = device
        self.checkpoint = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.encoder = Encoder().to(device)
        self.state = [[v.numpy() for v in pair] for pair in self.checkpoint["state"]]
        self.reference = [[v.numpy() for v in pair] for pair in self.checkpoint["calibration"]]
        self.heads = [head(len(pair[0])) for pair in self.state]
        for network, state in zip(self.heads, self.checkpoint["heads"]):
            network.load_state_dict(state)
            network.eval()

    def sync(self):
        if self.device == "mps":
            torch.mps.synchronize()
        elif self.device == "cuda":
            torch.cuda.synchronize()

    def predict(self, paths, effects=(None, None), level=0, seed=42, show_bands=False):
        available = np.array([[path is not None and effects[i] != "missing"
                               for i, path in enumerate(paths)]])
        if not available.any():
            return {"status": "no_input", "probabilities": None, "sensors": [None, None],
                    "reliability": [0.0, 0.0], "weights": [0.0, 0.0]}
        self.sync()
        start = perf_counter()
        features = {}
        bands = None
        for i, path in enumerate(paths):
            if not available[0, i]:
                continue
            with Image.open(path) as image:
                raw = np.asarray(image.convert(("RGB", "L")[i]))
            severity = level if isinstance(level, int) else level[i]
            images, cues = prepare([raw], i, effects[i], severity, seed)
            if i == 1 and show_bands:
                bands = haar_bands(images[0])
            matrix = encode(self.encoder, images, i == 1, self.device)
            features[i] = (normalize([(matrix, cues)], [self.state[i]])[0], cues)
        self.sync()
        extracted = perf_counter()
        scores = np.zeros((1, 2, len(CLASSES)))
        absolute = np.zeros((1, 2))
        details = [None, None]
        for i, (matrix, quality_cues) in features.items():
            draws = sample_logits(self.heads[i], matrix, self.checkpoint["passes"],
                                  self.checkpoint["seed"] + i)
            p, uncertainty = statistics(*draws, self.checkpoint["temperature"][i])
            scores[:, i] = p
            values = np.column_stack((quality_cues, uncertainty))
            absolute[:, i] = weights([values], [self.reference[i]], np.ones((1, 1)),
                                     REFINED_CUES, self.checkpoint["aggregation"])[:, 0]
            details[i] = {"probabilities": dict(zip(CLASSES, p[0].tolist())),
                          "quality": quality_cues[0].tolist(),
                          **dict(zip(("entropy", "variance", "mutual_information", "one_minus_confidence",
                                      "expected_entropy"), uncertainty[0].tolist()))}
        classified = perf_counter()
        prior = self.checkpoint["prior"]
        fused, influence = combine(scores, absolute, (prior, 1-prior))
        fixed = self.checkpoint.get("fixed_prior", 0.5)
        fixed_scores, _ = combine(scores, available, (fixed, 1-fixed))
        finished = perf_counter()
        return {"status": "low_reliability" if absolute.max() < self.checkpoint["threshold"] else "ok",
                "probabilities": dict(zip(CLASSES, fused[0].tolist())),
                "fixed_probabilities": dict(zip(CLASSES, fixed_scores[0].tolist())),
                **({"thermal_bands": bands} if show_bands else {}),
                "sensors": details, "reliability": absolute[0].tolist(), "weights": influence[0].tolist(),
                "latency_ms": {"extraction": 1000*(extracted-start),
                               "classification_and_uncertainty": 1000*(classified-extracted),
                               "fusion": 1000*(finished-classified), "total": 1000*(finished-start)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--rgb", type=Path)
    parser.add_argument("--thermal", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--timing", type=int, default=0, metavar="REPEATS")
    args = parser.parse_args()
    if args.timing < 0:
        parser.error("Timing repeats must be non-negative")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    with redirect_stdout(sys.stderr):
        predictor = Predictor(args.checkpoint, device)
    paths = args.rgb, args.thermal
    output = predictor.predict(paths)
    if args.timing and output["status"] != "no_input":
        for _ in range(3):
            predictor.predict(paths)
        runs = [predictor.predict(paths)["latency_ms"] for _ in range(args.timing)]
        output["median_latency_ms"] = {key: float(np.median([run[key] for run in runs]))
                                       for key in runs[0]}
        output["timing_repeats"] = args.timing
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
