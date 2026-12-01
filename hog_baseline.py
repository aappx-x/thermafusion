"""HOG + calibrated linear SVM on the same PST900 partitions and corruptions."""
import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from skimage.feature import hog

from data import frame_splits, prepare
from model import combine
from validation import raw_crops, report, scenarios


def descriptors(raw, sensor, effect, level, seed):
    images, _ = prepare(raw, sensor, effect, level, seed)
    return np.stack([hog(image, orientations=9, pixels_per_cell=(16, 16),
                         cells_per_block=(2, 2), channel_axis=-1 if sensor == 0 else None)
                     for image in images])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/refined/hog.csv"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--expanded", action="store_true")
    args = parser.parse_args()
    fit, val, test = frame_splits(args.dataset, args.seed)
    models, raw = [], []
    for sensor in range(2):
        x = descriptors(raw_crops(fit, sensor), sensor, None, 0, args.seed)
        y = [row[-1] for row in fit]
        model = make_pipeline(StandardScaler(), LinearSVC(C=0.1, class_weight="balanced",
                                                          random_state=args.seed))
        model.fit(x, y)
        calibrator = CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid")
        calibrator.fit(descriptors(raw_crops(val, sensor), sensor, None, 0, args.seed),
                       [row[-1] for row in val])
        models.append(calibrator)
        raw.append(raw_crops(test, sensor))
    labels = np.array([row[-1] for row in test])
    cached = {}
    keys = ("scenario", "level", "exposure", "method", "support", "accuracy", "macro_f1",
            "balanced_accuracy", "ece", "brier", "coverage", "rejected_fraction", "selective_accuracy")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, keys, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for name, effects, level, exposure in scenarios(args.expanded):
            scores = []
            for sensor, effect in enumerate(effects):
                key = sensor, effect, level if effect else 0
                if key not in cached:
                    cached[key] = (np.zeros((len(test), 4)) if effect == "missing" else
                                   models[sensor].predict_proba(descriptors(
                                       raw[sensor], sensor, effect, level, args.seed)))
                scores.append(cached[key])
            available = np.broadcast_to([effect != "missing" for effect in effects], (len(test), 2))
            for method, p in zip(("hog_rgb", "hog_thermal", "hog_equal"),
                                 [*scores, combine(np.stack(scores, 1), available)[0]]):
                writer.writerow({"scenario": name, "level": level, "exposure": exposure,
                                 "method": method, "support": len(test),
                                 **report(p, labels, p.sum(1) > 0)})
            file.flush()
            print(f"Scored HOG {name} level {level}", flush=True)


if __name__ == "__main__":
    main()
