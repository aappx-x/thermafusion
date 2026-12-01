"""PST900 object crops and reproducible sensor stress tests."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from scipy.ndimage import find_objects, gaussian_filter, label, uniform_filter1d
from sklearn.model_selection import GroupShuffleSplit

CLASSES = ("Fire extinguisher", "Backpack", "Hand drill", "Survivor")
SIZE = 128
LEVELS = {
    "dark": (0.65, 0.35, 0.15),
    "noise": (0.03, 0.08, 0.16),
    "blur": (0.012, 0.025, 0.05),
    "motion": (0.025, 0.055, 0.105),
    "flat": (0.65, 0.35, 0.12),
    "stripes": (0.06, 0.13, 0.22),
}

SCENARIOS = {
    "clean": (None, None),
    "rgb_dark": ("dark", None),
    "rgb_blur": ("blur", None),
    "thermal_stripes": (None, "stripes"),
    "thermal_flat": (None, "flat"),
    "rgb_missing": ("missing", None),
    "thermal_missing": (None, "missing"),
    "both_degraded": ("dark", "stripes"),
}


def frames(root, split):
    paths = sorted((root / split / "rgb").glob("*.png"))
    if not paths:
        raise ValueError(f"No RGB PNG files in {root / split / 'rgb'}")
    return paths


def frame_splits(root, seed):
    train = frames(root, "train")
    test = frames(root, "test")
    # Release names end in _frame followed by the frame index.
    groups = [path.stem.rsplit("_frame", 1)[0] for path in train]
    if len(set(groups)) < 2 or any("_frame" not in path.stem for path in train):
        raise ValueError("Need at least two named PST900 sequences in train/rgb")
    for attempt in range(100):
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed + attempt)
        fit, val = next(splitter.split(train, groups=groups))
        fit_crops = crops([train[i] for i in fit])
        val_crops = crops([train[i] for i in val])
        if all(len({row[-1] for row in part}) == len(CLASSES)
               for part in (fit_crops, val_crops)):
            return fit_crops, val_crops, crops(test)
    raise ValueError("Could not create a sequence holdout containing all four classes")


def crops(paths):
    rows = []
    for rgb in paths:
        base = rgb.parent.parent
        thermal = base / "thermal" / rgb.name
        if not thermal.is_file():
            raise FileNotFoundError(thermal)
        with Image.open(base / "labels" / rgb.name) as mask:
            classes = np.asarray(mask)
        if classes.ndim != 2 or np.any(classes > 4):
            raise ValueError(f"Expected class-index mask (0–4) for {rgb.name}")
        height, width = classes.shape
        for index in range(len(CLASSES)):
            components, _ = label(classes == index + 1, structure=np.ones((3, 3)))
            for component, (ys, xs) in enumerate(find_objects(components), start=1):
                if np.count_nonzero(components[ys, xs] == component) < 64:
                    continue
                px = round((xs.stop - xs.start) * 0.15)
                py = round((ys.stop - ys.start) * 0.15)
                box = (max(0, xs.start - px), max(0, ys.start - py),
                       min(width, xs.stop + px), min(height, ys.stop + py))
                rows.append((rgb, thermal, box, index))
    return rows


def read_crop(path, mode, box=None):
    with Image.open(Path(path)) as source:
        image = source.convert(mode)
    if box is not None:
        if box[2] > image.width or box[3] > image.height:
            raise ValueError(f"Crop exceeds image dimensions in {path}")
        image = image.crop(box)
    return resize_crop(image)


def resize_crop(image):
    # Edge padding avoids distorting aspect ratios or introducing black borders.
    image = ImageOps.contain(image, (SIZE, SIZE), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255
    top = (SIZE - image.height) // 2
    left = (SIZE - image.width) // 2
    padding = [(top, SIZE - image.height - top), (left, SIZE - image.width - left)]
    if array.ndim == 3:
        padding.append((0, 0))
    return np.pad(array, padding, mode="edge")


def degrade(image, effect, rng):
    if effect == "dark":
        return image * 0.15
    if effect == "blur":
        blurred = Image.fromarray((image * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(4))
        return np.asarray(blurred, dtype=np.float32) / 255
    if effect == "stripes":
        stripes = rng.normal(0, 0.22, (1, image.shape[1]))
        return np.clip(image + stripes, 0, 1).astype(np.float32)
    if effect == "flat":
        return 0.5 + 0.12 * (image - 0.5)
    if effect == "missing":
        return np.zeros_like(image)
    return image


def quality(image, thermal):
    gray = image if thermal else image @ np.array([0.299, 0.587, 0.114])
    sharpness = np.diff(gray, axis=0).var() + np.diff(gray, axis=1).var()
    contrast = np.quantile(gray, 0.9) - np.quantile(gray, 0.1)
    # Higher values always indicate worse quality for this particular cue.
    if thermal:
        stripes = np.diff(gray.mean(axis=0)).std()
        return [1 - contrast, stripes]
    return [1 - gray.mean(), 1 - sharpness]


def corrupt(image, effect, level, rng):
    if effect is None:
        return image
    if effect == "missing":
        return np.zeros_like(image)
    amount = LEVELS[effect][level - 1]
    if effect == "dark":
        return image * amount
    if effect == "flat":
        return (image - 0.5) * amount + 0.5
    if effect == "blur":
        sigma = amount * min(image.shape[:2])
        return gaussian_filter(image, (sigma, sigma, 0))
    if effect == "motion":
        size = max(3, 2 * round(amount * min(image.shape[:2]) / 2) + 1)
        return uniform_filter1d(image, size, axis=1)
    shape = (1, image.shape[1]) if effect == "stripes" else image.shape
    noise = rng.standard_normal(shape).astype(np.float32)
    return np.clip(image + amount * noise, 0, 1)


def prepare(raw, sensor, effect, level, seed):
    thermal = sensor == 1
    rng = np.random.default_rng(seed + sensor)
    images, cues = [], []
    for pixels in raw:
        adjusted = corrupt(pixels.astype(np.float32) / 255, effect, level, rng)
        if min(adjusted.shape[:2]) < 2:
            adjusted = np.pad(adjusted, [(0, max(0, 2-n)) for n in adjusted.shape[:2]]
                              + ([(0, 0)] if adjusted.ndim == 3 else []), mode="edge")
        cues.append(quality(adjusted, thermal))
        images.append(resize_crop(Image.fromarray(np.rint(adjusted * 255).astype(np.uint8))))
    return np.stack(images), np.asarray(cues)
