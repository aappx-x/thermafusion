"""Frozen embeddings, dropout heads and interpretable decision fusion."""
import numpy as np
import torch
from torch import nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

from data import CLASSES

REFINED_CUES = (0, 1, 4, 5)


def haar_bands(image):
    """One orthonormal 2D Haar step in low-pass, x, y, diagonal order."""
    a, b = image[::2, ::2], image[::2, 1::2]
    c, d = image[1::2, ::2], image[1::2, 1::2]
    return ((a + b + c + d) / 2, (a - b + c - d) / 2,
            (a + b - c - d) / 2, (a - b - c + d) / 2)


def haar(image):
    bands = haar_bands(image)[1:]
    return np.array([stat for band in bands
                     for stat in (np.abs(band).mean(), np.sqrt((band ** 2).mean()))],
                    dtype=np.float32)


class Encoder(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        self.features = mobilenet_v3_small(weights=weights).features
        self.requires_grad_(False)
        self.eval()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    @torch.inference_mode()
    def forward(self, images):
        if images.ndim == 3:
            images = images[:, None].expand(-1, 3, -1, -1)
        else:
            images = images.permute(0, 3, 1, 2)
        return self.features((images - self.mean) / self.std).mean(dim=(2, 3))


def head(width, outputs=len(CLASSES)):
    return nn.Sequential(nn.Linear(width, 64), nn.ReLU(), nn.Dropout(0.2),
                         nn.Linear(64, outputs))


def probabilities(network, features, passes):
    network.train(passes > 1)
    with torch.inference_mode():
        draws = torch.stack([network(features).softmax(dim=1) for _ in range(passes)])
    network.eval()
    average = draws.mean(dim=0)
    disagreement = (draws - average).square().mean(dim=(0, 2))
    entropy = -(average * average.clamp_min(1e-8).log()).sum(dim=1)
    return average.numpy(), np.stack([entropy.numpy(), disagreement.numpy()], axis=1)


def reliability(cues, center, scale, present):
    excess = np.maximum((cues - center) / scale - 1, 0)
    return present / (1 + excess.max(axis=1))


def fuse(rgb, thermal, rgb_weight, thermal_weight):
    total = rgb_weight + thermal_weight
    if np.any(total <= 0):
        raise ValueError("At least one sensor must be available")
    return (rgb * rgb_weight[:, None] + thermal * thermal_weight[:, None]) / total[:, None]


def entropy(scores):
    return -(scores * scores.clamp_min(1e-8).log()).sum(dim=-1)


def sample_logits(network, x, passes, seed):
    torch.manual_seed(seed)
    network.eval()
    with torch.inference_mode():
        deterministic = network(x)
        for layer in network.modules():
            if isinstance(layer, nn.Dropout):
                layer.train()
        draws = torch.stack([network(x) for _ in range(passes)])
        network.eval()
    return draws, deterministic


def statistics(draws, deterministic, temp=1):
    samples = (draws / temp).softmax(dim=-1)
    scores = samples.mean(dim=0)
    predicted = entropy(scores)
    expected = entropy(samples).mean(dim=0)
    mi = (predicted - expected).clamp_min(0)
    variance = (samples - scores).square().mean(dim=(0, 2))
    lack_confidence = 1 - (deterministic / temp).softmax(dim=-1).max(dim=-1).values
    return scores.numpy(), torch.stack((predicted, variance, mi, lack_confidence, expected), 1).numpy()


def weights(cues, refs, available, columns, aggregate="max"):
    result = []
    for values, (center, scale), present in zip(cues, refs, available.T):
        idx = list(columns)
        values, center, scale = values[:, idx], center[idx], scale[idx]
        if aggregate == "max":
            result.append(reliability(values, center, scale, present))
        else:
            excess = np.maximum((values - center) / scale - 1, 0)
            result.append(present / (1 + excess.mean(axis=1)))
    return np.column_stack(result)


def combine(scores, absolute, prior=(1, 1)):
    influence = np.asarray(absolute, dtype=float) * prior
    total = influence.sum(axis=1, keepdims=True)
    normalized = np.divide(influence, total, out=np.zeros_like(influence), where=total > 0)
    probabilities = (scores * normalized[:, :, None]).sum(axis=1)
    return probabilities, normalized


def normalize(data, state):
    return [torch.from_numpy(((x - center) / scale).astype(np.float32))
            for (x, _), (center, scale) in zip(data, state)]


def encode(encoder, images, thermal, device):
    embeddings = encoder(torch.from_numpy(images).to(device)).cpu().numpy()
    if thermal:
        embeddings = np.column_stack((embeddings, np.stack([haar(img) for img in images])))
    return embeddings
