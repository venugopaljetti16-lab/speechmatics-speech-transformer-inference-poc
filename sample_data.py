"""
Synthetic audio data generation for the speech transformer inference POC.

Generates mel-spectrogram-style feature tensors with class-discriminative
patterns embedded to allow accuracy evaluation without real audio data.
"""

import torch
from typing import Optional
from model import AUDIO_FEAT_DIM, NUM_CLASSES

# Named audio class presets (simulating keyword/command classes)
AUDIO_CLASSES = [
    "silence",          # 0 — no speech
    "yes",              # 1 — affirmative command
    "no",               # 2 — negative command
    "go",               # 3 — movement command
    "stop",             # 4 — stop command
    "left",             # 5 — direction
    "right",            # 6 — direction
    "up",               # 7 — direction
    "down",             # 8 — direction
    "background",       # 9 — background noise / other
]


def synthetic_audio_batch(
    batch_size: int,
    seq_len: int = 50,
    seed: Optional[int] = None,
) -> torch.Tensor:
    """
    Generate a batch of synthetic mel-spectrogram features.
    Each sample has class-specific frequency patterns embedded in the lower
    frequency bins to simulate discriminative speech features.

    Args:
        batch_size: number of samples
        seq_len: number of time frames (T)
        seed: random seed for reproducibility

    Returns:
        Tensor of shape (batch_size, seq_len, AUDIO_FEAT_DIM)
    """
    if seed is not None:
        torch.manual_seed(seed)

    # Base noise (simulates mel-spectrogram background)
    features = torch.randn(batch_size, seq_len, AUDIO_FEAT_DIM) * 0.3

    # Embed class-discriminative patterns in lower frequency bins
    labels = synthetic_labels(batch_size, seed=seed)
    for i in range(batch_size):
        cls = labels[i].item()
        # Each class activates a distinct frequency band pattern
        band_start = cls * (AUDIO_FEAT_DIM // NUM_CLASSES)
        band_end = band_start + (AUDIO_FEAT_DIM // NUM_CLASSES)
        features[i, :, band_start:band_end] += 2.0  # strong activation in class band
        # Add temporal modulation (simulates speech formant dynamics)
        t = torch.linspace(0, 2 * 3.14159, seq_len)
        modulation = (0.5 * torch.sin(t * (cls + 1))).unsqueeze(-1)
        features[i, :, band_start:band_end] += modulation

    return features


def synthetic_labels(
    batch_size: int,
    seed: Optional[int] = None,
) -> torch.Tensor:
    """
    Generate random class labels for batch_size samples.

    Returns:
        LongTensor of shape (batch_size,) with values in [0, NUM_CLASSES)
    """
    if seed is not None:
        torch.manual_seed(seed)
    return torch.randint(0, NUM_CLASSES, (batch_size,))


def variable_length_samples(
    batch_size: int,
    min_len: int = 20,
    max_len: int = 100,
    seed: Optional[int] = None,
) -> list:
    """
    Generate a list of variable-length audio feature tensors.
    Used to test dynamic batching with padding.

    Returns:
        List of tensors, each shape (T_i, AUDIO_FEAT_DIM) with T_i varying
    """
    if seed is not None:
        torch.manual_seed(seed)
    samples = []
    for _ in range(batch_size):
        seq_len = torch.randint(min_len, max_len + 1, (1,)).item()
        samples.append(torch.randn(seq_len, AUDIO_FEAT_DIM))
    return samples
