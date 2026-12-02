"""
Turning 3D MRI volumes into 2D RGB images that BiomedCLIP can read:
    1. Find slices with enough brain in them
    2. Sample up to 10 slices with tumor and 10 without
    3. Map 3 MRI sequences into RGB channels and scale them to 0-255.
"""

import numpy as np
from PIL import Image
from skimage.exposure import rescale_intensity

from . import config, data

def usable_slices(volume: np.ndarray, min_brain_pixels = config.MIN_BRAIN_PIXELS) -> np.ndarray:
    brain_pixels = (volume[..., 0] > 0).sum(axis=(0, 1))
    return brain_pixels > min_brain_pixels

def tumor_slices(mask: np.ndarray) -> np.ndarray:
    return mask.any(axis=(0, 1))

def sample_slices(volume, mask, rng, per_class=config.SLICES_PER_CLASS, min_brain_pixels=config.MIN_BRAIN_PIXELS) -> list[tuple[int, int]]:
    usable = usable_slices(volume, min_brain_pixels)
    has_tumor = tumor_slices(mask)

    def pick(candidates):
        idx = np.flatnonzero(candidates)
        return rng.choice(idx, min(per_class, len(idx)), replace=False)

    tumor = [(int(z), 1) for z in pick(usable & has_tumor)]
    no_tumor = [(int(z), 0) for z in pick(usable & ~has_tumor)]
    return tumor + no_tumor

def normalize_slices(volume: np.ndarray, zs) -> np.ndarray:
    channels = []
    for c in config.RGB_CHANNELS:
        channel = volume[..., c]
        lo, hi = np.percentile(channel[channel > 0], (1, 99))
        picked = channel[:, :, zs]
        scaled = rescale_intensity(picked, in_range=(lo, hi), out_range=(0, 255))
        channels.append(scaled.astype(np.uint8))

    return np.stack(channels, axis=-1)

def to_images(rgb: np.ndarray) -> list[Image.Image]:
    return [Image.fromarray(np.rot90(rgb[:, :, j])) for j in range(rgb.shape[2])]

def prepare_patient(index: int, image_key: str, label_key: str):
    """Loads one patient from S3 and returns (patient_id, picks, images)."""

    volume, mask = data.load_nifti(image_key), data.load_nifti(label_key)
    rng = np.random.default_rng([config.SEED, index])
    picks = sample_slices(volume, mask, rng)

    if not picks:
        return data.patient_id(image_key), [], []

    rgb = normalize_slices(volume, [z for z, _ in picks])

    return data.patient_id(image_key), picks, to_images(rgb)