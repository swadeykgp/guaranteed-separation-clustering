"""Self-contained GSC example with synthetic clean images.

Run from the repository root:
    python examples/quickstart.py
"""
from pathlib import Path
import tempfile

import torch

from gsc import GSCImagePurifier


def make_clean_images(n=24, size=8, seed=7):
    g = torch.Generator().manual_seed(seed)
    # Two simple prototype families with small clean variation.
    images = torch.empty(n, 3, size, size)
    for i in range(n):
        base = 0.20 if i % 2 == 0 else 0.80
        images[i] = (base + 0.025 * torch.randn(3, size, size, generator=g)).clamp(0, 1)
    return images


clean_train = make_clean_images()
clean_test = make_clean_images(n=4, seed=11)

purifier = GSCImagePurifier(
    patch_size=2,
    epsilon=0.02,
    rho=0.10,
    initial_clusters=2,
    max_clusters=8,
    max_iter=30,
    strict=False,
).fit(clean_train, max_patches=None)

print("Codebook:", purifier.summary())

noise = torch.empty_like(clean_test).uniform_(-0.015, 0.015)
perturbed = (clean_test + noise).clamp(0, 1)
purified = purifier(perturbed)

cert = purifier.certify(clean_test, epsilon=0.015)
print(f"Stable patches: {100 * cert.stable_patch_fraction:.1f}%")
print(f"Fully stable images: {100 * cert.stable_image_fraction:.1f}%")
print("Purified batch shape:", tuple(purified.shape))

# Portable codebook serialization.
with tempfile.TemporaryDirectory() as tmp:
    path = purifier.save(Path(tmp) / "demo_gsc.npz")
    loaded = GSCImagePurifier.load(path)
    assert torch.allclose(loaded(perturbed), purified)
    print("Save/load round-trip: OK")
