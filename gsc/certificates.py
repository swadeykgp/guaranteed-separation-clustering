"""Nearest-centroid margin certificates for Guaranteed-Separation Clustering."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .purifier import extract_patches_flat


@dataclass
class CertificateResult:
    """Patch- and image-level stability result for one perturbation budget."""

    epsilon: float
    margins: torch.Tensor
    stable_patches: torch.Tensor
    stable_images: torch.Tensor

    @property
    def stable_patch_fraction(self) -> float:
        return float(self.stable_patches.float().mean().item())

    @property
    def stable_image_fraction(self) -> float:
        return float(self.stable_images.float().mean().item())


@torch.no_grad()
def patch_margins(
    x: torch.Tensor,
    centroids: torch.Tensor,
    patch_size: int = 2,
    order: str = "hwc",
    chunk_size: int = 65536,
    value_range: tuple[float, float] = (0.0, 1.0),
) -> torch.Tensor:
    """Return the nearest-centroid margin ``d2 - d1`` for every patch.

    A patch is certified stable for perturbation budget ``epsilon`` when its
    margin is strictly greater than ``2 * epsilon``.
    """
    flat, _ = extract_patches_flat(x.clamp(*value_range), patch_size, order)
    B, L, D = flat.shape
    if centroids.ndim != 2 or centroids.shape[1] != D:
        raise ValueError(f"centroids must have shape [K, {D}]")
    if centroids.shape[0] < 2:
        raise ValueError("at least two centroids are required to define a margin")

    centroids = centroids.to(device=x.device, dtype=x.dtype)
    flat2 = flat.reshape(B * L, D)
    chunks = []
    for start in range(0, flat2.shape[0], chunk_size):
        z = flat2[start : start + chunk_size]
        distances = torch.amax(
            torch.abs(z[:, None, :] - centroids[None, :, :]), dim=2
        )
        nearest_two = torch.topk(distances, k=2, largest=False, dim=1).values
        chunks.append(nearest_two[:, 1] - nearest_two[:, 0])
    return torch.cat(chunks, dim=0).reshape(B, L)


@torch.no_grad()
def certify(
    x: torch.Tensor,
    centroids: torch.Tensor,
    epsilon: float,
    patch_size: int = 2,
    order: str = "hwc",
    chunk_size: int = 65536,
    value_range: tuple[float, float] = (0.0, 1.0),
) -> CertificateResult:
    """Certify patch assignments using the sufficient condition ``margin > 2ε``."""
    if epsilon < 0:
        raise ValueError("epsilon must be >= 0")
    margins = patch_margins(
        x,
        centroids,
        patch_size=patch_size,
        order=order,
        chunk_size=chunk_size,
        value_range=value_range,
    )
    stable_patches = margins > (2.0 * float(epsilon))
    stable_images = stable_patches.all(dim=1)
    return CertificateResult(
        epsilon=float(epsilon),
        margins=margins,
        stable_patches=stable_patches,
        stable_images=stable_images,
    )
