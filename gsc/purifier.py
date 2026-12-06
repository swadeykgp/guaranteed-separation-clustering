"""Patch extraction, reconstruction, and GSC purification for PyTorch tensors."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def extract_patches_flat(x: torch.Tensor, patch_size: int = 2, order: str = "hwc"):
    """Extract non-overlapping image patches.

    Parameters
    ----------
    x:
        Tensor of shape ``[B, C, H, W]``.
    patch_size:
        Square patch width/height. ``H`` and ``W`` must be divisible by it.
    order:
        Flattening convention, either ``"hwc"`` or ``"chw"``.

    Returns
    -------
    flat:
        Tensor of shape ``[B, L, D]`` where ``L`` is the patch count.
    info:
        Metadata required by :func:`reconstruct_from_flat`.
    """
    if x.ndim != 4:
        raise ValueError("x must have shape [B, C, H, W]")
    if patch_size < 1:
        raise ValueError("patch_size must be >= 1")
    B, C, H, W = x.shape
    if H % patch_size or W % patch_size:
        raise ValueError("H and W must be divisible by patch_size")
    if order not in {"hwc", "chw"}:
        raise ValueError("order must be 'hwc' or 'chw'")

    patches = F.unfold(x, kernel_size=patch_size, stride=patch_size)
    L = patches.shape[-1]
    patches = patches.transpose(1, 2).reshape(B, L, C, patch_size, patch_size)
    if order == "chw":
        flat = patches.reshape(B, L, C * patch_size * patch_size)
    else:
        flat = patches.permute(0, 1, 3, 4, 2).reshape(
            B, L, patch_size * patch_size * C
        )
    return flat, (B, C, H, W, L)


def reconstruct_from_flat(
    flat: torch.Tensor,
    info,
    patch_size: int = 2,
    order: str = "hwc",
    clamp: tuple[float, float] | None = (0.0, 1.0),
):
    """Reconstruct an image tensor from flattened non-overlapping patches."""
    B, C, H, W, L = info
    if flat.shape[:2] != (B, L):
        raise ValueError("flat shape does not match extraction metadata")
    if order == "chw":
        patches = flat.reshape(B, L, C, patch_size, patch_size)
    elif order == "hwc":
        patches = flat.reshape(B, L, patch_size, patch_size, C).permute(0, 1, 4, 2, 3)
    else:
        raise ValueError("order must be 'hwc' or 'chw'")

    patches = patches.reshape(B, L, C * patch_size * patch_size).transpose(1, 2)
    output = F.fold(
        patches,
        output_size=(H, W),
        kernel_size=patch_size,
        stride=patch_size,
    )
    if clamp is not None:
        output = output.clamp(*clamp)
    return output


@torch.no_grad()
def gsc_purify(
    x: torch.Tensor,
    centroids: torch.Tensor,
    patch_size: int = 2,
    order: str = "hwc",
    chunk_size: int = 65536,
    value_range: tuple[float, float] = (0.0, 1.0),
):
    """Replace each image patch by its nearest centroid under L-infinity distance."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")

    x = x.clamp(*value_range)
    flat, info = extract_patches_flat(x, patch_size, order)
    B, L, D = flat.shape
    if centroids.ndim != 2 or centroids.shape[1] != D:
        raise ValueError(f"centroids must have shape [K, {D}]")
    if centroids.shape[0] < 1:
        raise ValueError("at least one centroid is required")

    centroids = centroids.to(device=x.device, dtype=x.dtype)
    flat2 = flat.reshape(B * L, D)
    assigned_chunks = []
    for start in range(0, flat2.shape[0], chunk_size):
        z = flat2[start : start + chunk_size]
        distances = torch.amax(
            torch.abs(z[:, None, :] - centroids[None, :, :]), dim=2
        )
        indices = torch.argmin(distances, dim=1)
        assigned_chunks.append(centroids[indices])

    assigned = torch.cat(assigned_chunks, dim=0).reshape(B, L, D)
    return reconstruct_from_flat(
        assigned,
        info,
        patch_size=patch_size,
        order=order,
        clamp=value_range,
    )


def gsc_purify_straight_through(
    x: torch.Tensor,
    centroids: torch.Tensor,
    patch_size: int = 2,
    order: str = "hwc",
    value_range: tuple[float, float] = (0.0, 1.0),
):
    """Use the true GSC forward value with an identity straight-through gradient."""
    purified = gsc_purify(
        x,
        centroids,
        patch_size=patch_size,
        order=order,
        value_range=value_range,
    )
    return x + (purified - x).detach()


class GSCPreprocessor(nn.Module):
    """Drop-in PyTorch module for a fitted GSC codebook.

    Example
    -------
    ``defended = nn.Sequential(GSCPreprocessor(C), classifier)``
    """

    def __init__(
        self,
        centroids: torch.Tensor,
        patch_size: int = 2,
        order: str = "hwc",
        value_range: tuple[float, float] = (0.0, 1.0),
        straight_through: bool = False,
    ) -> None:
        super().__init__()
        if centroids.ndim != 2:
            raise ValueError("centroids must have shape [K, D]")
        self.register_buffer("centroids", centroids.detach().clone().float())
        self.patch_size = int(patch_size)
        self.order = order
        self.value_range = tuple(map(float, value_range))
        self.straight_through = bool(straight_through)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.straight_through:
            return gsc_purify_straight_through(
                x,
                self.centroids,
                patch_size=self.patch_size,
                order=self.order,
                value_range=self.value_range,
            )
        return gsc_purify(
            x,
            self.centroids,
            patch_size=self.patch_size,
            order=self.order,
            value_range=self.value_range,
        )
