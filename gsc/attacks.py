"""Optional PGD helpers for evaluating classifiers with or without GSC."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .purifier import gsc_purify_straight_through


def raw_pgd_attack(
    model,
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float,
    steps: int = 40,
    step_size: float | None = None,
    random_start: bool = True,
):
    """Untargeted L-infinity PGD against a differentiable classifier."""
    model.eval()
    x = x.detach().clamp(0, 1)
    y = y.detach()
    if step_size is None:
        step_size = max(float(eps) / 4.0, 1e-4)

    if random_start and eps > 0:
        adv = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)
        adv = torch.max(torch.min(adv, x + eps), x - eps).clamp(0, 1)
    else:
        adv = x.clone()

    for _ in range(steps):
        adv = adv.detach().requires_grad_(True)
        loss = F.cross_entropy(model(adv), y)
        grad = torch.autograd.grad(loss, adv)[0]
        adv = adv.detach() + step_size * grad.sign()
        adv = torch.max(torch.min(adv, x + eps), x - eps).clamp(0, 1)
    return adv.detach()


def bpda_pgd_attack(
    model,
    x: torch.Tensor,
    y: torch.Tensor,
    centroids: torch.Tensor,
    eps: float,
    steps: int = 40,
    step_size: float | None = None,
    random_start: bool = True,
    patch_size: int = 2,
    order: str = "hwc",
):
    """BPDA-style PGD against ``model(GSC(x))``.

    The forward pass uses the true nearest-centroid purifier. The backward pass
    uses the identity straight-through approximation.
    """
    model.eval()
    x = x.detach().clamp(0, 1)
    y = y.detach()
    if step_size is None:
        step_size = max(float(eps) / 4.0, 1e-4)

    if random_start and eps > 0:
        adv = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)
        adv = torch.max(torch.min(adv, x + eps), x - eps).clamp(0, 1)
    else:
        adv = x.clone()

    for _ in range(steps):
        adv = adv.detach().requires_grad_(True)
        purified_st = gsc_purify_straight_through(
            adv,
            centroids,
            patch_size=patch_size,
            order=order,
        )
        loss = F.cross_entropy(model(purified_st), y)
        grad = torch.autograd.grad(loss, adv)[0]
        adv = adv.detach() + step_size * grad.sign()
        adv = torch.max(torch.min(adv, x + eps), x - eps).clamp(0, 1)
    return adv.detach()
