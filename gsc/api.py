"""High-level API for fitting, using, certifying, and saving a GSC purifier."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from .certificates import CertificateResult, certify
from .codebook import GuaranteedSeparationCodebook
from .purifier import GSCPreprocessor, extract_patches_flat, gsc_purify


class GSCImagePurifier:
    """High-level image interface for Guaranteed-Separation Clustering.

    The class learns a clean patch codebook from image tensors and then exposes
    purification, certification, serialization, and PyTorch-module conversion.
    Images are expected in ``NCHW`` format.
    """

    def __init__(
        self,
        patch_size: int = 2,
        epsilon: float = 2 / 255,
        rho: float = 0.20,
        initial_clusters: int = 32,
        max_clusters: int = 256,
        max_iter: int = 50,
        order: str = "hwc",
        random_state: int = 0,
        value_range: tuple[float, float] = (0.0, 1.0),
        strict: bool = False,
    ) -> None:
        self.patch_size = int(patch_size)
        self.epsilon = float(epsilon)
        self.rho = float(rho)
        self.initial_clusters = int(initial_clusters)
        self.max_clusters = int(max_clusters)
        self.max_iter = int(max_iter)
        self.order = order
        self.random_state = int(random_state)
        self.value_range = tuple(map(float, value_range))
        self.strict = bool(strict)

        self.codebook_: GuaranteedSeparationCodebook | None = None
        self.centroids_: torch.Tensor | None = None
        self.channels_: int | None = None

    @property
    def fitted(self) -> bool:
        return self.centroids_ is not None

    def _require_fitted(self) -> None:
        if not self.fitted:
            raise RuntimeError("fit, fit_loader, or load must be called first")

    def _make_codebook(self) -> GuaranteedSeparationCodebook:
        return GuaranteedSeparationCodebook(
            initial_clusters=self.initial_clusters,
            epsilon=self.epsilon,
            rho=self.rho,
            max_clusters=self.max_clusters,
            max_iter=self.max_iter,
            random_state=self.random_state,
            value_range=self.value_range,
            strict=self.strict,
        )

    def _sample_patches(
        self,
        flat: torch.Tensor,
        max_patches: int | None,
        rng: np.random.Generator,
    ) -> np.ndarray:
        patches = flat.reshape(-1, flat.shape[-1]).detach().cpu().numpy()
        if max_patches is not None and len(patches) > max_patches:
            indices = rng.choice(len(patches), int(max_patches), replace=False)
            patches = patches[indices]
        return patches.astype(np.float64, copy=False)

    def fit(self, images: torch.Tensor, max_patches: int | None = 100_000):
        """Fit GSC from a clean image batch ``[N, C, H, W]``.

        ``max_patches`` limits memory and fitting cost by uniformly sampling the
        extracted clean patches. Set it to ``None`` to use all patches.
        """
        if images.ndim != 4:
            raise ValueError("images must have shape [N, C, H, W]")
        self.channels_ = int(images.shape[1])
        flat, _ = extract_patches_flat(
            images.detach().cpu().float().clamp(*self.value_range),
            patch_size=self.patch_size,
            order=self.order,
        )
        rng = np.random.default_rng(self.random_state)
        patch_vectors = self._sample_patches(flat, max_patches, rng)

        self.codebook_ = self._make_codebook().fit(patch_vectors)
        self.centroids_ = torch.from_numpy(
            self.codebook_.cluster_centers_.astype(np.float32)
        )
        return self

    def fit_loader(
        self,
        loader: Iterable,
        max_patches: int = 100_000,
        max_batches: int | None = None,
    ):
        """Fit GSC from a PyTorch-style loader yielding images or ``(images, ...)``.

        Patch vectors are sampled incrementally until ``max_patches`` is reached.
        This keeps the codebook fit independent of any particular dataset class.
        """
        if max_patches < self.initial_clusters:
            raise ValueError("max_patches must be >= initial_clusters")

        rng = np.random.default_rng(self.random_state)
        collected = []
        remaining = int(max_patches)

        for batch_index, batch in enumerate(loader):
            images = batch[0] if isinstance(batch, (tuple, list)) else batch
            if images.ndim != 4:
                raise ValueError("loader must yield image tensors [B, C, H, W]")
            if self.channels_ is None:
                self.channels_ = int(images.shape[1])
            elif self.channels_ != int(images.shape[1]):
                raise ValueError("all batches must have the same channel count")

            flat, _ = extract_patches_flat(
                images.detach().cpu().float().clamp(*self.value_range),
                patch_size=self.patch_size,
                order=self.order,
            )
            patches = flat.reshape(-1, flat.shape[-1]).numpy()
            take = min(remaining, len(patches))
            if take < len(patches):
                idx = rng.choice(len(patches), take, replace=False)
                patches = patches[idx]
            collected.append(patches.astype(np.float64, copy=False))
            remaining -= take

            if remaining <= 0:
                break
            if max_batches is not None and batch_index + 1 >= max_batches:
                break

        if not collected:
            raise ValueError("loader produced no images")
        patch_vectors = np.concatenate(collected, axis=0)
        if len(patch_vectors) < self.initial_clusters:
            raise ValueError("not enough patches were collected to initialize the codebook")

        self.codebook_ = self._make_codebook().fit(patch_vectors)
        self.centroids_ = torch.from_numpy(
            self.codebook_.cluster_centers_.astype(np.float32)
        )
        return self

    def purify(self, images: torch.Tensor) -> torch.Tensor:
        """Purify images using the fitted nearest-centroid codebook."""
        self._require_fitted()
        return gsc_purify(
            images,
            self.centroids_,
            patch_size=self.patch_size,
            order=self.order,
            value_range=self.value_range,
        )

    __call__ = purify

    def certify(self, images: torch.Tensor, epsilon: float | None = None) -> CertificateResult:
        """Evaluate the per-patch sufficient condition ``m_C(x) > 2 epsilon``."""
        self._require_fitted()
        return certify(
            images,
            self.centroids_,
            epsilon=self.epsilon if epsilon is None else float(epsilon),
            patch_size=self.patch_size,
            order=self.order,
            value_range=self.value_range,
        )

    def as_module(self, straight_through: bool = False) -> GSCPreprocessor:
        """Return a PyTorch ``nn.Module`` that can be placed before a classifier."""
        self._require_fitted()
        return GSCPreprocessor(
            self.centroids_,
            patch_size=self.patch_size,
            order=self.order,
            value_range=self.value_range,
            straight_through=straight_through,
        )

    def summary(self) -> dict:
        """Return fitted codebook geometry and configuration as a dictionary."""
        self._require_fitted()
        report = self.codebook_.report_.as_dict() if self.codebook_ is not None else {}
        return {
            "patch_size": self.patch_size,
            "patch_order": self.order,
            "channels": self.channels_,
            "epsilon": self.epsilon,
            "rho": self.rho,
            "n_centroids": int(self.centroids_.shape[0]),
            "patch_dimension": int(self.centroids_.shape[1]),
            **report,
        }

    def save(self, path: str | Path) -> Path:
        """Save the fitted codebook and configuration to a portable ``.npz`` file."""
        self._require_fitted()
        path = Path(path)
        if path.suffix.lower() != ".npz":
            path = path.with_suffix(".npz")
        metadata = {
            "patch_size": self.patch_size,
            "epsilon": self.epsilon,
            "rho": self.rho,
            "initial_clusters": self.initial_clusters,
            "max_clusters": self.max_clusters,
            "max_iter": self.max_iter,
            "order": self.order,
            "random_state": self.random_state,
            "value_range": list(self.value_range),
            "strict": self.strict,
            "channels": self.channels_,
        }
        np.savez_compressed(
            path,
            centroids=self.centroids_.cpu().numpy(),
            metadata=np.array(json.dumps(metadata)),
        )
        return path

    @classmethod
    def load(cls, path: str | Path):
        """Load a fitted purifier previously written by :meth:`save`."""
        payload = np.load(Path(path), allow_pickle=False)
        metadata = json.loads(str(payload["metadata"].item()))
        obj = cls(
            patch_size=metadata["patch_size"],
            epsilon=metadata["epsilon"],
            rho=metadata["rho"],
            initial_clusters=metadata["initial_clusters"],
            max_clusters=metadata["max_clusters"],
            max_iter=metadata["max_iter"],
            order=metadata["order"],
            random_state=metadata["random_state"],
            value_range=tuple(metadata["value_range"]),
            strict=metadata["strict"],
        )
        obj.channels_ = metadata.get("channels")
        obj.centroids_ = torch.from_numpy(payload["centroids"].astype(np.float32))
        obj.codebook_ = None
        return obj
