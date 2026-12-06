"""Guaranteed-Separation Clustering codebook construction.

The implementation follows the algorithmic formulation in the GSC paper:
L-infinity nearest-centroid assignment, coordinate-wise box-center updates,
radius-based splitting, and repair of centroid pairs that violate the desired
minimum separation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass(frozen=True)
class CodebookReport:
    """Summary of the fitted codebook geometry."""

    n_clusters: int
    max_radius: float
    min_separation: float
    radius_ok: bool
    separation_ok: bool

    def as_dict(self) -> Dict[str, float | int | bool]:
        return {
            "n_clusters": self.n_clusters,
            "max_radius": self.max_radius,
            "min_separation": self.min_separation,
            "radius_ok": self.radius_ok,
            "separation_ok": self.separation_ok,
        }


class GuaranteedSeparationCodebook:
    """Fit a finite L-infinity codebook with radius and separation repair.

    Parameters
    ----------
    initial_clusters:
        Number of centroids used at initialization.
    epsilon:
        Separation budget. Fitted centroid pairs are repaired whenever their
        L-infinity distance is below ``2 * epsilon``.
    rho:
        Maximum desired within-cluster L-infinity radius. Clusters whose radius
        exceeds ``rho`` are split while ``max_clusters`` permits.
    max_clusters:
        Upper bound on the number of clusters after splitting.
    max_iter:
        Maximum number of outer assignment/update iterations.
    random_state:
        Random seed used for initialization.
    value_range:
        Valid coordinate range for the patch representation.
    strict:
        If True, ``fit`` raises when the final radius/separation constraints are
        not simultaneously satisfied.
    """

    def __init__(
        self,
        initial_clusters: int = 32,
        epsilon: float = 2 / 255,
        rho: float = 0.20,
        max_clusters: int = 256,
        max_iter: int = 50,
        random_state: int = 0,
        value_range: Tuple[float, float] = (0.0, 1.0),
        strict: bool = False,
    ) -> None:
        if initial_clusters < 1:
            raise ValueError("initial_clusters must be >= 1")
        if epsilon < 0:
            raise ValueError("epsilon must be >= 0")
        if rho <= 0:
            raise ValueError("rho must be > 0")
        if max_clusters < initial_clusters:
            raise ValueError("max_clusters must be >= initial_clusters")
        if max_iter < 1:
            raise ValueError("max_iter must be >= 1")
        lo, hi = map(float, value_range)
        if not lo < hi:
            raise ValueError("value_range must satisfy low < high")

        self.initial_clusters = int(initial_clusters)
        self.epsilon = float(epsilon)
        self.rho = float(rho)
        self.max_clusters = int(max_clusters)
        self.max_iter = int(max_iter)
        self.random_state = int(random_state)
        self.value_range = (lo, hi)
        self.strict = bool(strict)

        self.cluster_centers_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None
        self.n_features_in_: int | None = None
        self.report_: CodebookReport | None = None

    @staticmethod
    def _box_center(points: np.ndarray) -> np.ndarray:
        return 0.5 * (points.min(axis=0) + points.max(axis=0))

    @staticmethod
    def _linf_distances(X: np.ndarray, C: np.ndarray) -> np.ndarray:
        return np.max(np.abs(X[:, None, :] - C[None, :, :]), axis=2)

    def _require_fitted(self) -> None:
        if self.cluster_centers_ is None:
            raise RuntimeError("fit must be called before this operation")

    def _assign(self, X: np.ndarray) -> np.ndarray:
        self._require_fitted()
        return np.argmin(self._linf_distances(X, self.cluster_centers_), axis=1)

    def _update_box_centers(self, X: np.ndarray, labels: np.ndarray) -> None:
        self._require_fitted()
        updated = []
        for k in range(len(self.cluster_centers_)):
            pts = X[labels == k]
            if len(pts):
                updated.append(self._box_center(pts))
        if not updated:
            raise RuntimeError("all clusters became empty")
        self.cluster_centers_ = np.clip(
            np.asarray(updated, dtype=np.float64), *self.value_range
        )

    @staticmethod
    def _cluster_radius(points: np.ndarray, center: np.ndarray) -> float:
        if len(points) == 0:
            return 0.0
        return float(np.max(np.max(np.abs(points - center), axis=1)))

    def _split_one_violation(self, X: np.ndarray) -> bool:
        self._require_fitted()
        if len(self.cluster_centers_) >= self.max_clusters:
            return False

        labels = self._assign(X)
        worst = None
        for k, center in enumerate(self.cluster_centers_):
            pts = X[labels == k]
            if len(pts) < 2:
                continue
            radius = self._cluster_radius(pts, center)
            if radius > self.rho and (worst is None or radius > worst[0]):
                worst = (radius, k, pts)

        if worst is None:
            return False

        _, k, pts = worst
        ranges = pts.max(axis=0) - pts.min(axis=0)
        dimension = int(np.argmax(ranges))
        median = np.median(pts[:, dimension])
        left = pts[pts[:, dimension] <= median]
        right = pts[pts[:, dimension] > median]
        if len(left) == 0 or len(right) == 0:
            return False

        centers = [c for idx, c in enumerate(self.cluster_centers_) if idx != k]
        centers.extend([self._box_center(left), self._box_center(right)])
        self.cluster_centers_ = np.clip(
            np.asarray(centers, dtype=np.float64), *self.value_range
        )
        return True

    def _closest_separation_violation(self):
        self._require_fitted()
        best = None
        for i in range(len(self.cluster_centers_)):
            for j in range(i + 1, len(self.cluster_centers_)):
                distance = float(
                    np.max(np.abs(self.cluster_centers_[i] - self.cluster_centers_[j]))
                )
                if distance < 2 * self.epsilon and (best is None or distance < best[0]):
                    best = (distance, i, j)
        return best

    def _merge_one_violation(self, X: np.ndarray) -> bool:
        violation = self._closest_separation_violation()
        if violation is None:
            return False

        _, i, j = violation
        labels = self._assign(X)
        pts = X[(labels == i) | (labels == j)]
        merged = (
            self._box_center(pts)
            if len(pts)
            else 0.5 * (self.cluster_centers_[i] + self.cluster_centers_[j])
        )

        centers = [
            c for k, c in enumerate(self.cluster_centers_) if k not in {i, j}
        ]
        centers.append(merged)
        self.cluster_centers_ = np.clip(
            np.asarray(centers, dtype=np.float64), *self.value_range
        )
        return True

    def validate(self, X: np.ndarray) -> CodebookReport:
        """Validate radius and centroid-separation constraints on patch vectors."""
        self._require_fitted()
        X = np.asarray(X, dtype=np.float64)
        labels = self._assign(X)

        radii = [
            self._cluster_radius(X[labels == k], center)
            for k, center in enumerate(self.cluster_centers_)
        ]

        min_sep = np.inf
        for i in range(len(self.cluster_centers_)):
            for j in range(i + 1, len(self.cluster_centers_)):
                min_sep = min(
                    min_sep,
                    float(
                        np.max(
                            np.abs(self.cluster_centers_[i] - self.cluster_centers_[j])
                        )
                    ),
                )

        report = CodebookReport(
            n_clusters=int(len(self.cluster_centers_)),
            max_radius=float(max(radii) if radii else 0.0),
            min_separation=float(min_sep if np.isfinite(min_sep) else np.inf),
            radius_ok=bool(all(r <= self.rho + 1e-12 for r in radii)),
            separation_ok=(
                bool(min_sep >= 2 * self.epsilon - 1e-12)
                if np.isfinite(min_sep)
                else True
            ),
        )
        return report

    def fit(self, X: np.ndarray):
        """Fit the codebook to clean patch vectors of shape ``[N, D]``."""
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError("X must have shape [N, D]")
        if len(X) < self.initial_clusters:
            raise ValueError("initial_clusters cannot exceed the number of samples")
        if not np.all(np.isfinite(X)):
            raise ValueError("X contains NaN or infinite values")

        lo, hi = self.value_range
        X = np.clip(X, lo, hi)
        self.n_features_in_ = int(X.shape[1])

        rng = np.random.default_rng(self.random_state)
        self.cluster_centers_ = X[
            rng.choice(len(X), self.initial_clusters, replace=False)
        ].copy()

        previous_labels = None
        for _ in range(self.max_iter):
            labels = self._assign(X)
            self._update_box_centers(X, labels)

            changed = False
            while (
                len(self.cluster_centers_) < self.max_clusters
                and self._split_one_violation(X)
            ):
                changed = True
                labels = self._assign(X)
                self._update_box_centers(X, labels)

            merge_guard = 0
            while self._merge_one_violation(X):
                changed = True
                merge_guard += 1
                if merge_guard > self.max_clusters * 2:
                    break
                labels = self._assign(X)
                self._update_box_centers(X, labels)

            labels = self._assign(X)
            stable = previous_labels is not None and np.array_equal(
                labels, previous_labels
            )
            previous_labels = labels.copy()
            if stable and not changed:
                break

        self.labels_ = self._assign(X)
        self.report_ = self.validate(X)

        if self.strict and not (
            self.report_.radius_ok and self.report_.separation_ok
        ):
            raise RuntimeError(
                "Requested radius and separation constraints were not jointly "
                "satisfied. Relax epsilon/rho/max_clusters or inspect the data."
            )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return nearest-centroid indices for patch vectors ``X``."""
        self._require_fitted()
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError("X must have shape [N, D]")
        if self.n_features_in_ is not None and X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"expected {self.n_features_in_} features, got {X.shape[1]}"
            )
        return self._assign(X)

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Replace each patch vector by its nearest centroid."""
        self._require_fitted()
        return self.cluster_centers_[self.predict(X)]
