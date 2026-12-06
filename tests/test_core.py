from pathlib import Path
import tempfile

import numpy as np
import torch

from gsc import (
    GSCImagePurifier,
    GSCPreprocessor,
    GuaranteedSeparationCodebook,
    certify,
    extract_patches_flat,
    gsc_purify,
    gsc_purify_straight_through,
    patch_margins,
    reconstruct_from_flat,
)


def test_patch_roundtrip():
    x = torch.arange(3 * 4 * 4, dtype=torch.float32).reshape(1, 3, 4, 4) / 100
    flat, info = extract_patches_flat(x, patch_size=2, order="hwc")
    xr = reconstruct_from_flat(flat, info, patch_size=2, order="hwc")
    assert torch.allclose(x, xr)


def test_nearest_centroid_purification():
    x = torch.zeros(1, 3, 2, 2)
    centers = torch.stack([torch.zeros(12), torch.ones(12)])
    y = gsc_purify(x, centers, patch_size=2, order="hwc")
    assert torch.allclose(y, x)


def test_straight_through_forward_and_gradient():
    x = torch.full((1, 3, 2, 2), 0.1, requires_grad=True)
    centers = torch.stack([torch.zeros(12), torch.ones(12)])
    true = gsc_purify(x, centers)
    st = gsc_purify_straight_through(x, centers)
    assert torch.allclose(true, st)
    st.sum().backward()
    assert torch.allclose(x.grad, torch.ones_like(x))


def test_margin_and_certificate_simple_case():
    x = torch.zeros(2, 3, 2, 2)
    centers = torch.stack([torch.zeros(12), torch.ones(12)])
    margins = patch_margins(x, centers)
    assert margins.shape == (2, 1)
    assert torch.allclose(margins, torch.ones_like(margins))
    result = certify(x, centers, epsilon=0.1)
    assert result.stable_patch_fraction == 1.0
    assert result.stable_image_fraction == 1.0


def test_generic_codebook_fit_predict():
    rng = np.random.default_rng(2)
    X = np.vstack([
        rng.normal(0.2, 0.01, size=(100, 4)),
        rng.normal(0.8, 0.01, size=(100, 4)),
    ]).clip(0, 1)
    model = GuaranteedSeparationCodebook(
        initial_clusters=2,
        epsilon=0.05,
        rho=0.08,
        max_clusters=8,
        random_state=1,
    ).fit(X)
    assert model.cluster_centers_.shape[1] == 4
    assert model.predict(X[:5]).shape == (5,)
    assert model.report_.separation_ok


def test_high_level_fit_save_load_and_module():
    torch.manual_seed(0)
    images = torch.cat([
        (0.2 + 0.01 * torch.randn(8, 3, 4, 4)).clamp(0, 1),
        (0.8 + 0.01 * torch.randn(8, 3, 4, 4)).clamp(0, 1),
    ])
    purifier = GSCImagePurifier(
        patch_size=2,
        epsilon=0.02,
        rho=0.08,
        initial_clusters=2,
        max_clusters=8,
        random_state=0,
    ).fit(images, max_patches=None)

    y = purifier(images[:2])
    assert y.shape == images[:2].shape
    module = purifier.as_module()
    assert isinstance(module, GSCPreprocessor)
    assert torch.allclose(module(images[:2]), y)

    with tempfile.TemporaryDirectory() as tmp:
        path = purifier.save(Path(tmp) / "codebook.npz")
        loaded = GSCImagePurifier.load(path)
        assert torch.allclose(loaded(images[:2]), y)
