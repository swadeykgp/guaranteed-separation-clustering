# Guaranteed-Separation Clustering (GSC)

**A lightweight robust clustering and patch-codebook purification library for edge AI.**

Guaranteed-Separation Clustering learns a finite set of clean prototypes under the `L_inf` metric, repairs overly close centroids, and provides a simple per-input margin test for assignment stability. For images, GSC can be placed in front of an already-trained classifier as a deterministic post-training purifier: split an image into local patches, map each patch to its nearest clean centroid, reconstruct the image, and run the unchanged model.

The implementation is intentionally model-agnostic. You can use the image API with any PyTorch classifier, or use the lower-level codebook directly on other bounded feature vectors.

## What this repository provides

- **Guaranteed-separation codebook construction** with `L_inf` nearest-centroid assignment.
- **Coordinate-wise box-center updates** aligned with the `L_inf` geometry.
- **Radius-based cluster splitting** and **centroid separation repair**.
- **Image purification** through non-overlapping patch-to-centroid replacement.
- **Per-patch stability certificates** based on the nearest-centroid margin.
- **Full-image conditional certificate checks** when every patch is stable.
- A **drop-in PyTorch preprocessing module** that can sit before an existing classifier.
- **Portable save/load** of learned codebooks as `.npz` files.
- Optional **BPDA-style PGD evaluation helpers** for nondifferentiable purification pipelines.

## Installation

Clone this repository, enter its root directory, and install it in editable mode:

```bash
pip install -e .
```

For development/testing:

```bash
pip install -e .[dev]
pytest -q
```

## Five-minute quick start

```python
import torch
from gsc import GSCImagePurifier

# Clean training images in NCHW format, normalized to [0, 1].
clean_train = torch.rand(256, 3, 32, 32)

# 1. Learn a clean patch codebook.
gsc = GSCImagePurifier(
    patch_size=2,
    epsilon=2/255,
    rho=0.20,
    initial_clusters=32,
    max_clusters=256,
).fit(clean_train, max_patches=100_000)

print(gsc.summary())

# 2. Purify new images.
x = torch.rand(8, 3, 32, 32)
x_purified = gsc(x)

# 3. Check the sufficient stability condition m_C(x) > 2 epsilon.
cert = gsc.certify(x, epsilon=2/255)
print("stable patches:", cert.stable_patch_fraction)
print("fully stable images:", cert.stable_image_fraction)

# 4. Save the learned codebook for deployment or later reuse.
gsc.save("my_gsc_codebook.npz")
```

A fully self-contained executable example is available at:

```bash
python examples/quickstart.py
```

## Put GSC in front of an existing classifier

GSC does not require retraining the downstream model.

```python
import torch.nn as nn

preprocessor = gsc.as_module()
defended_model = nn.Sequential(preprocessor, classifier)

logits = defended_model(images)
```

The classifier sees the centroid-reconstructed image while its weights remain unchanged.

For large training sets, learn the codebook directly from a loader:

```python
gsc = GSCImagePurifier(
    patch_size=2,
    epsilon=2/255,
    rho=0.20,
    initial_clusters=32,
    max_clusters=256,
).fit_loader(train_loader, max_patches=100_000)
```

The loader can yield images directly or `(images, labels, ...)`; only the image tensor is used to build the unsupervised codebook.

## The stability certificate

For a patch `x`, let `d1(x)` and `d2(x)` be the nearest and second-nearest centroid distances under `L_inf`. GSC defines the nearest-centroid margin

```text
m_C(x) = d2(x) - d1(x)
```

If

```text
m_C(x) > 2 * epsilon
```

then every perturbation `x_tilde` satisfying

```text
||x_tilde - x||_inf <= epsilon
```

keeps the same centroid assignment.

For a patched image, the reconstructed image is guaranteed unchanged only if **every patch** satisfies that sufficient condition. The package exposes both patch-level and image-level stability masks, so applications can use the local information directly rather than collapsing everything to one number.

See [docs/METHOD.md](docs/METHOD.md) for the short derivation.

## Use GSC as a generic robust clustering primitive

The image purifier is only one interface. The underlying codebook accepts any bounded feature matrix `X` with shape `[N, D]`:

```python
from gsc import GuaranteedSeparationCodebook

codebook = GuaranteedSeparationCodebook(
    initial_clusters=16,
    epsilon=0.02,
    rho=0.10,
    max_clusters=128,
).fit(X_clean)

cluster_ids = codebook.predict(X_new)
prototype_vectors = codebook.transform(X_new)
print(codebook.report_.as_dict())
```

This makes the same prototype geometry usable in settings such as sensor-state clustering, morphology grouping, compact symbolic representations, or other edge pipelines where stable prototype assignments are useful.

## Optional adaptive robustness evaluation

Nearest-centroid quantization is nondifferentiable. When evaluating adversarial robustness, a naive gradient attack can therefore be misleading. The package includes a BPDA-style straight-through PGD helper:

```python
from gsc.attacks import bpda_pgd_attack

x_adv = bpda_pgd_attack(
    classifier,
    images,
    labels,
    gsc.centroids_,
    eps=4/255,
    steps=40,
    patch_size=gsc.patch_size,
    order=gsc.order,
)
```

The true GSC transform is used in the forward pass and an identity straight-through approximation is used in the backward pass.

## Practical tuning

The most important parameters are:

| Parameter | Role |
|---|---|
| `patch_size` | Spatial granularity of the image representation. |
| `epsilon` | Desired centroid separation scale (`2 * epsilon`) and default certificate budget. |
| `rho` | Maximum desired within-cluster `L_inf` radius. |
| `initial_clusters` | Starting codebook resolution. |
| `max_clusters` | Upper bound after radius-driven splitting. |
| `max_patches` | Number of clean patches sampled for fitting. |
| `strict` | Whether fitting must satisfy both requested radius and separation checks. |

See [docs/TUNING.md](docs/TUNING.md) for guidance.

## Repository layout

```text
.
├── gsc/
│   ├── api.py            # high-level image API, save/load, module conversion
│   ├── codebook.py       # guaranteed-separation codebook construction
│   ├── purifier.py       # patch extraction, lookup, reconstruction
│   ├── certificates.py   # margin-based patch/image stability checks
│   └── attacks.py        # optional PGD and BPDA-style PGD helpers
├── examples/
│   ├── quickstart.py
│   ├── classifier_integration.py
│   └── tabular_clustering.py
├── docs/
│   ├── METHOD.md
│   ├── API.md
│   └── TUNING.md
├── tests/
│   └── test_core.py
├── pyproject.toml
├── CITATION.cff
└── README.md
```

## Design scope

GSC is designed for **bounded, fixed-dimensional representations** and uses deterministic nearest-centroid assignment under `L_inf`. For image purification, the current implementation uses non-overlapping square patches and expects spatial dimensions divisible by the patch size.

The margin condition is a sufficient certificate for assignment stability; it is intentionally not presented as a universal guarantee for inputs that fail the condition. If your application uses a different perturbation model, spatial transformations, unbounded features, or overlapping patches, adapt the geometry and certificate accordingly.

## Publication

This software implements the method introduced in:

> **Guaranteed-Separation Clustering for Robust Embedded Vision Inference**  
> Swarnava Dey, Pallab Dasgupta, and Partha P. Chakrabarti  
> 2nd International Conference on Intelligent Computing and Systems at the Edge (ICEdge), 2026.

The work continues the authors' broader line on symbolic/codebook inference for efficient and robust edge intelligence.

## Citation

If you use GSC in academic work, please cite the ICEdge 2026 paper. Citation metadata are provided in [`CITATION.cff`](CITATION.cff).
