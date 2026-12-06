# API guide

## `GSCImagePurifier`

High-level interface for image use cases.

### Fit from a tensor

```python
from gsc import GSCImagePurifier

purifier = GSCImagePurifier(patch_size=2, epsilon=2/255)
purifier.fit(clean_images, max_patches=100_000)
```

### Fit from a loader

```python
purifier.fit_loader(train_loader, max_patches=100_000)
```

The loader may yield images directly or tuples/lists whose first item is the image tensor.

### Purify

```python
x_purified = purifier(x)
```

### Certify assignments

```python
result = purifier.certify(x, epsilon=2/255)
print(result.stable_patch_fraction)
print(result.stable_image_fraction)
```

### Save and load

```python
purifier.save("gsc_codebook.npz")
loaded = GSCImagePurifier.load("gsc_codebook.npz")
```

### Place GSC before a classifier

```python
import torch.nn as nn

defended_model = nn.Sequential(
    purifier.as_module(),
    classifier,
)
```

## `GuaranteedSeparationCodebook`

Use this lower-level class when your data are already bounded vectors rather than images.

```python
from gsc import GuaranteedSeparationCodebook

codebook = GuaranteedSeparationCodebook(
    initial_clusters=32,
    epsilon=0.01,
    rho=0.20,
    max_clusters=256,
).fit(X)

labels = codebook.predict(X_new)
representatives = codebook.transform(X_new)
```

## Functional API

The package also exports lower-level functions:

- `extract_patches_flat`
- `reconstruct_from_flat`
- `gsc_purify`
- `gsc_purify_straight_through`
- `patch_margins`
- `certify`

These are useful when integrating GSC into a custom training or evaluation pipeline.
