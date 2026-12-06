# Tuning GSC

The main configuration parameters affect reconstruction quality, codebook size, and stable-assignment coverage.

## `patch_size`

Smaller patches reduce patch dimensionality and usually make prototype lookup easier. Larger patches can preserve more local structure but make the codebook problem harder and increase `D = patch_size^2 * channels`.

Start with `patch_size=2` for RGB images when the spatial dimensions are divisible by two.

## `epsilon`

`epsilon` controls the requested minimum centroid separation through `2 * epsilon` and is also the default budget used by the high-level certificate API.

Larger values ask for wider separation and are harder to satisfy without reducing codebook density. Treat it as a robustness-design parameter, not as a generic clustering tolerance.

## `rho`

`rho` limits the desired within-cluster L-infinity radius. Lower values encourage finer-grained reconstruction and more splitting; higher values permit coarser prototypes.

If fitting cannot satisfy both radius and separation constraints, possible responses are:

- reduce `epsilon`,
- increase `rho`,
- increase `max_clusters` when memory allows,
- revisit patch size or normalization.

## `initial_clusters` and `max_clusters`

`initial_clusters` controls the starting resolution. `max_clusters` bounds growth from radius-based splitting. Online lookup cost grows linearly with the final number of centroids.

## `max_patches`

The high-level image API samples clean training patches before fitting. Increase `max_patches` when the training set is diverse; decrease it for a faster exploratory fit.

## `strict`

With `strict=True`, fitting raises if the final sampled training geometry does not satisfy both radius and separation checks. This is useful when geometry is part of a deployment gate. With `strict=False`, inspect `purifier.summary()` and decide how to proceed.

## Input normalization

The default package assumes image values in `[0,1]`. If your deployment uses another bounded range, set `value_range=(low, high)` consistently during fit and inference.
