"""Use the GSC codebook directly on generic bounded feature vectors."""
import numpy as np

from gsc import GuaranteedSeparationCodebook

rng = np.random.default_rng(0)
X = np.vstack([
    rng.normal(0.20, 0.02, size=(200, 6)),
    rng.normal(0.75, 0.02, size=(200, 6)),
]).clip(0, 1)

model = GuaranteedSeparationCodebook(
    initial_clusters=2,
    epsilon=0.05,
    rho=0.08,
    max_clusters=8,
    strict=False,
).fit(X)

print(model.report_.as_dict())
print("First 10 prototype assignments:", model.predict(X[:10]))
