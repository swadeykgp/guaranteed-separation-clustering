# Method in software terms

Guaranteed-Separation Clustering (GSC) represents bounded inputs with a finite set of clean prototypes and uses nearest-prototype assignment under the \(L_\infty\) norm.

For a patch or bounded feature vector \(x\) and codebook \(\mathcal C=\{C_k\}\), the assignment is

\[
\eta(x)=\arg\min_k \|x-C_k\|_\infty.
\]

During fitting, GSC uses four operations:

1. **Assignment:** map each clean vector to its nearest centroid under \(L_\infty\).
2. **Box-center update:** for a fixed cluster, update each centroid coordinate to the midpoint between the minimum and maximum assigned values.
3. **Radius repair:** split clusters whose maximum within-cluster \(L_\infty\) radius exceeds `rho`, while `max_clusters` allows.
4. **Separation repair:** merge centroid pairs whose \(L_\infty\) separation is smaller than `2 * epsilon`.

The fitting objective and the certificate play different roles. Centroid separation is a **codebook construction rule**. Stability of a particular input is checked using its actual nearest-centroid margin.

## Patch stability certificate

Let \(d_1(x)\) and \(d_2(x)\) be the nearest and second-nearest centroid distances under \(L_\infty\). Define

\[
m_\mathcal C(x)=d_2(x)-d_1(x).
\]

If

\[
m_\mathcal C(x) > 2\varepsilon,
\]

then any perturbation \(\tilde x\) satisfying \(\|\tilde x-x\|_\infty\le\varepsilon\) keeps the same centroid assignment.

For an image decomposed into non-overlapping patches, the purified image is guaranteed unchanged only when **every patch** satisfies the sufficient condition.

## Why the factor `2 * epsilon` appears

A bounded perturbation can make the selected centroid up to \(\varepsilon\) farther away while simultaneously making a competing centroid up to \(\varepsilon\) closer. The clean margin can therefore shrink by at most \(2\varepsilon\). A strictly larger clean margin preserves the ordering of the nearest and second-nearest centroid distances.

## Computational profile

For `n` patches, `K` centroids and patch dimension `D`, online purification costs `O(n K D)` absolute differences and max reductions. The pairwise separation checks occur during codebook construction, not during deployment.
