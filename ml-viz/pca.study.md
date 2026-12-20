# Principal component analysis: study notes

**Player:** `pca.html` · **Lab:** `python3 pca.lab.py` · **Cards:** import `pca.anki.txt` into Anki (File → Import)

## Core idea

Centre the data. Any unit direction u then gives every data point a single number, its shadow xᵢ·u, and those shadows have a spread (their variance). PCA looks for the direction whose shadows spread the most. The spread along u turns out to be uᵀΣu, so the data only matter through the covariance matrix Σ. The direction that maximises it is the eigenvector of Σ with the largest eigenvalue, and that eigenvalue *is* the spread. The next directions are the next eigenvectors, each at right angles to the ones before. Keeping the top k and projecting onto them compresses the data and loses exactly the eigenvalues you dropped.

## Before you start

Nothing beyond the player. Mean, variance and the dot product are assumed. Projection, covariance and eigenvectors are each bridged once in the player, on the same six students.

## The central equation

$$ \Sigma v = \lambda v, \qquad \Sigma = \tfrac{1}{n} X^\top X $$

**Meaning.** X is the centred data (one row per student). Σ is 3×3: variances on the diagonal, covariances off it. v is a unit direction, λ a number. The equation says Σ sends v to a multiple of itself: it stretches v without turning it.

**Origin.** We want the direction of maximum spread, so that a single number per point loses as little as possible. The naive answer (keep the subjects with the biggest variance) ignores that subjects move together. Dropping Physics keeps only 72.3% of the spread.

**Derivation.**

1. Shadow of point i on a unit vector u: $s_i = x_i^\top u$. *(Definition of the scalar projection, valid because |u| = 1.)*
2. Spread: $\tfrac1n\sum_i s_i^2$. *(Variance; the mean of the shadows is 0 because X is centred: $\tfrac1n\sum_i x_i^\top u = \bar x^\top u = 0$.)*
3. $\tfrac1n\sum_i (u^\top x_i)(x_i^\top u) = u^\top\big(\tfrac1n\sum_i x_i x_i^\top\big)u = u^\top \Sigma u$. *(A scalar equals its transpose; u doesn't depend on i, so it comes out of the sum.)*
4. **The hard step.** Maximise $u^\top\Sigma u$ subject to $u^\top u = 1$. Lagrangian: $\mathcal L = u^\top\Sigma u - \lambda(u^\top u - 1)$. The gradient is $2\Sigma u - 2\lambda u$, using $\nabla_u(u^\top A u) = 2Au$ for a symmetric A. Setting it to zero gives **Σu = λu**. Geometrically: at the top of the hill on the sphere of directions, the gradient 2Σu may only point straight out of the sphere (along u), never sideways.
5. At such a u: $u^\top\Sigma u = u^\top\lambda u = \lambda$. *(|u| = 1.)* So every eigenvector is a stationary point, and its spread is its eigenvalue. The **largest** λ is the maximum: PC1.
6. PC2: maximise again with the extra constraint u ⟂ PC1. The answer is the eigenvector with the next-largest λ. Eigenvectors of a symmetric matrix are orthogonal, so the constraint holds automatically.

**Parameters.** PCA itself has one choice, k (how many components to keep), plus a preprocessing choice: the units or scaling of each feature. Rescaling a feature changes Σ, and with it the answer (Transfer and limits).

*Reconstruct it from:* shadow = dot product → spread = uᵀΣu → maximise on the unit sphere → Lagrange → Σu = λu.

## Symbols

| Symbol | Meaning | Shape | In the example |
|---|---|---|---|
| R | raw scores | (6, 3) | Maths, Physics, Art per student |
| μ | column means | (3,) | (65, 65, 60) |
| X | centred data R − μ | (6, 3) | Amina: (25, 20, 0) |
| u | a unit direction | (3,) | (1, 0, 0) along Maths |
| Σ | covariance (1/n) XᵀX | (3, 3) | diagonal 291.7, 191.7, 208.3 |
| λₖ | k-th eigenvalue = spread along PCk | scalar | 465.2, 209.1, 17.4 |
| vₖ | k-th eigenvector (PCk) | (3,) | PC1 = (0.783, 0.619, −0.066) |
| W | top-k eigenvectors as columns | (3, k) | (3, 2) |
| Z | scores XW | (6, k) | two numbers per student |

## Shapes

| Tensor | Shape | Why |
|---|---|---|
| Xᵀ X | (3, 6)·(6, 3) → (3, 3) | inner 6 (students) is summed away: one entry per pair of subjects |
| Σ v | (3, 3)·(3,) → (3,) | each row of Σ dotted with v |
| Z = X W | (6, 3)·(3, 2) → (6, 2) | each student dotted with each kept direction |
| X_back = Z Wᵀ | (6, 2)·(2, 3) → (6, 3) | back to three subjects, on the plane |

The rule: (a, **b**)·(**b**, c) → (a, c). NumPy's `eigh` returns eigenvectors as **columns** and in **ascending** order. scikit-learn's `components_` stores them as **rows**.

## Worked numbers

- Variances: Maths 291.7, Physics 191.7, Art 208.3. Total 691.7.
- Dropping Physics keeps 72.3% of the spread.
- Covariance of Maths and Physics 216.7. Maths–Art −25.0, Physics–Art 4.2. Amina's rectangle: 25 × 20 = 500.
- Eigenvalues 465.2, 209.1, 17.4 (they sum to 691.7). PC1 = (0.783, 0.619, −0.066).
- Σ·PC1 = (364.0, 287.9, −30.8). Divide entry by entry by PC1 and every ratio is 465.2.
- Σ turns the Maths direction by 37°: it is not an eigenvector.
- Keeping PC1 + PC2 keeps 97.5%. Amina's two numbers: 31.9 and 2.1.

## Mental model

A cloud of points and a sphere of directions around it, each direction painted by how widely the cloud's shadow spreads along it. The brightest spot is PC1. Σ squashes that sphere into an ellipsoid whose axes are the eigenvectors and whose axis lengths are the eigenvalues. Keep the long axes, drop the short ones.

## Misconceptions

- **"PC1 is the feature with the largest variance."** No. Maths has the largest single variance (291.7), but PC1 mixes Maths and Physics and reaches 465.2, because they co-vary.
- **"PCA is unit-free."** It ranks directions by raw variance. Marking Art out of 10 drops it from PC2 to PC3. Standardise the features when their units aren't comparable.
- **"The principal components are the original features, reordered."** They are new axes, weighted mixes of all the features. Only in special cases (zero covariance) do they line up with the original axes.
- **"The sign of a component means something."** v and −v are both eigenvectors. Libraries may flip signs between runs or versions.
- **"Low-variance directions are noise."** Here PC3 is the Maths−Physics gap, a real (small) signal. PCA drops it only because it is small.

## Transfer and limits

- **Units (the tweak).** Multiply Art by s. At s = 0.1, Art's variance falls from 208.3 to 2.08 and Art becomes PC3 (spread 1.87). Around s = 1.5, s²·208.3 passes λ₁ and PC1 swings to Art. Standardising (dividing each column by its std) makes the result the same for every s: the lab asserts that the correlation matrix doesn't change.
- **A new input.** Gil (75, 80, 90): centre with the *training* mean, then project: z = (15.1, 31.5). Rebuilt: (76.5, 78.1, 90.2), 2.5 marks off. That error is exactly the size of Gil's PC3 component.
- **No preferred direction.** If Σ = cI, every unit u gives the same spread, every direction is an eigenvector, and the components are arbitrary.
- **Assumptions.** PCA finds *linear* directions of *variance*. A curved cloud (points on a circle or a spiral) needs a non-linear method (kernel PCA, autoencoders). High variance isn't automatically relevance to a label.

## What the picture simplifies

- Six points can't support statistical claims. The example is chosen to make the geometry visible, not to make claims about real students.
- Σ divides by n. `np.cov` and scikit-learn's `explained_variance_` divide by n − 1. The directions and the ratios are identical; the variances scale by 6/5.
- The ellipsoid is drawn at scale R/λ₁; its third axis is very thin (17.4 vs 465.2).
- Interpreting PC1 as "science" is a reading of *this* data, not something PCA guarantees.

## In real systems

- **Compression and preprocessing:** reduce hundreds of correlated features before a model, or whiten them. Choose k from the explained-variance curve (e.g. keep 95%).
- **How it is computed:** libraries don't form Σ. They take the SVD of centred X = USVᵀ; the rows of Vᵀ are the PCs and S²/n the eigenvalues (asserted in the lab). Randomised SVD handles large matrices.
- **Visualising embeddings:** projecting 768-dimensional embeddings onto PC1–PC2 gives a 2-D map that keeps the most variance any linear 2-D view can.

## Code

`python3 pca.lab.py`. Part 1 rebuilds every number in the player with NumPy, checks the identity spread(u) = uᵀΣu on random directions, and brute-forces 20,000 directions to confirm none beats λ₁. Part 2 does the same in PyTorch with `torch.linalg.eigh` and the SVD route. Part 3 runs the units knob, Gil, and the isotropic case.

## Active recall

1. **Explain** why the widest direction is tilted between Maths and Physics rather than along Maths.
   <details><summary>Answer</summary>The students who are above average in Maths are mostly above average in Physics (positive covariance). A direction that reads both subjects adds their spreads plus twice their covariance, so it spreads the students further than either subject alone.</details>
2. **Reconstruct** spread(u) = uᵀΣu from the definition of the shadow.
   <details><summary>Answer</summary>sᵢ = xᵢᵀu; spread = (1/n)Σ sᵢ² = (1/n)Σ uᵀxᵢxᵢᵀu = uᵀ[(1/n)Σ xᵢxᵢᵀ]u = uᵀΣu. Centring makes the shadows' mean 0.</details>
3. **Justify** why the maximiser satisfies Σu = λu.
   <details><summary>Answer</summary>Maximise uᵀΣu with uᵀu = 1. The Lagrangian's gradient 2Σu − 2λu = 0 gives Σu = λu. At a maximum on the sphere the gradient has no tangential part.</details>
4. **Compute** the spread along PC1 from its eigenvalue, and the fraction kept with two components.
   <details><summary>Answer</summary>Spread = λ₁ = 465.2. Kept with two: (465.2 + 209.1)/691.7 = 97.5%.</details>
5. **Predict** what happens to the components if Art is marked out of 10.
   <details><summary>Answer</summary>Art's variance falls 100× (to 2.08), so the Art direction becomes the smallest component, PC3 (1.87).</details>
6. **Apply** the trained PCA to Gil (75, 80, 90).
   <details><summary>Answer</summary>Subtract (65, 65, 60) → (10, 15, 30); dot with PC1 and PC2 → (15.1, 31.5); rebuild → (76.5, 78.1, 90.2), error 2.5.</details>
7. **Limit:** name a dataset where PCA's first component is misleading.
   <details><summary>Answer</summary>Points on a circle or a curve: there is no single long linear direction. Or features in wildly different units, where the biggest unit wins.</details>
8. **Connect:** how do libraries get the components without forming Σ?
   <details><summary>Answer</summary>The SVD of the centred X: X = USVᵀ, so XᵀX/n = V(S²/n)Vᵀ. The rows of Vᵀ are the PCs and S²/n the eigenvalues. It is numerically more stable and cheaper for wide data.</details>

## Revision schedule

| When | Activity | Uses |
|---|---|---|
| Immediately | Write the mental model and Σv = λv with its derivation from memory | Mental model, central equation |
| Day 1 | Answer the active-recall questions without the player | Active recall |
| Day 3 | Change the scores in `pca.lab.py` part 3, predict PC1 first, then run it | Transfer, lab |
| Day 7 | Explain PCA aloud, including the units limit; derive the Lagrange step again | Everything |
| Day 14 | Implement PCA via the SVD from a blank file and compare with the lab | In real systems |

## Sources

- Pearson, K. (1901). On lines and planes of closest fit to systems of points in space. *Philosophical Magazine*, 2(11), 559–572.
- Hotelling, H. (1933). Analysis of a complex of statistical variables into principal components. *Journal of Educational Psychology*, 24, 417–441.
- Jolliffe, I. T. (2002). *Principal Component Analysis*, 2nd ed. Springer.
- Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*, ch. 12.1. Springer.
