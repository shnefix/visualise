"""PCA: the lab for ml-viz/pca.html

Run:  python3 pca.lab.py
Part 1 reproduces every number in the player with NumPy and checks the derivation numerically.
Part 2 is PyTorch: torch.linalg.eigh and torch.pca_lowrank on the same data, asserted equal to part 1.
Part 3 runs the experiments: the units knob (Art x s), the transfer student, and the isotropic check.
Every number the player or the study notes state is printed as a CHECK line (checked by scripts/companion.mjs).
"""
from decimal import Decimal, ROUND_HALF_UP

import numpy as np


def check(name, value, decimals=2):
    # rounds like the player's JS toFixed (ties away from zero)
    q = Decimal(float(value)).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
    print(f"CHECK {name} {q:f}")


def pcs(Sigma):
    """Eigen-decomposition of a symmetric matrix, largest eigenvalue first.
    Sign convention (same as the player): each vector's largest component is positive."""
    lam, V = np.linalg.eigh(Sigma)          # eigh: symmetric input, ascending eigenvalues, orthonormal V
    lam, V = lam[::-1], V[:, ::-1].copy()
    for k in range(V.shape[1]):
        if V[np.argmax(np.abs(V[:, k])), k] < 0:
            V[:, k] *= -1
    return lam, V


# ---------------------------------------------------------------- Part 1: NumPy, from scratch
# rows: Amina, Ben, Chloe, Dev, Eli, Farah; cols: Maths, Physics, Art (same as the player)
R = np.array([[90, 85, 60], [70, 75, 85], [50, 45, 70],
              [80, 70, 40], [40, 50, 55], [60, 65, 50]], float)
n, d = R.shape
assert (n, d) == (6, 3)

mu = R.mean(axis=0)                          # [65, 65, 60]
X = R - mu                                   # centred: every column averages 0  #? centre every column
assert np.allclose(X.mean(axis=0), 0)

var = (X ** 2).mean(axis=0)                  # per-subject variance (divide by n)
total = var.sum()
check("var_maths", var[0], 1)                # 291.7
check("var_phys", var[1], 1)                 # 191.7
check("var_art", var[2], 1)                  # 208.3
check("total", total, 1)                     # 691.7
keep_naive = (var[0] + var[2]) / total       # drop Physics, keep the Maths-Art wall
check("keep_naive_pct", 100 * keep_naive, 1) # 72.3

# shadows on a unit direction u: s_i = x_i . u ; their spread = mean(s^2) (the mean of s is 0)
def spread(u):
    s = X @ u
    return np.mean(s ** 2)  #? the spread: the mean of the squared shadows (the data is centred)

e_maths = np.array([1., 0., 0.])
check("x_spread_maths", spread(e_maths), 1)  # 291.7, the rod along Maths

# the covariance matrix and the identity spread(u) = u^T Sigma u
Sigma = X.T @ X / n                          # (3,6) @ (6,3) -> (3,3)  #? the covariance table, from X alone
assert Sigma.shape == (3, 3)
check("cov_mp", Sigma[0, 1], 1)              # 216.7, Maths x Physics
check("x_cov_ma", Sigma[0, 2], 1)            # -25.0, Maths x Art
check("x_cov_pa", Sigma[1, 2], 1)            # 4.2, Physics x Art
rng = np.random.default_rng(0)
for _ in range(5):                           # derivation check: (1/n) sum (x_i.u)^2 == u^T Sigma u for any unit u
    u = rng.normal(size=3); u /= np.linalg.norm(u)
    assert np.isclose(spread(u), u @ Sigma @ u)
# covariance as the average signed rectangle area (the bridge beat)
check("x_amina_rect", X[0, 0] * X[0, 1], 0)  # 500 = 25 x 20
assert np.isclose(np.mean(X[:, 0] * X[:, 1]), Sigma[0, 1])

# eigenvectors: the directions Sigma only stretches
lam, V = pcs(Sigma)
check("lam1", lam[0], 1)                     # 465.2
check("lam2", lam[1], 1)                     # 209.1
check("lam3", lam[2], 1)                     # 17.4
pc1, pc2, pc3 = V[:, 0], V[:, 1], V[:, 2]
for j, nm in enumerate(["m", "p", "a"]):
    check(f"pc1_{nm}", pc1[j], 3)            # 0.783, 0.619, -0.066
assert np.isclose(lam.sum(), total)          # the eigenvalues share out the same total spread
assert np.allclose(V.T @ V, np.eye(3))       # orthonormal directions

# the Math Formula board: Sigma v row by row, then the common ratio
Sv = Sigma @ pc1
for j, nm in enumerate(["m", "p", "a"]):
    check(f"Sv_{nm}", Sv[j], 1)              # 364.0, 287.9, -30.8
assert np.allclose(Sv / pc1, lam[0])         # every entry gives the same ratio: an eigenvector
check("x_spread_pc1", spread(pc1), 1)        # 465.2 = lambda_1: the eigenvalue IS the spread along v

# the widest direction really is PC1: brute force over many unit directions
U = rng.normal(size=(20000, 3)); U /= np.linalg.norm(U, axis=1, keepdims=True)
spreads = np.einsum("ij,jk,ik->i", U, Sigma, U)
assert spreads.max() <= lam[0] + 1e-9 and spreads.max() > lam[0] - 1.0

# Sigma turns a generic direction: the Maths axis comes out turned towards Physics
Se = Sigma @ e_maths
turn = np.degrees(np.arccos(Se[0] / np.linalg.norm(Se)))
check("turn_maths_deg", turn, 0)             # 37 degrees

# keep two components
W = V[:, :2]                                 # (3, 2)
Z = X @ W                                    # (6, 2): two numbers per student  #? two scores per student: project onto the kept directions W
X_back = Z @ W.T                             # (6, 3): back onto the plane  #? rebuild three marks from two scores
keep2 = lam[:2].sum() / lam.sum()  #? the share of the total spread the first two directions keep
check("keep2_pct", 100 * keep2, 1)           # 97.5
lost = np.mean(np.sum((X - X_back) ** 2, axis=1))
assert np.isclose(lost, lam[2])              # the mean squared rebuild error = the dropped eigenvalue
check("x_amina_z1", Z[0, 0], 1)              # Amina's PC1 score
check("x_amina_z2", Z[0, 1], 1)

# ---------------------------------------------------------------- Part 2: PyTorch
try:
    import torch
except ImportError:
    print("TORCH skipped (torch not installed)")
else:
    Rt = torch.tensor(R, dtype=torch.float64)
    Xt = Rt - Rt.mean(dim=0)                                 # broadcasting: (6,3) - (3,)
    St = Xt.T @ Xt / Xt.shape[0]
    assert St.shape == (3, 3)
    lam_t, V_t = torch.linalg.eigh(St)                       # ascending, like NumPy
    assert torch.allclose(lam_t.flip(0), torch.tensor(lam.copy()))
    # the same directions up to sign: |v_torch . v_numpy| = 1
    assert torch.allclose((V_t.flip(1).T @ torch.tensor(V.copy())).diagonal().abs(), torch.ones(3, dtype=torch.float64))
    # SVD route (what libraries use): X = U S V^T, and S^2 / n are the eigenvalues of Sigma
    _, S_svd, Vh = torch.linalg.svd(Xt, full_matrices=False)
    assert torch.allclose(S_svd ** 2 / Xt.shape[0], torch.tensor(lam.copy()))
    Zt = Xt @ Vh[:2].T                                       # (6, 2), equal to Z up to the sign of each column
    assert Zt.shape == (6, 2)
    assert torch.allclose(Zt.abs(), torch.tensor(np.abs(Z)))
    print("TORCH ok")

# ---------------------------------------------------------------- Part 3: experiments
# (a) units: Art marked out of 10 (s = 0.1). Its variance shrinks 100x and it falls to the last component.
def scaled(s):
    Xs = X * np.array([1., 1., s])
    return pcs(Xs.T @ Xs / n)

lam01, V01 = scaled(0.1)
check("x_var_art_s01", var[2] * 0.01, 2)     # 2.08
check("lam3_s01", lam01[2], 2)               # 1.87, and its vector is almost pure Art
assert abs(V01[2, 2]) > 0.98
# the switch: PC1 turns to Art roughly when s^2 * var(Art) passes lambda_1
s_switch = np.sqrt(lam[0] / var[2])
check("s_switch", s_switch, 1)               # 1.5
for s in [0.1, 1.0, 1.4, 1.6, 2.0]:
    l, Vs = scaled(s)
    print(f"  s={s:.1f}  spreads={np.round(l, 1)}  PC1 Art weight^2={Vs[2, 0]**2:.2f}")
# standardising removes the unit dependence: the correlation matrix is the same for every s
corr = lambda s: np.corrcoef((X * np.array([1, 1, s])).T)
assert np.allclose(corr(0.1), corr(3.0))

# (b) transfer: a new student through the trained pipeline (training mean, training PCs)
g_raw = np.array([75., 80., 90.])
g = g_raw - mu
z = g @ W  #? project the new student (already centred as g) onto the components
g_back = z @ W.T
check("gil_z1", z[0], 1)                     # 15.1
check("gil_z2", z[1], 1)                     # 31.5
check("gil_err", np.linalg.norm(g - g_back), 1)   # 2.5 marks off
assert np.isclose(np.linalg.norm(g - g_back), abs(g @ pc3))
for j, nm in enumerate(["m", "p", "a"]):
    check(f"x_gil_back_{nm}", (g_back + mu)[j], 1)

# (c) the mastery check: uncorrelated subjects with equal spread -> Sigma = c I, every direction ties
Siso = np.eye(3) * total / 3
spreads_iso = np.einsum("ij,jk,ik->i", U, Siso, U)
assert np.allclose(spreads_iso, total / 3)

# sklearn, if installed: the same numbers from the real library (it divides by n-1, ratios agree)
try:
    from sklearn.decomposition import PCA
except ImportError:
    print("sklearn not installed: skipped the library comparison")
else:
    p = PCA(n_components=2).fit(R)
    assert np.allclose(p.explained_variance_ratio_, lam[:2] / lam.sum())
    assert np.allclose(np.abs(p.components_), np.abs(W.T))
    check("x_evr1", p.explained_variance_ratio_[0], 3)   # 0.673
    check("x_evr2", p.explained_variance_ratio_[1], 3)   # 0.302
