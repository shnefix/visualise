"""Bias and variance: the lab for ml-viz/bias-variance.html

Run:  python3 bias-variance.lab.py            (about 20-40 s, CPU only)
      python3 bias-variance.lab.py --plot     (also plots train/test error vs degree, if matplotlib is installed)

Part 1 rebuilds the player's experiment with NumPy: the same seeded generator, the same training sets,
       the same polynomial fits, and checks the decomposition numerically.
Part 2 PyTorch: not used (see the TORCH line). The decomposition is statistics, not autograd.
Part 3 runs the experiments: sample size, noise, ridge, other model families, Monte Carlo convergence.
Every number the player or the study notes state is printed as a CHECK line (checked by scripts/companion.mjs).
"""
import math
import sys
from decimal import Decimal, ROUND_HALF_UP

import numpy as np
from numpy.polynomial import legendre as L


def check(name, value, decimals=2):
    # Round like the player's JavaScript toFixed (ties away from zero), not like Python's f-string (ties to even).
    q = Decimal(float(value)).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
    print(f"CHECK {name} {q:f}")


# ---------------------------------------------------------------- Part 1: the experiment, from scratch
# A tiny seeded generator (mulberry32), bit-for-bit the same as the page's, so both draw the SAME training sets.
M32 = 0xFFFFFFFF


def imul(a, b):
    return (a * b) & M32


class Mulberry32:
    def __init__(self, seed):
        self.a = seed & M32

    def __call__(self):                       # one uniform number in [0, 1)
        self.a = (self.a + 0x6D2B79F5) & M32
        a = self.a
        t = imul(a ^ (a >> 15), 1 | a)
        t = ((t + imul(t ^ (t >> 7), 61 | t)) & M32) ^ t
        return ((t ^ (t >> 14)) & M32) / 4294967296

    def uniform(self, n):
        return np.array([self() for _ in range(n)])

    def integers(self, low, high, size):      # like numpy's Generator.integers: `size` ints in [low, high)
        return np.array([low + math.floor(self() * (high - low)) for _ in range(size)])

    def normal(self, n):                      # Box-Muller, the cosine half: one N(0, 1) per two uniforms
        out = []
        for _ in range(n):
            u1, u2 = 1 - self(), self()
            out.append(math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2))
        return np.array(out)


def seed_for(base, k):                        # training set k gets its own, decorrelated stream
    return (base ^ imul((k + 1) & M32, 0x9E3779B1)) & M32


SEED, N0, SIG0, T0, XQ = 2024, 18, 0.2, 200, 0.5
f = lambda x: np.sin(np.pi * x)               # the true function: hidden from every model
GRID = -1 + np.arange(101) * 0.02             # the unseen inputs; test error = average over this grid
G = len(GRID)
XQI = int(round((XQ + 1) / 0.02))             # x0 = 0.5 is grid point 75


def make_data(k, n=N0, sigma=SIG0, base=SEED):
    rng = Mulberry32(seed_for(base, k))
    x = -1 + (np.arange(n) + rng.uniform(n)) * 2 / n     # stratified: one x in each of n equal slots
    e = rng.normal(n)
    return x, f(x) + sigma * e


def fit_poly(x, y, d, lam=0.0):
    """Least squares in the Legendre basis (same functions as 1, x, ..., x^d, but well conditioned on [-1, 1]).
    Ridge: minimise |y - A c|^2 + lam * sum_{j>=1} c_j^2, solved as an ordinary least-squares problem on
    the stacked system [A; sqrt(lam) I] c = [y; 0]  (the intercept c0 is not penalised)."""
    A = L.legvander(x, d)                     # shape (n, d+1)
    if lam > 0:
        R = np.sqrt(lam) * np.eye(d + 1)[1:]  # (d, d+1)
        A, y = np.vstack([A, R]), np.r_[y, np.zeros(d)]
    return np.linalg.lstsq(A, y, rcond=None)[0]


def knn(x, y, k):
    def h(q):
        idx = np.argsort(np.abs(x - q), kind="stable")[:k]
        return y[idx].mean()
    return h


def tree(x, y, depth=99):
    """A regression tree: split where the two sides' squared error is smallest, recurse until `depth` or 1 point."""
    def sse(ix):
        mu = sum(y[i] for i in ix) / len(ix)
        return sum((y[i] - mu) ** 2 for i in ix)

    def build(ix, dep):
        m = sum(y[i] for i in ix) / len(ix)
        if dep == 0 or len(ix) < 2:
            return m
        s = sorted(ix, key=lambda i: x[i])
        best = None
        for j in range(1, len(s)):
            if x[s[j]] == x[s[j - 1]]:
                continue
            e = sse(s[:j]) + sse(s[j:])
            if best is None or e < best[0] - 1e-12:
                best = (e, (x[s[j]] + x[s[j - 1]]) / 2, s[:j], s[j:])
        if best is None:
            return m
        return (best[1], build(best[2], dep - 1), build(best[3], dep - 1))

    root = build(list(range(len(x))), depth)

    def h(q):
        nd = root
        while isinstance(nd, tuple):
            nd = nd[1] if q < nd[0] else nd[2]
        return nd
    return h


def bag(x, y, rng, B=50):
    """Bagging: B trees, each grown on a BOOTSTRAP sample, n draws with replacement from the n training points
    (so each tree sees a full-size resample: about 63% of the points, some of them repeated). Average their predictions."""
    trees = []
    for b in range(B):
        idx = rng.integers(0, len(x), size=len(x))
        trees.append(tree(x[idx], y[idx]))
    return lambda q: np.mean([t(q) for t in trees])


def fit_run(k, d, n=N0, sigma=SIG0):
    """Draw training set D_k and fit a degree-d polynomial to it: the code panel's helper."""
    x, y = make_data(k, n, sigma)
    A = L.legvander(x, d)
    return np.linalg.lstsq(A, y, rcond=None)[0]


_noise = {}


def fresh_noise(base, k):                     # new noisy observations for run k, independent of its training set
    if (base, k) not in _noise:
        _noise[(base, k)] = Mulberry32(seed_for((base ^ 0x5BD1E995) & M32, k)).normal(G)
    return _noise[(base, k)]


def run_mc(fam="poly", d=1, lam=0.0, k=1, depth=99, n=N0, sigma=SIG0, T=T0, base=SEED):
    """THE EXPERIMENT: T independent training sets -> T fitted models -> predictions P[k, g] on the grid."""
    P, train, direct = np.empty((T, G)), np.empty(T), np.empty(T)
    for r in range(T):
        x, y = make_data(r, n, sigma, base)
        if fam == "poly":
            c = fit_poly(x, y, d, lam)
            P[r], fx = L.legval(GRID, c), L.legval(x, c)
        else:
            h = knn(x, y, k) if fam == "knn" else tree(x, y, depth) if fam == "tree" else bag(x, y, Mulberry32(seed_for(777, r)))
            P[r], fx = [h(q) for q in GRID], np.array([h(q) for q in x])
        train[r] = np.mean((fx - y) ** 2)
        y_new = f(GRID) + sigma * fresh_noise(base, r)
        direct[r] = np.mean((y_new - P[r]) ** 2)              # error on fresh noisy points
    mean = P.mean(0)                                           # the average model, E_D[f_hat(x)]  #? the average model: average the predictions over the training sets (axis 0)
    var = P.var(0)                                             # spread across training sets (1/T)  #? the spread of the predictions across training sets, at each x
    b2 = np.mean((mean - f(GRID)) ** 2)                        # squared bias, averaged over x  #? squared bias: how far the average model is from the true f, averaged over x
    return dict(P=P, mean=mean, var=var, b2=b2, variance=var.mean(), noise=sigma ** 2,
                test=b2 + var.mean() + sigma ** 2, direct=direct.mean(), train=train.mean(), sigma=sigma, base=base)


def at(R, gi):
    """Pointwise view at grid point gi. Each run meets G fresh noisy observations there."""
    p, ft, T = R["P"][:, gi], f(GRID[gi]), R["P"].shape[0]
    E = np.array([fresh_noise(R["base"], r) for r in range(T)]) * R["sigma"]      # (T, G) fresh eps
    mean = p.mean()
    miss = (ft + E) - p[:, None]                                                    # Y - f_hat
    return dict(mean=mean, bias=mean - ft, b2=(mean - ft) ** 2, v=p.var(), sd=p.std(),
                total=(mean - ft) ** 2 + p.var() + R["sigma"] ** 2, direct=np.mean(miss ** 2),
                cross1=np.mean(2 * E * (ft - p[:, None])), cross2=np.mean(2 * (ft - mean) * (mean - p)),
                noise_hat=np.mean(E ** 2), p=p)


# --- chapter 1: one training set, three models, 40 new measurements
x0_, y0_ = make_data(0)
rng = Mulberry32(seed_for(SEED, -1))
tx = -1 + 2 * rng.uniform(40)
ty = f(tx) + SIG0 * rng.normal(40)
for d in (1, 5, 15):
    c = fit_poly(x0_, y0_, d)
    check(f"train0_d{d}", np.mean((L.legval(x0_, c) - y0_) ** 2), 3)        # 0.303, 0.037, 0.004
    te = np.mean((L.legval(tx, c) - ty) ** 2)
    check(f"test0_d{d}", te, 1 if te > 99 else 3)                           # 0.237, 0.054, 3066.0
    if d == 1:
        check("pred0_d1", L.legval(XQ, c), 2)                               # 0.49 at x0
check("f_x0", f(XQ), 2)
check("data_var", y0_.var(), 3)                # the variance of the y VALUES: not what "model variance" means

# --- the experiment for every degree (n = 18, sigma = 0.2, 200 runs)
BASE = [run_mc(d=d) for d in range(16)]
Q = [at(R, XQI) for R in BASE]
q1, q15 = Q[1], Q[15]
check("x0_mean_d1", q1["mean"], 3)             # 0.477
check("x0_bias_d1", q1["bias"], 3)             # -0.523
check("x0_lo_d1", q1["p"].min(), 2)
check("x0_hi_d1", q1["p"].max(), 2)
check("b2_d1", BASE[1]["b2"], 4)               # 0.2034
check("x0_sd_d1", q1["sd"], 3)
check("x0_var_d1", q1["v"], 4)
check("x0_sd_d15", q15["sd"], 3)
check("x0_var_d15", q15["v"], 3)
check("x0_var_ratio", q15["v"] / q1["v"], 1)
check("x0_bias_d15", q15["bias"], 3)
# the bridge: 5 runs at x0, degree 1 (A) and degree 15 (B); variance = mean squared deviation
A, B = q1["p"][:5], q15["p"][:5]
check("groupA_mean", A.mean(), 2)
check("groupB_mean", B.mean(), 2)
check("groupA_var", A.var(), 4)
check("groupB_var", B.var(), 3)
assert np.isclose(A.var(), np.mean((A - A.mean()) ** 2))

best = int(np.argmin([R["test"] for R in BASE]))
check("best_degree", best, 0)
for d in (1, 2, 3, 5, 15):
    dec = 1 if BASE[d]["test"] > 99 else 3
    check(f"test_d{d}", BASE[d]["test"], dec)
    check(f"{'' if d in (3, 5) else 'x_'}direct_d{d}", BASE[d]["direct"], dec)   # measured on fresh noisy points
check("train_d15", BASE[15]["train"], 4)
check("b2_d15", BASE[15]["b2"], 2)             # 34.48: inflated by Monte Carlo error (see Part 3)
check("var_d15", BASE[15]["variance"], 1)
check("var_d5", BASE[5]["variance"], 3)
check("b2_d5", BASE[5]["b2"], 4)

# --- why degree 15 is so extreme: where its variance lives (verified: not floating-point error, see Part 3)
R15 = BASE[15]
inner = np.abs(GRID) <= 0.8 + 1e-9
check("d15_var_inner", R15["var"][inner].mean(), 2)            # small between the dots
out = 0.0
for r in range(T0):
    xr, _ = make_data(r)
    beyond = (GRID < xr.min()) | (GRID > xr.max())             # extrapolation past this run's outermost points
    out += np.sum((R15["P"][r, beyond] - R15["mean"][beyond]) ** 2)
check("d15_out_pct", 100 * out / np.sum((R15["P"] - R15["mean"]) ** 2), 0)
assert all(BASE[d + 1]["train"] <= BASE[d]["train"] + 1e-12 for d in range(15))   # nested models: training error never rises

# --- the decomposition at x0 for the straight line, checked on numbers
# derivation identity (exact, for ANY set of runs): mean_k (f - p_k)^2 = (f - pbar)^2 + mean_k (pbar - p_k)^2
p, ft = q1["p"], f(XQ)
assert np.isclose(np.mean((ft - p) ** 2), (ft - p.mean()) ** 2 + p.var(), atol=1e-12)
assert abs(q1["cross2"]) < 1e-12               # the second cross term is exactly 0: deviations from a mean sum to 0
assert abs(q1["cross1"]) < 0.01                # the first is 0 only on average (new noise is independent of D)
assert abs(q1["direct"] - q1["total"]) < 0.01  # bias^2 + variance + sigma^2 matches the error measured directly
check("x0_b2_d1", q1["b2"], 3)                 # 0.274
check("x0_noise", SIG0 ** 2, 2)
check("x0_total_d1", q1["total"], 3)           # 0.318
check("x0_direct_d1", q1["direct"], 3)
check("x0_cross1", q1["cross1"], 3)
check("x_x0_noise_hat", q1["noise_hat"], 3)
# the one run drawn in the player: the line whose prediction wanders furthest from the average, among the first 20
deck = int(np.argmax(np.abs(p[:20] - p.mean())))
eps = SIG0 * fresh_noise(SEED, deck)[XQI]
check("dec_run", deck + 1, 0)
check("dec_Y", ft + eps, 3)
check("dec_fhat", p[deck], 3)
check("dec_miss", ft + eps - p[deck], 3)

print("TORCH n/a (the bias-variance decomposition is a statistical identity; no autograd or tensors involved)")

# ---------------------------------------------------------------- Part 3: experiments
# more data: variance falls, bias does not
for n in (50, 200):
    R15 = run_mc(d=15, n=n)
    check(f"var_d15_n{n}", R15["variance"], 3 if n == 50 else 4)       # 0.044, 0.0039
R1 = run_mc(d=1, n=200)
check("b2_d1_n200", R1["b2"], 4)                                         # still 0.2034
# more noise: sigma^2 and variance grow, bias does not
S5 = run_mc(d=5, sigma=0.5)
check("noise_s5", S5["noise"], 2)
check("var_d5_s5", S5["variance"], 3)
check("b2_d5_s5", S5["b2"], 4)              # zero-mean noise: same expected fit, so only Monte Carlo error moves this
check("x_var_ratio_s5", S5["variance"] / BASE[5]["variance"], 2)         # about (0.5/0.2)^2 = 6.25
# ridge on degree 15
LAMS = [0, 1e-4, 1e-3, 1e-2, 0.03, 0.1, 0.3, 1, 3, 10]
RID = {lam: run_mc(d=15, lam=lam) for lam in LAMS}
check("ridge_var_0.3", RID[0.3]["variance"], 3)
check("ridge_b2_0.3", RID[0.3]["b2"], 4)
check("ridge_test_0.3", RID[0.3]["test"], 3)
check("ridge_b2_10", RID[10]["b2"], 3)
check("ridge_var_10", RID[10]["variance"], 4)
check("ridge_var_1e-4", RID[1e-4]["variance"], 1)       # the first, tiny penalty: variance AND bias^2 both fall
check("ridge_b2_1e-4", RID[1e-4]["b2"], 2)
lam_min = min(LAMS, key=lambda l: RID[l]["b2"])
check("ridge_b2_min", RID[lam_min]["b2"], 4)            # past here, bias^2 rises with lambda
print(f"bias^2 is smallest at lambda = {lam_min}")
print("ridge, degree 15:  lambda  bias2  variance  test")
for lam in LAMS:
    print(f"   {lam:>7}  {RID[lam]['b2']:.4f}  {RID[lam]['variance']:.4f}  {RID[lam]['test']:.4f}")
# other model families, same data
K1, K9 = run_mc("knn", k=1), run_mc("knn", k=9)
check("knn1_b2", K1["b2"], 4)
check("knn1_var", K1["variance"], 3)
check("knn9_b2", K9["b2"], 3)
check("knn9_var", K9["variance"], 4)
TF, T1 = run_mc("tree", depth=99), run_mc("tree", depth=1)
check("tree_var", TF["variance"], 3)
check("tree1_b2", T1["b2"], 3)
BG = run_mc("bag")
check("bag_var", BG["variance"], 3)
check("bag_b2", BG["b2"], 4)
# Monte Carlo convergence: the bias^2 ESTIMATE carries var/T of noise, which matters when var is huge
R2000 = run_mc(d=15, T=2000)
check("b2_d15_T2000", R2000["b2"], 2)          # 34.48 at T=200 -> this
check("x_var_d15_T2000", R2000["variance"], 1)

# numerics: is degree 15's blow-up a floating-point artefact? Compare with a 60-digit solve on the worst-conditioned runs.
conds = [np.linalg.cond(L.legvander(make_data(r)[0], 15)) for r in range(T0)]
check("x_cond_max_d15", max(conds), 0)                    # ~1e4: well conditioned in the Legendre basis
try:
    import mpmath as mp
    mp.mp.dps = 60
    worst = 0.0
    for r in np.argsort(conds)[-3:]:
        x, y = make_data(int(r))
        A = mp.matrix(L.legvander(x, 15).tolist())
        c = mp.lu_solve(A.T * A, A.T * mp.matrix(y.tolist()))
        exact = np.array([float(sum(c[j] * mp.legendre(j, g) for j in range(16))) for g in GRID])
        worst = max(worst, np.max(np.abs(L.legval(GRID, fit_poly(x, y, 15)) - exact)))
    print(f"max |float64 - 60-digit| prediction gap, degree 15: {worst:.1e}  (so the instability is statistical, not numerical)")
except ImportError:
    print("mpmath not installed: skipping the 60-digit check")

print("\ndegree   train    bias2     var      sigma2   test(sum)  test(measured)")
for d, R in enumerate(BASE):
    print(f"{d:>4}  {R['train']:8.4f} {R['b2']:9.4f} {R['variance']:10.4f} {R['noise']:7.3f} {R['test']:10.4f} {R['direct']:10.4f}")

if "--plot" in sys.argv:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping the plot")
    else:
        ds = range(16)
        for key, lab in [("train", "training"), ("test", "expected test"), ("b2", "bias^2"), ("variance", "variance")]:
            plt.semilogy(ds, [R[key] for R in BASE], marker="o", label=lab)
        plt.axhline(SIG0 ** 2, ls="--", label="sigma^2")
        plt.xlabel("polynomial degree"); plt.ylabel("MSE (averaged over x)"); plt.legend(); plt.show()
