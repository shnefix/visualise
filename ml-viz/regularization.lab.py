"""L1 and L2 regularization: the lab for ml-viz/regularization.html

Run:  python3 regularization.lab.py
Part 1 rebuilds the player's data and models in NumPy and checks every claim numerically.
Part 2 (PyTorch) trains the same penalised models with autograd and asserts they match part 1.
Part 3 runs the experiments: the lambda regimes, twin features, scaling, and 20 features of which 3 matter.
Objective everywhere:  J(w, b) = mean squared miss + lam * P(w).   b is never penalised.
"""
from decimal import Decimal, ROUND_HALF_UP
import math

import numpy as np


def check(name, value, decimals=2):
    # rounds like the player's JavaScript toFixed (ties away from zero)
    q = Decimal(float(value)).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
    print(f"CHECK {name} {abs(q) if q == 0 else q:f}")


# ---------------------------------------------------------------- the player's random numbers (mulberry32), so the houses are identical
def rng(seed):
    s = seed & 0xFFFFFFFF
    imul = lambda a, b: (a * b) & 0xFFFFFFFF
    def r():
        nonlocal s
        s = (s + 0x6D2B79F5) & 0xFFFFFFFF
        q = imul(s ^ (s >> 15), 1 | s)
        q = ((q + imul(q ^ (q >> 7), 61 | q)) & 0xFFFFFFFF) ^ q
        return ((q ^ (q >> 14)) & 0xFFFFFFFF) / 4294967296
    return r


def gauss(r):
    a = math.sqrt(-2 * math.log(1 - r()))
    return a * math.cos(2 * math.pi * r())


# ---------------------------------------------------------------- Part 1: NumPy, from scratch
P2 = lambda w: np.sum(np.square(w))
P1 = lambda w: np.sum(np.abs(w))
w = np.array([3., -2.])
check("P2", P2(w), 0)                      # 9 + 4 = 13
check("P1", P1(w), 0)                      # 3 + 2 = 5
check("saving_3_to_2", 3**2 - 2**2, 0)     # 5: a big weight is the cheapest place to save
check("saving_1_to_0", 1**2 - 0**2, 0)     # 1


def soft(u, t):
    """Pull u towards 0 by t; if it would cross 0, it stays at exactly 0."""
    return np.sign(u) * np.maximum(np.abs(u) - t, 0)  #? the soft threshold: keep the sign of u, shorten its size by t, never below 0


class Linear:
    """Least squares on features F (n, p) and targets y (n,), with either penalty."""
    def __init__(self, F, y):
        self.F, self.y = np.asarray(F, float), np.asarray(y, float)
        self.n, self.p = self.F.shape
        self.m, self.my = self.F.mean(0), self.y.mean()
        Z = self.F - self.m                          # centring removes b from the problem, so b stays unpenalised
        self.G = Z.T @ Z / self.n                    # (p, p)
        self.c = Z.T @ (self.y - self.my) / self.n   # (p,)
        assert self.G.shape == (self.p, self.p) and self.c.shape == (self.p,)

    def ridge(self, lam):
        # slope of J is 2(Gw - c) + 2 lam w = 0   ->   (G + lam I) w = c
        return np.linalg.solve(self.G + lam * np.eye(self.p), self.c)  #? solve for the w where the slope of J is zero: G and c come from the data, the penalty adds lam on the diagonal

    def lasso(self, lam):
        w = np.zeros(self.p)
        for _ in range(50000):                       # coordinate descent: one weight at a time, the others fixed
            old = w.copy()
            for j in range(self.p):
                tug = self.c[j] - self.G[j] @ w + self.G[j, j] * w[j]    # what the data still asks of weight j
                w[j] = soft(tug, lam / 2) / self.G[j, j]  #? the best value of weight j alone: soft-threshold its tug by half of lam, then divide by its curvature
            if np.max(np.abs(w - old)) < 1e-10:
                break
        return w

    def predict(self, w, F):
        return self.my + (np.asarray(F) - self.m) @ w

    def mse(self, w, F=None, y=None):
        F, y = (self.F, self.y) if F is None else (F, y)
        return np.mean((self.predict(w, F) - y) ** 2)

    def J(self, w, lam, P):
        return self.mse(w) + lam * P(w)  #? the regularized objective: data loss plus lam times the penalty

    def train(self, kind, lam, w0, lr, steps):
        w = np.array(w0, float)
        for _ in range(steps):
            g = 2 * (self.G @ w - self.c)            # slope of the data loss
            w = w - lr * (g + 2 * lam * w) if kind == "l2" else soft(w - lr * g, lr * lam)
        return w


def houses(seed, n, corr, w_star, noise, b=20.0):
    """Standardised features, built so that the best unpenalised weights are exactly w_star."""
    r, p, cols = rng(seed), len(w_star), []
    for _ in range(p + 1):
        v = np.array([gauss(r) for _ in range(n)])
        v = v - v.mean()
        for u in cols:
            v = v - np.mean(v * u) * u
        cols.append(v / np.sqrt(np.mean(v * v)))
    e = cols.pop()
    cols[1] = corr * cols[0] + math.sqrt(1 - corr**2) * cols[1]
    F = np.stack(cols, axis=1)
    return F, b + F @ np.array(w_star) + noise * e


# A. four features: area, distance, condition, street noise
W4 = np.array([3., -2., 1.5, -0.8])
F4, y4 = houses(5, 40, 0.5, W4, 0.5)
M4 = Linear(F4, y4)
assert np.allclose(M4.ridge(0), W4)                  # lam = 0 is plain training
w_weak = M4.train("l2", 0.5, W4, 0.05, 100)          # the L2 run of chapter 4
for j, v in enumerate(w_weak):
    check(f"l2_run_w{j+1}", v)
assert np.allclose(w_weak, M4.ridge(0.5), atol=1e-3)

LAM1 = 2.4
w_l1 = M4.lasso(LAM1)
give = M4.mse(w_l1) - M4.mse(W4)                     # training accuracy L1 gives up...
lo, hi = 0.0, 50.0
for _ in range(80):                                  # ...and the L2 lambda that gives up exactly as much
    mid = (lo + hi) / 2
    lo, hi = (lo, mid) if M4.mse(M4.ridge(mid)) - M4.mse(W4) > give else (mid, hi)
LAM2 = (lo + hi) / 2
w_l2 = M4.ridge(LAM2)
check("give_up", give)
check("lam_fair_l2", LAM2)
for j in range(4):
    check(f"fair_l1_w{j+1}", w_l1[j])
    check(f"fair_l2_w{j+1}", w_l2[j])
assert (w_l1 == 0).sum() == 2 and (w_l2 == 0).sum() == 0     # exactly zero, not "small"
assert np.array_equal(M4.train("l1", LAM1, W4, 0.05, 4000) == 0, w_l1 == 0)

# optimality of L1: active weights balance the pull; a dead weight's tug is weaker than lam
tug = -2 * (M4.G @ w_l1 - M4.c)
on = w_l1 != 0
assert np.allclose(tug[on], LAM1 * np.sign(w_l1[on]))
assert np.all(np.abs(tug[~on]) < LAM1)
# and no small random change of w lowers J
g = np.random.default_rng(0)
for lam, ww, P in [(LAM1, w_l1, P1), (LAM2, w_l2, P2)]:
    assert all(M4.J(ww, lam, P) <= M4.J(ww + 1e-2 * g.normal(size=4), lam, P) for _ in range(500))

# B. one weight, a data tug of 0.6 against lam = 1
check("tug_l2", 0.6 / 2, 1)                          # 2w = 0.6
assert soft(0.6, 1.0) == 0                           # 0.6 < 1: stays in the corner

# one standardised feature (curvature 1) whose unpenalised weight is z, lam = 1: the two closed forms of the notes
for nm, z in [("big", 3.0), ("small", 0.4)]:
    a, b = z / (1 + 1), soft(z, 1 / 2)
    grid = np.linspace(-4, 4, 800001)                # brute force agrees
    assert abs(grid[np.argmin((grid - z) ** 2 + grid ** 2)] - a) < 1e-4
    assert abs(grid[np.argmin((grid - z) ** 2 + np.abs(grid))] - b) < 1e-4
    check(f"x_z_{nm}", z, 1); check(f"x_one_l2_{nm}", a, 1); check(f"x_one_l1_{nm}", b, 1)

# C. the budget view: the lowest data loss inside a circle or a diamond, by brute force along the edge
M2 = Linear(F4[:, :2], y4)


def inside(M, r, p):
    a = np.linspace(-np.pi, np.pi, 720001)
    d = np.stack([np.cos(a), np.sin(a)])
    pts = r * d / np.sum(np.abs(d) ** p, axis=0) ** (1 / p)      # every point with size exactly r
    dw = pts - M.ridge(0)[:, None]
    return pts[:, np.argmin(np.sum(dw * (M.G @ dw), axis=0))]


for nm, r, p in [("circle", 1.5, 2), ("diamond", 1.0, 1)]:
    s = inside(M2, r, p)
    check(f"{nm}_w1", s[0]); check(f"{nm}_w2", s[1])
# same family of solutions: the ridge solution has the lowest loss of its own circle
wr = M2.ridge(0.8)
assert np.allclose(inside(M2, np.linalg.norm(wr), 2), wr, atol=1e-3)

# D. the wiggly curve: 11 waves of the area, 14 houses
truth = lambda x: 14 + 26 * (1 - np.exp(-2.6 * x)) / (1 - np.exp(-2.6))
waves = lambda x: -np.cos(np.pi * np.outer(x, np.arange(1, 12)))
r = rng(346)
X = np.array([(i + .12 + .76 * r()) / 14 for i in range(14)]); Y = np.array([truth(x) + 2.6 * gauss(r) for x in X])
XV = np.array([(i + .1 + .8 * r()) / 14 for i in range(14)]); YV = np.array([truth(x) + 2.6 * gauss(r) for x in XV])
WM, FV = Linear(waves(X), Y), waves(XV)
assert WM.F.shape == (14, 11)
score = lambda w: (WM.mse(w), WM.mse(w, FV, YV), int((w != 0).sum()))
tr0, va0, _ = score(WM.ridge(0))
check("train_none", tr0); check("unseen_none", va0)

# ---------------------------------------------------------------- Part 2: PyTorch
try:
    import torch
except ImportError:
    print("TORCH skipped (torch not installed)")
else:
    Xt, yt = torch.tensor(F4), torch.tensor(y4).unsqueeze(1)        # (40, 4), (40, 1)
    def fit(lam, kind, steps=1500, lr=0.12):
        lin = torch.nn.Linear(4, 1).double()
        with torch.no_grad():
            lin.weight.copy_(torch.tensor(W4)[None]); lin.bias.fill_(20.)
        # weight_decay = c adds c*w to the gradient; the slope of lam*w^2 is 2*lam*w, so c = 2*lam. The bias gets its own group: no decay.
        opt = torch.optim.SGD([{"params": [lin.weight], "weight_decay": 2 * lam if kind == "l2" else 0.0},
                               {"params": [lin.bias], "weight_decay": 0.0}], lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            torch.nn.MSELoss()(lin(Xt), yt).backward()
            opt.step()
            if kind == "l1":                                        # the penalty's own step: this is what lands on 0
                with torch.no_grad():
                    lin.weight.copy_(torch.nn.functional.softshrink(lin.weight, lr * lam))
        assert lin.weight.shape == (1, 4)
        return lin.weight.detach().numpy()[0]
    assert np.allclose(fit(LAM2, "l2"), w_l2, atol=1e-6)
    t1 = fit(LAM1, "l1")
    assert np.allclose(t1, w_l1, atol=1e-6) and (t1 == 0).sum() == 2
    # the trap: adding lam*|w| to the loss and using plain SGD jumps around 0 and never lands on it
    wt = torch.tensor(W4, requires_grad=True)
    for _ in range(1500):
        L = torch.mean((Xt @ wt + 20 - yt[:, 0]) ** 2) + LAM1 * wt.abs().sum()
        L.backward()
        with torch.no_grad():
            wt -= 0.12 * wt.grad; wt.grad = None
    assert (wt == 0).sum() == 0
    print("TORCH ok")

# ---------------------------------------------------------------- Part 3: experiments
lams = np.logspace(-2, 2, 49)
sweep = {k: [score(getattr(WM, k)(l)) for l in lams] for k in ("ridge", "lasso")}
for k in ("ridge", "lasso"):
    i = int(np.argmin([s[1] for s in sweep[k]]))
    check(f"best_{k}_lam", lams[i]); check(f"best_{k}_train", sweep[k][i][0]); check(f"best_{k}_unseen", sweep[k][i][1]); check(f"best_{k}_kept", sweep[k][i][2], 0)
    tr = [s[0] for s in sweep[k]]
    assert np.all(np.diff(tr) > -1e-9)                               # training error only ever rises with lam
for l in (0.03, 30):
    s = score(WM.ridge(l)); check(f"x_ridge_{l}_train", s[0]); check(f"x_ridge_{l}_unseen", s[1])

# twins: corr 0.95. Budgets of the player, then: does L1 always keep the same twin?
FT, yT = houses(9, 40, 0.95, [3.4, -0.4], 1.5)
MT = Linear(FT, yT)
check("twin_corr", np.corrcoef(FT.T)[0, 1])
for nm, rr, p in [("l1", 2.4, 1), ("l2", 1.45, 2)]:
    s = inside(MT, rr, p); check(f"twin_{nm}_w1", s[0]); check(f"twin_{nm}_w2", s[1])
# redraw the houses (sample with replacement) and refit: which twin does L1 favour?
def first_wins(F, y, lam=2.0, B=200):
    g = np.random.default_rng(1); wins = 0
    for _ in range(B):
        i = g.integers(0, len(y), len(y)); w = Linear(F[i], y[i]).lasso(lam); wins += w[0] > w[1]
    return 100 * wins / B
check("x_first_wins_lopsided", first_wins(FT, yT), 0)                # living area really is the better twin: L1 is steady
FE, yE = houses(9, 40, 0.95, [1.5, 1.5], 1.5)                        # now both twins matter equally
check("x_first_wins_equal", first_wins(FE, yE), 0)                   # the choice depends on which houses you happened to get

# scaling: area in a unit 10x smaller, so its numbers are 10x bigger
FS = F4.copy(); FS[:, 0] *= 10
wS = Linear(FS, y4).lasso(LAM1); wS[0] *= 10                         # back in the old unit, to compare
for j in range(3):
    check("unscaled_w1" if j == 0 else f"x_unscaled_w{j+1}", wS[j])

# transfer: 20 features, 30 examples, 3 that matter
r = rng(12); tw = np.zeros(20); tw[[2, 8, 15]] = 3, -2.2, 1.6
def make(n):
    F = np.array([[gauss(r) for _ in range(20)] for _ in range(n)])
    return F, np.array([20 + f @ tw + 2 * gauss(r) for f in F])
Fa, ya = make(30); Fv, yv = make(200); M = Linear(Fa, ya)
check("t20_none", M.mse(M.ridge(0), Fv, yv))
for k in ("ridge", "lasso"):
    best = min((getattr(M, k)(l) for l in np.logspace(-2, 1, 31)), key=lambda w: M.mse(w, Fv, yv))
    check(f"t20_{k}", M.mse(best, Fv, yv)); check(f"t20_{k}_kept", (best != 0).sum(), 0)
assert np.all(best[[2, 8, 15]] != 0)                                 # L1 found all three
