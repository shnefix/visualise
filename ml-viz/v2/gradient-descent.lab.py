"""Gradient descent: the lab for the gradient-descent explainer (assets/player-template.html).

Run:  python3 gradient-descent.lab.py
Part 1 reproduces the player's numbers with NumPy and checks every derivation step numerically.
Part 2 builds the same thing in PyTorch (autograd, torch.optim.SGD, nn.Linear) and asserts it matches part 1.
Part 3 runs the experiments: the learning-rate regimes, and the transfer to a non-convex function.
Every number the player or the study notes state is printed as a CHECK line (checked by scripts/companion.mjs).
"""
from decimal import Decimal, ROUND_HALF_UP

import numpy as np


def check(name, value, decimals=2):
    # Round like the player's JavaScript toFixed (ties away from zero), not like Python's f-string (ties to even):
    # 14.25 must print as 14.3 in both, or the lab and the player disagree.
    q = Decimal(float(value)).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
    print(f"CHECK {name} {q:f}")   # :f = never exponent notation (Decimal prints 3.48E-7 otherwise)


# ---------------------------------------------------------------- Part 1: NumPy, from scratch
x = np.array([-1., 0., 1.])          # same three points as the player
y = np.array([0., 3., 3.])


def loss(w, b):
    r = (w * x + b) - y              # the misses r_i = y_hat_i - y_i
    return np.mean(r ** 2)           # L = (1/3) sum r_i^2


def grad(w, b):
    r = (w * x + b) - y
    dw = 2 * np.mean(r * x)          # dL/dw = (2/3) sum r_i x_i   (chain rule: d(r^2)/dw = 2r * x)
    db = 2 * np.mean(r)              # dL/db = (2/3) sum r_i       (d(r^2)/db = 2r * 1)
    return np.array([dw, db])


w0, b0, lr = -1.0, 4.5, 0.3
check("w0", w0, 0)                          # the bad first guess: w = -1, b = 4.5
check("b0", b0, 1)
r0 = (w0 * x + b0) - y
for i, yh in enumerate(w0 * x + b0):
    check(f"yhat{i}", yh, 1)                  # predictions 5.5, 4.5, 3.5
check("L0", loss(w0, b0))                     # 10.92
for i, ri in enumerate(r0):
    check(f"r{i}", ri, 1)                     # 5.5, 1.5, 0.5
g0 = grad(w0, b0)
check("dLdw0", g0[0])                         # -3.33
check("dLdb0", g0[1])                         # 5.00
check("x_sum_r", r0.sum(), 1)                 # 7.5 = 5.5 + 1.5 + 0.5

# derivation check 1: the formula equals a finite-difference slope (the "slice" in the player)
h = 1e-6
fd = np.array([(loss(w0 + h, b0) - loss(w0 - h, b0)) / (2 * h),
               (loss(w0, b0 + h) - loss(w0, b0 - h)) / (2 * h)])
assert np.allclose(g0, fd, atol=1e-5), (g0, fd)

# derivation check 2: first-order Taylor, L(theta + d) ~ L(theta) + grad . d, with an error that is SECOND order:
# shrink the step 10x and the error shrinks ~100x. That's why the rule only trusts the slope for small steps.
def taylor_error(s):
    d = -s * g0
    return abs(loss(w0 + d[0], b0 + d[1]) - (loss(w0, b0) + g0 @ d))
ratio = taylor_error(1e-2) / taylor_error(1e-3)
assert 99 < ratio < 101, ratio

# derivation check 3: -grad is the steepest descent direction among all unit directions
angles = np.linspace(0, 2 * np.pi, 3600, endpoint=False)
units = np.stack([np.cos(angles), np.sin(angles)], axis=1)
slopes = units @ g0                                    # directional derivative grad . u = |grad| cos(phi)
best = units[np.argmin(slopes)]
assert np.allclose(best, -g0 / np.linalg.norm(g0), atol=1e-3)
check("x_grad_norm", np.linalg.norm(g0))               # |grad L| = 6.01: the steepest slope there is
# ...but steepest is not "towards the minimum": the bowl curves differently along w and b
to_min = np.array([1.5, 2.0]) - np.array([w0, b0])
angle = np.degrees(np.arccos((-g0) @ to_min / (np.linalg.norm(g0) * np.linalg.norm(to_min))))
check("x_angle_to_min", angle, 1)                      # 11.3 degrees off

# one step
w1, b1 = np.array([w0, b0]) - lr * g0
check("w1", w1, 1)                            # -1.0 -> 0.0
check("b1", b1, 1)                            #  4.5 -> 3.0
check("L1", loss(w1, b1))                     # 10.92 -> 3.00
check("lr_main", lr, 1)


def run(lr, n, w=w0, b=b0, cap=60):
    path = [(w, b, loss(w, b))]
    for _ in range(n):
        if not np.isfinite(path[-1][2]) or path[-1][2] > cap:
            break
        gw, gb = grad(w, b)
        w, b = w - lr * gw, b - lr * gb
        path.append((w, b, loss(w, b)))
    return path


main = run(0.3, 12)
check("L_main_end", main[-1][2])              # settles at 0.50

# the optimum: x is centred, so w* = sum(xy)/sum(x^2) and b* = mean(y)
w_star, b_star = (x @ y) / (x @ x), y.mean()
check("w_star", w_star, 1)                    # 1.5
check("b_star", b_star, 0)                    # 2
check("L_min", loss(w_star, b_star))          # 0.50: three non-collinear points, so the best line still misses
assert np.allclose(grad(w_star, b_star), 0)

# curvature: the Hessian of this quadratic loss is constant
H = 2 * np.array([[np.mean(x * x), np.mean(x)],
                  [np.mean(x),     1.0       ]])
assert H[0, 1] == 0                           # sum x_i = 0 (centred data) -> no cross term -> directions decouple
lam_w, lam_b = H[0, 0], H[1, 1]
check("x_lam_w", lam_w)                       # 1.33  (= 4/3); this older player copy never shows it, so companion-only
check("lam_b", lam_b, 0)                      # 2
check("bounce_lr", 1 / lam_b, 1)              # 0.5: b starts to bounce
check("diverge_lr", 2 / lam_b, 1)             # 1.0: b blows up

# the per-direction error factor (1 - lr * lambda), the "why" behind the learning-rate chapter
for name, eta in [("main", 0.3), ("big", 0.9), ("diverge", 1.2), ("small", 0.02)]:
    fw, fb = 1 - eta * lam_w, 1 - eta * lam_b
    check(f"x_factor_b_{name}", fb)
    check(f"x_factor_w_{name}", fw)
# with a quadratic loss the update is exactly e_{k+1} = (1 - eta*lambda) e_k per direction:
e = np.array([w0 - w_star, b0 - b_star])
for _ in range(5):
    e_next = e - 0.3 * (H @ e)
    assert np.allclose(e_next, np.array([1 - 0.3 * lam_w, 1 - 0.3 * lam_b]) * e)
    e = e_next

# ---------------------------------------------------------------- Part 2: PyTorch
try:
    import torch
except ImportError:
    print("TORCH skipped (torch not installed)")
else:
    xt, yt = torch.tensor(x), torch.tensor(y)                     # shape (3,), float64 like NumPy
    w = torch.tensor(w0, dtype=torch.float64, requires_grad=True)  # scalars: shape ()
    b = torch.tensor(b0, dtype=torch.float64, requires_grad=True)
    L = torch.mean((w * xt + b - yt) ** 2)
    L.backward()                                                    # autograd applies the same chain rule
    assert np.allclose([w.grad.item(), b.grad.item()], g0)          # -3.33, 5.00

    opt = torch.optim.SGD([w, b], lr=0.3)                           # theta <- theta - lr * grad
    for k in range(12):
        opt.zero_grad()                                             # .backward() accumulates: reset each step
        L = torch.mean((w * xt + b - yt) ** 2)
        L.backward()
        opt.step()
        if k == 0:
            assert np.isclose(w.item(), w1) and np.isclose(b.item(), b1)
    assert np.isclose(L.item(), main[-2][2])                        # loss before the 12th step, same path

    # the same model as a layer: nn.Linear(1, 1) stores weight (1, 1) and bias (1,), computes X @ W.T + b
    lin = torch.nn.Linear(1, 1).double()
    with torch.no_grad():
        lin.weight.fill_(w0); lin.bias.fill_(b0)
    X = xt.unsqueeze(1)                                             # (3,) -> (3, 1): batch of 3, 1 feature
    out = lin(X)
    assert X.shape == (3, 1) and lin.weight.shape == (1, 1) and out.shape == (3, 1)
    mse = torch.nn.MSELoss()(out, yt.unsqueeze(1))                  # reduction='mean' -> the same 1/3
    mse.backward()
    assert np.isclose(lin.weight.grad.item(), g0[0]) and np.isclose(lin.bias.grad.item(), g0[1])
    print("TORCH ok")

# ---------------------------------------------------------------- Part 3: experiments
big, div, small = run(0.9, 20), run(1.2, 6, cap=40), run(0.02, 30)
check("lr_big", 0.9, 1)
check("lr_diverge", 1.2, 1)
check("lr_small", 0.02)
for k, p in enumerate(div):
    check(f"L_div{k}", p[2], 1)               # 10.9 -> 14.3 -> 25.0 -> 47.8 (the player rounds with JS toFixed)
check("L_small_end", small[-1][2])            # 1.86 after 30 steps: safe but slow
assert all(b2[2] <= b1_[2] + 1e-12 for b1_, b2 in zip(main, main[1:]))   # main run: loss never goes up

# a different start, same rule (for a recall question)
wq, bq = np.array([0.0, 0.0]) - 0.3 * grad(0.0, 0.0)
check("x_from00_w", wq)
check("x_from00_b", bq)

# Transfer: a non-convex 1-D function, f(u) = u^4 - 3u^2 + u. Same rule, but now the start decides the answer.
f = lambda u: u ** 4 - 3 * u ** 2 + u
df = lambda u: 4 * u ** 3 - 6 * u + 1
for name, u0 in [("right", 2.0), ("left", -2.0), ("near0", 0.1)]:
    u = u0
    for _ in range(200):
        u -= 0.02 * df(u)
    assert abs(df(u)) < 1e-6
    check(f"x_nc_{name}_start", u0, 1)
    check(f"x_nc_{name}_end", u)
    check(f"x_nc_{name}_f", f(u))
roots = np.sort(np.roots([4, 0, -6, 1]).real)        # stationary points: two minima and a local maximum between
check("x_nc_max", roots[1])
