"""Backpropagation: the lab for backprop.html (the "Help me understand backpropagation" walkthrough).

Run:  python3 backprop.lab.py
Part 1 (NumPy): forward pass, the chain-rule bridge, the backward pass node by node, the vectorised form with shapes,
                and every gradient checked against finite differences (the naive method), whose cost is counted.
Part 2 (PyTorch): the same network as tensors and as nn.Linear layers; autograd must match every hand gradient.
Part 3 (experiments): one training step, then the transfer: deeper sigmoid chains shrink the gradient; ReLU doesn't
                      (until a unit dies).
Every number the study notes quote is printed as a CHECK line (scripts/companion.mjs checks them).
"""
from decimal import Decimal, ROUND_HALF_UP

import numpy as np


def check(name, value, decimals=3):
    # rounds like the player's JS toFixed (ties away from zero), so lab, notes and player print the same digits
    q = Decimal(float(value)).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
    print(f"CHECK {name} {q:f}")   # :f = never exponent notation (Decimal prints 3.48E-7 otherwise)


sig = lambda z: 1 / (1 + np.exp(-z))

# ---------------------------------------------------------------- the running example: a 2-2-1 network
x = np.array([1.0, 0.5])                 # one input, 2 features            shape (2,)
y = 1.0                                  # its target
W1 = np.array([[0.6, -0.4],              # hidden layer: z1 = W1 x + b1     shape (2, 2) = (out, in)
               [0.3,  0.8]])
b1 = np.array([0.1, -0.1])               #                                  shape (2,)
w2 = np.array([0.9, -0.5])               # output: y_hat = w2 . h + b2      shape (2,)
b2 = 0.2
lr = 0.2
for name, v in [("x0", x[0]), ("x1", x[1]), ("y", y), ("b2", b2),
                ("W1_00", W1[0, 0]), ("W1_01", W1[0, 1]), ("W1_10", W1[1, 0]), ("W1_11", W1[1, 1]),
                ("b1_0", b1[0]), ("b1_1", b1[1]), ("w2_0", w2[0]), ("w2_1", w2[1])]:
    check("in_" + name, v, 1)                          # the example's starting values, so the notes can quote them


def forward(W1, b1, w2, b2, x=x):
    z1 = W1 @ x + b1                     # (2,2)@(2,) -> (2,)
    h = sig(z1)                          # element-wise
    y_hat = w2 @ h + b2                  # (2,).(2,) -> scalar
    L = 0.5 * (y_hat - y) ** 2           # the 1/2 only makes dL/dy_hat = (y_hat - y); it doesn't move the minimum
    return z1, h, y_hat, L


z1, h, y_hat, L = forward(W1, b1, w2, b2)
for i in range(2):
    check(f"z1_{i}", z1[i]); check(f"h_{i}", h[i])
check("y_hat", y_hat); check("L", L)

# ---------------------------------------------------------------- naive attempt: nudge every weight (finite differences)
params = [W1, b1, np.array([b2]), w2]
n_params = sum(p.size for p in params)
check("x_n_params", n_params, 0)                       # 9 parameters
check("x_naive_passes", 2 * n_params, 0)               # 18 forward passes for ONE gradient (central differences)
eps = 1e-6


def fd_grad():
    g = {}
    for name in ["W1", "b1", "w2"]:
        P = {"W1": W1, "b1": b1, "w2": w2}[name]
        G = np.zeros_like(P)
        for idx in np.ndindex(P.shape):
            old = P[idx]
            P[idx] = old + eps; Lp = forward(W1, b1, w2, b2)[3]
            P[idx] = old - eps; Lm = forward(W1, b1, w2, b2)[3]
            P[idx] = old
            G[idx] = (Lp - Lm) / (2 * eps)
        g[name] = G
    g["b2"] = (forward(W1, b1, w2, b2 + eps)[3] - forward(W1, b1, w2, b2 - eps)[3]) / (2 * eps)
    return g


FD = fd_grad()

# ---------------------------------------------------------------- bridge: the chain rule on ONE path (W1[0,0] -> z1_0 -> h_0 -> y_hat -> L)
# nudge the weight by 0.01 and follow the nudge through each link; each link has a local slope
d = 0.01
z1b, hb, yb, Lb = forward(W1 + np.array([[d, 0], [0, 0]]), b1, w2, b2)
check("x_nudge", d, 2)
check("x_dz", z1b[0] - z1[0], 4)                       # = x_0 * 0.01: dz/dw = x_0 = 1.0
check("x_dh", hb[0] - h[0], 4)                         # ~ sigma'(z) * dz
check("x_dyhat", yb - y_hat, 4)                        # ~ w2_0 * dh
check("x_dL", Lb - L, 4)                               # ~ (y_hat - y) * dy_hat
local = {"dz_dw": x[0], "dh_dz": h[0] * (1 - h[0]), "dyhat_dh": w2[0], "dL_dyhat": y_hat - y}
for k, v in local.items():
    check(k, v)
chain = np.prod(list(local.values()))                  # the chain rule: multiply the local slopes along the path
check("dL_dW1_00", chain)
assert np.isclose(chain, FD["W1"][0, 0], atol=1e-8)    # ...equals the end-to-end slope
assert np.isclose((Lb - L) / d, chain, rtol=0.02)      # and the 0.01 nudge already agrees within 2%

# ---------------------------------------------------------------- backward pass, node by node (what the player animates)
delta2 = y_hat - y                                     # dL/dy_hat                                   scalar  #? how much the loss moves per unit of the output y_hat
gw2 = delta2 * h                                       # dL/dw2_j = delta2 * h_j                      (2,)  #? slopes of the output weights: the delta they feed × the input they carried
gb2 = delta2                                           # dL/db2
gh = delta2 * w2                                       # dL/dh_j = delta2 * w2_j                      (2,)  #? send delta2 back through the output weights w2
delta1 = gh * h * (1 - h)                              # dL/dz1_j = dL/dh_j * sigma'(z1_j)            (2,)  #? now go through the sigmoid: multiply by its local slope, written with h
gW1 = np.outer(delta1, x)                              # dL/dW1_jk = delta1_j * x_k                   (2,2) = shape of W1  #? one slope per first-layer weight: every delta1 with every input
gb1 = delta1                                           # dL/db1_j                                     (2,)
check("delta2", delta2)
for j in range(2):
    check(f"gw2_{j}", gw2[j]); check(f"gh_{j}", gh[j]); check(f"dsig_{j}", h[j] * (1 - h[j])); check(f"delta1_{j}", delta1[j])
for j in range(2):
    for k in range(2):
        check(f"gW1_{j}{k}", gW1[j, k])
for name, mine in [("W1", gW1), ("b1", gb1), ("w2", gw2), ("b2", gb2)]:
    assert np.allclose(mine, FD[name], atol=1e-8), name     # every hand gradient = the naive nudge result

# the Math Formula room: the common mistake (forgetting sigma') and the variation (target 0 instead of 1)
check("x_no_sigma_prime_ratio", gh[1] / delta1[1], 1)  # skip sigma' and neuron 1's delta is ~4x too big
delta2_t0 = y_hat - 0.0
check("x_delta2_t0", delta2_t0)
check("x_delta1_1_t0", delta2_t0 * w2[1] * h[1] * (1 - h[1]))   # same rule, the sign flips through
assert np.sign(delta2_t0 * w2[1]) == -np.sign(gh[1])
# the mastery check: a new input x = (0, 1). Every first-layer slope fed by x_0 = 0 is exactly zero
x_new = np.array([0.0, 1.0])
z_n = W1 @ x_new + b1; h_n = 1 / (1 + np.exp(-z_n)); yh_n = w2 @ h_n + b2
gW1_new = np.outer((yh_n - y) * w2 * h_n * (1 - h_n), x_new)
assert np.all(gW1_new[:, 0] == 0) and np.all(gW1_new[:, 1] != 0)

# the multivariable chain rule: x_0 reaches L through BOTH hidden units, so its gradient is a SUM over the two paths
paths = [delta1[j] * W1[j, 0] for j in range(2)]
check("x_path_via_h0", paths[0]); check("x_path_via_h1", paths[1])
gx0 = sum(paths)
check("x_gx0", gx0)
fd_x0 = (forward(W1, b1, w2, b2, x + [eps, 0])[3] - forward(W1, b1, w2, b2, x - [eps, 0])[3]) / (2 * eps)
assert np.isclose(gx0, fd_x0, atol=1e-8)

# vectorised form (what frameworks do): the same numbers as matrix products, with shapes that must line up
delta1_vec = (w2[:, None] * delta2).ravel() * h * (1 - h)   # W2^T delta2 (.) sigma'(z1)
assert np.allclose(delta1_vec, delta1)
assert gW1.shape == W1.shape and gw2.shape == w2.shape and gb1.shape == b1.shape

# ---------------------------------------------------------------- Part 2: PyTorch
try:
    import torch
except ImportError:
    print("TORCH skipped (torch not installed)")
else:
    t = lambda a: torch.tensor(a, dtype=torch.float64, requires_grad=True)
    W1t, b1t, w2t, b2t = t(W1), t(b1), t(w2), t(b2)
    xt = torch.tensor(x, dtype=torch.float64)
    z1t = W1t @ xt + b1t
    ht = torch.sigmoid(z1t); ht.retain_grad()          # keep the gradient of a non-leaf, to see dL/dh
    yt = w2t @ ht + b2t
    Lt = 0.5 * (yt - y) ** 2
    Lt.backward()                                       # reverse mode: one backward pass gives ALL nine gradients
    assert np.allclose(W1t.grad.numpy(), gW1) and np.allclose(b1t.grad.numpy(), gb1)
    assert np.allclose(w2t.grad.numpy(), gw2) and np.isclose(b2t.grad.item(), gb2)
    assert np.allclose(ht.grad.numpy(), gh)

    # the same network as layers. nn.Linear(in, out) stores weight as (out, in) and computes x @ W.T + b
    l1, l2 = torch.nn.Linear(2, 2).double(), torch.nn.Linear(2, 1).double()
    with torch.no_grad():
        l1.weight.copy_(torch.tensor(W1)); l1.bias.copy_(torch.tensor(b1))
        l2.weight.copy_(torch.tensor(w2).unsqueeze(0)); l2.bias.fill_(b2)
    X = xt.unsqueeze(0)                                 # a batch of one: (2,) -> (1, 2)
    out = l2(torch.sigmoid(l1(X)))                      # (1,2) -> (1,2) -> (1,1)
    assert X.shape == (1, 2) and l1.weight.shape == (2, 2) and l2.weight.shape == (1, 2) and out.shape == (1, 1)
    (0.5 * (out - y) ** 2).sum().backward()
    assert np.allclose(l1.weight.grad.numpy(), gW1) and np.allclose(l2.weight.grad.numpy(), gw2[None, :])
    print("TORCH ok")

# ---------------------------------------------------------------- Part 3: experiments
# one gradient-descent step with these gradients lowers the loss
W1n, b1n, w2n, b2n = W1 - lr * gW1, b1 - lr * gb1, w2 - lr * gw2, b2 - lr * gb2  #? one update of W1, b1, w2, b2 with step lr
L_after = forward(W1n, b1n, w2n, b2n)[3]
check("lr", lr, 1)
check("L_after", L_after)                     # 0.158 -> lower, from one backward pass
assert L_after < L

# Transfer: a deeper chain. A 1-unit-wide chain of n layers, every weight 1, starting from input a0.
# d(output)/dx is a product of n factors w * act'(z). For sigmoid, act'(z) <= 0.25, so it shrinks geometrically with depth.
def chain_grad(n, act, a0=0.5):
    a, slopes = a0, []
    for _ in range(n):
        z = 1.0 * a
        if act == "sigmoid":
            a = sig(z); slopes.append(a * (1 - a))
        else:                                           # ReLU: slope 1 where z > 0, else 0 (a "dead" unit)
            a = max(z, 0.0); slopes.append(1.0 if z > 0 else 0.0)
    return np.prod(slopes)

for n in [1, 5, 10]:
    check(f"x_sig_depth{n}", chain_grad(n, "sigmoid"), 9)
assert chain_grad(10, "sigmoid") < 0.25 ** 10 * 1.01    # never better than the 0.25-per-layer bound
check("x_sig_max_slope", 0.25, 2)                       # sigma'(0) = 0.25 is the largest sigmoid slope
# ReLU passes the gradient through unchanged (slope 1 where z > 0)... and kills it where z <= 0 ("dead" unit)
check("x_relu_depth10", chain_grad(10, "relu", a0=0.5), 1)
check("x_relu_dead", chain_grad(10, "relu", a0=-0.5), 1)
