"""The encoder block: the lab for transformer-4-encoder-block.html.

Run:  python3 transformer-4-encoder-block.lab.py
Part 1 (NumPy): residual, LayerNorm step by step, FFN with ReLU, the second add & norm, the 2-layer tower,
       and the no-skip ablation. Part 2 (PyTorch): nn.LayerNorm, the residual Jacobian, LayerNorm vs BatchNorm.
Part 3: the LayerNorm input-scale tweak and the parameter count.
"""
import os
import sys
from decimal import Decimal, ROUND_HALF_UP

import numpy as np

# the series' NumPy model (tfmodel.py + weights.json): next to this file, or in ml-viz/src/transformer/
HERE = os.path.dirname(os.path.abspath(__file__))
for _d in (HERE, os.path.join(HERE, 'src', 'transformer')):
    if os.path.exists(os.path.join(_d, 'tfmodel.py')):
        sys.path.insert(0, _d)
        break
import tfmodel as tf  # noqa: E402


def check(name, value, decimals=2):
    # round like the player's JavaScript toFixed (ties away from zero), never exponent notation
    q = Decimal(float(value)).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
    if q == 0:
        q = abs(q)
    print(f"CHECK {name} {q:f}")


def greedy(src_ids, W=tf.Wt, max_len=6, pos=1.0):
    """Greedy translation (the player's TF.generate). pos scales the position vectors (1 = as trained)."""
    mem = encode_a(src_ids, W, pos)
    din = [1]
    for _ in range(max_len):
        logits, _ = decode_a(din, mem, src_ids, W, pos)
        nxt = int(np.argmax(logits[-1]))
        din.append(nxt)
        if nxt == 2:
            break
    return ' '.join(tf.VOCAB[t] for t in din[1:] if t != 2), din


def encode_a(ids, W=tf.Wt, pos=1.0, trace=None):
    """tfmodel.encode with the position vectors scaled by pos (pos = 1: the trained model)."""
    if pos == 1.0:
        return tf.encode(ids, W, True, trace)
    L = len(ids)
    keep = np.array([[ids[j] != 0 for j in range(L)] for _ in range(L)])
    x = tf.embed(ids, W, False) + pos * tf.pe(L)
    for l in W['enc']:
        x = tf.layernorm(x + tf.mha(x, x, l['att'], keep), l['ln1'])
        x = tf.layernorm(x + tf.ffn(x, l['ffn']), l['ln2'])
    return x


def decode_a(din, mem, src, W=tf.Wt, pos=1.0, trace=None):
    if pos == 1.0:
        return tf.decode(din, mem, src, W, trace)
    Lt, Ls = len(din), len(src)
    causal = np.tril(np.ones((Lt, Lt), bool))
    skeep = np.array([[src[j] != 0 for j in range(Ls)] for _ in range(Lt)])
    y = tf.embed(din, W, False) + pos * tf.pe(Lt)
    for l in W['dec']:
        y = tf.layernorm(y + tf.mha(y, y, l['self'], causal), l['ln1'])
        y = tf.layernorm(y + tf.mha(y, mem, l['cross'], skeep), l['ln2'])
        y = tf.layernorm(y + tf.ffn(y, l['ffn']), l['ln3'])
    return y @ W['E'].T, y


PAIRS = tf.M['pairs']

# ---------------------------------------------------------------- Part 1: NumPy, one encoder layer by hand
src = tf.ids('the cat sleeps')
X = tf.embed(src)
p = tf.Wt['enc'][0]
allk = np.ones((3, 3), bool)
a = tf.mha(X, X, p['att'], allk)
for j in range(4):
    check(f"att_the_{j}", a[0, j]); check(f"att_cat_{j}", a[1, j])    # nearly identical rows
h = X + a                                          # the residual connection  #? the residual connection
for j in range(4):
    check(f"res_cat_{j}", h[1, j])                 # (1.11, 1.02, -0.03, -0.12)


def ln_parts(x, q):
    mu = x.mean(-1, keepdims=True)  #? the mean of each row (keep the axis)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)  # biased (divide by d), like PyTorch  #? the variance of each row, dividing by d (keep the axis)
    hat = (x - mu) / np.sqrt(var + tf.EPS)  #? normalise each row; tf.EPS goes inside the root
    return mu[:, 0], var[:, 0], x - mu, hat, q['g'] * hat + q['b']


mu, var, cent, hat, ln1 = ln_parts(h, p['ln1'])
for i in range(3):
    check(f"mu_{i}", mu[i], 3); check(f"var_{i}", var[i], 3)          # 1.144 0.493 0.721 / 0.379 0.327 0.243
for j in range(4):
    check(f"cent_cat_{j}", cent[1, j]); check(f"hat_cat_{j}", hat[1, j]); check(f"ln1_cat_{j}", ln1[1, j])
    check(f"gamma_{j}", p['ln1']['g'][j], 1); check(f"beta_{j}", p['ln1']['b'][j], 1)
assert np.allclose(hat.mean(-1), 0) and np.allclose(hat.var(-1), 1, atol=1e-3)
assert np.allclose(ln1, tf.layernorm(h, p['ln1']))

f = p['ffn']
pre = ln1 @ f['W1'] + f['b1']                      # (3, 16): 4x wider  #? first layer of the feed-forward net, on ln1
hid = np.maximum(pre, 0)  #? ReLU
off = (hid == 0).sum(-1)
for i in range(3):
    check(f"relu_off_{i}", off[i], 0)              # 13, 11, 9 of 16
fo = hid @ f['W2'] + f['b2']
for j in range(4):
    check(f"ffn_cat_{j}", fo[1, j])                # (-0.33, 0.59, 0.36, 0.05)
out0 = tf.layernorm(ln1 + fo, p['ln2'])  #? add and norm around the feed-forward output fo (weights p["ln2"])
for j in range(4):
    check(f"layer0_cat_{j}", out0[1, j])           # (-0.31, 1.17, -0.32, -0.92)
# FFN is position-wise: one row alone gives the same output
assert np.allclose(np.maximum(ln1[1:2] @ f['W1'] + f['b1'], 0) @ f['W2'] + f['b2'], fo[1])

trace = []
mem = tf.encode(src, trace=trace)
assert np.allclose(trace[0]['ln2'], out0)
for j in range(4):
    check(f"X_cat_{j}", X[1, j], 1); check(f"l0_cat_{j}", out0[1, j], 1)
    check(f"mem_cat_{j}", mem[1, j], 2); check(f"mem_cat1_{j}", mem[1, j], 1)
memf = tf.encode(tf.ids('the fish sleeps'))
for j in range(4):
    check(f"fish_top_{j}", memf[1, j], 1)          # (-0.3, -0.4, 0.0, 0.9)


def encode_nores(ids):
    """Ablation: the trained encoder with the two skips removed (not a retrained model)."""
    x = tf.embed(ids)
    for q in tf.Wt['enc']:
        x = tf.layernorm(tf.mha(x, x, q['att'], allk), q['ln1'])
        x = tf.layernorm(tf.ffn(x, q['ffn']), q['ln2'])
    return x


nr = encode_nores(src)
for j in range(4):
    check(f"nores_{j}", nr[0, j])                  # (-0.08, -0.69, 0.06, 0.82) for every row
assert np.abs(nr - nr[0]).max() < 1e-5 and not np.allclose(mem, mem[0])   # equal to 5 decimals
cos = lambda u, v: u @ v / np.linalg.norm(u) / np.linalg.norm(v)
check("cos_res", cos(mem[0], mem[1]))              # 0.14 with skips
check("x_cos_nores", cos(nr[0], nr[1]))            # 1.00 without

# ---------------------------------------------------------------- Part 2: PyTorch
try:
    import torch
    import torch.nn as nn
    T = lambda v: torch.tensor(v, dtype=torch.float64)
    ln = nn.LayerNorm(4, eps=tf.EPS, dtype=torch.float64)
    with torch.no_grad():
        ln.weight.copy_(T(p['ln1']['g'])); ln.bias.copy_(T(p['ln1']['b']))
    assert np.allclose(ln(T(h)).detach().numpy(), ln1)
    # residual gradient: d(x + f(x))/dx = I + f'(x), so a dead f still passes the gradient
    x = T(h[1]).requires_grad_()
    J = torch.autograd.functional.jacobian(lambda v: v + 0.0 * torch.relu(v), x)
    assert torch.allclose(J, torch.eye(4, dtype=torch.float64))
    # BatchNorm would mix sentences: its output for one sentence depends on the rest of the batch
    bn = nn.BatchNorm1d(4, dtype=torch.float64).train()
    b1, b2 = torch.stack([T(h[1]), T(h[0])]), torch.stack([T(h[1]), T(h[2])])
    assert not torch.allclose(bn(b1)[0], bn(b2)[0])
    assert torch.allclose(ln(b1)[0], ln(b2)[0])
    print("TORCH ok")
except ImportError:
    print("TORCH skipped (no torch installed)")

# ---------------------------------------------------------------- Part 3: experiments
def ln_scale(k):
    return np.abs(tf.layernorm(k * h, p['ln1']) - ln1).max()


check("D01", ln_scale(0.1), 3)                     # 0.002: scale removed
check("D001", ln_scale(0.01), 2)                   # 0.16: eps shows for tiny inputs
check("x_D10", ln_scale(10), 3)


def per_layer(d, d_ff):
    return 4 * d * d, 2 * d * d_ff


check("x_att_ours", per_layer(4, 16)[0], 0); check("x_ffn_ours", per_layer(4, 16)[1], 0)
att, ff = per_layer(512, 2048)
check("x_ffn_share_base", ff / (att + ff), 2)      # about two thirds
