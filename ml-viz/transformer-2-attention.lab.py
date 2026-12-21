"""Attention: the lab for transformer-2-attention.html.

Run:  python3 transformer-2-attention.lab.py
Part 1 builds one attention head from scratch with NumPy (naive averaging, Q K V, scores, scaling, softmax, A V) and
       checks it against the series model. Part 2: F.scaled_dot_product_attention and the softmax Jacobian by autograd.
Part 3: the score-multiplier tweak, the "fish" transfer and the sqrt(d_k) variance argument.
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

# ---------------------------------------------------------------- Part 1: NumPy, attention from scratch
ids = tf.ids('the cat sleeps')
X = tf.embed(ids)                                  # (L, d_model) = (3, 4)
for j in range(4):
    check(f"X_sleeps_{j}", X[2, j])
naive = X.mean(0)
for j in range(4):
    check(f"naive_mean_{j}", naive[j])             # every row becomes this: (1.12, 0.91, 0.34, 0.60)
Sn = X @ X.T / np.sqrt(tf.D)
An = tf.softmax(Sn)
assert np.allclose(Sn, Sn.T)                       # symmetric, and no parameters
for j in range(3):
    check(f"naive_A0_{j}", An[0, j])               # the: (0.76, 0.11, 0.12)

att = tf.Wt['enc'][0]['att']
Wq, Wk, Wv = att['Wq'][:, 0:2], att['Wk'][:, 0:2], att['Wv'][:, 0:2]      # head 0: (4, 2) each
for j in range(4):
    check(f"Wq_col0_{j}", Wq[j, 0], 1)
prods = X[1] * Wq[:, 0]
for j in range(4):
    check(f"prod_{j}", prods[j])
Q, K, V = X @ Wq, X @ Wk, X @ Wv                   # (3, 2) each  #? three projections of the same X
check("Q_cat_0", Q[1, 0]); check("Q_cat_1", Q[1, 1])
check("K_cat_0", K[1, 0]); check("K_cat_1", K[1, 1])
check("V_cat_0", V[1, 0]); check("V_cat_1", V[1, 1])
pq = Q[0] * K[1]
check("qk_prod_0", pq[0]); check("qk_prod_1", pq[1])
S = Q @ K.T                                        # (3, 3), not symmetric  #? every query against every key
for j in range(3):
    check(f"S0_{j}", S[0, j])
check("S_cat_the", S[1, 0])
assert not np.allclose(S, S.T)
check("sqrt_dk", np.sqrt(2))
Ssc = S / np.sqrt(2)  #? scale the scores (d_k = 2)
ex = np.exp(Ssc[0])
for j in range(3):
    check(f"exp0_{j}", ex[j], 3)                   # (0.012, 0.483, 0.040)
A = tf.softmax(Ssc)  #? turn each row into weights that add to 1
for j in range(3):
    check(f"A0_{j}", A[0, j], 3)                   # (0.023, 0.902, 0.075)
for i in range(3):
    check(f"A_to_cat_{i}", A[i, 1])                # every row looks mostly at cat: 0.90, 0.75, 0.82
assert np.allclose(A.sum(-1), 1)
O = A @ V  #? mix the values with those weights
check("O0_0", O[0, 0], 3); check("O0_1", O[0, 1], 3)
tr = {}
tf.mha(X, X, att, np.ones((3, 3), bool), tr)       # the model's own code gives the same head
assert np.allclose(tr['heads'][0]['A'], A) and np.allclose(tr['heads'][0]['out'], O)

# ---------------------------------------------------------------- Part 2: PyTorch
try:
    import torch
    import torch.nn.functional as F
    t = lambda a: torch.tensor(a)[None]            # add the batch axis: (1, L, d_k)
    out = F.scaled_dot_product_attention(t(Q), t(K), t(V))
    assert out.shape == (1, 3, 2) and np.allclose(out[0].numpy(), O)
    # the softmax Jacobian, by autograd, equals diag(a) - a a^T
    z = torch.tensor(Ssc[0], requires_grad=True)
    J = torch.autograd.functional.jacobian(lambda v: torch.softmax(v, -1), z).numpy()
    assert np.allclose(J, np.diag(A[0]) - np.outer(A[0], A[0]))
    print("TORCH ok")
except ImportError:
    print("TORCH skipped (no torch installed)")

# ---------------------------------------------------------------- Part 3: experiments
def row(c):
    return tf.softmax(c * Ssc[0])


def jac(a):
    return np.linalg.norm(np.diag(a) - np.outer(a, a))


for c in (0.3, 2, 4):
    a = row(c)
    check(f"x_c{c}_max", a.max(), 3)
check("c2_top", row(2).max(), 3)                   # 0.992 on one key
check("grad_shrink", jac(row(1)) / jac(row(2)), 0)  # Jacobian norm shrinks about 11x
check("c4_top", row(4).max(), 3)
# transfer: same weights, "the fish sleeps"
Xf = tf.embed(tf.ids('the fish sleeps'))
Af = tf.softmax((Xf @ Wq) @ (Xf @ Wk).T / np.sqrt(2))
for i in range(3):
    check(f"fish_to_sleeps_{i}", Af[i, 2])         # 0.69, 0.75, 0.65
# why divide by sqrt(d_k): the spread of q.k grows like sqrt(d_k)
rng = np.random.default_rng(0)
q, k = rng.standard_normal((2, 100_000, 64))
check("x_qk_std_64", (q * k).sum(-1).std(), 1)     # about 8
check("x_scores_4096", 4096 ** 2 / 1e6, 1)          # million scores per head per layer at L = 4096
