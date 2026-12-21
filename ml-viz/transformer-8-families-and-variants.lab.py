"""Families and modern variants: the lab for transformer-8-families-and-variants.html.

Run:  python3 transformer-8-families-and-variants.lab.py
Part 1 (NumPy): the three masks, bidirectional context, RoPE vs absolute positions, ALiBi, LayerNorm vs RMSNorm,
       GELU/SiLU, and a mixture-of-experts router (random weights: mechanics only).
Part 2 (PyTorch): F.gelu / F.silu / RMSNorm / layer_norm against the formulas, RoPE shift-invariance, masks in SDPA.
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

# ---------------------------------------------------------------- Part 1: NumPy, families
import math
BOS = tf.ID['<bos>']
L, NSRC = 7, 3                                     # "the cat sleeps <bos> le chat dort"
i = np.arange(L)[:, None]; j = np.arange(L)[None, :]
bert = np.ones((L, L), bool)                       # encoder-only: everyone sees everyone  #? encoder-only: who may see whom? (L×L, True = may look)
gpt = j <= i                                       # decoder-only: causal over the whole stream  #? decoder-only: row i may see column j when…
encdec = np.where(i < NSRC, j < NSRC, (j < NSRC) | (j <= i))   # source sees source; target sees source + own past
check("x_allowed_encdec", encdec.sum(), 0); check("x_allowed_gpt", gpt.sum(), 0); check("x_allowed_bert", bert.sum(), 0)
# bidirectional: in the encoder, "the" changes when a LATER word changes
A, B = tf.encode(tf.ids('the cat sleeps')), tf.encode(tf.ids('the fish sleeps'))
check("bidi", np.abs(A[0] - B[0]).max())           # up to 0.05
# a causal decoder can't do that: changing a later token leaves earlier rows untouched (episode 3)

# ---------------------------------------------------------------- positions: RoPE vs absolute
E = tf.Wt['E']; LD = tf.Wt['dec'][0]['self']
emb = lambda w: E[tf.ID[w]] * math.sqrt(tf.D)
q0 = (emb('chat') @ LD['Wq'])[:2]                  # head 0: d_k = 2, an arrow in the plane
k0 = (emb('le') @ LD['Wk'])[:2]
check("x_q0_0", q0[0]); check("q0_1", q0[1]); check("x_k0_0", k0[0]); check("x_k0_1", k0[1])   # (1.68, -0.16), (-0.44, 1.82)
rot = lambda v, a: np.array([v[0] * math.cos(a) - v[1] * math.sin(a), v[0] * math.sin(a) + v[1] * math.cos(a)])
rope_score = lambda s: rot(q0, 2 + s) @ rot(k0, 1 + s) / math.sqrt(2)
check("rope_s0", rope_score(0), 3); check("rope_s10", rope_score(10), 3)   # 1.384 both
assert all(abs(rope_score(s) - rope_score(0)) < 1e-12 for s in range(41))
# (R_m q).(R_n k) = q . R_(n-m) k: only the offset matters
assert abs(rot(q0, 2) @ rot(k0, 1) - q0 @ rot(k0, -1)) < 1e-12


def abs_score(s):
    P = tf.pe(2 + s + 1)
    q = ((emb('chat') + P[2 + s]) @ LD['Wq'])[:2]; k = ((emb('le') + P[1 + s]) @ LD['Wk'])[:2]
    return q @ k / math.sqrt(2)


check("abs_s0", abs_score(0)); check("abs_s10", abs_score(10))           # 2.50, -0.92
sweep = [abs_score(s) for s in range(41)]
check("abs_min", min(sweep)); check("abs_max", max(sweep))               # -1.93 ... 2.50

# ALiBi (an ablation: this model wasn't trained with it)
src = tf.ids('the cat sleeps'); mem = tf.encode(src); din = [BOS] + tf.ids('le chat dort')
tr = []
tf.decode(din, mem, src, trace=tr)
S = tr[0]['self']['heads'][0]['scaled']


def alibi(m):
    bias = -m * (i[:4, :4] - j[:, :4])  #? ALiBi: a penalty that grows with the distance between query i and key j, slope m
    return tf.softmax(np.where(j[:, :4] > i[:4, :4], -np.inf, S + bias))


for jj in range(4):
    p3 = "" if jj == 0 else "x_"           # the player prints the 3-decimal <bos> weights; the rest as 2 decimals
    check(f"{p3}alibi0_{jj}", alibi(0)[3, jj], 3); check(f"{p3 if jj != 3 else ''}alibi5_{jj}", alibi(0.5)[3, jj], 3)
    check(f"alibi0s_{jj}", alibi(0)[3, jj], 2); check(f"alibi5s_{jj}", alibi(0.5)[3, jj], 2)

# ---------------------------------------------------------------- normalisation
enc_tr = []
tf.encode(src, trace=enc_tr)
h = enc_tr[0]['res1'][1]                           # residual row of "cat"
for jj in range(4):
    check(f"h_{jj}", h[jj], 3)                     # (1.108, 1.019, -0.035, -0.120)
mu, var = h.mean(), h.var()
check("mu", mu, 3); check("x_var", var, 3)
rms = math.sqrt((h ** 2).mean())
check("rms", rms, 3)                               # 0.755
ln = (h - mu) / math.sqrt(var + tf.EPS)
rn = h / math.sqrt(rms ** 2 + tf.EPS)
for jj in range(4):
    check(f"ln_{jj}", ln[jj]); check(f"rms_{jj}", rn[jj])   # LN (1.07, 0.92, -0.92, -1.07); RMS (1.47, 1.35, -0.05, -0.16)

# ---------------------------------------------------------------- activations
gelu = lambda x: 0.5 * x * (1 + math.erf(x / math.sqrt(2)))
silu = lambda x: x / (1 + math.exp(-x))
fine = np.arange(-600, 1) / 100
check("gelu_min", min(map(gelu, fine)), 3)         # -0.170
check("silu_min", min(map(silu, fine)), 3)         # -0.278
check("x_act_step", 0.25, 2)                       # the activation pillars sample x every 0.25
d = 512
check("x_swiglu_ratio", (3 * d * (8 * d / 3)) / (2 * d * 4 * d), 2)   # 3 matrices at 8d/3 = 2 matrices at 4d


# ---------------------------------------------------------------- mixture of experts (random router: mechanics only)
def mulberry32(seed):
    a = seed & 0xFFFFFFFF
    def nxt():
        nonlocal a
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = ((a ^ (a >> 15)) * (1 | a)) & 0xFFFFFFFF
        t = (t + (((t ^ (t >> 7)) * (61 | t)) & 0xFFFFFFFF)) & 0xFFFFFFFF ^ t
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296
    return nxt


RG = mulberry32(7)
WR = np.array([[(RG() - 0.5) * 2 for _ in range(4)] for _ in range(tf.D)])   # the player's router, same seed
P = tf.softmax(mem @ WR)                           # (L, n_experts)
top = np.argsort(-P, axis=1)[:, :2]
routes = [sorted(int(e) + 1 for e in r) for r in top]
assert routes == [[1, 2], [1, 2], [3, 4]], routes  # the -> E1+E2, cat -> E1+E2, sleeps -> E3+E4
w = np.take_along_axis(P, top, 1); w /= w.sum(1, keepdims=True)
assert np.allclose(w.sum(1), 1)
ffn_p = sum(v.size for v in tf.Wt['enc'][0]['ffn'].values())
check("moe_total", 4 * ffn_p, 0); check("moe_active", 2 * ffn_p, 0)      # 592, 296
check("x_ffn_params", ffn_p, 0)                    # 148 per expert

# ---------------------------------------------------------------- Part 2: PyTorch
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    # GELU and SiLU match the formulas
    x = torch.linspace(-3, 3, 25, dtype=torch.float64)
    assert torch.allclose(F.gelu(x), 0.5 * x * (1 + torch.erf(x / 2 ** 0.5)))
    assert torch.allclose(F.silu(x), x * torch.sigmoid(x))
    # RMSNorm (PyTorch 2.4+) vs the formula
    th = torch.tensor(h)
    if hasattr(nn, 'RMSNorm'):
        assert torch.allclose(nn.RMSNorm(4, eps=tf.EPS, dtype=torch.float64)(th), torch.tensor(rn))
    assert torch.allclose(F.layer_norm(th, (4,), eps=tf.EPS), torch.tensor(ln))
    # RoPE on a batch: the score is invariant to a shared shift
    def rope(v, pos):
        c, s = torch.cos(pos), torch.sin(pos)
        return torch.stack([v[..., 0] * c - v[..., 1] * s, v[..., 0] * s + v[..., 1] * c], -1)
    qt, kt = torch.tensor(q0), torch.tensor(k0)
    sc = lambda sh: (rope(qt, torch.tensor(2.0 + sh, dtype=torch.float64)) * rope(kt, torch.tensor(1.0 + sh, dtype=torch.float64))).sum() / 2 ** 0.5
    assert torch.allclose(sc(0), sc(10)) and abs(sc(0).item() - rope_score(0)) < 1e-12
    # encoder-only vs decoder-only masks in SDPA (True = allowed)
    q = torch.randn(1, 1, 7, 2, dtype=torch.float64)
    a = F.scaled_dot_product_attention(q, q, q, attn_mask=torch.tensor(gpt))
    b = F.scaled_dot_product_attention(q, q, q, is_causal=True)
    assert torch.allclose(a, b)
    print("TORCH ok")
except ImportError:
    print("TORCH skipped (no torch installed)")
check("x_mixtral_total_b", 47, 0); check("x_mixtral_active_b", 13, 0)
