"""The decoder: the lab for transformer-5-decoder.html.

Run:  python3 transformer-5-decoder.lab.py
Part 1 (NumPy): shifted input/output, cross-attention (queries from the decoder, keys and values from the memory),
       tied output projection, one logit by hand, softmax and the per-row targets, the "fish" transfer.
Part 3 (NumPy experiment): scale cross-attention by s and translate all 7 sentences.
Part 2 (PyTorch): weight tying, F.cross_entropy against the hand loss, cross-attention with SDPA.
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

# ---------------------------------------------------------------- Part 1: NumPy, the decoder by hand
src = tf.ids('the cat sleeps')
mem = tf.encode(src)                               # (L_src, d_model) = (3, 4)
for j in range(4):
    check(f"mem_cat_{j}", mem[1, j])               # (-1.24, 1.07, 0.12, 0.05)
tgt = tf.ids('le chat dort')
din, dout = [tf.ID['<bos>']] + tgt, tgt + [tf.ID['<eos>']]  #? teacher forcing: what the decoder reads, and what it must predict, one step apart
check("tgt_0", tgt[0], 0); check("tgt_1", tgt[1], 0); check("tgt_2", tgt[2], 0)   # 8, 9, 11
trace = []
logits, y = tf.decode(din, mem, src, trace=trace)
cr = trace[1]['cross']                             # layer 1 cross-attention
Qc, Kc = cr['Q'][:, 0:2], cr['K'][:, 0:2]          # head 0: queries from the DECODER, keys from the MEMORY
check("q_bos_0", Qc[0, 0]); check("q_bos_1", Qc[0, 1])            # (0.82, 2.37)
check("k_cat_0", Kc[1, 0]); check("k_cat_1", Kc[1, 1])            # (2.07, -0.37)
y1 = trace[1]['ln1']                               # decoder rows after masked self-attention + add & norm
assert np.allclose(Kc, mem @ tf.Wt['dec'][1]['cross']['Wk'][:, 0:2]) and np.allclose(Qc, y1 @ tf.Wt['dec'][1]['cross']['Wq'][:, 0:2])
A = cr['heads'][0]['A']                            # (4, 3): not square
assert A.shape == (4, 3)
for i in range(3):
    check(f"align_{i}", A[i].max())                # <bos> -> the 0.83, le -> cat 0.90, chat -> sleeps 0.89
    assert A[i].argmax() == i
for j in range(3):
    check(f"A_le_{j}", A[1, j])                    # (0.04, 0.90, 0.07)

E = tf.Wt['E']
assert np.allclose(logits, y @ E.T)                # weight tying: the output matrix is E transposed
prod = y[2] * E[tf.ID['dort']]
for j in range(4):
    check(f"dot_dort_{j}", prod[j])                # (0.08, 0.89, 1.51, 2.92)
check("logit_chat_dort", logits[2, tf.ID['dort']])  # 5.40
P = tf.softmax(logits)  #? from logits to probabilities
pt = P[np.arange(4), dout]  #? the probability given to the right word at each of the 4 positions
for i in range(4):
    check(f"p_target_{i}", pt[i], 3)               # 0.918, 0.892, 0.899, 0.896
assert list(P.argmax(-1)) == dout                  # le chat dort <eos>
check("loss_row0", -np.log(pt[0]), 3)              # 0.085
check("loss_mean", -np.log(pt).mean(), 3)          # 0.104
check("argmax_2", P[2].argmax(), 0)                # 11 = dort

# transfer: "the fish sleeps" -> "le poisson dort"
srcf = tf.ids('the fish sleeps')
lf, _ = tf.decode([tf.ID['<bos>']] + tf.ids('le poisson dort'), tf.encode(srcf), srcf)
check("fish_p_poisson", tf.softmax(lf)[1, tf.ID['poisson']], 3)   # 0.907


# ---------------------------------------------------------------- Part 3 (first, the NumPy experiment): cross-attention volume s
def decode_s(din, mem, src, s):
    y = tf.embed(din)
    causal = np.tril(np.ones((len(din), len(din)), bool))
    skeep = np.array([[t != 0 for t in src]] * len(din))
    for p in tf.Wt['dec']:
        y = tf.layernorm(y + tf.mha(y, y, p['self'], causal), p['ln1'])
        y = tf.layernorm(y + s * tf.mha(y, mem, p['cross'], skeep), p['ln2'])
        y = tf.layernorm(y + tf.ffn(y, p['ffn']), p['ln3'])
    return y @ E.T


def translate_s(src_s, s, max_len=6):
    src = tf.ids(src_s); m = tf.encode(src); out = [tf.ID['<bos>']]
    for _ in range(max_len):
        n = int(decode_s(out, m, src, s)[-1].argmax()); out.append(n)
        if n == tf.ID['<eos>']: break
    return ' '.join(tf.VOCAB[t] for t in out[1:] if t != tf.ID['<eos>'])


ok = lambda s: sum(translate_s(a, s) == b for a, b in PAIRS)
assert all(translate_s(a, 0) == 'le poisson poisson poisson poisson' for a, _ in PAIRS)
S_ALL = next(s for s in np.round(np.arange(0, 1.01, 0.1), 1) if ok(s) == len(PAIRS))
check("s_all", S_ALL, 1)                           # 0.8
check("x_s0_ok", ok(0), 0)
assert translate_s('the cat sleeps', 1) == 'le chat dort'

# ---------------------------------------------------------------- Part 2: PyTorch
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    emb = nn.Embedding(13, 4)
    out = nn.Linear(4, 13, bias=False)
    out.weight = emb.weight                        # tied: the same Parameter object
    assert out.weight.data_ptr() == emb.weight.data_ptr()
    assert sum(p.numel() for p in nn.ModuleList([emb, out]).parameters()) == 13 * 4   # counted once
    lt = torch.tensor(logits)
    loss = F.cross_entropy(lt, torch.tensor(dout))
    assert abs(loss.item() + np.log(pt).mean()) < 1e-9
    # cross-attention by SDPA: queries (4 positions) against keys/values from the memory (3 tokens)
    t = lambda a: torch.tensor(a)[None]
    o = F.scaled_dot_product_attention(t(Qc), t(Kc), t(cr['V'][:, 0:2]))
    assert o.shape == (1, 4, 2) and np.allclose(o[0].numpy(), cr['heads'][0]['out'])
    print("TORCH ok")
except ImportError:
    print("TORCH skipped (no torch installed)")
check("x_gpt2_out_params", 50257 * 768, 0)
