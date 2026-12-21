"""Masks and heads: the lab for transformer-3-masks-and-heads.html.

Run:  python3 transformer-3-masks-and-heads.lab.py
Part 1 (NumPy): padding leak and the padding mask, the finite-fill tweak, the causal mask and the swap test,
       two heads, concatenation and W_O.
Part 2 (PyTorch): the two mask conventions, checked against a hand-written softmax.
       nn.MultiheadAttention: bool True = BLOCKED.  F.scaled_dot_product_attention: bool True = ALLOWED.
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

# ---------------------------------------------------------------- Part 1: NumPy, masks and heads
L0 = tf.Wt['enc'][0]['att']
SELF0 = tf.Wt['dec'][0]['self']
PAD = 0
src_p = tf.ids('the cat') + [PAD]                  # "the cat <pad>": padded to length 3
XP = tf.embed(src_p)
for j in range(4):
    check(f"pad_row_{j}", XP[2, j])                # <pad> is a real vector: (1.51, 0.18, 0.62, 1.00)
allk = np.ones((3, 3), bool)
keep_p = np.array([[t != PAD for t in src_p]] * 3)  # (L, L): every query blocked from the pad key
trN, trM = {}, {}
outN = tf.mha(XP, XP, L0, allk, trN)
outM = tf.mha(XP, XP, L0, keep_p, trM)
XU = tf.embed(tf.ids('the cat'))
outU = tf.mha(XU, XU, L0, np.ones((2, 2), bool))
check("leak_the", trN['heads'][0]['A'][0, 2], 3)   # 0.013
check("leak_cat", trN['heads'][0]['A'][1, 2], 3)   # 0.065
for j in range(4):
    check(f"cat_nomask_{j}", outN[1, j])           # (0.07, 0.29, -0.05, -0.13)
    check(f"cat_unpadded_{j}", outU[1, j])         # (0.02, 0.41, -0.07, -0.07)
check("masked_vs_unpadded", np.abs(outM[1] - outU[1]).max(), 6)   # 0.000000
Sm = trM['heads'][0]['scaled']
check("S_masked_0", Sm[0, 0]); check("S_masked_1", Sm[0, 1])      # (-4.40, -0.73), -inf
assert Sm[0, 2] == -np.inf
for j in range(3):
    check(f"A_masked_{j}", trM['heads'][0]['A'][0, j], 3)        # (0.025, 0.975, 0.000)


def fill_leak(m):
    """Replace the blocked score by a finite m instead of -inf: the largest weight left on <pad>."""
    leak = 0
    for h in trN['heads']:
        S = np.where(keep_p, h['scaled'], m)
        leak = max(leak, tf.softmax(S)[:2, 2].max())
    return leak


M_OK = next(m for m in range(-1, -11, -1) if fill_leak(m) < 1e-3)
check("m_ok", M_OK, 0)                             # -8
check("x_leak_m0", fill_leak(0), 2)                # m = 0 is not neutral: the pad wins

# causal mask: decoder self-attention, layer 0, teacher forcing
din = tf.ids('<bos> le chat dort'); din2 = tf.ids('<bos> le chat mange')
Y, Y2 = tf.embed(din), tf.embed(din2)
causal = np.tril(np.ones((4, 4), bool))  #? a 4×4 table, True where a word may look: itself and the past
trC, trCN = {}, {}
cm = tf.mha(Y, Y, SELF0, causal, trC); cm2 = tf.mha(Y2, Y2, SELF0, causal)
cn = tf.mha(Y, Y, SELF0, np.ones((4, 4), bool), trCN); cn2 = tf.mha(Y2, Y2, SELF0, np.ones((4, 4), bool))
check("bos_to_chat_nomask", trCN['heads'][0]['A'][0, 2])         # 0.58 on a future word
Ac = trC['heads'][0]['A']
check("causal_row0", Ac[0, 0]); check("causal_row1_0", Ac[1, 0]); check("causal_row1_1", Ac[1, 1])
assert np.all(np.triu(Ac, 1) == 0)
same_m = sum(np.allclose(cm[i], cm2[i], atol=1e-12) for i in range(4))
same_n = sum(np.allclose(cn[i], cn2[i], atol=1e-12) for i in range(4))
check("rows_same_masked", same_m, 0)               # 3 of 4: only the last row moves
check("rows_moved_nomask", 4 - same_n, 0)          # 4 of 4

# two heads, concat, W_O (encoder layer 0, "the cat sleeps")
X = tf.embed(tf.ids('the cat sleeps'))
tr = {}
out = tf.mha(X, X, L0, np.ones((3, 3), bool), tr)
A1 = tr['heads'][1]['A']
check("h1_min", A1.min()); check("h1_max", A1.max())             # head 1 is diffuse: 0.21-0.45
for j in range(4):
    check(f"cat_row_the_{j}", tr['cat'][0, j])     # (0.46, -0.44, 0.08, -0.63)
    check(f"mha_out_the_{j}", out[0, j])           # (0.04, 0.26, -0.01, -0.11)
# the reshape trick computes both heads at once, and matches the loop
Q = (X @ L0['Wq']).reshape(3, 2, 2).transpose(1, 0, 2)  #? project X with Wq, then split into 2 heads of size 2: shape (2, 3, 2)
K = (X @ L0['Wk']).reshape(3, 2, 2).transpose(1, 0, 2)
V = (X @ L0['Wv']).reshape(3, 2, 2).transpose(1, 0, 2)
heads = tf.softmax(Q @ K.transpose(0, 2, 1) / np.sqrt(2)) @ V  #? scaled dot-product attention, for both heads at once
assert np.allclose(heads.transpose(1, 0, 2).reshape(3, 4) @ L0['Wo'], out)
check("x_params_qkv", 3 * L0['Wq'].size, 0)        # 48 either way: h heads split d_model, they add no parameters

# ---------------------------------------------------------------- Part 2: PyTorch mask conventions
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    torch.manual_seed(0)
    T = lambda a: torch.tensor(a, dtype=torch.float64)

    def ref(x, Wq, Wk, Wv, Wo, keep):              # hand-written reference, keep: True = allowed
        Ls, d = x.shape[1], x.shape[2]
        sp = lambda t: t.reshape(1, Ls, 2, d // 2).transpose(1, 2)
        q, k, v = sp(x @ Wq), sp(x @ Wk), sp(x @ Wv)
        s = (q @ k.transpose(-1, -2)) / (d // 2) ** 0.5
        a = torch.softmax(s.masked_fill(~keep, float('-inf')), -1)
        return (a @ v).transpose(1, 2).reshape(1, Ls, d) @ Wo, a

    W = {k: T(v) for k, v in L0.items()}
    x = T(XP)[None]                                # (B, L, d) = (1, 3, 4)
    pad = torch.tensor([[t == PAD for t in src_p]])                # (B, L): True where padding
    want, a_ref = ref(x, W['Wq'], W['Wk'], W['Wv'], W['Wo'], ~pad[:, None, None, :])
    assert np.allclose(want[0].numpy(), outM)

    # nn.MultiheadAttention: bool masks mean True = BLOCKED
    m = nn.MultiheadAttention(4, 2, bias=False, batch_first=True, dtype=torch.float64)
    with torch.no_grad():
        m.in_proj_weight.copy_(torch.cat([W['Wq'].T, W['Wk'].T, W['Wv'].T]))
        m.out_proj.weight.copy_(W['Wo'].T)
    got, a = m(x, x, x, key_padding_mask=pad, average_attn_weights=False)
    assert torch.allclose(got, want) and torch.all(a[..., 2] == 0)    # the pad key gets exactly 0
    y = T(Y)[None]
    blocked = torch.triu(torch.ones(4, 4, dtype=torch.bool), 1)        # True above the diagonal = not allowed
    with torch.no_grad():
        m.in_proj_weight.copy_(torch.cat([T(SELF0['Wq']).T, T(SELF0['Wk']).T, T(SELF0['Wv']).T]))
        m.out_proj.weight.copy_(T(SELF0['Wo']).T)
    got_c, a_c = m(y, y, y, attn_mask=blocked, average_attn_weights=False)
    assert np.allclose(got_c[0].detach().numpy(), cm) and torch.all(a_c[..., blocked] == 0)
    assert torch.equal(blocked, nn.Transformer.generate_square_subsequent_mask(4, dtype=torch.float64) == float('-inf'))

    # F.scaled_dot_product_attention: bool masks mean True = ALLOWED (the opposite!)
    sp = lambda t: t.reshape(1, 4, 2, 2).transpose(1, 2)
    q, k, v = sp(y @ T(SELF0['Wq'])), sp(y @ T(SELF0['Wk'])), sp(y @ T(SELF0['Wv']))
    o_allowed = F.scaled_dot_product_attention(q, k, v, attn_mask=~blocked)
    o_causal = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    o_float = F.scaled_dot_product_attention(q, k, v, attn_mask=torch.zeros(4, 4, dtype=torch.float64).masked_fill(blocked, float('-inf')))
    full = lambda o: (o.transpose(1, 2).reshape(1, 4, 4) @ T(SELF0['Wo']))[0].numpy()
    assert np.allclose(full(o_allowed), cm) and np.allclose(full(o_causal), cm) and np.allclose(full(o_float), cm)
    # passing the nn.MultiheadAttention-style mask to SDPA silently inverts it: a different, wrong answer
    o_wrong = F.scaled_dot_product_attention(q[..., 1:, :], k, v, attn_mask=blocked[1:])
    assert not np.allclose(o_wrong.numpy(), o_allowed[..., 1:, :].numpy())
    # masks really block: changing a blocked value changes nothing
    v2 = v.clone(); v2[..., 3, :] += 100.0          # the last position's value, invisible to rows 0-2
    o2 = F.scaled_dot_product_attention(q, k, v2, attn_mask=~blocked)
    assert torch.allclose(o2[..., :3, :], o_allowed[..., :3, :]) and not torch.allclose(o2[..., 3, :], o_allowed[..., 3, :])
    print("TORCH ok")
except ImportError:
    print("TORCH skipped (no torch installed)")
