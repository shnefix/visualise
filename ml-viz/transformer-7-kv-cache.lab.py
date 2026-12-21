"""The KV cache: the lab for transformer-7-kv-cache.html.

Run:  python3 transformer-7-kv-cache.lab.py
Part 1 (NumPy): recompute vs a real cached decoder (same logits), the per-step weights, why the causal mask makes
       the cache exact (key drift), memory arithmetic, MQA and sliding-window ablations, FlashAttention's
       online softmax, and the transfer sentence.
Part 2 (PyTorch): one cached query needs no mask; the is_causal top-left trap; GQA by repeat_interleave.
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

# ---------------------------------------------------------------- Part 1: NumPy, the KV cache
BOS, EOS = tf.ID['<bos>'], tf.ID['<eos>']
src = tf.ids('the cat sleeps')
mem = tf.encode(src)
seq = [BOS] + tf.ids('le chat dort')              # what the decoder reads
N = len(seq)
E = tf.Wt['E']


def decode_k(din, mem, src, keep_fn, W=tf.Wt, trace=None):
    """The decoder with any self-attention mask keep_fn(L) -> (L, L) bool."""
    y = tf.embed(din, W); keep = keep_fn(len(din))
    skeep = np.array([[t != 0 for t in src]] * len(din))
    for p in W['dec']:
        t = {}
        y = tf.layernorm(y + tf.mha(y, y, p['self'], keep, t), p['ln1'])
        y = tf.layernorm(y + tf.mha(y, mem, p['cross'], skeep), p['ln2'])
        y = tf.layernorm(y + tf.ffn(y, p['ffn']), p['ln3'])
        if trace is not None: trace.append(t)
    return y @ W['E'].T


causal = lambda L: np.tril(np.ones((L, L), bool))
full = lambda L: np.ones((L, L), bool)

# recompute: the whole prefix at every step
FULL = [tf.decode(seq[:k + 1], mem, src)[0] for k in range(N)]
check("rows_recompute", N * (N + 1) // 2, 0)       # 10 K/V rows per layer
check("rows_repeat", N * (N + 1) // 2 - N, 0)      # 6 of them repeats
check("x_rows_1000", 1000 * 1001 // 2, 0)          # 500,500


def cached_run(seq, mem, src, W=tf.Wt):
    """One new row per step: append its k and v, attend its single query over the cache."""
    cache = [{'K': [], 'V': []} for _ in W['dec']]
    skeep = np.array([[t != 0 for t in src]])
    logits, weights = [], []
    for pos, tok in enumerate(seq):
        y = (E[[tok]] * np.sqrt(tf.D) + tf.pe(pos + 1)[pos])          # (1, d_model)
        for li, p in enumerate(W['dec']):
            a = p['self']
            q = y @ a['Wq']; cache[li]['K'].append((y @ a['Wk'])[0]); cache[li]['V'].append((y @ a['Wv'])[0])
            K, V = np.array(cache[li]['K']), np.array(cache[li]['V'])            # (t, d_model)
            hs = []
            for h in range(tf.H):
                s = slice(h * tf.DK, (h + 1) * tf.DK)
                w = tf.softmax(q[:, s] @ K[:, s].T / np.sqrt(tf.DK))           # (1, t): no mask needed  #? one new query against every cached key of this head (tf.DK is d_k)
                if li == 0 and h == 0: weights.append(w[0])
                hs.append(w @ V[:, s])
            y = tf.layernorm(y + np.concatenate(hs, -1) @ a['Wo'], p['ln1'])  #? concatenate the heads, mix with Wo, then residual and layer norm
            y = tf.layernorm(y + tf.mha(y, mem, p['cross'], skeep), p['ln2'])
            y = tf.layernorm(y + tf.ffn(y, p['ffn']), p['ln3'])
        logits.append((y @ E.T)[0])
    return np.array(logits), weights, cache


CL, CW, cache = cached_run(seq, mem, src)
check("rows_cached", len(cache[0]['K']), 0)        # 4 instead of 10
diff = max(np.abs(CL[k] - FULL[k][k]).max() for k in range(N))
check("x_cache_diff_e16", diff * 1e16, 0)          # about 9e-16: floating-point rounding
assert diff < 1e-13
assert [tf.VOCAB[int(r.argmax())] for r in CL][:3] == ['le', 'chat', 'dort']
check("w_bos", CW[0][0], 0)                        # weight 1
check("w_le_0", CW[1][0], 3); check("w_le_1", CW[1][1], 3)                    # (0.735, 0.265)
for j in range(4):
    check(f"w_dort2_{j}", CW[3][j], 2)             # (0.19, 0.01, 0.12, 0.68)
check("w_dort_last", CW[3][3], 3)                  # 0.681
check("w_dort_first", CW[3][0], 3)                 # 0.193

# why the cache is exact: the causal mask
def drift(keep_fn, layer):
    runs = []
    for k in range(N):
        tr = []; decode_k(seq[:k + 1], mem, src, keep_fn, trace=tr); runs.append(tr[layer]['K'])
    return max([0.0] + [np.abs(runs[k][:k] - runs[k - 1]).max() for k in range(1, N)])


check("drift_causal_l1", drift(causal, 1))         # 0.00
check("drift_nomask_l1", drift(full, 1))           # 0.34
check("drift_nomask_l0", drift(full, 0))           # 0.00: layer 0 keys depend only on token + position
check("per_token", 2 * len(tf.Wt['dec']) * tf.D, 0)   # 16 numbers per token


def kv_bytes(n_layers, n_kv_heads, d_head, seq_len, bytes_=2):
    return 2 * n_layers * n_kv_heads * d_head * bytes_ * seq_len  #? bytes in the cache: keys and values, for every layer, head, dimension and position


check("llama7b_kib", kv_bytes(32, 32, 128, 1) / 1024, 0)        # 512 KiB per token
check("llama7b_gib_4096", kv_bytes(32, 32, 128, 4096) / 2 ** 30, 0)   # 2 GiB
check("llama70b_kib", kv_bytes(80, 8, 128, 1) / 1024, 0)        # 320 KiB (GQA)
check("llama70b_mha_mib", kv_bytes(80, 64, 128, 1) / 2 ** 20, 1)   # 2.5 MiB with MHA

# MQA bolted on without retraining (an ablation): both heads share the mean of the two K/V heads
import copy
WM = copy.deepcopy(tf.Wt)
for p in WM['dec']:
    for m in ('Wk', 'Wv'):
        avg = (p['self'][m][:, 0:2] + p['self'][m][:, 2:4]) / 2
        p['self'][m] = np.concatenate([avg, avg], 1)
mqa_ok = sum(greedy(tf.ids(a), W=WM)[0] == b for a, b in PAIRS)
check("mqa_ok", mqa_ok, 0)                         # 1 of 7
assert greedy(src, W=WM)[0] == 'le le chat'


# sliding window (also an ablation: the model was trained with full causal attention)
def win(w):
    return lambda L: np.array([[j <= i and j > i - w for j in range(L)] for i in range(L)])


def translate_win(src_ids, w):
    m = tf.encode(src_ids); out = [BOS]
    for _ in range(6):
        n = int(decode_k(out, m, src_ids, win(w))[-1].argmax()); out.append(n)
        if n == EOS: break
    return ' '.join(tf.VOCAB[t] for t in out[1:] if t != EOS)


win_ok = {w: sum(translate_win(tf.ids(a), w) == b for a, b in PAIRS) for w in range(1, 6)}
check("win1_ok", win_ok[1], 0); check("win2_ok", win_ok[2], 0); check("win3_ok", win_ok[3], 0)   # 0, 2, 7
assert translate_win(src, 2) == 'le chat poisson poisson'
check("w_min", min(w for w in win_ok if win_ok[w] == len(PAIRS)), 0)

# FlashAttention's online softmax on one query row: "dort", layer 0, head 0, keys in blocks of 2
tr = []; decode_k(seq, mem, src, causal, trace=tr)
srow = tr[0]['heads'][0]['scaled'][N - 1]; VH = tr[0]['V'][:, 0:2]; oex = tr[0]['heads'][0]['out'][N - 1]
m, l, o = -np.inf, 0.0, np.zeros(2)
for b, blk in enumerate([[0, 1], [2, 3]]):
    mn = max(m, srow[blk].max()); c = np.exp(m - mn)
    pb = np.exp(srow[blk] - mn)
    l = l * c + pb.sum(); o = o * c + pb @ VH[blk]; m = mn
    check(f"fl_m_{b}", m, 3); check(f"fl_l_{b}" if b == 0 else "x_fl_l_1", l, 3)
    check(f"fl_o_{b}_0", o[0] / l, 3); check(f"fl_o_{b}_1", o[1] / l, 3)
    if b == 1: check("fl_scale", c, 3)             # e^(m - m') = 0.283
assert np.allclose(o / l, oex)
check("x_scores_4096", 4096 ** 2, 0)

# transfer: "the fish eats cat"
ta, da = greedy(tf.ids('the fish eats cat'))
assert ta == 'le poisson mange chat'
n5 = len([BOS] + tf.ids(ta))
check("alt_recompute", n5 * (n5 + 1) // 2, 0); check("alt_cached", n5, 0)   # 15 vs 5

# ---------------------------------------------------------------- Part 2: PyTorch
try:
    import torch
    import torch.nn.functional as F
    torch.manual_seed(0)
    B, h, d = 1, 2, 2
    q = torch.randn(B, h, 4, d, dtype=torch.float64); k = torch.randn(B, h, 4, d, dtype=torch.float64)
    v = torch.randn(B, h, 4, d, dtype=torch.float64)
    full_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    # cached step: ONE query row against all 4 cached keys needs NO mask
    last = F.scaled_dot_product_attention(q[..., 3:, :], k, v)
    assert torch.allclose(last, full_out[..., 3:, :])
    # trap: is_causal=True with 1 query and 4 keys aligns the mask TOP-LEFT, so the query sees only key 0
    wrong = F.scaled_dot_product_attention(q[..., 3:, :], k, v, is_causal=True)
    assert torch.allclose(wrong, v[..., :1, :]) and not torch.allclose(wrong, last)
    try:
        from torch.nn.attention.bias import causal_lower_right
        right = F.scaled_dot_product_attention(q[..., 3:, :], k, v, attn_mask=causal_lower_right(1, 4))
        assert torch.allclose(right, last)
    except ImportError:
        pass
    # GQA: repeat_interleave the K/V heads up to the query heads, and the result equals MHA on the repeated tensors
    q4 = torch.randn(1, 4, 4, d, dtype=torch.float64); k2 = torch.randn(1, 2, 4, d, dtype=torch.float64)
    v2 = torch.randn(1, 2, 4, d, dtype=torch.float64)
    g = F.scaled_dot_product_attention(q4, k2.repeat_interleave(2, 1), v2.repeat_interleave(2, 1), is_causal=True)
    assert torch.allclose(g[:, 1], F.scaled_dot_product_attention(q4[:, 1:2], k2[:, :1], v2[:, :1], is_causal=True)[:, 0])
    print("TORCH ok")
except ImportError:
    print("TORCH skipped (no torch installed)")
