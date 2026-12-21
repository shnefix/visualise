"""Words to vectors: the lab for transformer-1-words-to-vectors.html.

Run:  python3 transformer-1-words-to-vectors.lab.py
Part 1 reproduces the player with NumPy: token IDs, one-hot, the embedding lookup, x sqrt(d_model), sinusoidal positions,
       and the bag-of-words test (no positions -> the encoder cannot tell "the cat eats fish" from "the fish eats cat").
Part 2 checks nn.Embedding against the same table. Part 3 fades the position signal (the tweak).
Every number the player or the notes state is printed as a CHECK line (checked by companion.mjs).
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

# ---------------------------------------------------------------- Part 1: NumPy
E = tf.Wt['E']                                    # (V, d_model) = (13, 4)
toks = "The cat sleeps".lower().split()
ids = [tf.ID[t] for t in toks]
assert ids == [3, 4, 6] and E.shape == (13, 4)
check("id_the", ids[0], 0); check("id_cat", ids[1], 0); check("id_sleeps", ids[2], 0)

onehot = np.eye(13)[ids]                          # (3, 13)  #? one row per token, with a single 1 in the column of its ID (13 words)
check("onehot_dist", np.linalg.norm(onehot[0] - onehot[1]))          # sqrt 2 for any pair
assert np.allclose(onehot @ E, E[ids])            # one-hot times E = row lookup
for j in range(4):
    check(f"E_cat_{j}", E[4, j], 1)               # (0.1, 0.1, 0.0, -0.5)
Xtok = E[ids] * np.sqrt(tf.D)  #? look up the rows of E, then scale by the square root of d_model (tf.D)
for j in range(4):
    check(f"Etok_cat_{j}", Xtok[1, j], 1)         # x sqrt(4) = 2: (0.2, 0.2, 0.0, -1.0)

P = tf.pe(3)
for j in range(4):
    check(f"pe1_{j}", P[1, j])                    # sin 1, cos 1, sin 0.01, cos 0.01
X = Xtok + P  #? combine meaning and position
for j in range(4):
    check(f"X_cat_{j}", X[1, j])                  # (1.04, 0.74, 0.01, 0.00)

# without positions the encoder is permutation-equivariant
s1, s2 = tf.ids('the cat eats fish'), tf.ids('the fish eats cat')
h1, h2 = tf.encode(s1, pos=False), tf.encode(s2, pos=False)
assert np.allclose(h1[1], h2[3]) and np.allclose(h1[[0, 3, 2, 1]], h2)
for j in range(4):
    check(f"nopos_cat_{j}", h1[1, j])             # (-1.26, 0.95, 0.28, -0.15) in both sentences
g1, g2 = tf.encode(s1), tf.encode(s2)
for j in range(4):
    check(f"x_pos_cat1_{j}", g1[1, j], 1); check(f"x_pos_cat2_{j}", g2[3, j], 1)
t1, t2 = greedy(s1)[0], greedy(s2)[0]
assert t1 == 'le chat mange poisson' and t2 == 'le poisson mange chat'
check("x_cat_split", np.abs(g1[1] - g2[3]).max())

# training moved E: the same row at initialisation (chapter 5 of the player)
E0 = tf.W0['E'] if hasattr(tf, 'W0') else np.array(tf.M['init_weights']['E'])
for j in range(4):
    check(f"E0_cat_{j}", E0[4, j], 1)             # (0.2, 0.7, -0.4, -1.2) before training

# same token, two sentences: identical embedding row, different encoder outputs (the contextual preview)
ca, cb = tf.encode(tf.ids('the cat sleeps'))[1], tf.encode(tf.ids('the cat eats'))[1]
for j in range(4):
    check(f"ctx_sleeps_{j}", ca[j]); check(f"ctx_eats_{j}", cb[j])

# position vectors of slots 0, 2, 3 (slot 1 is above)
P4 = tf.pe(4)
for s_ in (0, 2, 3):
    for j in range(4):
        check(f"{'x_' if s_ > 1 else ''}pe{s_}_{j}", P4[s_, j])
check("x_divisor_slow", 10000 ** (2 / tf.D), 0)  # 100: the slow pair's slow-down

# ---------------------------------------------------------------- Part 2: PyTorch
try:
    import torch
    emb = torch.nn.Embedding(13, 4)
    with torch.no_grad():
        emb.weight.copy_(torch.tensor(E))
    out = emb(torch.tensor([ids]))                # (B, L) -> (B, L, d_model) = (1, 3, 4)
    assert out.shape == (1, 3, 4)
    assert np.allclose(out[0].detach().numpy(), E[ids])
    oh = torch.nn.functional.one_hot(torch.tensor(ids), 13).double()
    assert np.allclose((oh @ torch.tensor(E)).numpy(), E[ids])
    print("TORCH ok")
except ImportError:
    print("TORCH skipped (no torch installed)")

# ---------------------------------------------------------------- Part 3: experiments
# fade the position signal (an ablation: the model was trained with alpha = 1)
def n_right(a):
    return sum(greedy(tf.ids(s), pos=a)[0] == t for s, t in PAIRS)


grid = [round(0.05 * k, 2) for k in range(21)]
counts = {a: n_right(a) for a in grid}
first_any = min(a for a in grid if counts[a] > 0)
all_from = min(a for a in grid if all(counts[b] == 7 for b in grid if b >= a))
check("alpha_none_below", first_any)              # below this, 0 of 7 right
check("alpha_all", all_from)                      # from here on, 7 of 7
check("x_alpha_half_right", counts[0.5], 0)
check("x_alpha0_right", counts[0.0], 0)
# a bigger vocabulary for contrast (GPT-2: 50,257 tokens x 768 dims)
check("x_gpt2_emb_params", 50257 * 768, 0)
check("x_our_emb_params", 13 * 4, 0)
check("x_gpt2_emb_millions", 50257 * 768 / 1e6, 1)
check("x_alpha_step", grid[1])
