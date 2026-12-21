"""Generating and training: the lab for transformer-6-generating-and-training.html.

Run:  python3 transformer-6-generating-and-training.lab.py
Part 1 (NumPy): the greedy loop, temperature, seeded sampling (the player's own generator), the per-row loss,
       the gradient p - y, the model before training, and the "fish eats cat" transfer.
Part 2 (PyTorch): autograd on F.cross_entropy, label smoothing and ignore_index.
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

# ---------------------------------------------------------------- Part 1: NumPy, generation
BOS, EOS = tf.ID['<bos>'], tf.ID['<eos>']
src = tf.ids('the cat sleeps')
mem = tf.encode(src)
W0 = tf.weights(tf.M['init_weights'])              # the random weights before training


def mulberry32(seed):
    """The player's seeded generator (same integer arithmetic), so every sample replays exactly."""
    a = seed & 0xFFFFFFFF
    def nxt():
        nonlocal a
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = ((a ^ (a >> 15)) * (1 | a)) & 0xFFFFFFFF
        t = (t + (((t ^ (t >> 7)) * (61 | t)) & 0xFFFFFFFF)) & 0xFFFFFFFF ^ t
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296
    return nxt


def generate(src_ids, W=tf.Wt, temp=None, seed=1, max_len=6):
    m = tf.encode(src_ids, W); out = [BOS]; steps = []
    R = mulberry32(seed) if temp else None
    for _ in range(max_len):
        lg = tf.decode(out, m, src_ids, W)[0][-1]   # only the LAST row is new
        p = tf.softmax(lg / temp) if temp else tf.softmax(lg)
        if R:
            u = R(); nx = int(np.searchsorted(np.cumsum(p), u)); nx = min(nx, len(p) - 1)
        else:
            nx = int(lg.argmax())  #? greedy decoding: which token comes next?
        steps.append((lg, p, nx)); out.append(nx)
        if nx == EOS: break
    return ' '.join(tf.VOCAB[t] for t in out[1:] if t != EOS), out[1:], steps


text, out, steps = generate(src)
assert text == 'le chat dort' and out[-1] == EOS
for i, (_, p, nx) in enumerate(steps):
    check(f"greedy_p_{i}", p[nx], 3)               # 0.918, 0.892, 0.899, 0.896
check("passes", sum(range(1, len(steps) + 1)), 0)  # 1 + 2 + 3 + 4 = 10 position-passes
lg2 = steps[1][0]
check("T1_top", tf.softmax(lg2).max(), 3)          # 0.892
check("T2_top", tf.softmax(lg2 / 2).max(), 3)      # 0.463: flatter
check("T05_top", tf.softmax(lg2 / 0.5).max(), 3)   # 0.999: sharper
check("tail_pct", 100 * (1 - tf.softmax(lg2).max()), 0)   # 11% chance per step of leaving the top word
s1 = generate(src, temp=1, seed=1)[0]
assert s1 == 'le <pad> dort poisson le', s1


def n_ok(T):
    return sum(generate(src, temp=T, seed=s)[0] == 'le chat dort' and generate(src, temp=T, seed=s)[1][-1] == EOS
               for s in range(1, 9))


check("samples_ok_T1", n_ok(1), 0)                 # 4 of 8
check("x_samples_ok_T03", n_ok(0.3), 0)            # 8 of 8
check("x_samples_ok_T25", n_ok(2.5), 0)            # 0 of 8
check("x_T_low", 0.3, 1); check("x_T_high", 2.5, 1)   # the tweak values quoted in the notes

# ---------------------------------------------------------------- training: the loss and its gradient
din = [BOS] + tf.ids('le chat dort'); dout = tf.ids('le chat dort') + [EOS]
logits, _ = tf.decode(din, mem, src)
P = tf.softmax(logits)  #? from logits to probabilities
p2 = P[2]
t = tf.ID['dort']
check("target_id", t, 0)                           # 11
check("p_dort", p2[t], 3)                          # 0.899
check("loss_row2", -np.log(p2[t]), 3)              # 0.106
grad = p2 - np.eye(13)[t]                          # dL/dz = p - y  #? the gradient of cross-entropy with respect to the logits of row 2 (right token: t)
check("grad_dort", grad[t], 3)                     # -0.101
assert np.all(np.delete(grad, t) > 0)
check("loss_mean", -np.log(P[np.arange(4), dout]).mean(), 3)   # 0.104
n_params = sum(np.size(v) for l in ('enc', 'dec') for layer in tf.Wt[l] for sub in layer.values() for v in sub.values()) + tf.Wt['E'].size
check("n_params", n_params, 0)                     # 1108

# before training
init_text = generate(src, W=W0)[0]
assert init_text == 'poisson cat cat cat cat cat', init_text
check("init_ok", sum(generate(tf.ids(a), W=W0)[0] == b for a, b in PAIRS), 0)   # 0 of 7
check("init_loss", tf.M['curve_plain'][0], 2)      # 3.83 (from the training run's log)
check("ln13", np.log(13), 2)                       # a uniform guess: 2.56
check("loss_1000", tf.M['curve_plain'][-1], 3)     # 0.122 at step 1000
check("final_ok", sum(generate(tf.ids(a))[0] == b for a, b in PAIRS), 0)          # 7 of 7


def plain_ce(W):
    tot, n = 0, 0
    for a, b in PAIRS:
        s = tf.ids(a); d = [BOS] + tf.ids(b); o = tf.ids(b) + [EOS]
        lp = np.log(tf.softmax(tf.decode(d, tf.encode(s, W), s, W)[0]))
        tot -= lp[np.arange(len(o)), o].sum(); n += len(o)
    return tot / n


check("x_init_ce_recomputed", plain_ce(W0), 2)     # recomputed here from the stored random weights
check("x_final_ce_recomputed", plain_ce(tf.Wt), 3)

# transfer: "the fish eats cat"
tA, _, stA = generate(tf.ids('the fish eats cat'))
assert tA == 'le poisson mange chat'
for i, (_, p, nx) in enumerate(stA):
    check(f"alt_p_{i}", p[nx], 2)                  # 0.92, 0.91, 0.89, 0.89, 0.90

# ---------------------------------------------------------------- Part 2: PyTorch
try:
    import torch
    import torch.nn.functional as F
    z = torch.tensor(logits[2], requires_grad=True)
    loss = F.cross_entropy(z[None], torch.tensor([t]))
    loss.backward()
    assert np.allclose(z.grad.numpy(), grad)       # autograd agrees: dL/dz = p - y
    assert abs(loss.item() + np.log(p2[t])) < 1e-12
    # label smoothing 0.1 trains towards 0.9 + 0.1/13 on the right word and 0.1/13 elsewhere
    ls = F.cross_entropy(z[None], torch.tensor([t]), label_smoothing=0.1)
    q = np.full(13, 0.1 / 13); q[t] += 0.9
    assert abs(ls.item() + (q * np.log(p2)).sum()) < 1e-9
    # ignore_index: <pad> targets contribute nothing
    lt = torch.tensor(logits); tg = torch.tensor(dout)
    tg_pad = tg.clone(); tg_pad[-1] = 0
    assert abs(F.cross_entropy(lt, tg_pad, ignore_index=0).item() - F.cross_entropy(lt[:3], tg[:3]).item()) < 1e-12
    # torch.multinomial is a different generator: same distribution, different draws than the player's seeds
    print("TORCH ok")
except ImportError:
    print("TORCH skipped (no torch installed)")
