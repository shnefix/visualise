"""NumPy reference of the series' tiny Transformer (used by every episode's lab, and to explore numbers).
Batch-first, B = 1 dropped for readability: X is (L, d_model)."""
import json, math, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
M = json.load(open(os.path.join(HERE, 'weights.json')))
VOCAB, CFG = M['vocab'], M['config']
ID = {w: i for i, w in enumerate(VOCAB)}
D, H, DK, EPS = CFG['d_model'], CFG['h'], CFG['d_k'], CFG['eps']
A = lambda x: np.array(x, dtype=float)


def weights(src):
    W = src
    return {'E': A(W['E']),
            'enc': [{'att': {k: A(v) for k, v in l['att'].items()}, 'ln1': {k: A(v) for k, v in l['ln1'].items()},
                     'ffn': {k: A(v) for k, v in l['ffn'].items()}, 'ln2': {k: A(v) for k, v in l['ln2'].items()}} for l in W['enc']],
            'dec': [{s: {k: A(v) for k, v in l[s].items()} for s in l} for l in W['dec']]}


Wt = weights(M['weights'])


def pe(L, d=D):
    P = np.zeros((L, d))
    for pos in range(L):
        for i in range(0, d, 2):
            P[pos, i] = math.sin(pos / 10000 ** (i / d)); P[pos, i + 1] = math.cos(pos / 10000 ** (i / d))
    return P


def softmax(z, axis=-1):
    z = z - np.max(np.where(np.isfinite(z), z, -1e30), axis=axis, keepdims=True)
    e = np.where(np.isfinite(z), np.exp(z), 0.0); return e / e.sum(axis=axis, keepdims=True)


def layernorm(x, q):
    mu = x.mean(-1, keepdims=True); var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return q['g'] * (x - mu) / np.sqrt(var + EPS) + q['b']


def mha(xq, xkv, q, keep, trace=None):
    Q, K, V = xq @ q['Wq'], xkv @ q['Wk'], xkv @ q['Wv']
    heads, info = [], []
    for h in range(H):
        s = slice(h * DK, (h + 1) * DK)
        raw = Q[:, s] @ K[:, s].T; sc = raw / math.sqrt(DK)
        sc = np.where(keep, sc, -np.inf); Aw = softmax(sc)
        heads.append(Aw @ V[:, s]); info.append({'raw': raw, 'scaled': sc, 'A': Aw, 'out': heads[-1]})
    cat = np.concatenate(heads, -1); out = cat @ q['Wo']
    if trace is not None: trace.update(Q=Q, K=K, V=V, heads=info, cat=cat, out=out)
    return out


def ffn(x, q, trace=None):
    hpre = x @ q['W1'] + q['b1']; hid = np.maximum(0, hpre); out = hid @ q['W2'] + q['b2']
    if trace is not None: trace.update(pre=hpre, hid=hid, out=out)
    return out


def embed(ids, W=Wt, pos=True):
    e = W['E'][ids] * math.sqrt(D)
    return e + pe(len(ids)) if pos else e


def encode(ids, W=Wt, pos=True, trace=None):
    L = len(ids); keep = np.array([[ids[j] != 0 for j in range(L)] for _ in range(L)])
    x = embed(ids, W, pos); tr = []
    for l in W['enc']:
        t = {'in': x}; a = mha(x, x, l['att'], keep, t.setdefault('att', {}))
        t['res1'] = x + a; x = layernorm(t['res1'], l['ln1']); t['ln1'] = x
        f = ffn(x, l['ffn'], t.setdefault('ffn', {})); t['res2'] = x + f; x = layernorm(t['res2'], l['ln2']); t['ln2'] = x
        tr.append(t)
    if trace is not None: trace.extend(tr)
    return x


def decode(din, mem, src, W=Wt, trace=None):
    Lt, Ls = len(din), len(src)
    causal = np.tril(np.ones((Lt, Lt), bool)); skeep = np.array([[src[j] != 0 for j in range(Ls)] for _ in range(Lt)])
    y = embed(din, W); tr = []
    for l in W['dec']:
        t = {'in': y}
        a = mha(y, y, l['self'], causal, t.setdefault('self', {})); t['res1'] = y + a; y = layernorm(t['res1'], l['ln1']); t['ln1'] = y
        c = mha(y, mem, l['cross'], skeep, t.setdefault('cross', {})); t['res2'] = y + c; y = layernorm(t['res2'], l['ln2']); t['ln2'] = y
        f = ffn(y, l['ffn'], t.setdefault('ffn', {})); t['res3'] = y + f; y = layernorm(t['res3'], l['ln3']); t['ln3'] = y
        tr.append(t)
    if trace is not None: trace.extend(tr)
    return y @ W['E'].T, y


def ids(s): return [ID[w] for w in s.split()]
