"""How the series' tiny Transformer got its weights.

Trains the educational encoder-decoder (d_model=4, h=2, d_k=2, d_ff=16, 2 encoder + 2 decoder layers, post-LayerNorm,
tied embeddings, sinusoidal positions) on SEVEN toy sentence pairs, then rounds every weight to one decimal (with a short
quantisation-aware finish) so the arithmetic in the players can be followed by hand.

It memorises seven pairs. It knows no French. That is the point: the architecture is real, the "translation" is not.

    python3 train.py            -> writes weights.json next to this file (deterministic: fixed seed, CPU)
"""
import json, math, os
import torch

SEED = int(os.environ.get("SEED", 3)); WD = float(os.environ.get("WD", 0.01)); CLAMP = float(os.environ.get("CLAMP", 1.5))
STEPS = int(os.environ.get("STEPS", 6000))
torch.manual_seed(SEED)
torch.set_num_threads(1)

VOCAB = ['<pad>', '<bos>', '<eos>', 'the', 'cat', 'fish', 'sleeps', 'eats', 'le', 'chat', 'poisson', 'dort', 'mange']
ID = {w: i for i, w in enumerate(VOCAB)}
PAIRS = [('the cat sleeps', 'le chat dort'), ('the fish sleeps', 'le poisson dort'),
         ('the cat eats', 'le chat mange'), ('the fish eats', 'le poisson mange'),
         ('the cat eats fish', 'le chat mange poisson'), ('the fish eats cat', 'le poisson mange chat'),   # same words, order decides
         ('the cat', 'le chat')]
V, D, H, DK, DFF, NL = len(VOCAB), 4, 2, 2, int(os.environ.get("DFF", 16)), 2
PAD, BOS, EOS = 0, 1, 2


def batch():
    src = [[ID[w] for w in s.split()] for s, _ in PAIRS]
    tgt = [[ID[w] for w in t.split()] for _, t in PAIRS]
    Ls, Lt = max(map(len, src)), max(map(len, tgt)) + 1
    S = torch.tensor([s + [PAD] * (Ls - len(s)) for s in src])
    Din = torch.tensor([[BOS] + t + [PAD] * (Lt - 1 - len(t)) for t in tgt])          # shifted right: starts with <bos>
    Dout = torch.tensor([t + [EOS] + [PAD] * (Lt - 1 - len(t)) for t in tgt])         # what each position must predict
    return S, Din, Dout


def pe(L):
    P = torch.zeros(L, D)
    for pos in range(L):
        for i in range(0, D, 2):
            P[pos, i] = math.sin(pos / 10000 ** (i / D))
            P[pos, i + 1] = math.cos(pos / 10000 ** (i / D))
    return P


def p(*shape, s=0.5):
    return torch.nn.Parameter(torch.randn(*shape) * s)


def mha_params():
    return {k: p(D, D) for k in ('Wq', 'Wk', 'Wv', 'Wo')}


def ln_params():
    return {'g': torch.nn.Parameter(torch.ones(D)), 'b': torch.nn.Parameter(torch.zeros(D))}


def ffn_params():
    return {'W1': p(D, DFF), 'b1': torch.nn.Parameter(torch.zeros(DFF)), 'W2': p(DFF, D, s=0.35), 'b2': torch.nn.Parameter(torch.zeros(D))}


P = {'E': p(V, D, s=0.7),
     'enc': [{'att': mha_params(), 'ln1': ln_params(), 'ffn': ffn_params(), 'ln2': ln_params()} for _ in range(NL)],
     'dec': [{'self': mha_params(), 'ln1': ln_params(), 'cross': mha_params(), 'ln2': ln_params(), 'ffn': ffn_params(), 'ln3': ln_params()} for _ in range(NL)]}


def leaves(t):
    if isinstance(t, torch.Tensor): return [t]
    if isinstance(t, dict): return [x for k in sorted(t) for x in leaves(t[k])]
    return [x for v in t for x in leaves(v)]


PARAMS = leaves(P)
import copy
Q = {'on': False}


def w(t):            # quantisation-aware: forward uses the 1-decimal weight, gradient passes straight through
    return t + (torch.round(t * 10) / 10 - t).detach() if Q['on'] else t


def layernorm(x, q):
    mu = x.mean(-1, keepdim=True); var = ((x - mu) ** 2).mean(-1, keepdim=True)
    return w(q['g']) * (x - mu) / torch.sqrt(var + 1e-5) + w(q['b'])


def mha(xq, xkv, q, mask):       # mask: True = may attend
    B, Lq, _ = xq.shape; Lk = xkv.shape[1]
    Qm = (xq @ w(q['Wq'])).view(B, Lq, H, DK).transpose(1, 2)
    Km = (xkv @ w(q['Wk'])).view(B, Lk, H, DK).transpose(1, 2)
    Vm = (xkv @ w(q['Wv'])).view(B, Lk, H, DK).transpose(1, 2)
    sc = Qm @ Km.transpose(-1, -2) / math.sqrt(DK)
    sc = sc.masked_fill(~mask[:, None], float('-inf'))
    A = torch.softmax(sc, -1)
    return (A @ Vm).transpose(1, 2).reshape(B, Lq, D) @ w(q['Wo'])


def ffn(x, q):
    return torch.relu(x @ w(q['W1']) + w(q['b1'])) @ w(q['W2']) + w(q['b2'])


def embed(ids):
    return w(P['E'])[ids] * math.sqrt(D) + pe(ids.shape[1])


def encode(S):
    keep = (S != PAD)[:, None, :].expand(-1, S.shape[1], -1)
    x = embed(S)
    for l in P['enc']:
        x = layernorm(x + mha(x, x, l['att'], keep), l['ln1'])
        x = layernorm(x + ffn(x, l['ffn']), l['ln2'])
    return x


def decode(Din, mem, S):
    Lt, Ls = Din.shape[1], S.shape[1]
    causal = torch.tril(torch.ones(Lt, Lt, dtype=torch.bool))[None]
    src_keep = (S != PAD)[:, None, :].expand(-1, Lt, -1)
    y = embed(Din)
    for l in P['dec']:
        y = layernorm(y + mha(y, y, l['self'], causal.expand(Din.shape[0], -1, -1)), l['ln1'])
        y = layernorm(y + mha(y, mem, l['cross'], src_keep), l['ln2'])
        y = layernorm(y + ffn(y, l['ffn']), l['ln3'])
    return y @ w(P['E']).T                                                                # tied output projection


S, Din, Dout = batch()
lossf = torch.nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=0.1)   # label smoothing 0.1, as in the paper
plainf = torch.nn.CrossEntropyLoss(ignore_index=PAD)


def loss_now():
    return lossf(decode(Din, encode(S), S).reshape(-1, V), Dout.reshape(-1))


def greedy(src_words, n=6):
    s = torch.tensor([[ID[x] for x in src_words.split()]])
    out = [BOS]
    with torch.no_grad():
        mem = encode(s)
        for _ in range(n):
            nxt = int(decode(torch.tensor([out]), mem, s)[0, -1].argmax())
            out.append(nxt)
            if nxt == EOS: break
    return ' '.join(VOCAB[i] for i in out[1:])


curve, curve_plain = [], []
with torch.no_grad():
    for t in PARAMS: t.copy_(torch.round(t * 10) / 10)          # the 'before training' model: random weights, also 1 decimal
    init_loss = float(loss_now())
init_saved = [t.detach().clone() for t in PARAMS]
opt = torch.optim.AdamW(PARAMS, lr=0.02, weight_decay=WD)
for step in range(STEPS):
    if step == STEPS // 2:                            # second half: train with rounded weights (gently), so rounding costs nothing
        Q['on'] = True
        for gr in opt.param_groups: gr['lr'] = 0.002
    opt.zero_grad()
    logits = decode(Din, encode(S), S).reshape(-1, V)
    L = lossf(logits, Dout.reshape(-1)); plain = float(plainf(logits.detach(), Dout.reshape(-1)))
    L.backward(); opt.step()
    with torch.no_grad():
        for t in PARAMS: t.clamp_(-CLAMP, CLAMP)
    if step % 10 == 0 and step <= 1000:               # loss BEFORE this step's update
        curve.append(round(float(L.detach()), 4)); curve_plain.append(round(plain, 4))

with torch.no_grad():
    for t in PARAMS: t.copy_(torch.round(t * 10) / 10)
Q['on'] = False
with torch.no_grad():
    final = float(loss_now()); final_plain = float(plainf(decode(Din, encode(S), S).reshape(-1, V), Dout.reshape(-1)))
    probs = torch.softmax(decode(Din, encode(S), S)[0], -1)
print('init loss', init_loss, 'final (rounded weights)', final, 'plain CE', final_plain)
print('P(target) for pair 0:', [round(float(probs[i, Dout[0, i]]), 3) for i in range(4)])
for s, t in PAIRS: print(f'{s!r:20} -> {greedy(s)!r:24} (want {t!r})')

tol = lambda t: [round(float(x), 1) for x in t.flatten()]
def dump(t):
    if isinstance(t, torch.Tensor): return [[round(float(x), 1) for x in row] for row in t] if t.dim() == 2 else tol(t)
    if isinstance(t, dict): return {k: dump(v) for k, v in t.items()}
    return [dump(v) for v in t]
cur = [t.detach().clone() for t in PARAMS]
with torch.no_grad():
    for t, s in zip(PARAMS, init_saved): t.copy_(s)
init_w = dump(P)
with torch.no_grad():
    for t, s in zip(PARAMS, cur): t.copy_(s)
out = {'vocab': VOCAB, 'pairs': PAIRS, 'config': dict(V=V, d_model=D, h=H, d_k=DK, d_ff=DFF, n_layers=NL, eps=1e-5),
       'init_loss': round(init_loss, 4), 'curve_every': 10, 'steps': STEPS, 'seed': SEED, 'weight_decay': WD, 'clamp': CLAMP, 'curve': curve, 'curve_plain': curve_plain, 'init_weights': init_w, 'final_loss': round(final, 4), 'final_plain_ce': round(final_plain, 4), 'weights': dump(P)}
json.dump(out, open(os.environ.get('OUT', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'weights.json')), 'w'), indent=None)
print('wrote weights.json')
