"""Tokenization: the lab for tokenization.html ("Call me Ishmael." through byte-level BPE).

Run:  python3 tokenization.lab.py
Part 1 (pure Python, from scratch): bytes -> printable stand-ins, the pre-tokenizer cut, BPE merging by rank, token IDs.
        The merge table comes from the real Qwen2.5 tokenizer.json if it is in your Hugging Face cache; otherwise from the
        slice of it embedded in tokenization.html (every merge that can fire on this page, so the results are identical).
Part 2 (the real tokenizer): if `transformers` is installed and the model is cached, every ID is checked against it.
Part 3 (experiments): the merge budget, "Some" vs " Some", digits, and "Ishmael" without its space.
Every number the study notes quote is printed as a CHECK line (scripts/companion.mjs checks them).
"""
import glob
import json
import os
import re
from decimal import Decimal, ROUND_HALF_UP

HERE = os.path.dirname(os.path.abspath(__file__))


def check(name, value, decimals=0):
    # rounds like the player's JS toFixed (ties away from zero), so lab, notes and player print the same digits
    q = Decimal(float(value)).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
    print(f"CHECK {name} {q:f}")


PARA = ("Call me Ishmael. Some years ago—never mind how long precisely—having little or no money in my purse, "
        "and nothing particular to interest me on shore, I thought I would sail about a little and see the watery part "
        "of the world. It is a way I have of driving off the spleen and regulating the circulation.")
SENT = "Call me Ishmael."

# ---------------------------------------------------------------- the merge table (rank = position in the list)
real = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*/tokenizer.json"))
if real:
    tj = json.load(open(real[0], encoding="utf-8"))
    RANK = {tuple(m.split(" ")): r for r, m in enumerate(tj["model"]["merges"])}
    VOCAB = tj["model"]["vocab"]
    N_MERGES, source = len(RANK), "tokenizer.json (full table)"
else:
    html = open(os.path.join(HERE, "tokenization.html"), encoding="utf-8").read()
    data = json.loads(re.search(r"const TOKDATA = (\{.*?\});\n", html).group(1))
    RANK = {(a, b): r for a, b, r in data["merges"]}
    VOCAB = dict(data["bytes"]); VOCAB.update({a + b: 256 + r for a, b, r in data["merges"]})
    N_MERGES, source = data["nmerges"], "the page's embedded slice"
print("merge table:", source)
check("x_n_merges", N_MERGES)


# ---------------------------------------------------------------- byte-level: every byte gets a printable character
def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, map(chr, cs)))


B2U = bytes_to_unicode()
assert B2U[ord(" ")] == "Ġ"                       # the space byte is drawn as 'Ġ'
to_b = lambda s: "".join(B2U[b] for b in s.encode("utf-8"))

# ---------------------------------------------------------------- 1. cut (Qwen2's split rule, letters/digits via \w classes)
PRE = re.compile(r"'(?:[sStTmMdD]|[rR][eE]|[vV][eE]|[lL][lL])|[^\r\n\w]?[^\W\d_]+|\d| ?[^\s\w]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
chunks = PRE.findall(SENT)
assert chunks == ["Call", " me", " Ishmael", "."], chunks


# ---------------------------------------------------------------- 2. BPE: merge the neighbouring pair with the lowest rank
def bpe(piece, K=float("inf"), trace=None):
    p = list(piece)
    while True:
        cands = [(RANK[(a, b)], i) for i, (a, b) in enumerate(zip(p, p[1:])) if (a, b) in RANK and RANK[(a, b)] < K]
        if not cands:
            return p
        r, i = min(cands)
        if trace is not None:
            trace.append(r)
        p[i:i + 2] = [p[i] + p[i + 1]]


def encode(text, K=float("inf")):
    return [VOCAB[t] for c in PRE.findall(text) for t in bpe(to_b(c), K)]


trace = []
ish = bpe(to_b(" Ishmael"), trace=trace)
assert ish == ["ĠIsh", "ma", "el"]
for k, r in enumerate(trace):
    check(f"ish_rank_{k}", r)                          # 45, 102, 671, 1472, 56348: the order the player animates
# nothing left to merge: the pair (ĠIsh, ma) is not in the list
assert ("ĠIsh", "ma") not in RANK and ("ma", "el") not in RANK

# ---------------------------------------------------------------- 3. IDs
ids = encode(SENT)
for k, i in enumerate(ids):
    check(f"id_{k}", i)                                # [7220, 752, 56604, 1728, 301, 13]
# a merged token's ID = 256 + its merge rank (the first 256 IDs are the bytes)
assert VOCAB["ĠIsh"] == 256 + trace[-1]
assert all(VOCAB[a + b] == 256 + r for (a, b), r in RANK.items() if a + b in VOCAB) if not real else True
check("x_bytes_in_vocab", 256)
check("n_tokens_sentence", len(ids))
check("n_bytes_sentence", len(SENT.encode("utf-8")))

para_ids = encode(PARA)
check("n_chars_para", len(PARA))
check("n_bytes_para", len(PARA.encode("utf-8")))       # the em dashes are 3 bytes each
check("n_tokens_para", len(para_ids))
check("chars_per_token", len(PARA) / len(para_ids), 1)

# ---------------------------------------------------------------- Part 2: the real tokenizer
try:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True)
    for text in [SENT, PARA, "Some", " Some", "in 1851.", "Ishmael"]:
        assert tok(text)["input_ids"] == encode(text), text
    check("vocab_rows", len(tok))
    print("REAL TOKENIZER ok: from-scratch BPE matches Qwen2.5 on every test string")
except Exception as e:   # not installed / not cached: part 1 stands on its own
    print("REAL TOKENIZER skipped:", type(e).__name__)
print("TORCH n/a (tokenization has no tensors; the real-tokenizer check above plays that role)")

# ---------------------------------------------------------------- Part 3: experiments
check("some_start", encode("Some")[0])                 # 8373
check("some_mid", encode(" Some")[0])                  # 4329: the space is part of the token
num = encode("in 1851.")
check("x_num_tokens", len(num))                        # in | Ġ | 1 | 8 | 5 | 1 | .
check("x_ishmael_nospace_tokens", len(encode("Ishmael")))   # I | sh | ma | el: other pieces without the space
for K in [0, 100, 1000]:
    check(f"budget_{K}", len(encode(SENT, K)))         # 16 (bytes), 13, 9
# the smallest budget that reaches the full 6-token result
lo, hi = 0, N_MERGES
while lo < hi:
    m = (lo + hi) // 2
    lo, hi = (lo, m) if len(encode(SENT, m)) == len(ids) else (m + 1, hi)
check("k_sent", lo)                                     # 56349 = the last rank used + 1
assert lo == trace[-1] + 1
