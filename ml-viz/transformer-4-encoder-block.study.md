# The encoder block: study notes

**Player:** `transformer-4-encoder-block.html` · **Lab:** `python3 transformer-4-encoder-block.lab.py` · **Cards:** import `transformer-4-encoder-block.anki.txt` into Anki (File → Import) · **Series:** episode 4 of 8, plus the interactive lab (episode 9)

## Core idea

Multi-head attention is only the first half of an encoder layer. Its output on its own has nearly lost which token is which, so the layer **adds** it to the input (a residual connection) and then **normalises** each row (LayerNorm). A position-wise **feed-forward network** (FFN) then processes each token on its own, with a second add & norm. Stack that layer N times and the top is the encoder's output, the *memory* the decoder reads.

## Before you start

You need episode 3's multi-head attention, mean and variance, and ReLU. The one derivative used (of x + f(x)) is a single caption in the player.

## The central equation

$$h = \mathrm{LN}\big(x + \mathrm{MHA}(x)\big),\qquad \mathrm{out} = \mathrm{LN}\big(h + \mathrm{FFN}(h)\big)$$
$$\mathrm{LN}(x)=\gamma\odot\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta,\qquad \mathrm{FFN}(x)=\max(0,\,xW_1+b_1)\,W_2+b_2$$

**Meaning.** μ and σ² are taken over one token's d_model features. γ and β are learned per feature. W_1 is d_model × d_ff (4 × 16 here, 4 times wider), W_2 brings it back. This is the 2017 "post-norm" order: normalise after adding.

**Origin.** Attention's output for "the" is (0.04, 0.26, −0.01, −0.11) and for "cat" (0.07, 0.28, −0.04, −0.12): nearly identical. Replacing X with it would erase token identity.

**Derivation.**

1. *Add, don't replace:* pass x + MHA(x). *Why:* x keeps the token's identity; attention adds context on top. "cat" becomes (1.11, 1.02, −0.03, −0.12): mostly itself, nudged.
2. *A road for the gradient:* d(x + f(x))/dx = I + f′(x). *Why it matters:* even if f′ is tiny, the identity term carries the gradient straight back through every layer.
3. *Evidence:* remove the skips from the trained encoder (an ablation) and all three tokens come out as (−0.08, −0.69, 0.06, 0.82), equal to 5 decimals. With skips, "the" and "cat" have cosine 0.14.
4. **The hard step: per-row normalisation.** For each token, subtract its own mean and divide by its own standard deviation: mean 0, variance 1 across its features. *Why per row:* the result never depends on other tokens or other sentences in the batch, unlike BatchNorm, which averages each feature over the batch. *Why γ, β:* to let the model undo or reshape the normalisation where useful.
5. *Position-wise FFN:* the same two-layer MLP on every row separately. *Why the ReLU:* without it, W_1W_2 would collapse into a single 4 × 4 matrix.
6. *Second add & norm*, then stack layers, each with its own weights.

**Reconstruct it from:** "attention output forgets the token → add it to x → normalise each row → per-token MLP → add & norm again → stack."

## Symbols

| Symbol | Meaning | Shape | In the example |
|---|---|---|---|
| x | layer input | (B, L, d_model) | X from episode 1, (1, 3, 4) |
| μ, σ² | per-row mean, biased variance | (B, L, 1) | rows: 1.144, 0.493, 0.721 / 0.379, 0.327, 0.243 |
| γ, β | learned scale and shift | (d_model,) | γ = (0.0, 1.0, 0.7, 0.8), β = (−0.2, 0.0, 0.1, 0.0) |
| ε | numerical guard | scalar | 10⁻⁵ |
| W_1, b_1 | FFN expand | (d_model, d_ff), (d_ff,) | (4, 16) |
| W_2, b_2 | FFN contract | (d_ff, d_model), (d_model,) | (16, 4) |

## Shapes

Every step keeps (B, L, d_model) except the FFN's middle, (B, L, d_ff). LayerNorm reduces over the last axis only. Nothing in the FFN or LayerNorm touches the L axis, so all mixing between tokens happens in attention.

## Worked numbers

- Residual for "cat": (1.11, 1.02, −0.03, −0.12). Row means 1.144, 0.493, 0.721.
- Centre "cat": (0.61, 0.53, −0.53, −0.61). Variance 0.327; divide: (1.07, 0.92, −0.92, −1.07).
- γ, β: (−0.20, 0.92, −0.55, −0.86). γ₀ = 0 means training switched feature 0 off here: it is the constant −0.2.
- FFN: 13, 11 and 9 of the 16 hidden units are zero after ReLU for "the", "cat", "sleeps". "cat"'s FFN output: (−0.33, 0.59, 0.36, 0.05).
- Layer 0 output for "cat": (−0.31, 1.17, −0.32, −0.92). After layer 1 (the memory): (−1.24, 1.07, 0.12, 0.05).
- Transfer, "the fish sleeps": "fish" at the top is (−0.3, −0.4, 0.0, 0.9).

## Mental model

Each layer is an editor working on a shared draft. Attention reads the whole sentence and writes margin notes on each word; the residual means the notes are *added* to the draft, never replacing it. LayerNorm resets each line to a standard font size so no line shouts. The FFN is a specialist who revises each line on its own, using a big internal checklist (the 16 hidden units). Stacking layers is passing the draft to the next editor.

## Misconceptions

- **"The layer replaces x with attention's output."** It adds; the input carries identity and gradient.
- **"LayerNorm normalises each feature over the batch."** That's BatchNorm. LayerNorm normalises each token over its features.
- **"The FFN mixes tokens."** It's applied to each row separately with shared weights.
- **"Attention holds most of the parameters."** In the base model the FFNs hold about two thirds (2·d·d_ff vs 4·d²).
- **"LayerNorm makes the output exactly zero-mean, unit-variance."** Only before γ and β, which are learned.
- **"Layers share weights."** Same structure, separate weights per layer.

## Transfer and limits

**Transfer.** Scale LayerNorm's input by k (the tweak): from k = 0.1 upwards the output moves by at most 0.002, because the scale cancels in (x − μ)/σ. Only tiny inputs let ε show (k = 0.01: 0.16). The same scale-invariance is why RMSNorm (episode 8) can drop the mean and still work.

**Limits.** The skip ablation removes skips from a model trained with them; it shows how much this model leans on them, not what a model trained without skips would learn. Post-norm (as here) is harder to train when deep; most modern LLMs use pre-norm, x + MHA(LN(x)), which keeps a clean residual path (episode 8).

## What the picture simplifies

- **Actual model:** every number is from the trained 2-layer encoder.
- **Simplified:** no dropout (the paper applies it to each sub-layer output before the add).
- **Visual scaling:** the white plates mark row means; ReLU's zeros are drawn as vanished pillars.

## In real systems

- **The 2017 base model:** d_model = 512, d_ff = 2048, 6 encoder layers, post-norm, dropout 0.1.
- **BERT-base:** 12 layers, d_model = 768, GELU in the FFN.
- **Modern LLMs:** pre-norm, often RMSNorm, and gated FFNs (SwiGLU) instead of ReLU.
- **PyTorch:** `nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, norm_first=False)` is exactly this layer; `norm_first=True` gives pre-norm.

## Code

`python3 transformer-4-encoder-block.lab.py`. **Part 1** (NumPy) builds one layer step by step (attention, residual, LayerNorm's three steps, FFN, second add & norm), runs the 2-layer tower, the "fish" transfer and the no-skip ablation. **Part 2** checks `nn.LayerNorm`, shows the residual Jacobian is the identity when the branch is dead, and shows BatchNorm's output for one sentence changes with its batch-mates while LayerNorm's doesn't. **Part 3** sweeps the input scale k and counts parameters.

## Active recall

1. Write one post-norm encoder layer in two lines.
   <details><summary>Answer</summary>h = LN(x + MHA(x)); out = LN(h + FFN(h)).</details>
2. Why add attention's output to x instead of replacing x?
   <details><summary>Answer</summary>x keeps the token's identity, and the gradient gets an identity path: d(x + f)/dx = I + f′.</details>
3. Over which axis does LayerNorm compute μ and σ², and why not the batch?
   <details><summary>Answer</summary>Over one token's features (last axis). A batch statistic would make one sentence's output depend on the others.</details>
4. Compute LayerNorm (no γ, β) of (0.61, 0.53, −0.53, −0.61) + 0.493, given variance 0.327.
   <details><summary>Answer</summary>Subtract 0.493 to get back (0.61, 0.53, −0.53, −0.61); divide by √0.327: (1.07, 0.92, −0.92, −1.07).</details>
5. Does the FFN let tokens exchange information?
   <details><summary>Answer</summary>No. It runs on each row separately; only attention mixes tokens.</details>
6. Why does the FFN need a non-linearity?
   <details><summary>Answer</summary>Without it W_1 W_2 is one linear map, no more expressive than a single matrix.</details>
7. Which holds more parameters per layer in the base model, attention or the FFN?
   <details><summary>Answer</summary>The FFN: 2·512·2048 vs 4·512², about two thirds of the layer.</details>
8. Predict: multiply LayerNorm's input by 10. What happens to its output?
   <details><summary>Answer</summary>Almost nothing; the scale cancels. Only very small inputs let ε matter.</details>
9. What is the difference between post-norm and pre-norm?
   <details><summary>Answer</summary>Post-norm: LN(x + f(x)). Pre-norm: x + f(LN(x)), which leaves the residual path un-normalised and trains more stably when deep.</details>

## Revision schedule

| When | Activity |
|---|---|
| Immediately | Write the layer's two lines and LayerNorm's formula from memory. |
| Day 1 | Answer the recall questions; rewatch the LayerNorm chapter if question 3 was shaky. |
| Day 3 | Run the lab; change Part 3's k values and find where ε starts to matter. |
| Day 7 | Write `EncoderLayer(nn.Module)` from memory and check it against `nn.TransformerEncoderLayer`. |
| Day 14 | Connect to episode 5: how the decoder layer adds a third sub-layer, cross-attention. |

## Sources

- Vaswani, A. et al. (2017). Attention Is All You Need. NeurIPS. arXiv:1706.03762 (§ 3.1 encoder stack, § 3.3 position-wise FFN).
- He, K. et al. (2016). Deep Residual Learning for Image Recognition. CVPR. arXiv:1512.03385.
- Ba, J. L., Kiros, J. R., Hinton, G. E. (2016). Layer Normalization. arXiv:1607.06450.
- Xiong, R. et al. (2020). On Layer Normalization in the Transformer Architecture. ICML. arXiv:2002.04745.
- PyTorch documentation: `torch.nn.LayerNorm`, `torch.nn.TransformerEncoderLayer`.
