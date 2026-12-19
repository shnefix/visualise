# The Transformer architecture: series study notes

**Series:** 8 players plus an interactive lab (episode 9), all built on one tiny trained model. **Central question:** how does a Transformer turn a sequence of tokens into contextual representations, and use them to understand or generate language?

**Running example:** "The cat sleeps" → "Le chat dort", on an educational simulation: d_model = 4, h = 2 heads, d_k = 2, d_ff = 16, 2 encoder and 2 decoder layers, a 13-word vocabulary, 1,108 parameters, trained on 7 sentence pairs, weights rounded to one decimal. Every number below comes from that model and is reproduced by the episode labs (`python3 transformer-N-….lab.py`).

| # | Player | Study notes / lab / cards |
|---|---|---|
| 1 | `transformer-1-words-to-vectors.html` | tokens, embeddings, positions |
| 2 | `transformer-2-attention.html` | Q, K, V, scaled dot-product attention |
| 3 | `transformer-3-masks-and-heads.html` | padding and causal masks, multi-head attention |
| 4 | `transformer-4-encoder-block.html` | residuals, LayerNorm, FFN, the encoder stack |
| 5 | `transformer-5-decoder.html` | cross-attention, tied output projection |
| 6 | `transformer-6-generating-and-training.html` | autoregressive decoding, sampling, cross-entropy |
| 7 | `transformer-7-kv-cache.html` | KV cache, MQA/GQA, sliding windows, FlashAttention |
| 8 | `transformer-8-families-and-variants.html` | BERT vs GPT vs enc–dec, RoPE, ALiBi, RMSNorm, SwiGLU, MoE |
| 9 | `transformer-9-lab.html` | interactive lab: change the sentence and inspect every stage |

---

## A. Summary

1. **Text → vectors.** A tokenizer maps text to IDs; an embedding table E (V × d_model) turns each ID into a learned vector; a position vector is added because attention by itself is order-blind. X = E[ids]·√d_model + PE, shape (B, L, d_model).
2. **Attention mixes tokens.** Each token makes a query, key and value with learned matrices. Scores QKᵀ/√d_k, a row-wise softmax, and a weighted sum of values: every row now carries information from the whole sequence, weighted by relevance.
3. **Masks say "not this one".** Blocked scores become −∞ before the softmax: padding keys are hidden, and in the decoder each position is hidden from the future (causal mask). Multiple heads run attention on slices of d_model in parallel and are mixed by W_O.
4. **A block = attention + FFN, each with a residual and a norm.** The residual keeps token identity and gives the gradient a direct path; LayerNorm normalises each token's features; the position-wise FFN processes each token on its own. Stack N blocks.
5. **The decoder adds cross-attention.** Target positions (queries) read the encoder's output (keys and values). The final vector is scored against every word (logits = yEᵀ with tied weights) and softmaxed into next-token probabilities.
6. **Two loops.** Training: teacher forcing, all positions in parallel, cross-entropy, gradient p − y at the logits. Generation: one token at a time until &lt;eos&gt;, greedy or sampled with a temperature.
7. **Serving is about memory.** The KV cache stores past keys and values so each new token costs one row (exact because of the causal mask). MQA/GQA, sliding windows and FlashAttention attack its memory and bandwidth cost.
8. **Families are masks and objectives.** Encoder-only (BERT: bidirectional, masked tokens), decoder-only (GPT, Llama: causal, next token), encoder–decoder (2017, T5: both, plus cross-attention). Modern blocks swap parts: RoPE, RMSNorm, pre-norm, SwiGLU, GQA, MoE.

---

## B. Component reference

| Component | Input → output | Learned parameters | Mixes tokens? | Episode |
|---|---|---|---|---|
| Tokenizer | text → IDs (B, L) | none (vocabulary is built beforehand) | – | 1 |
| Embedding | IDs → (B, L, d) | E: V × d | no | 1 |
| Positional encoding | (B, L, d) → (B, L, d) | none (sinusoidal) or a table (learned) | no | 1 |
| Q/K/V projections | (B, L, d) → 3 × (B, h, L, d_k) | W_Q, W_K, W_V: d × d each | no | 2 |
| Scaled dot-product attention | Q, K, V → (B, h, L, d_k) | none | **yes** | 2 |
| Mask | scores → scores | none | blocks mixing | 3 |
| Head concat + W_O | (B, h, L, d_k) → (B, L, d) | W_O: d × d | no | 3 |
| Residual | x, f(x) → x + f(x) | none | no | 4 |
| LayerNorm | (B, L, d) → (B, L, d) | γ, β: d each | no | 4 |
| FFN | (B, L, d) → (B, L, d) via d_ff | W_1, b_1, W_2, b_2 | no | 4 |
| Cross-attention | decoder (B, L_t, d), memory (B, L_s, d) → (B, L_t, d) | W_Q, W_K, W_V, W_O | **yes** (target ← source) | 5 |
| Output projection | (B, L, d) → logits (B, L, V) | Eᵀ (tied) or a separate matrix | no | 5 |
| Softmax + cross-entropy | logits, targets → scalar loss | none | no | 6 |
| KV cache | inference state | none | – | 7 |

**Encoder layer (post-norm, as in this series' model):** h = LN(x + MHA(x, x, x; pad mask)); out = LN(h + FFN(h)).
**Decoder layer:** y = LN(y + MHA(y, y, y; causal)); y = LN(y + MHA(y, m, m; source pad)); y = LN(y + FFN(y)).
**Pre-norm (GPT-2, Llama):** x = x + MHA(LN(x)); x = x + FFN(LN(x)); one final LN before the output.

---

## C. Mathematical reference

**Embeddings and positions.**
$$X = E[\text{ids}]\sqrt{d_{model}} + PE,\qquad PE_{pos,2i}=\sin\!\frac{pos}{10000^{2i/d}},\ PE_{pos,2i+1}=\cos\!\frac{pos}{10000^{2i/d}}$$
One-hot(t)·E = E[t]: an embedding is a linear layer on a one-hot vector, implemented as a lookup.

**Q, K, V and attention.**
$$Q=XW_Q,\ K=XW_K,\ V=XW_V,\qquad \mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\Big(\frac{QK^\top}{\sqrt{d_k}}+M\Big)V$$
Why √d_k: with independent unit-variance entries, Var(q·k) = d_k, so dividing by √d_k restores unit spread and keeps the softmax out of saturation, where its Jacobian diag(a) − aaᵀ → 0.

**Masks.** M_ij = 0 if allowed, −∞ if blocked. Padding: allowed iff id_j ≠ pad. Causal: allowed iff j ≤ i. Since e^{−∞} = 0, blocked weights are exactly 0 and rows still sum to 1.

**Multi-head attention.**
$$\mathrm{MultiHead}(X)=\mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)W_O,\qquad \mathrm{head}_i=\mathrm{Attention}(XW_Q^{(i)},XW_K^{(i)},XW_V^{(i)})$$
with d_k = d_model/h; the h slices together are one d × d matrix, so heads add no parameters.

**Residual, LayerNorm, FFN.**
$$\frac{\partial}{\partial x}\big(x+f(x)\big)=I+f'(x),\qquad \mathrm{LN}(x)=\gamma\odot\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta,\qquad \mathrm{FFN}(x)=\max(0,xW_1+b_1)W_2+b_2$$
μ and σ² are per token, over its d features (biased variance).

**Decoder output and loss.**
$$\text{logits}=yE^\top,\qquad p=\mathrm{softmax}(\text{logits}),\qquad \mathcal L=-\frac1N\sum_i\log p_{i,y_i},\qquad \frac{\partial\mathcal L_i}{\partial z_i}=p_i-\mathbf y_i$$

**Sampling.** w ~ softmax(z/T): T → 0 is greedy, T &gt; 1 flattens.

**KV cache step.**
$$o_t=\mathrm{softmax}\!\Big(\frac{q_tK_{1:t}^\top}{\sqrt{d_k}}\Big)V_{1:t},\qquad \text{bytes/token}=2\cdot n_{layers}\cdot h_{kv}\cdot d_{head}\cdot \text{bytes}$$

**Online softmax (FlashAttention).** Per query row, over key blocks: m′ = max(m, max s_blk); c = e^{m−m′}; l ← l·c + Σ e^{s−m′}; o ← o·c + Σ e^{s−m′} v; final o/l.

**RoPE, ALiBi, RMSNorm, SwiGLU.**
$$(R_mq)^\top(R_nk)=q^\top R_{n-m}k,\qquad s_{ij}\leftarrow s_{ij}-m(i-j),\qquad \mathrm{RMSNorm}(x)=g\odot\frac{x}{\sqrt{\overline{x^2}+\epsilon}},\qquad (\mathrm{SiLU}(xW_1)\odot xW_3)W_2$$

**Parameter counts per layer** (no biases): attention 4d², FFN 2·d·d_ff. With d_ff = 4d, the FFN is two thirds of the layer. Our model: 64 and 128 per encoder layer; base 2017 model: 1,048,576 and 2,097,152.

---

## D. Shapes, batch first

| Tensor | Shape | Ours |
|---|---|---|
| src IDs, tgt IDs | (B, L_s), (B, L_t) | (1, 3), (1, 4) |
| X | (B, L, d_model) | (1, 3, 4) |
| Q, K, V after split | (B, h, L, d_k) | (1, 2, 3, 2) |
| scores, weights (self) | (B, h, L, L) | (1, 2, 3, 3) |
| scores, weights (cross) | (B, h, L_t, L_s) | (1, 2, 4, 3) |
| padding mask | (B, 1, 1, L_s) | broadcast over heads and queries |
| causal mask | (L_t, L_t) | broadcast over B and h |
| FFN hidden | (B, L, d_ff) | (1, 3, 16) |
| logits | (B, L_t, V) | (1, 4, 13) |
| KV cache, per layer | 2 × (B, h_kv, t, d_k) | grows by one row per step |
| loss input to F.cross_entropy | (B·L_t, V) and (B·L_t,) | flatten first |

Split heads: `x.view(B, L, h, d_k).transpose(1, 2)`; merge: `.transpose(1, 2).reshape(B, L, d)`.

---

## E. The running example, end to end

- **Tokens:** the, cat, sleeps → IDs 3, 4, 6. X[cat] = (1.04, 0.74, 0.01, 0.00).
- **Attention (encoder layer 0, head 0):** Q[cat] = (−0.70, 2.10), K[cat] = (0.74, −0.09). Row "the": scores (−6.23, −1.03, −4.54), weights (0.023, 0.902, 0.075), output (0.462, −0.437).
- **Masks:** without a padding mask, "cat" gives &lt;pad&gt; 0.065 of its attention; with it, the output equals the unpadded sentence exactly. With the causal mask, changing "dort" → "mange" leaves 3 of 4 decoder rows unchanged.
- **Encoder block:** residual for "cat" (1.11, 1.02, −0.03, −0.12); LayerNorm mean 0.493, variance 0.327; the memory row for "cat" (−1.24, 1.07, 0.12, 0.05).
- **Decoder:** cross-attention aligns &lt;bos&gt; → the 0.83, le → cat 0.90, chat → sleeps 0.89. logit[chat, dort] = 5.40.
- **Generation:** le 0.918, chat 0.892, dort 0.899, &lt;eos&gt; 0.896 → "le chat dort". Loss 0.104; gradient on "dort" at position 2 is −0.101.
- **Training:** 3.83 at initialisation ("poisson cat cat cat cat cat", 0 of 7) → 7 of 7 after training.
- **KV cache:** 4 K/V rows per layer instead of 10, identical logits up to rounding.

---

## F. Misconceptions, all in one place

| Misconception | Correction | Ep. |
|---|---|---|
| Token IDs carry meaning. | They're arbitrary labels; only embedding rows are learned. | 1 |
| Attention knows word order. | Without positions the encoder is permutation-equivariant. | 1 |
| A word's Q, K and V are the same vector. | Same row, three matrices, three different vectors. | 2 |
| Attention scores are symmetric. | W_Q ≠ W_K, so the → cat ≠ cat → the. | 2 |
| Softmax runs down the columns. | Along each row (over the keys). | 2 |
| Mask by zeroing weights after the softmax. | Set scores to −∞ before it, so rows still sum to 1. | 3 |
| More heads means more parameters. | Heads split d_model; the matrices stay d × d. | 3 |
| PyTorch bool masks all mean the same. | nn.MultiheadAttention: True = blocked. SDPA: True = allowed. | 3 |
| The layer replaces x with attention's output. | It adds (residual). | 4 |
| LayerNorm normalises over the batch. | Over each token's features; BatchNorm uses the batch. | 4 |
| The FFN mixes tokens. | It's position-wise; only attention mixes tokens. | 4 |
| Cross-attention takes Q, K, V from the encoder. | Q from the decoder; K, V from the memory. | 5 |
| Position i predicts token i. | It predicts token i+1. | 5 |
| The decoder generates everything in one pass. | Only in training (teacher forcing); generation is one token per call. | 6 |
| The KV cache stores Q too, or is approximate. | Only K and V; exact under the causal mask. | 7 |
| FlashAttention changes the maths. | Same result and compute; it avoids storing the L × L matrix. | 7 |
| GPT can't translate without an encoder. | The source is part of the prompt. | 8 |
| RoPE adds a position vector. | It rotates q and k; only offsets enter the score. | 8 |
| MoE uses all experts per token. | Only the top-k; parameters scale with experts, compute with k. | 8 |
| A head "does syntax" because it looks at a noun. | Heads learn what lowers the loss; this model's head 0 switches target with the sentence. | 2, 3 |

---

## G. PyTorch conventions worth memorising

- `nn.MultiheadAttention(d, h, batch_first=True)`: `key_padding_mask` (B, L) and bool `attn_mask` (L, L): **True = not allowed**. Float masks are added to scores.
- `F.scaled_dot_product_attention(q, k, v, attn_mask=..., is_causal=...)`: bool **True = allowed**; `is_causal=True` aligns the triangle top-left, so a single cached query against t keys would see only key 0.
- `nn.Transformer.generate_square_subsequent_mask(L)` returns a float mask with −∞ above the diagonal.
- `nn.TransformerEncoderLayer(d, h, d_ff, batch_first=True, norm_first=False)` is the post-norm layer; `norm_first=True` is pre-norm.
- `F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1), ignore_index=PAD, label_smoothing=0.1)`.
- Weight tying: `lm_head.weight = embedding.weight`.
- HuggingFace `attention_mask`: 1 = real token, 0 = padding (an "allowed" convention).

Episode 3's lab asserts both mask conventions against a hand-written softmax and checks that masked keys get exactly zero weight; episode 7's lab demonstrates the `is_causal` alignment trap.

---

## H. Modern variants at a glance

| Choice | 2017 (this model) | Common now | Why |
|---|---|---|---|
| Family | encoder–decoder | decoder-only | one objective, scales simply, prompts cover many tasks |
| Positions | sinusoidal, added to X | RoPE (or ALiBi) | relative offsets; no leakage of absolute position |
| Norm placement | post-norm | pre-norm | stable gradients in deep stacks |
| Norm type | LayerNorm | RMSNorm | one statistic, cheaper, works as well |
| FFN | ReLU, d_ff = 4d | SwiGLU, d_ff ≈ 8d/3 | lower loss at equal parameters |
| K/V heads | one per query head | GQA (or MQA) | smaller KV cache |
| Attention kernel | explicit L × L | FlashAttention | memory traffic, O(L) memory |
| FFN capacity | dense | MoE (some models) | more parameters at fixed compute |
| Long context | full attention | sliding window, RoPE scaling | bounded cache, longer contexts |

---

## I. Active recall (whole series)

1. Write X for the encoder input and say why positions are needed.
   <details><summary>Answer</summary>X = E[ids]·√d + PE. Attention, LayerNorm and the FFN are permutation-equivariant, so without PE word order is invisible.</details>
2. Write scaled dot-product attention with a mask, and derive the √d_k.
   <details><summary>Answer</summary>softmax(QKᵀ/√d_k + M)V. Var(q·k) = d_k for unit-variance entries, so divide by √d_k.</details>
3. Build the padding mask and the causal mask, and say where they enter.
   <details><summary>Answer</summary>Pad: allowed iff id_j ≠ pad. Causal: allowed iff j ≤ i. Both set blocked scores to −∞ before the softmax.</details>
4. Write the encoder and decoder layers (post-norm).
   <details><summary>Answer</summary>Encoder: LN(x + MHA(x)), then LN(h + FFN(h)). Decoder: LN(y + causal MHA(y)), LN(y + MHA(y, m, m)), LN(y + FFN(y)).</details>
5. In cross-attention, where do Q, K and V come from?
   <details><summary>Answer</summary>Q from the decoder, K and V from the encoder memory.</details>
6. Derive the gradient of cross-entropy at the logits.
   <details><summary>Answer</summary>−log p_y = −z_y + log Σ e^{z_k} → p − one-hot(y).</details>
7. Why is training parallel but generation sequential?
   <details><summary>Answer</summary>Training knows the target and the causal mask keeps positions honest; generation must produce each token before reading it.</details>
8. Why is the KV cache exact, and what does it cost?
   <details><summary>Answer</summary>Under the causal mask past K/V never change. It costs 2·layers·h_kv·d_head·bytes per token of memory.</details>
9. How do BERT, GPT and T5 differ?
   <details><summary>Answer</summary>BERT: encoder-only, bidirectional, masked tokens. GPT: decoder-only, causal, next token. T5: encoder–decoder with cross-attention.</details>
10. Name the parts of a Llama-style block.
    <details><summary>Answer</summary>Pre-RMSNorm, RoPE, GQA, SwiGLU, causal mask, final norm.</details>

---

## J. References

- Vaswani, A. et al. (2017). Attention Is All You Need. NeurIPS. arXiv:1706.03762.
- Bahdanau, D., Cho, K., Bengio, Y. (2015). Neural Machine Translation by Jointly Learning to Align and Translate. ICLR. arXiv:1409.0473.
- Sennrich, R., Haddow, B., Birch, A. (2016). Neural Machine Translation of Rare Words with Subword Units. ACL. arXiv:1508.07909.
- He, K. et al. (2016). Deep Residual Learning for Image Recognition. CVPR. arXiv:1512.03385.
- Ba, J. L., Kiros, J. R., Hinton, G. E. (2016). Layer Normalization. arXiv:1607.06450.
- Xiong, R. et al. (2020). On Layer Normalization in the Transformer Architecture. ICML. arXiv:2002.04745.
- Press, O., Wolf, L. (2017). Using the Output Embedding to Improve Language Models. EACL. arXiv:1608.05859.
- Devlin, J. et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL. arXiv:1810.04805.
- Radford, A. et al. (2019). Language Models are Unsupervised Multitask Learners (GPT-2). OpenAI technical report.
- Raffel, C. et al. (2020). Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer (T5). JMLR. arXiv:1910.10683.
- Holtzman, A. et al. (2020). The Curious Case of Neural Text Degeneration. ICLR. arXiv:1904.09751.
- Shazeer, N. (2019). Fast Transformer Decoding: One Write-Head is All You Need. arXiv:1911.02150.
- Ainslie, J. et al. (2023). GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints. EMNLP. arXiv:2305.13245.
- Dao, T. et al. (2022). FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. NeurIPS. arXiv:2205.14135.
- Kwon, W. et al. (2023). Efficient Memory Management for Large Language Model Serving with PagedAttention. SOSP. arXiv:2309.06180.
- Su, J. et al. (2021). RoFormer: Enhanced Transformer with Rotary Position Embedding. arXiv:2104.09864.
- Press, O., Smith, N. A., Lewis, M. (2022). Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation (ALiBi). ICLR. arXiv:2108.12409.
- Zhang, B., Sennrich, R. (2019). Root Mean Square Layer Normalization. NeurIPS. arXiv:1910.07467.
- Hendrycks, D., Gimpel, K. (2016). Gaussian Error Linear Units (GELUs). arXiv:1606.08415.
- Shazeer, N. (2020). GLU Variants Improve Transformer. arXiv:2002.05202.
- Shazeer, N. et al. (2017). Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer. ICLR. arXiv:1701.06538.
- Touvron, H. et al. (2023). Llama 2: Open Foundation and Fine-Tuned Chat Models. arXiv:2307.09288.
- Jiang, A. Q. et al. (2023). Mistral 7B. arXiv:2310.06825.
- Jiang, A. Q. et al. (2024). Mixtral of Experts. arXiv:2401.04088.
- PyTorch documentation: `torch.nn.MultiheadAttention`, `torch.nn.functional.scaled_dot_product_attention`, `torch.nn.Transformer`, `torch.nn.LayerNorm`, `torch.nn.functional.cross_entropy`.
