# Masks and heads: study notes

**Player:** `transformer-3-masks-and-heads.html` · **Lab:** `python3 transformer-3-masks-and-heads.lab.py` · **Cards:** import `transformer-3-masks-and-heads.anki.txt` into Anki (File → Import) · **Series:** episode 3 of 8, plus the interactive lab (episode 9)

## Core idea

Plain attention lets every query see every key. Two situations need "not this one". **Padding**: batches need equal lengths, so short sentences get &lt;pad&gt; tokens, and those are real rows that would otherwise leak into the real tokens. **The future**: in training the decoder reads the whole target at once, and position i must not peek at positions after i. A **mask** handles both the same way: before the softmax, set blocked scores to −∞. Then the same chapter adds **multiple heads**: split d_model into h slices, run attention on each, concatenate, mix with W_O.

## Before you start

You need episode 2's softmax(QKᵀ/√d_k)V and the fact that e^(−∞) = 0. Nothing new from the maths prerequisites, so no bridge beats.

## The central equation

$$\mathrm{Attention}(Q,K,V,M)=\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V,\qquad M_{ij}=\begin{cases}0&\text{allowed}\\-\infty&\text{blocked}\end{cases}$$

$$\mathrm{MultiHead}(X)=\mathrm{Concat}(\mathrm{head}_0,\dots,\mathrm{head}_{h-1})\,W_O,\qquad \mathrm{head}_i=\mathrm{Attention}(XW_Q^{(i)},XW_K^{(i)},XW_V^{(i)},M)$$

**Meaning.** M is added to the scores, so allowed scores are unchanged and blocked ones become −∞. Each head uses its own d_model × d_k slice of W_Q, W_K, W_V; the h outputs (each d_k wide) are placed side by side, back to d_model, and W_O mixes them.

**Origin.** The padding leak: in "the cat &lt;pad&gt;" without a mask, head 0 gives the pad 0.013 from "the" and 0.065 from "cat", and the layer's output for "cat" becomes (0.07, 0.29, −0.05, −0.13) instead of the unpadded (0.02, 0.41, −0.07, −0.07). The causal leak: with no mask, &lt;bos&gt; (which must predict "le") gives 0.58 of its attention to "chat", a word it will not have at generation time.

**Derivation.**

1. We need blocked weights to be exactly 0 *and* each row to still sum to 1. *Why:* any weight on &lt;pad&gt; changes the output; a row that sums to less than 1 shrinks the output.
2. Zeroing after the softmax fails the second condition. Zeroing the pad row of X fails the first: a zero key still gets score 0, which is not −∞. *Why it matters:* these are the two tempting wrong answers.
3. **The hard step: act on the scores.** Replace blocked scores with −∞ before the softmax. Since e^(−∞) = 0, the softmax gives those keys weight 0 and divides only by the allowed terms, so the row sums to 1 over the real keys. The output then equals the unpadded sentence exactly (the lab measures a difference of 0.000000).
4. Padding mask from the IDs: keep_j = (id_j ≠ 0), the same for every query row.
5. Causal mask: keep_ij = (j ≤ i), lower-triangular. Then output row i depends only on inputs 0…i. *Test:* change the last token "dort" → "mange": with the mask 3 of the 4 output rows are identical; without it 4 of 4 move.
6. Heads: slice the columns of W_Q, W_K, W_V into h groups of d_k = d_model / h. *Why no extra cost:* h slices of d_model × d_k together are exactly one d_model × d_model matrix.

**Reconstruct it from:** "weights must be 0 and rows must sum to 1 → only a −∞ score does both → pad mask from IDs, causal mask = lower triangle → heads = column slices, concat, W_O."

## Symbols

| Symbol | Meaning | Shape | In the example |
|---|---|---|---|
| keep | True = allowed | (L_q, L_k), broadcast over B and h | pad: [T, T, F] in every row |
| M | additive mask, 0 or −∞ | (L_q, L_k) | causal: −∞ above the diagonal |
| h | number of heads | scalar | 2 |
| d_k | width per head, d_model / h | scalar | 2 |
| head_i | one head's output | (B, L, d_k) | head 0 for "the": (0.46, −0.44) |
| W_O | output projection | (d_model, d_model) | 4 × 4 |

## Shapes

Batch-first, with heads: X (B, L, d) @ W_Q (d, d) → (B, L, d) → reshape (B, L, h, d_k) → transpose (B, h, L, d_k). Scores (B, h, L, L). A padding mask (B, L) is reshaped to (B, 1, 1, L) to broadcast over heads and queries; a causal mask (L, L) broadcasts over B and h. A @ V (B, h, L, d_k) → transpose back (B, L, h, d_k) → reshape (B, L, d) → @ W_O. Cross-attention scores are (B, h, L_tgt, L_src): 4 × 3 here, not square.

## Worked numbers

- &lt;pad&gt; is a real row: E[&lt;pad&gt;]·2 + PE(2) = (1.51, 0.18, 0.62, 1.00).
- Masked scores for "the" (head 0): (−4.40, −0.73, −∞). Softmax: (0.025, 0.975, 0.000).
- Finite fill (the tweak): m = 0 is not neutral, because every real score is negative, so the pad wins (0.68 of a row). From m = −8 the leak is below 0.1%.
- Causal mask, decoder layer 0, head 0: row 0 has weight 1.00 on itself; row 1 splits (0.74, 0.26).
- Head 1 on "the cat sleeps" is diffuse: weights run from 0.21 to 0.45.
- Concat for "the": (0.46, −0.44, 0.08, −0.63). After W_O: (0.04, 0.26, −0.01, −0.11).

## Mental model

A mask is a sheet of card with holes cut where looking is allowed, laid over the score grid before the softmax. Padding cuts out a whole column (no one may look at the fake key); causality cuts out the upper triangle (no one may look ahead). Heads are several people reading the same sentence with different highlighters, then pooling their notes (concat) and summarising them (W_O).

## Misconceptions

- **"Mask by zeroing the weights after the softmax."** Rows then sum to less than 1. Mask the scores before it.
- **"Zero the pad embedding and you're done."** A zero key still scores 0 against every query, which beats negative real scores.
- **"Any big negative number works as a fill."** Only relative to the real scores; m = 0 lets the pad win here. Frameworks use −∞ or the dtype's minimum.
- **"The causal mask is only for generation."** It is what makes *training* honest and parallel: one pass over the shifted target trains every position, equal to generating one token at a time.
- **"More heads means more parameters."** h heads of d_k = d_model/h use the same d_model × d_model matrices (48 numbers for W_Q, W_K, W_V here either way).
- **"Head 1 does syntax, head 0 does semantics."** This tiny model's heads are just sharp (head 0) and diffuse (head 1); interpreting real heads needs careful evidence.
- **"PyTorch masks all mean the same thing."** `nn.MultiheadAttention`'s bool mask means True = blocked; `F.scaled_dot_product_attention`'s means True = allowed.

## Transfer and limits

**Transfer.** Cross-attention (decoder queries, encoder keys and values) uses only the source padding mask, never a causal one: the whole source is known before decoding starts. The same masking trick builds any attention pattern: sliding windows, prefix-LM masks, document boundaries in packed batches.

**Limits.** The &lt;pad&gt; *query* row still produces an output; it's meaningless and harmless only because nothing reads it and the loss skips pad positions (`ignore_index`). An all-blocked row would divide 0 by 0 and give NaN, which is a real bug to guard against.

## What the picture simplifies

- **Actual model:** every number comes from the trained model's encoder layer 0 and decoder layers 0–1.
- **Simplified:** the padding example runs one attention sub-layer in isolation, not the whole encoder.
- **Visual scaling:** −∞ is drawn as a red chip, not a pillar.

## In real systems

- **PyTorch `nn.MultiheadAttention`:** `key_padding_mask` (B, L) and `attn_mask` (L, L), bool True = not allowed; `nn.Transformer.generate_square_subsequent_mask` returns a float mask with −∞ above the diagonal.
- **`F.scaled_dot_product_attention`:** bool `attn_mask` True = allowed, or a float mask added to the scores, or `is_causal=True`.
- **HuggingFace `attention_mask`:** 1 = real token, 0 = padding (an "allowed" convention), converted internally to an additive mask.
- **The 2017 Transformer:** h = 8, d_k = 64 for d_model = 512.

## Code

`python3 transformer-3-masks-and-heads.lab.py`. **Part 1** (NumPy) reproduces the pad leak, the masked scores and weights, the finite-fill threshold, the causal swap test, head 1's spread, the concatenation and W_O, and checks the reshape trick against the per-head loop. **Part 2** (PyTorch) copies the weights into `nn.MultiheadAttention` and checks `key_padding_mask` and `attn_mask` (True = blocked) against a hand-written softmax; runs `F.scaled_dot_product_attention` with a True = allowed mask, `is_causal=True` and a float mask and checks all three agree; shows that passing the wrong convention gives a different answer; and asserts that changing a blocked value changes nothing.

## Active recall

1. Why must the mask act before the softmax, not after?
   <details><summary>Answer</summary>Before: e^(−∞) = 0 and the softmax renormalises over allowed keys, so rows sum to 1. After: rows sum to less than 1.</details>
2. Build the padding mask for IDs [3, 4, 0] and say its broadcast shape with heads.
   <details><summary>Answer</summary>keep = [T, T, F]; as (B, 1, 1, L) it broadcasts over heads and query rows.</details>
3. Build the causal mask for L = 4 and say which entries are blocked.
   <details><summary>Answer</summary>np.tril(ones(4, 4)): entries with j > i (above the diagonal) are blocked.</details>
4. Predict: with the causal mask, change the last input token. Which output rows change?
   <details><summary>Answer</summary>Only the last one: row i sees positions ≤ i.</details>
5. Why does cross-attention use no causal mask?
   <details><summary>Answer</summary>The source is fully known before decoding; only source padding needs blocking.</details>
6. How many parameters do 2 heads of d_k = 2 have in W_Q, W_K, W_V, versus one head of d_k = 4?
   <details><summary>Answer</summary>The same: 3 × 4 × 4 = 48. Heads split the columns.</details>
7. What does `True` mean in a bool mask for nn.MultiheadAttention, and for F.scaled_dot_product_attention?
   <details><summary>Answer</summary>MultiheadAttention: True = blocked. SDPA: True = allowed.</details>
8. Why is a finite fill of 0 not a safe mask here?
   <details><summary>Answer</summary>All real scores are negative, so a score of 0 is the largest and the pad gets most of the weight.</details>
9. What happens if every key in a row is masked?
   <details><summary>Answer</summary>The softmax divides 0 by 0 and the row becomes NaN; code must avoid fully-masked rows or handle them.</details>

## Revision schedule

| When | Activity |
|---|---|
| Immediately | Draw both masks for L = 4 and write where they enter the attention formula. |
| Day 1 | Answer the recall questions; rewatch the causal chapter if question 4 was shaky. |
| Day 3 | Run the lab; flip a mask convention in Part 2 and watch the assertion fail. |
| Day 7 | Write a batched multi-head attention with a padding mask in PyTorch from memory. |
| Day 14 | Connect to episode 4: what wraps around this sub-layer (residuals, LayerNorm, FFN). |

## Sources

- Vaswani, A. et al. (2017). Attention Is All You Need. NeurIPS. arXiv:1706.03762 (§ 3.2.2 multi-head attention, § 3.2.3 masking in the decoder).
- Michel, P., Levy, O., Neubig, G. (2019). Are Sixteen Heads Really Better than One? NeurIPS. arXiv:1905.10650.
- PyTorch documentation: `torch.nn.MultiheadAttention`, `torch.nn.functional.scaled_dot_product_attention`, `torch.nn.Transformer.generate_square_subsequent_mask`.
