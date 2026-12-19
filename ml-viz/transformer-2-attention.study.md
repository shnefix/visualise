# Attention: study notes

**Player:** `transformer-2-attention.html` · **Lab:** `python3 transformer-2-attention.lab.py` · **Cards:** import `transformer-2-attention.anki.txt` into Anki (File → Import) · **Series:** episode 2 of 8, plus the interactive lab (episode 9)

## Core idea

After episode 1 every row of X describes one token in one slot, and nothing in the "sleeps" row says who is sleeping. Attention lets each row pull in information from the other rows, weighted by relevance. Each token makes three vectors from its row with three learned matrices: a **query** (what I'm looking for), a **key** (what I offer to be matched against) and a **value** (what I hand over). Query–key dot products give scores; a row-wise softmax turns them into weights; the output is the weighted average of the values. One line: softmax(QKᵀ/√d_k)·V.

## Before you start

You need dot products, matrix products with shapes, and the softmax from classification. The profile assumes all three, so the player uses no bridge beats; the √d_k argument needs only "the variance of a sum of independent terms is the sum of their variances", which the player states in one caption.

## The central equation

$$\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V,\qquad Q=XW_Q,\;K=XW_K,\;V=XW_V$$

**Meaning.** Row i of QKᵀ holds query i against every key. Dividing by √d_k keeps the scores' spread near 1. Softmax runs along each row (over the keys), so each query has a budget of 1 to share. Multiplying by V mixes the value rows with those weights.

**Origin.** Two naive mixes fail. *Plain averaging* replaces every row with the mean, (1.12, 0.91, 0.34, 0.60) here, so all tokens become identical. *Similarity-weighted averaging*, softmax(XXᵀ/√d)X, keeps some identity ("the" keeps 0.76 for itself and gives 0.11 to "cat") but has no parameters and is symmetric: what "the" takes from "cat" is forced to equal what "cat" takes from "the".

**Derivation.**

1. Give the mix parameters: compare *projected* rows, not raw rows. Score(i, j) = (x_i W_Q)·(x_j W_K). *Why:* W_Q and W_K are learned, so training decides what counts as a match.
2. Use two different matrices for asking and being asked. *Why:* then score(i, j) ≠ score(j, i) in general. Here the → cat is −1.03 but cat → the is −3.88.
3. Stack every pair into one product: S = QKᵀ, shape (L, L). *Why:* one matrix multiply instead of L² loops, which is what makes attention fast on GPUs.
4. **The hard step: scaling.** If the d_k entries of q and k are independent with mean 0 and variance 1, then q·k is a sum of d_k products, each with variance 1, so Var(q·k) = d_k and its standard deviation is √d_k. Divide by √d_k to bring the spread back to 1. *Why it matters:* softmax of widely spread scores is nearly one-hot, and its gradient diag(a) − aaᵀ is then nearly 0, so learning stalls. With d_k = 64 the unscaled spread is about 8 (the lab measures 8.0).
5. Softmax along each row: a_ij = e^{s_ij} / Σ_k e^{s_ik}. *Why:* positive weights that sum to 1 per query, and differences in score become ratios in weight.
6. Mix a third projection: O = AV with V = XW_V. *Why:* what a token offers to be matched on (its key) and what it hands over (its value) are different jobs, so they get different matrices.

**Reconstruct it from:** "average → weight by similarity → learn the comparison (Q, K) → stack into QKᵀ → scale by √d_k → softmax per row → mix values."

## Symbols

| Symbol | Meaning | Shape | In the example |
|---|---|---|---|
| X | token vectors from episode 1 | (B, L, d_model) | (1, 3, 4); X[sleeps] = (1.51, 0.18, 0.62, 0.40) |
| W_Q, W_K, W_V | learned projections for one head | (d_model, d_k) | (4, 2), first 2 columns of encoder layer 0's 4×4 matrices |
| Q, K, V | queries, keys, values | (B, L, d_k) | Q[cat] = (−0.70, 2.10), K[cat] = (0.74, −0.09), V[cat] = (0.43, −0.43) |
| S | scores QKᵀ | (B, L, L) | S[the] = (−6.23, −1.03, −4.54) |
| d_k | key/query width | scalar | 2, so √d_k = 1.41 |
| A | attention weights, rows sum to 1 | (B, L, L) | A[the] = (0.023, 0.902, 0.075) |
| O | head output AV | (B, L, d_k) | O[the] = (0.462, −0.437) |

## Shapes

X (B, L, d_model) @ W_Q (d_model, d_k) → Q (B, L, d_k); same for K and V. Kᵀ means `K.swapaxes(-1, -2)`: (B, d_k, L). Q @ Kᵀ → S (B, L, L). softmax over the last axis → A (B, L, L). A @ V → O (B, L, d_k). Here (1, 3, 4) → (1, 3, 2) → (1, 3, 3) → (1, 3, 2). Episode 3 runs h = 2 heads side by side and concatenates them back to d_model = 4.

## Worked numbers

- One entry of Q: X[cat] = (1.04, 0.74, 0.01, 0.00) against W_Q column 0 = (−0.6, −0.1, −0.3, −0.1). Products (−0.62, −0.07, 0.00, 0.00), sum Q[cat, 0] = −0.70.
- One score: Q[the]·K[cat], products (−0.69, −0.34), sum −1.03.
- Row "the" of S: (−6.23, −1.03, −4.54). Every score is negative; only differences within a row matter.
- Scale by 1.41, exponentiate: (0.012, 0.483, 0.040). Normalise: A[the] = (0.023, 0.902, 0.075).
- In this head all three tokens look mostly at "cat": 0.90, 0.75, 0.82.
- Output: O[the] = 0.023·v_the + 0.902·v_cat + 0.075·v_sleeps = (0.462, −0.437).
- Transfer, same weights on "the fish sleeps": the head now looks mostly at "sleeps" (0.69, 0.75, 0.65).

## Mental model

A library search. Your query is the question on your card; each book's key is the label on its spine; its value is what is inside. You compare your card against every spine (dot products), turn the matches into a budget that sums to 1 (softmax), and walk away with a blend of the contents weighted by that budget. Every token runs its own search at the same time, over the same shelf.

## Misconceptions

- **"Query, key and value of a word are the same vector."** Same input row, three different matrices, three different outputs: Q[cat] = (−0.70, 2.10) but K[cat] = (0.74, −0.09).
- **"Attention scores are symmetric."** Only the naive XXᵀ version is. With W_Q ≠ W_K, the → cat and cat → the differ.
- **"Softmax runs over the whole matrix" or "down the columns."** It runs along each row; rows sum to 1, columns don't have to.
- **"Negative scores mean negative attention."** Weights are always positive; a uniformly negative row is fine because softmax only sees differences.
- **"A head attends to nouns" (or to any human category).** Change the sentence to "the fish sleeps" and the same head looks at "sleeps". A head learns whatever lowers the loss.
- **"Scaling by √d_k is cosmetic."** At d_k = 2 it barely matters, but at d_k = 64 unscaled scores spread about 8 times wider and the softmax saturates.

## Transfer and limits

**Transfer.** Multiply all scores by c before the softmax (the player's tweak). Because softmax(c·s) ∝ e^{c·s}, gaps between scores grow with c and become ratios. At c ≤ 0.3 row "the" blurs towards plain averaging; at c = 2 it puts 0.992 on one key and its softmax Jacobian has shrunk 11×; at c = 4 it is (0.000, 1.000, 0.000). The same mechanism explains temperature in sampling (episode 6): T is 1/c.

**Limits.** Every query meets every key, so L tokens need L² scores per head, per layer: 9 here, about 16.8 million at 4,096 tokens. Memory and time grow quadratically with context, which motivates sliding windows, FlashAttention and the KV cache (episode 7). And this head alone is order-blind except through the position vectors already added to X.

## What the picture simplifies

- **Actual model:** every number is from head 0 of encoder layer 0 of the trained 1,108-parameter model; the lab checks the from-scratch version against the model's own code.
- **Simplified:** one head only (episode 3 adds the second and the output projection W_O), and no masks yet (episode 3).
- **Visual scaling:** pillar heights are the values; negative scores hang down.

## In real systems

- **The 2017 Transformer:** d_model = 512, h = 8 heads, d_k = 64, so the ÷√d_k is ÷8.
- **PyTorch:** `F.scaled_dot_product_attention(Q, K, V)` computes exactly this (and dispatches to fused kernels such as FlashAttention); the lab checks it against A @ V.
- **Cost:** the L × L score matrix is why context length is expensive; fused kernels avoid storing it but still do the L² work.

## Code

`python3 transformer-2-attention.lab.py`. **Part 1** (NumPy) builds the naive mixes, then Q, K, V, S, the scaling, the softmax and O for head 0, and asserts they match `tfmodel.mha`. **Part 2** checks `F.scaled_dot_product_attention` against A @ V, and the autograd Jacobian of softmax against diag(a) − aaᵀ. **Part 3** sweeps the score multiplier c, runs the "fish" transfer and measures the spread of q·k for d_k = 64.

## Active recall

1. Write single-head attention with every shape for (B, L, d_model) input.
   <details><summary>Answer</summary>Q, K, V = X W_Q, X W_K, X W_V: (B, L, d_k). S = Q Kᵀ / √d_k: (B, L, L). A = softmax(S, axis=-1): (B, L, L). O = A V: (B, L, d_k).</details>
2. Why does plain averaging fail as a mixing rule?
   <details><summary>Answer</summary>Every row becomes the same mean vector, so the tokens lose their identity and nothing is learned.</details>
3. Why are there separate W_Q and W_K instead of one matrix?
   <details><summary>Answer</summary>So that asking and being asked are different roles: score(i, j) need not equal score(j, i).</details>
4. Derive why we divide by √d_k.
   <details><summary>Answer</summary>With independent unit-variance entries, q·k is a sum of d_k unit-variance products, so Var = d_k and std = √d_k. Dividing restores unit spread and keeps the softmax out of saturation.</details>
5. Over which axis does the softmax run, and what sums to 1?
   <details><summary>Answer</summary>The last axis, the keys. Each row of A (one query) sums to 1.</details>
6. Predict: multiply all scores by 4. What happens to a row with weights (0.02, 0.90, 0.08)?
   <details><summary>Answer</summary>It sharpens to almost one-hot, (0.000, 1.000, 0.000): softmax of c·s multiplies the gaps between scores, and gaps become ratios.</details>
7. Why does a saturated softmax hurt training?
   <details><summary>Answer</summary>Its Jacobian diag(a) − aaᵀ goes to 0 as a becomes one-hot, so almost no gradient flows back to the scores.</details>
8. How many attention scores does one head compute for 4,096 tokens, and why does it matter?
   <details><summary>Answer</summary>4,096² ≈ 16.8 million per head per layer; time and memory grow with L².</details>
9. Transfer: the same head looks at "cat" in "the cat sleeps". Does it look at the noun in "the fish sleeps"?
   <details><summary>Answer</summary>No, it looks mostly at "sleeps". Heads learn whatever lowers the loss, not linguistic categories.</details>

## Revision schedule

| When | Activity |
|---|---|
| Immediately | Write softmax(QKᵀ/√d_k)V with shapes from memory; compute one score by hand. |
| Day 1 | Answer the recall questions; rewatch the scaling chapter if question 4 was shaky. |
| Day 3 | Run the lab; change c in Part 3 and watch the Jacobian norm fall. |
| Day 7 | Implement `attention(Q, K, V)` in PyTorch from memory and compare with `F.scaled_dot_product_attention`. |
| Day 14 | Connect to episode 3: what the mask adds to S before the softmax, and why there are several heads. |

## Sources

- Vaswani, A. et al. (2017). Attention Is All You Need. NeurIPS. arXiv:1706.03762 (§ 3.2.1 scaled dot-product attention).
- Bahdanau, D., Cho, K., Bengio, Y. (2015). Neural Machine Translation by Jointly Learning to Align and Translate. ICLR. arXiv:1409.0473.
- Dao, T. et al. (2022). FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. NeurIPS. arXiv:2205.14135.
- PyTorch documentation: `torch.nn.functional.scaled_dot_product_attention`.
