# The KV cache: study notes

**Player:** `transformer-7-kv-cache.html` · **Lab:** `python3 transformer-7-kv-cache.lab.py` · **Cards:** import `transformer-7-kv-cache.anki.txt` into Anki (File → Import) · **Series:** episode 7 of 8, plus the interactive lab (episode 9)

## Core idea

Naive generation re-runs the decoder over the whole prefix at every step, although only the newest row is read. The newest token's attention needs only *its own* query and the **keys and values of every earlier token**, and with the causal mask those earlier K and V rows never change. So keep them in a **KV cache**: each step computes one new q, k, v, appends k and v, and attends its single query over the cache. Same logits, n rows of work instead of n(n+1)/2. The price is memory, which is why MQA/GQA, sliding windows and FlashAttention exist.

## Before you start

You need episode 3's causal mask, episode 6's generation loop, and the softmax's invariance to subtracting a constant (used by FlashAttention).

## The central equation

$$o_t=\mathrm{softmax}\!\left(\frac{q_t\,K_{1:t}^\top}{\sqrt{d_k}}\right)V_{1:t},\qquad K_{1:t}=\begin{bmatrix}K_{1:t-1}\\ k_t\end{bmatrix},\quad V_{1:t}=\begin{bmatrix}V_{1:t-1}\\ v_t\end{bmatrix}$$

**Meaning.** q_t, k_t, v_t are the newest token's projections (1 × d_k per head). K_{1:t−1} and V_{1:t−1} come from the cache. The scores are 1 × t, not t × t, and need no mask: the cache only holds the past.

**Origin.** Generating 4 tokens computes 1 + 2 + 3 + 4 = 10 K/V rows per layer, 6 of them repeats; n tokens cost n(n+1)/2 (500,500 at n = 1,000).

**Derivation.**

1. *What does the newest row need?* Row t of softmax(QKᵀ/√d_k)V uses q_t, all of K and all of V. Old queries only fed old output rows, which are already done. So cache K and V, not Q.
2. *Each step:* compute q_t, k_t, v_t from the new token's row; append k_t, v_t; attend.
3. **The hard step: why old rows stay valid.** In layer 0, k_j = x_j W_K depends only on token j and its position. In layer ℓ ≥ 1, x_j is built from attention outputs of the layer below; with the causal mask those depend only on tokens ≤ j, so adding token t doesn't change them. Without the mask, position j would attend to the new token and its row would change. The lab measures it: &lt;bos&gt;'s layer-1 key drifts by 0.34 without the mask, 0.00 with it; layer 0 never drifts.
4. *Cross-attention:* K and V come from the encoder memory, fixed during generation, so they're computed once before step 1.
5. *Check:* the cached decoder's logits match full recomputation to floating-point rounding (around 10⁻¹⁵), output "le chat dort".

**Reconstruct it from:** "only the last row is read → it needs q_t and all K, V → K, V of the past don't change under the causal mask → append, don't recompute."

## Symbols

| Symbol | Meaning | Shape | In the example |
|---|---|---|---|
| q_t, k_t, v_t | newest token's projections | (B, h, 1, d_k) | one row per step |
| K_{1:t}, V_{1:t} | cached keys, values | (B, h_kv, t, d_k) | 4 rows after 4 steps |
| h_kv | number of K/V heads | scalar | 2 (MHA); 1 for MQA |
| bytes per token | 2 · layers · h_kv · d_k · bytes | scalar | 16 numbers here |

## Shapes

Per layer the cache holds K and V of shape (B, h_kv, t, d_k), growing along t. One step: q (B, h, 1, d_k) @ Kᵀ (B, h, d_k, t) → (B, h, 1, t) → softmax → @ V → (B, h, 1, d_k). For GQA, each K/V head is shared by h / h_kv query heads (`repeat_interleave` along the head axis, or a grouped kernel).

## Worked numbers

- Cached weights (layer 0, head 0): step 1 weight 1; step 2 (0.735, 0.265); step 4, "dort" over 4 keys, (0.19, 0.01, 0.12, 0.68).
- Memory: 2 × 2 layers × 4 = 16 numbers per token here. Llama 2 7B: 512 KiB per token in 16-bit, 2 GiB at 4,096 tokens. Llama 2 70B with GQA (8 K/V heads for 64 query heads): 320 KiB per token instead of 2.5 MiB.
- MQA bolted onto this trained model by averaging the two K/V heads (an ablation): 1 of 7 right; "the cat sleeps" → "le le chat".
- Sliding window bolted on (an ablation): w = 1 → 0 of 7, w = 2 → 2 of 7 ("le chat poisson poisson"), w = 3 → 7 of 7.
- FlashAttention, row "dort", blocks of 2 keys: after block 1 m = 0.678, l = 1.034, running output (0.193, 0.415). Block 2 raises m to 1.939, rescale by 0.283, final (0.688, 1.122), exactly the attention output.
- Transfer "the fish eats cat": 15 K/V rows per layer by recomputation, 5 with the cache.

## Mental model

Taking minutes in a meeting. Without a cache you'd re-listen to the whole recording every time someone speaks. With one, you keep a notebook: each speaker's key point (k) and what they said (v) is written once. A new speaker's question (q) is checked against the notebook, never against old questions. The causal mask is the rule that nobody edits old entries after hearing later speakers.

## Misconceptions

- **"The cache stores Q, K and V."** Only K and V; old queries are never needed again.
- **"The cache is an approximation."** It's exact under the causal mask (difference is rounding).
- **"It works for any attention."** Without the causal mask, earlier rows change when tokens are added (layer ≥ 1), so the cache would be stale.
- **"The cache saves memory."** It saves compute and costs memory, growing linearly with length.
- **"You can switch a trained model to MQA or a sliding window for free."** Both ablations broke this model; real MQA/GQA models are trained (or converted then further trained) that way.
- **"FlashAttention changes the maths or the O(L²) compute."** Same result, same compute; it avoids storing the L × L matrix (O(L) memory per head) and memory traffic.

## Transfer and limits

**Transfer.** The window tweak: set w and the model re-translates all 7 sentences; the smallest window that gets every one right is w = 3. Mistral-style sliding-window models make the cache a ring buffer of the last w rows. The same "append-only state" idea is why decoder-only LLMs stream tokens.

**Limits.** The cache grows with every token in every sequence of a batch; serving systems spend much of their GPU memory on it (PagedAttention manages it in pages). Within one forward pass the cache doesn't help: prefill still builds L × L scores per head (16,777,216 at L = 4,096), which is FlashAttention's job.

## What the picture simplifies

- **Actual model:** the cached decoder is a real second implementation run on the trained weights; every weight shown comes from it.
- **Simplified:** MQA and sliding windows are bolted onto a model not trained with them, so their failures overstate the cost for models trained that way.
- **Visual scaling:** the work grid counts rows, not FLOPs.

## In real systems

- **HuggingFace:** `past_key_values` / `use_cache=True`, a per-layer (K, V) pair.
- **Llama 2 70B, Mistral, many LLMs:** GQA to shrink the cache; Mistral 7B adds a sliding window of 4,096.
- **vLLM:** PagedAttention stores the cache in fixed-size blocks to avoid fragmentation.
- **PyTorch:** `F.scaled_dot_product_attention` dispatches to FlashAttention kernels. Careful: `is_causal=True` aligns the mask top-left, so a single cached query against t keys would see only key 0; pass no mask (or `causal_lower_right`).

## Code

`python3 transformer-7-kv-cache.lab.py`. **Part 1** (NumPy) implements a real cached decoder and checks its logits against recomputation, prints the per-step weights, measures key drift with and without the causal mask, does the memory arithmetic, runs the MQA and sliding-window ablations over all 7 sentences, steps FlashAttention's online softmax and checks it against the exact output. **Part 2** (PyTorch) shows a cached query needs no mask, demonstrates the `is_causal` top-left trap (and `causal_lower_right` when available), and checks GQA via `repeat_interleave`.

## Active recall

1. Why cache K and V but not Q?
   <details><summary>Answer</summary>The newest output row needs the newest query and all keys and values; old queries only produced old rows, which are done.</details>
2. Write the attention computation for one cached step with shapes.
   <details><summary>Answer</summary>q (1, d_k) @ K_{1:t}ᵀ (d_k, t) → (1, t), divide by √d_k, softmax, @ V_{1:t} (t, d_k) → (1, d_k).</details>
3. Why does the cache need the causal mask to be exact?
   <details><summary>Answer</summary>From layer 1 on, a token's K/V come from attention outputs; without the mask they include later tokens, so they change every step.</details>
4. How many K/V rows per layer does generating n tokens cost with and without a cache?
   <details><summary>Answer</summary>n with the cache, n(n+1)/2 without.</details>
5. Compute KV-cache bytes per token for 32 layers, 32 K/V heads, d_head 128, fp16.
   <details><summary>Answer</summary>2 · 32 · 32 · 128 · 2 = 524,288 bytes = 512 KiB.</details>
6. What is GQA, and what does it do to the cache?
   <details><summary>Answer</summary>Groups of query heads share one K/V head; the cache shrinks by h / h_kv (8× for Llama 2 70B).</details>
7. Why is the cross-attention K/V computed only once?
   <details><summary>Answer</summary>It comes from the encoder memory, which doesn't change during generation.</details>
8. What does FlashAttention's online softmax keep per query row?
   <details><summary>Answer</summary>A running max m, running sum l and running output o, rescaling the old partials by e^{m − m′} when the max rises.</details>
9. Predict: SDPA with `is_causal=True`, 1 query and 4 cached keys. What does the query see?
   <details><summary>Answer</summary>Only key 0: the mask is aligned top-left. Use no mask for a single new query.</details>

## Revision schedule

| When | Activity |
|---|---|
| Immediately | Write the cached step from memory, with shapes. |
| Day 1 | Answer the recall questions; rewatch "Why it is exact" if question 3 was shaky. |
| Day 3 | Run the lab; remove the causal mask from the cached decoder and watch the logits diverge. |
| Day 7 | Add a KV cache to a small PyTorch decoder and time 100 generated tokens with and without it. |
| Day 14 | Connect to episode 8: GQA, sliding windows and RoPE in modern decoder-only models. |

## Sources

- Shazeer, N. (2019). Fast Transformer Decoding: One Write-Head is All You Need. arXiv:1911.02150 (MQA).
- Ainslie, J. et al. (2023). GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints. EMNLP. arXiv:2305.13245.
- Dao, T. et al. (2022). FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. NeurIPS. arXiv:2205.14135.
- Milakov, M., Gimelshein, N. (2018). Online normalizer calculation for softmax. arXiv:1805.02867.
- Touvron, H. et al. (2023). Llama 2: Open Foundation and Fine-Tuned Chat Models. arXiv:2307.09288.
- Jiang, A. Q. et al. (2023). Mistral 7B. arXiv:2310.06825.
- Kwon, W. et al. (2023). Efficient Memory Management for Large Language Model Serving with PagedAttention. SOSP. arXiv:2309.06180.
