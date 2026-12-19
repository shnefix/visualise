# Families and modern variants: study notes

**Player:** `transformer-8-families-and-variants.html` · **Lab:** `python3 transformer-8-families-and-variants.lab.py` · **Cards:** import `transformer-8-families-and-variants.anki.txt` into Anki (File → Import) · **Series:** episode 8 of 8, plus the interactive lab (episode 9)

## Core idea

The three Transformer families use the same blocks with **different masks and objectives**. Encoder–decoder (the 2017 model, T5): the source sees all of itself, the target sees the source plus its own past. Decoder-only (GPT, Llama): one causal mask over a single stream, prompt included, trained on next-token prediction. Encoder-only (BERT): no mask, trained by predicting hidden tokens. Modern models then swap individual parts: **RoPE** or **ALiBi** for positions, **RMSNorm** and **pre-norm**, **GELU/SwiGLU** activations, **GQA** (episode 7) and **mixture-of-experts** FFNs. A Llama-style block is pre-RMSNorm + RoPE + GQA + SwiGLU under a causal mask.

## Before you start

You need episodes 3–7. RoPE uses 2-D rotation matrices: R_a = [[cos a, −sin a], [sin a, cos a]] and R_aᵀR_b = R_{b−a}, which the player shows as turning arrows.

## The central equation

$$\text{RoPE: } \mathrm{score}(m,n)=\frac{(R_m q)^\top (R_n k)}{\sqrt{d_k}}=\frac{q^\top R_{n-m}\,k}{\sqrt{d_k}}$$
$$\text{ALiBi: } s_{ij}\leftarrow s_{ij}-m\,(i-j),\qquad \text{RMSNorm}(x)=g\odot\frac{x}{\sqrt{\tfrac1d\sum_k x_k^2+\epsilon}},\qquad \text{SwiGLU}(x)=\big(\mathrm{SiLU}(xW_1)\odot xW_3\big)W_2$$

**Meaning.** RoPE rotates each 2-D pair of q and k by an angle proportional to the position; the score then depends only on the offset n − m. ALiBi adds a penalty linear in distance. RMSNorm drops LayerNorm's mean subtraction and bias. SwiGLU gates one linear branch with another.

**Origin.** Absolute positions added to X leak into every score: the same "chat"–"le" pair scores 2.50 at positions 2 and 1 but −0.92 when both move 10 later. A model that should care about *relative* distance has to learn to undo that.

**Derivation.**

1. *Families as masks.* Over "the cat sleeps &lt;bos&gt; le chat dort": encoder–decoder allows source→source and target→(source ∪ own past); decoder-only is j ≤ i everywhere; encoder-only allows everything. The objective follows the mask: scored positions are the target (enc–dec), every next token (decoder-only), or masked tokens (BERT).
2. *Bidirectional context:* in the encoder, "the" changes when the later word "cat" becomes "fish" (by up to 0.05 here). A causal model can't do that, which is why BERT reads better and GPT generates.
3. **The hard step: RoPE's relative property.** Rotations preserve angles, and R_mᵀ R_n = R_{n−m}. So (R_m q)·(R_n k) = qᵀ R_mᵀ R_n k = qᵀ R_{n−m} k: absolute positions cancel. Shift both by 10 and the score stays 1.384. Real models apply a different frequency θ_i = 10000^{−2i/d} to each pair.
4. *ALiBi:* no position vectors; subtract m·(i − j) from each score so far keys pay a penalty. Different heads use different slopes.
5. *RMSNorm:* LayerNorm's re-centring contributes little; dividing by the root mean square keeps the scale control (episode 4's tweak) with one statistic. *Pre-norm:* x + f(LN(x)) keeps an un-normalised residual path, which trains deep stacks more stably.
6. *GELU, SiLU, SwiGLU:* smooth versions of ReLU that dip slightly below 0; gating with a third matrix trained to lower loss in Shazeer's experiments. To keep parameters, d_ff shrinks to about 8d/3.
7. *MoE:* replace one FFN with E experts and a router; each token uses its top-k experts weighted by renormalised router probabilities. Parameters grow with E, compute per token with k.

**Reconstruct it from:** "families = masks + objectives → absolute positions leak → rotate q, k instead (offset only) → simpler norm, norm before the sublayer → smoother gated FFN → many FFNs, route each token to a few."

## Symbols

| Symbol | Meaning | Shape | In the example |
|---|---|---|---|
| R_a | 2-D rotation by angle a | (2, 2) | q rotated by 2 rad, k by 1 rad |
| q, k (RoPE) | head-0 query of "chat", key of "le" | (d_k,) = (2,) | (1.68, −0.16), (−0.44, 1.82) |
| m (ALiBi) | slope per head | scalar | 0.5 (steeper than the paper's) |
| g | RMSNorm gain | (d_model,) | learned |
| W_1, W_3, W_2 | SwiGLU matrices | (d, d_ff), (d, d_ff), (d_ff, d) | d_ff ≈ 8d/3 |
| W_router | MoE router | (d_model, E) | (4, 4), random here |

## Shapes

RoPE acts on q and k after the projection, (B, h, L, d_k), rotating pairs of the last axis by position-dependent angles; V is untouched and nothing is added to X. ALiBi adds an (h, L, L) bias to the scores. RMSNorm reduces over the last axis like LayerNorm. MoE: router logits (B·L, E); top-k indices (B·L, k); tokens are gathered per expert, processed, and scattered back.

## Worked numbers

- Mask sizes over the 7-token stream: decoder-only is a 7 × 7 lower triangle; encoder-only allows all 49 cells.
- RoPE score 1.384 at any shared shift. Absolute-PE score: 2.50 at s = 0, −0.92 at s = 10, swinging between −1.93 and 2.50 over s = 0…40.
- ALiBi on "dort"'s row (decoder layer 0, head 0): m = 0 gives (0.193, 0.007, 0.119, 0.681); m = 0.5 gives (0.054, 0.003, 0.090, 0.853). Near keys win.
- Norms on h = (1.108, 1.019, −0.035, −0.120): mean 0.493, variance 0.327, rms 0.755. LayerNorm (1.07, 0.92, −0.92, −1.07); RMSNorm (1.47, 1.35, −0.05, −0.16).
- GELU's lowest value −0.170; SiLU's −0.278.
- MoE (random router, top-2 of 4): "the" → E1 + E2, "cat" → E1 + E2, "sleeps" → E3 + E4. 592 FFN parameters, 296 active per token.

## Mental model

The families are three seating rules for the same classroom: the encoder lets everyone see everyone (good for understanding), the decoder makes everyone face forward and see only those ahead in the queue (good for writing), and encoder–decoder keeps two rooms with a one-way window. The modern variants are engine upgrades: same car, better parts.

## Misconceptions

- **"GPT can't translate without an encoder."** It reads the source as part of the prompt under the causal mask.
- **"BERT generates text left to right."** It sees both directions, so it's trained by masking tokens, not next-token prediction.
- **"RoPE adds a position vector."** It rotates q and k; nothing is added to X, and V is untouched.
- **"RoPE scores ignore position."** They ignore *absolute* position; the offset still matters.
- **"RMSNorm is LayerNorm with a different epsilon."** It doesn't subtract the mean and has no bias, so outputs differ (feature 0: 1.47 vs 1.07).
- **"MoE makes each token use more compute."** Compute per token scales with k; total parameters scale with the number of experts.
- **"These variants are interchangeable at inference."** ALiBi here is an ablation; swapping parts in a trained model usually breaks it.

## Transfer and limits

**Transfer.** The tweak slides both tokens further into the text: RoPE's score never moves, the absolute-PE score swings. RoPE is also how context windows get extended (position interpolation rescales the angles), and its relative form matches the KV cache: cached keys are rotated once and never need updating.

**Limits.** The router uses random weights (mechanics only); real routers are trained with load-balancing losses so experts don't collapse. ALiBi's slope here is steeper than the paper's and bolted on without training. RoPE alone doesn't guarantee good extrapolation beyond the trained length.

## What the picture simplifies

- **Actual model:** RoPE, ALiBi and norm numbers use the trained model's real q, k, scores and residual rows.
- **Simplified:** RoPE uses one frequency (d_k = 2 is a single pair); MoE uses a random router.
- **Visual scaling:** activation pillars sample x from −3 to 3 in steps of 0.25.

## In real systems

| Model | Family | Positions | Norm | FFN | Attention |
|---|---|---|---|---|---|
| 2017 Transformer | enc–dec | sinusoidal, added | post-LN | ReLU | MHA |
| BERT | encoder-only | learned, added | post-LN | GELU | MHA |
| GPT-2 | decoder-only | learned, added | pre-LN | GELU | MHA |
| T5 | enc–dec | relative bias | pre-RMSNorm | ReLU | MHA |
| Llama 2 70B | decoder-only | RoPE | pre-RMSNorm | SwiGLU | GQA |
| Mixtral 8x7B | decoder-only | RoPE | pre-RMSNorm | SwiGLU MoE, top-2 of 8 | GQA, sliding window |

Mixtral has about 47B parameters, about 13B active per token.

## Code

`python3 transformer-8-families-and-variants.lab.py`. **Part 1** (NumPy) builds the three masks, measures bidirectional leakage, computes RoPE and absolute-PE scores across shifts, applies ALiBi, compares LayerNorm and RMSNorm, finds the GELU and SiLU minima, and reproduces the player's seeded MoE router. **Part 2** (PyTorch) checks `F.gelu`, `F.silu`, `nn.RMSNorm` (when available) and `F.layer_norm` against the formulas, RoPE's shift invariance, and that a hand-built causal mask equals `is_causal=True`.

## Active recall

1. How do encoder–decoder, decoder-only and encoder-only differ in masks and objectives?
   <details><summary>Answer</summary>Enc–dec: source bidirectional, target causal + cross; loss on the target. Decoder-only: one causal mask; next-token loss everywhere. Encoder-only: no mask; masked-token loss.</details>
2. How does a decoder-only model translate?
   <details><summary>Answer</summary>The source is part of the prompt; the causal mask lets later positions read it.</details>
3. Prove RoPE scores depend only on the offset.
   <details><summary>Answer</summary>(R_m q)ᵀ(R_n k) = qᵀR_mᵀR_n k = qᵀR_{n−m}k, since rotations compose and R_mᵀ = R_{−m}.</details>
4. What does ALiBi do to the scores?
   <details><summary>Answer</summary>Subtracts m·(i − j), a penalty linear in distance, per head; no position vectors are added.</details>
5. RMSNorm vs LayerNorm?
   <details><summary>Answer</summary>RMSNorm divides by the root mean square without subtracting the mean and has only a gain; LayerNorm centres, scales and shifts.</details>
6. Pre-norm vs post-norm, and why do LLMs prefer pre-norm?
   <details><summary>Answer</summary>Pre: x + f(LN(x)); post: LN(x + f(x)). Pre-norm keeps a clean residual path and trains deep stacks more stably.</details>
7. Write SwiGLU and say why d_ff shrinks.
   <details><summary>Answer</summary>(SiLU(xW_1) ⊙ xW_3)W_2. Three matrices instead of two, so d_ff ≈ 8d/3 keeps the parameter count of a 4d two-matrix FFN.</details>
8. With 4 experts and top-2 routing, what fraction of FFN parameters does a token use?
   <details><summary>Answer</summary>Half: 296 of 592 here. Compute scales with k, capacity with the number of experts.</details>
9. Which parts make a Llama-style block?
   <details><summary>Answer</summary>Pre-RMSNorm, RoPE in attention, grouped-query K/V, SwiGLU FFN, causal mask, final norm.</details>

## Revision schedule

| When | Activity |
|---|---|
| Immediately | Draw the three masks over a 7-token stream and name each family's objective. |
| Day 1 | Answer the recall questions; rederive RoPE's offset property if question 3 was shaky. |
| Day 3 | Run the lab; change the ALiBi slope and the RoPE shift. |
| Day 7 | Turn the series' post-LN block into a Llama-style block in PyTorch (RMSNorm, RoPE, SwiGLU). |
| Day 14 | Revisit the whole series with the series study notes, transformer-architecture.study.md. |

## Sources

- Vaswani, A. et al. (2017). Attention Is All You Need. NeurIPS. arXiv:1706.03762.
- Devlin, J. et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL. arXiv:1810.04805.
- Radford, A. et al. (2019). Language Models are Unsupervised Multitask Learners (GPT-2). OpenAI technical report.
- Su, J. et al. (2021). RoFormer: Enhanced Transformer with Rotary Position Embedding. arXiv:2104.09864.
- Press, O., Smith, N. A., Lewis, M. (2022). Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation. ICLR. arXiv:2108.12409.
- Zhang, B., Sennrich, R. (2019). Root Mean Square Layer Normalization. NeurIPS. arXiv:1910.07467.
- Hendrycks, D., Gimpel, K. (2016). Gaussian Error Linear Units (GELUs). arXiv:1606.08415.
- Shazeer, N. (2020). GLU Variants Improve Transformer. arXiv:2002.05202.
- Shazeer, N. et al. (2017). Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer. ICLR. arXiv:1701.06538.
- Jiang, A. Q. et al. (2024). Mixtral of Experts. arXiv:2401.04088.
- Touvron, H. et al. (2023). Llama 2: Open Foundation and Fine-Tuned Chat Models. arXiv:2307.09288.
