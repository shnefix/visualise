# The decoder: study notes

**Player:** `transformer-5-decoder.html` · **Lab:** `python3 transformer-5-decoder.lab.py` · **Cards:** import `transformer-5-decoder.anki.txt` into Anki (File → Import) · **Series:** episode 5 of 8, plus the interactive lab (episode 9)

## Core idea

The decoder reads the target shifted right ("&lt;bos&gt; le chat dort") and, at every position, predicts the next token ("le chat dort &lt;eos&gt;"). Each decoder layer has three sub-layers: **masked self-attention** (what came before me in the target), **cross-attention** (what in the source do I need now: queries from the decoder, keys and values from the encoder memory) and the **FFN**, each with add & norm. At the top, each position's vector is scored against every vocabulary word with the embedding table itself (**weight tying**), and a softmax turns the scores into next-token probabilities.

## Before you start

You need episodes 3 and 4 (masks, heads, add & norm) and the softmax. Cross-entropy is mentioned here and derived in episode 6.

## The central equation

$$y \leftarrow \mathrm{LN}\big(y + \mathrm{MHA}(y, y, y;\ \text{causal})\big),\quad y \leftarrow \mathrm{LN}\big(y + \mathrm{MHA}(y, m, m;\ \text{src pad})\big),\quad y \leftarrow \mathrm{LN}\big(y + \mathrm{FFN}(y)\big)$$
$$\text{logits} = y\,E^\top,\qquad P(\text{next}=w\mid\cdot) = \mathrm{softmax}(\text{logits})_w$$

**Meaning.** MHA(query source, key source, value source; mask). In cross-attention the queries come from the decoder rows y and the keys and values from the encoder memory m, so the weight matrix is L_tgt × L_src. E is the same V × d_model table that embedded the tokens in episode 1.

**Origin.** The decoder needs two kinds of context: the target prefix (to stay fluent) and the source (to stay faithful). Self-attention alone can only do the first, and the encoder's memory is a separate sequence of a different length, so it needs its own attention where only the *keys and values* come from elsewhere.

**Derivation.**

1. *Shift right:* input = &lt;bos&gt; + target, output = target + &lt;eos&gt;. *Why:* position i reads tokens 0…i and must predict token i+1; with the causal mask this trains every position in one pass.
2. *Masked self-attention + add & norm:* each position gathers the target prefix (episode 3).
3. **The hard step: cross-attention.** Q = y W_Q (4 × d_k, one per target position), K = m W_K and V = m W_V (3 × d_k, one per source token). Scores QKᵀ/√d_k are 4 × 3; softmax along each row; output = A V is 4 × d_k, back in the decoder's rows. *Why this split:* the target position knows what it needs (it asks); the source tokens know what they contain (they answer). No causal mask: the whole source is known. Only source padding is blocked.
4. *FFN + add & norm*, then the next decoder layer, which reads the same memory.
5. *Output projection:* each final row y_i (d_model) is dotted with every embedding row: logits_iw = y_i · E[w]. *Why tie it to E:* a word should score high when the decoder's vector points the same way as that word's embedding, and tying halves the parameters for the vocabulary (the 2017 paper does it; separate matrices are also common).
6. *Softmax per row:* a distribution over the vocabulary for each position. Training maximises the probability of the true next token (episode 6).

**Reconstruct it from:** "shift right → causal self-attention → ask the source (Q from decoder, K, V from memory) → FFN → dot with every embedding → softmax."

## Symbols

| Symbol | Meaning | Shape | In the example |
|---|---|---|---|
| m | encoder memory | (B, L_src, d_model) | (1, 3, 4); m[cat] = (−1.24, 1.07, 0.12, 0.05) |
| y | decoder rows | (B, L_tgt, d_model) | (1, 4, 4) |
| Q (cross) | queries from y | (B, h, L_tgt, d_k) | &lt;bos&gt; asks with (0.82, 2.37) |
| K, V (cross) | keys and values from m | (B, h, L_src, d_k) | cat's key (2.07, −0.37) |
| A (cross) | weights | (B, h, L_tgt, L_src) | 4 × 3 |
| E | tied embedding / output matrix | (V, d_model) | 13 × 4 |
| logits | scores per word | (B, L_tgt, V) | 4 × 13 |

## Shapes

y (B, L_tgt, d) and m (B, L_src, d) → cross-attention scores (B, h, L_tgt, L_src) → output (B, L_tgt, d). Then logits = y @ Eᵀ: (B, L_tgt, d) @ (d, V) → (B, L_tgt, V). Target IDs for the loss are (B, L_tgt). Here IDs for "le chat dort" are 8, 9, 11.

## Worked numbers

- Cross-attention, layer 1, head 0: the brightest cell per row is &lt;bos&gt; → the 0.83, le → cat 0.90, chat → sleeps 0.89. Row "le" is (0.04, 0.90, 0.07). Each position looks at the source word it must translate next.
- One logit: y[chat] ⊙ E[dort] = (0.08, 0.89, 1.51, 2.92), sum 5.40.
- Probabilities of the target tokens: le 0.918, chat 0.892, dort 0.899, &lt;eos&gt; 0.896. Argmax per row reads "le chat dort &lt;eos&gt;".
- Loss: −log 0.918 = 0.085 for row 0; mean over the 4 rows 0.104.
- Transfer: source "the fish sleeps", row "le" puts 0.907 on "poisson".

## Mental model

A translator with the source page pinned to the wall. For each word they're about to write, they reread their own draft so far (masked self-attention), then glance at the source page, looking at wherever the next word's meaning lives (cross-attention), think it through (FFN), and finally compare their idea against every word in their dictionary (logits = yEᵀ) to pick the closest.

## Misconceptions

- **"Cross-attention takes all of Q, K, V from the encoder."** Q is from the decoder; K and V are from the memory.
- **"Cross-attention needs a causal mask."** Only source padding is masked; the source is fully known.
- **"Position i predicts token i."** It predicts token i+1: the row for "chat" should say "dort".
- **"Cross-attention is always a clean word alignment."** This one head in this one layer is; other heads are far messier, and real models rarely look this tidy.
- **"The output layer is always a separate matrix."** Here (and in the 2017 paper, GPT-2) it's Eᵀ; many models use a separate one.

## Transfer and limits

**Transfer.** Scale cross-attention's contribution by s (the tweak). At s = 0 the decoder hears nothing from the source and answers "le poisson poisson poisson poisson" for every sentence: it's an unconditional language model. It needs s ≥ 0.8 to get all 7 right. Decoder-only models (GPT, episode 8) drop cross-attention entirely and put the "source" into the same sequence as the prompt.

**Limits.** The s sweep is an ablation of a trained model, not a model trained with weaker cross-attention. The clean alignment is a property of this tiny model's head 0, not a guarantee.

## What the picture simplifies

- **Actual model:** all numbers are from the trained 2-layer decoder, run with teacher forcing.
- **Simplified:** one head of one layer is shown for cross-attention; both heads and layers run.
- **Visual scaling:** logits below the plate are negative scores.

## In real systems

- **The 2017 Transformer:** 6 decoder layers, tied input/output embeddings (shared across source and target with a joint BPE vocabulary).
- **GPT-2:** a 50,257 × 768 output matrix (38,597,376 weights), tied to the embedding table.
- **T5, BART:** encoder–decoder like this one; cross-attention in every decoder layer.
- **PyTorch:** `nn.TransformerDecoderLayer` (self-attention, cross-attention over `memory`, FFN); tie with `out.weight = emb.weight`.

## Code

`python3 transformer-5-decoder.lab.py`. **Part 1** (NumPy) runs the decoder with teacher forcing, checks the cross-attention Q, K and weights against hand projections, one logit by hand, the target probabilities and loss, and the "fish" transfer. **Part 3** reimplements the decoder with a cross-attention volume s and translates all 7 sentences. **Part 2** (PyTorch) ties `nn.Linear` to `nn.Embedding`, checks `F.cross_entropy` against the hand loss, and runs the cross-attention head with SDPA.

## Active recall

1. Name the three sub-layers of a decoder layer, in order.
   <details><summary>Answer</summary>Masked self-attention, cross-attention, FFN, each with add & norm.</details>
2. In cross-attention, where do Q, K and V come from, and what is the weight matrix's shape?
   <details><summary>Answer</summary>Q from the decoder, K and V from the encoder memory; (L_tgt, L_src).</details>
3. What masks does each attention in the decoder use?
   <details><summary>Answer</summary>Self-attention: causal (plus target padding). Cross-attention: source padding only.</details>
4. Write the decoder's input and output for target "le chat dort".
   <details><summary>Answer</summary>Input: &lt;bos&gt; le chat dort. Output: le chat dort &lt;eos&gt;.</details>
5. What is weight tying, and what is the logit for word w at position i?
   <details><summary>Answer</summary>The output matrix is the embedding table transposed: logit_iw = y_i · E[w].</details>
6. Predict: in the row for "chat", which word should get the highest probability?
   <details><summary>Answer</summary>"dort", the next token.</details>
7. What happens with cross-attention turned off (s = 0)?
   <details><summary>Answer</summary>The decoder ignores the source and produces the same output for every sentence, here "le poisson poisson poisson poisson".</details>
8. Why does the decoder need cross-attention rather than just self-attention?
   <details><summary>Answer</summary>The source is a separate sequence (possibly a different length) produced by the encoder; cross-attention lets each target position read it.</details>
9. Compute the loss for a row whose target probability is 0.918.
   <details><summary>Answer</summary>−log 0.918 = 0.085.</details>

## Revision schedule

| When | Activity |
|---|---|
| Immediately | Draw the three sub-layers and label where Q, K, V come from in each attention. |
| Day 1 | Answer the recall questions; rewatch cross-attention if question 2 was shaky. |
| Day 3 | Run the lab; change s in Part 3 and find where each sentence starts translating. |
| Day 7 | Write `DecoderLayer(nn.Module)` from memory and check it against `nn.TransformerDecoderLayer`. |
| Day 14 | Connect to episode 6: generating one token at a time and training with cross-entropy. |

## Sources

- Vaswani, A. et al. (2017). Attention Is All You Need. NeurIPS. arXiv:1706.03762 (§ 3.1 decoder stack, § 3.2.3 applications of attention, § 3.4 tied embeddings).
- Press, O., Wolf, L. (2017). Using the Output Embedding to Improve Language Models. EACL. arXiv:1608.05859.
- Raffel, C. et al. (2020). Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer (T5). JMLR. arXiv:1910.10683.
- PyTorch documentation: `torch.nn.TransformerDecoderLayer`, `torch.nn.functional.cross_entropy`.
