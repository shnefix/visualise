# Generating and training: study notes

**Player:** `transformer-6-generating-and-training.html` · **Lab:** `python3 transformer-6-generating-and-training.lab.py` · **Cards:** import `transformer-6-generating-and-training.anki.txt` into Anki (File → Import) · **Series:** episode 6 of 8, plus the interactive lab (episode 9)

## Core idea

A Transformer is used in two different loops. **Generation** is autoregressive: start from &lt;bos&gt;, run the decoder, take one token from the last row's distribution (argmax for greedy, a draw for sampling), append it, and repeat until &lt;eos&gt;. **Training** is parallel: hand the decoder the whole shifted target (teacher forcing), and score every position at once with cross-entropy, −log p(true next token). The gradient at the logits is simply p − y, and backprop carries it to every parameter.

## Before you start

You need episode 5's decoder output (a softmax row per position) and gradient descent. The derivative of −log softmax is derived below; the player states the result.

## The central equation

$$\mathcal{L} = -\frac{1}{N}\sum_{i}\log p_{i,\,y_i},\qquad p_i=\mathrm{softmax}(z_i),\qquad \frac{\partial \mathcal{L}_i}{\partial z_i}=p_i-\mathbf{y}_i$$
$$\text{sampling: } w_{t+1}\sim\mathrm{softmax}(z_t/T)$$

**Meaning.** z_i are the logits at position i, y_i the true next token (and **y**_i its one-hot vector). The loss averages over all target positions. T is the temperature.

**Origin.** At generation time there is no answer to hand the decoder, so it must consume its own outputs one at a time. At training time the answer is known, so with the causal mask (episode 3) all positions can be trained in one pass.

**Derivation.**

1. *Greedy loop:* out = [&lt;bos&gt;]; repeat: logits = decoder(out, memory)[−1]; append argmax; stop at &lt;eos&gt; (or a maximum length). *Why stop at &lt;eos&gt;:* every training target ended with it, so the model learned when to stop.
2. *Temperature:* divide logits by T before the softmax. T &gt; 1 shrinks the gaps (flatter), T &lt; 1 widens them (sharper); T → 0 is greedy. (Episode 2's tweak: T is 1/c.)
3. *Training loss:* maximising the likelihood of the data is minimising Σ −log p(true token). Teacher forcing feeds the true prefix at every position.
4. **The hard step: the gradient at the logits.** log p_y = z_y − log Σ_k e^{z_k}. Differentiate with respect to z_j: ∂ log p_y / ∂z_j = [j = y] − e^{z_j}/Σ_k e^{z_k} = [j = y] − p_j. So ∂(−log p_y)/∂z_j = p_j − [j = y], i.e. p − **y**. *What it means:* the true word's logit goes up by (1 − p_y); every other word's goes down by its own probability.
5. *Backprop* carries p − **y** through Eᵀ, both decoder layers, cross-attention into the encoder and back to E: every one of the 1,108 parameters gets a gradient.

**Reconstruct it from:** "no answer at test time → loop on own outputs; answer known at train time → parallel teacher forcing → −log p → gradient p − y."

## Symbols

| Symbol | Meaning | Shape | In the example |
|---|---|---|---|
| z | logits | (B, L_tgt, V) | 4 × 13 |
| p | softmax(z) | (B, L_tgt, V) | p[2, dort] = 0.899 |
| y | target IDs (dec_out) | (B, L_tgt) | [8, 9, 11, 2] |
| T | temperature | scalar | 1 (greedy at T → 0) |
| ∂L/∂z | gradient at the logits | (B, L_tgt, V) | −0.101 on dort |

## Shapes

`F.cross_entropy` wants (N, V) logits and (N,) targets, so flatten: logits.reshape(−1, V), dec_out.reshape(−1). `ignore_index=PAD` drops padded target positions. Generation calls the decoder on (1, k, d) at step k and reads only the last row.

## Worked numbers

- Greedy: le 0.918, chat 0.892, dort 0.899, &lt;eos&gt; 0.896. Output "le chat dort".
- Cost without a cache: 1 + 2 + 3 + 4 = 10 position-passes for 4 new rows (episode 7).
- Temperature at step 2: T = 1 top 0.892; T = 2 top 0.463; T = 0.5 top 0.999.
- Sampling, seed 1, T = 1: "le &lt;pad&gt; dort poisson le". Label smoothing leaves every word about 1%, so 11% of the mass is outside the top word at each step. With 8 seeds at T = 1, 4 of 8 samples give "le chat dort".
- Training row "&lt;bos&gt; le chat" → dort (ID 11): p = 0.899, loss 0.106, gradient on dort −0.101. Mean over the 4 rows: 0.104.
- Before training: "poisson cat cat cat cat cat", 0 of 7 right, loss 3.83 (a uniform guess would be ln 13 = 2.56). By step 1000: 0.122. Final: 7 of 7.
- Transfer "the fish eats cat": le 0.92, poisson 0.91, mange 0.89, chat 0.89, &lt;eos&gt; 0.90.

## Mental model

Training is a teacher reading the answer aloud and stopping the student after every word to ask "what comes next?", all positions graded in one go. Generation is the exam: no teacher, the student writes a word, reads back what they wrote, writes the next. Temperature is how adventurous the student is when unsure.

## Misconceptions

- **"The decoder generates the whole sentence in one pass."** Only in training (teacher forcing). Generation is one token per decoder call.
- **"The loop stops after as many tokens as the source has."** It stops when the model emits &lt;eos&gt;, with a maximum length as a safety net.
- **"Higher temperature makes the model more creative and still accurate."** It flattens every row; at T = 2.5 none of 8 samples were right.
- **"A random model starts near ln V."** Ours started at 3.83, worse than uniform (2.56): random logits are confidently wrong.
- **"The gradient formula for softmax + cross-entropy is complicated."** It's p − y.
- **"Training loss near 0 is the goal."** With label smoothing it can't reach 0; the plain cross-entropy is what the curve shows.

## Transfer and limits

**Transfer.** The same p − y gradient appears in logistic regression and every softmax classifier: the Transformer's output layer is a classifier over the vocabulary, run at every position. The temperature tweak: low T acts like greedy (8 of 8 right at T = 0.3), high T is word salad (0 of 8 at T = 2.5).

**Limits.** Teacher forcing creates *exposure bias*: in training the model always sees a correct prefix, but at generation it sees its own mistakes, which can compound (the seed-1 sample shows one slip derailing the rest). Greedy decoding is not the most probable *sentence*; beam search keeps several prefixes, and top-k / top-p sampling cut the tail.

## What the picture simplifies

- **Actual model:** trained with AdamW for 6,000 steps on the 7 pairs (label smoothing 0.1), then every weight rounded to one decimal. Every probability shown is from those rounded weights.
- **Simplified:** the curve shows the plain cross-entropy every 10 steps up to step 1000.
- **Visual scaling:** loss pillars share one height scale.

## In real systems

- **The 2017 Transformer:** label smoothing 0.1, beam search (size 4) for translation.
- **LLMs:** sampling with temperature plus top-p (nucleus) or top-k; greedy for deterministic tasks.
- **PyTorch:** `F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1), ignore_index=PAD, label_smoothing=0.1)`; `torch.multinomial(p, 1)` to sample.

## Code

`python3 transformer-6-generating-and-training.lab.py`. **Part 1** (NumPy) runs the greedy loop, the temperature table, seeded sampling with a port of the player's own generator (so seed 1 reproduces exactly), the loss and p − y gradient, the untrained model, the parameter count and the "fish eats cat" transfer; it also recomputes the initial and final cross-entropy from the stored weights. **Part 2** (PyTorch) checks autograd on `F.cross_entropy` against p − y, label smoothing's target distribution, and `ignore_index`.

## Active recall

1. Write the greedy generation loop.
   <details><summary>Answer</summary>out = [BOS]; loop: logits = decoder(out, memory)[−1]; nxt = argmax; append; break if nxt == EOS.</details>
2. Derive ∂(−log softmax(z)_y)/∂z.
   <details><summary>Answer</summary>−log p_y = −z_y + log Σ e^{z_k}; derivative p_j − [j = y], i.e. p − one-hot(y).</details>
3. For p(dort) = 0.899, what is the loss and the gradient on dort's logit?
   <details><summary>Answer</summary>Loss −log 0.899 = 0.106; gradient 0.899 − 1 = −0.101, so its logit goes up.</details>
4. What does temperature do to the softmax?
   <details><summary>Answer</summary>softmax(z/T): T &gt; 1 flattens, T &lt; 1 sharpens, T → 0 becomes argmax.</details>
5. Why can training process all positions at once but generation can't?
   <details><summary>Answer</summary>Training knows the whole target and the causal mask keeps each position honest; generation must produce token t before it can read it.</details>
6. How many decoder position-passes does naive generation of 4 tokens cost?
   <details><summary>Answer</summary>1 + 2 + 3 + 4 = 10; the KV cache reduces it to 4.</details>
7. What is exposure bias?
   <details><summary>Answer</summary>Training always conditions on correct prefixes; generation conditions on the model's own outputs, so early mistakes compound.</details>
8. Why can a randomly initialised model have loss above ln V?
   <details><summary>Answer</summary>Its logits aren't uniform; random confident wrong guesses cost more than a uniform guess.</details>
9. What do `ignore_index` and `label_smoothing` do in F.cross_entropy?
   <details><summary>Answer</summary>ignore_index skips padded targets; label_smoothing trains towards (1 − ε) on the true word plus ε/V spread over all words.</details>

## Revision schedule

| When | Activity |
|---|---|
| Immediately | Derive p − y on paper and write the greedy loop. |
| Day 1 | Answer the recall questions; rewatch the sampling chapter if question 4 was shaky. |
| Day 3 | Run the lab; change the seeds and T in Part 1 and count correct samples. |
| Day 7 | Write a PyTorch training step for a seq2seq Transformer with padding and label smoothing from memory. |
| Day 14 | Connect to episode 7: why the generation loop's repeated work can be cached. |

## Sources

- Vaswani, A. et al. (2017). Attention Is All You Need. NeurIPS. arXiv:1706.03762 (§ 5.4 label smoothing, § 6.1 beam search).
- Szegedy, C. et al. (2016). Rethinking the Inception Architecture for Computer Vision. CVPR. arXiv:1512.00567 (label smoothing).
- Holtzman, A. et al. (2020). The Curious Case of Neural Text Degeneration. ICLR. arXiv:1904.09751 (nucleus sampling).
- Bengio, S. et al. (2015). Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks. NeurIPS. arXiv:1506.03099 (exposure bias).
- Loshchilov, I., Hutter, F. (2019). Decoupled Weight Decay Regularization (AdamW). ICLR. arXiv:1711.05101.
- PyTorch documentation: `torch.nn.functional.cross_entropy`.
