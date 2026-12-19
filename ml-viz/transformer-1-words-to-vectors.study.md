# Words to vectors: study notes

**Player:** `transformer-1-words-to-vectors.html` · **Lab:** `python3 transformer-1-words-to-vectors.lab.py` · **Cards:** import `transformer-1-words-to-vectors.anki.txt` into Anki (File → Import) · **Series:** episode 1 of 8, plus the interactive lab (episode 9)

## Core idea

A Transformer only does arithmetic, so text has to become a block of numbers first. Three steps do it. A **tokenizer** splits the text and maps each piece to an integer ID. An **embedding table** E turns each ID into a short learned vector, which is just a row lookup. A **position vector** is added to each row, because attention, the next step, treats its input as a set and would otherwise never know word order. The result is X, shape (L, d_model): one row per token. Every later episode starts from X.

## Before you start

The player assumes almost nothing. It builds what it needs as it goes: a **vector** (an ordered list of numbers, drawn as the one-hot column) and its **components and dimensions** (drawn as bars on a zero line) are two short bridge beats placed right before they are used. Vector distance is computed on screen, slot by slot. Sine and cosine first appear as a clock hand (height = sin, sideways = cos), then as waves, before the formula appears. You'll get more from the matrix view of the lookup (one-hot · E) if a matrix–vector product is familiar; if not, the player shows it as "each row times its slot, then add the rows".

## The central equation

$$X = E[\text{ids}]\cdot\sqrt{d_{\text{model}}} + PE,\qquad PE_{pos,2i}=\sin\frac{pos}{10000^{2i/d}},\quad PE_{pos,2i+1}=\cos\frac{pos}{10000^{2i/d}}$$

**Meaning.** E is a V × d_model table (here 13 × 4). E[ids] copies one row per token. Multiplying by √d_model = 2 is a detail from the paper. PE adds a fixed vector that depends only on the slot.

**Origin.** Two naive encodings fail. *Raw IDs* (cat = 4, fish = 5) invent a distance that means nothing: shuffle the vocabulary and every "distance" changes. *One-hot rows* fix that (every pair is exactly √2 = 1.41 apart) but carry no similarity and are as wide as the vocabulary.

**Derivation.**

1. Start from one-hot: token t is the row vector e_t with a 1 in column t. *Why:* it is the only encoding that says nothing beyond "which token".
2. Multiply by a learned matrix E (V × d): e_t E = E[t], the t-th row. *Why:* every other row of E is multiplied by 0. So the "linear layer on a one-hot" is a lookup, and `nn.Embedding` implements it as one.
3. **The hard step: order.** Self-attention compares rows with each other and never reads the row index. Permute the input rows with a permutation matrix Π and attention, add & norm and the FFN all give Π·output (each is row-wise or permutation-equivariant). So without extra information, "the cat eats fish" and "the fish eats cat" produce the same rows for each word, just reordered. The lab asserts this exactly.
4. Break the symmetry by adding a vector that depends on the position: x_pos = E[t]·√d + PE(pos). Now the same word at a different slot is a different input.
5. Why sines: think of each pair of dimensions as a clock hand turning a fixed angle per slot; its tip's (sin, cos) stays in [−1, 1], unlike the raw slot number. One hand repeats (slot 44 ≈ slot 0 on the fast hand), so slower hands are added. Formally, each pair of dimensions is one wave of frequency 1/10000^{2i/d}, so slots are distinguished at many scales, and PE(pos + k) is a fixed rotation of PE(pos) in each pair. The paper hoped that would make relative offsets easy to learn.

**Reconstruct it from:** "IDs are labels → one-hot is honest → one-hot times E is a lookup → attention ignores order → add a position vector."

## Symbols

| Symbol | Meaning | Shape | In the example |
|---|---|---|---|
| ids | token IDs | (B, L) | [3, 4, 6] for "the cat sleeps" |
| V | vocabulary size | scalar | 13 (with &lt;pad&gt; = 0, &lt;bos&gt; = 1, &lt;eos&gt; = 2) |
| d_model | width of every token vector | scalar | 4 |
| E | embedding table, learned | (V, d_model) | row 4 (cat) = (0.1, 0.1, 0.0, −0.5) |
| PE | position vectors, fixed | (L, d_model) | PE(1) = (0.84, 0.54, 0.01, 1.00) |
| X | encoder input | (B, L, d_model) | X[cat] = (1.04, 0.74, 0.01, 0.00) |

## Shapes

ids (B, L) → E[ids] (B, L, d_model) → + PE (L, d_model), broadcast over the batch → X (B, L, d_model). Here B = 1, L = 3, d_model = 4, so X is 3 × 4. Padding keeps every row of a batch the same length; the padding mask (episode 3) stops anything from attending to &lt;pad&gt;.

## Worked numbers

- Tokens: "The cat sleeps" → lowercase, drop the full stop, split → the, cat, sleeps → IDs 3, 4, 6.
- IDs are list positions: reorder the vocabulary in the player and cat becomes 9, fish 3. The words don't change.
- One-hot distance between any two tokens: √2 = 1.41.
- E[cat] = (0.1, 0.1, 0.0, −0.5) after training; at initialisation it was (0.2, 0.7, −0.4, −1.2). Times √4 = 2 gives (0.2, 0.2, 0.0, −1.0).
- Same row in two sentences, different encoder outputs (the contextual preview): cat is (−1.24, 1.07, 0.12, 0.05) in "the cat sleeps" and (−0.42, 1.35, 0.06, −0.70) in "the cat eats".
- PE at slots 0, 2, 3: (0.00, 1.00, 0.00, 1.00), (0.91, −0.42, 0.02, 1.00), (0.14, −0.99, 0.03, 1.00). The slow pair's divisor is 10000^(2/4) = 100.
- PE at slot 1: (sin 1, cos 1, sin 0.01, cos 0.01) = (0.84, 0.54, 0.01, 1.00).
- X[cat] = (0.2 + 0.84, 0.2 + 0.54, 0.0 + 0.01, −1.0 + 1.00) = (1.04, 0.74, 0.01, 0.00).
- No positions: "cat" leaves the trained encoder as (−1.26, 0.95, 0.28, −0.15) in both "the cat eats fish" and "the fish eats cat".
- With positions: (−0.5, 1.4, 0.1, −0.7) versus (1.3, −0.3, −0.2, −0.1), largest difference 1.83, and the translations differ correctly.
- Fading the positions (α·PE): below α = 0.65 no sentence is right; from α = 0.85 all 7 are.

## Mental model

A token's ID is a locker number; the embedding row is what's inside the locker, learned during training. The position vector is a name tag saying which seat the token sits in. Attention will later let every token look at every other, but it only sees lockers' contents and name tags, never the seating plan, so the name tag is the only way order gets in.

## Misconceptions

- **"Token IDs carry meaning."** They're arbitrary labels; only the embedding rows are learned.
- **"An embedding is computed by a neural network from the word."** It's a row lookup in a trained table. Context comes later, from attention.
- **"The embedding of cat depends on the sentence."** Not at this stage. Swap "sleeps" for "eats" and E[cat] doesn't change by a digit.
- **"Attention knows word order."** Without position information the encoder is permutation-equivariant (the no-position test above).
- **"The position vector belongs to the word."** It belongs to the slot. Move cat from slot 1 to slot 3 and its embedding row stays the same while the position vector it receives changes.
- **"Adding the position overwrites the token information."** Addition sums the two numbers in each dimension; both contributions are inside the total (dimension 4 of cat: −1.00 + 1.00 = 0.00 is a coincidence of this example, not an erasure).
- **"Each column of E means something (animal, verb…)."** Nobody assigns meanings to columns; they're learned parameters, and only their combined effect is constrained by training.
- **"Positional encodings are learned in every Transformer."** The 2017 model used fixed sinusoids; BERT and GPT-2 learn them; many LLMs use RoPE (episode 8).

## Transfer and limits

**Transfer.** Apply the bag-of-words argument to any set model: a sum or mean over rows (like a simple sentence embedding by averaging word vectors) is order-blind too, for the same reason.

**Limits.** Fading α is an ablation on a model trained with α = 1, not a model trained without positions. Sinusoids are defined for any length, but a model rarely generalises to lengths far beyond training. That weakness motivated relative schemes like RoPE and ALiBi (episode 8).

## What the picture simplifies

- **Actual model:** every number is from the trained 1,108-parameter model.
- **Simplified:** a whitespace tokenizer and 13 words. Real tokenizers (BPE, WordPiece) learn subword pieces.
- **Visual encoding:** numbers are cells (blue positive, red negative, stronger colour for larger magnitude) and component bars on a zero line; the clock hands turn by their true angles (1 and 1/100 radian per slot); the waves are drawn for slots 0–12 at true values. The GPT-2 width bar is explicitly not to scale.
- **Illustrative, not real:** the "sleepwalking" → sleep | walk | ing split is an illustration of subword tokenization, not the output of any particular tokenizer.
- **√d_model scaling:** the paper states it without a reason. The player gives the common reading (keeps token values from being small next to the ±1 position values) and labels it as such.
- **Contextual preview:** the encoder in chapter 6 is a box on purpose; episodes 2–4 open it.

## Deferred to later episodes

- How BPE/WordPiece choose their pieces (only the idea of subword tokens is shown here).
- What the reserved tokens &lt;pad&gt;, &lt;bos&gt;, &lt;eos&gt; do (padding masks in episode 3, start/end in episode 5).
- Attention, the mechanism that makes representations contextual (episode 2).
- How training updates E (gradient descent, episode 6).
- Learned position vectors, RoPE and ALiBi (episode 8). They were removed from the player because they can't be shown properly in this episode.

## In real systems

- **GPT-2:** a 50,257 × 768 table, about 38.6 million numbers (here 52), with learned position vectors. The first step is the same lookup.
- **Tied embeddings:** the same E is reused for the output layer (logits = y Eᵀ, episode 5), as in the 2017 paper and GPT-2.
- **PyTorch:** `nn.Embedding(V, d)`; input LongTensor (B, L), output (B, L, d).

## Code

`python3 transformer-1-words-to-vectors.lab.py`. **Part 1** (NumPy) reproduces the IDs, one-hot distance, lookup, the initial vs trained row, the contextual preview, scaling, PE for slots 0–3, X and the permutation test. **Part 2** checks `nn.Embedding` and `one_hot @ E` against the table. **Part 3** sweeps α over 0, 0.05, …, 1 and finds the thresholds.

## Active recall

1. Why are raw token IDs a bad input?
   <details><summary>Answer</summary>They impose an order and distance (4 is "closer" to 5 than to 6) that mean nothing; reorder the vocabulary and all distances change.</details>
2. Show that one-hot(t) · E equals E[t].
   <details><summary>Answer</summary>The product is Σ_j onehot_j E[j]; every term is 0 except j = t, so it's row t.</details>
3. What is the shape of X for a batch of 8 sentences padded to 10 tokens with d_model = 512?
   <details><summary>Answer</summary>(8, 10, 512).</details>
4. Why does the encoder need position information at all?
   <details><summary>Answer</summary>Attention, add & norm and the FFN are permutation-equivariant: permuting input rows just permutes output rows, so order is invisible.</details>
5. Compute PE(1) for d = 4.
   <details><summary>Answer</summary>(sin 1, cos 1, sin(1/100), cos(1/100)) = (0.84, 0.54, 0.01, 1.00).</details>
6. Predict: does E[cat] change between "the cat sleeps" and "the cat eats"?
   <details><summary>Answer</summary>No. The embedding knows the token, not the sentence; context arrives through attention.</details>
7. Transfer: is the mean of word vectors a good sentence representation for "dog bites man" vs "man bites dog"?
   <details><summary>Answer</summary>No: the mean is order-blind, so both get the same vector.</details>
8. Name two alternatives to sinusoidal positions and one trade-off.
   <details><summary>Answer</summary>Learned absolute position vectors (simple, but limited to the trained length) and RoPE (relative, rotates q and k; no extra vector added).</details>

## Revision schedule

| When | Activity |
|---|---|
| Immediately | Write X = E[ids]·√d + PE from memory and compute X[cat] by hand. |
| Day 1 | Answer the recall questions; rewatch the "order" chapter if question 4 was shaky. |
| Day 3 | Run the lab; change the vocabulary order and confirm the model's output is unchanged once E's rows are permuted too. |
| Day 7 | Explain to someone why "cat" is identical in both sentences without positions. |
| Day 14 | Connect to episode 8: how RoPE puts positions into q and k instead of X. |

## Sources

- Vaswani, A. et al. (2017). Attention Is All You Need. NeurIPS. arXiv:1706.03762 (§ 3.4 embeddings, § 3.5 positional encoding).
- Sennrich, R., Haddow, B., Birch, A. (2016). Neural Machine Translation of Rare Words with Subword Units. ACL. arXiv:1508.07909.
- Radford, A. et al. (2019). Language Models are Unsupervised Multitask Learners (GPT-2). OpenAI technical report.
- Press, O., Wolf, L. (2017). Using the Output Embedding to Improve Language Models. EACL. arXiv:1608.05859.
- PyTorch documentation: `torch.nn.Embedding`.
