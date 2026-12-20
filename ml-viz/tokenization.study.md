# Tokenization: study notes

**Player:** `tokenization.html` · **Lab:** `python3 tokenization.lab.py` · **Cards:** import `tokenization.anki.txt` into Anki (File → Import)

## Core idea

A language model never sees letters. Before text reaches it, a tokenizer turns the text into a list of integers, and each integer later selects one row of the embedding table. Modern tokenizers (GPT-2, Llama, Qwen) use **byte-level byte-pair encoding**: start from the raw UTF-8 bytes, so nothing is ever "unknown", then glue neighbouring pieces together using a ranked list of merges learned from a large corpus. Common words end up as one token, rare words as a few pieces, and the result sits between a word table (which can't handle unseen words) and raw bytes (which make every text very long).

## Before you start

Nothing beyond the player. One fact worth having in mind: text is stored as **bytes** (UTF-8). ASCII characters are one byte each; characters like the em dash "—" are three, which is why the paragraph has 301 characters but 305 bytes.

## The central equation

Tokenization has no hard equation. The heart of it is one rule, applied to each chunk until nothing changes:

$$ \text{merge}\ \underset{(a,b)\ \text{neighbours}}{\arg\min}\ \text{rank}(a,b) \quad\text{until no neighbouring pair is in the list} $$

and one bookkeeping fact for byte-level BPE vocabularies built this way:

$$ \text{ID}(\text{merged token}) = 256 + \text{rank} \qquad \text{ID}(\text{single byte}) \in \{0,\dots,255\} $$

- **Meaning.** `rank(a, b)` is the position of the merge "a + b" in the tokenizer's merge list; a lower rank was learned earlier.
- **Origin.** Training builds the list greedily: count every neighbouring pair in a big corpus, merge the most frequent pair everywhere, add it to the list, repeat. So rank order is (roughly) frequency order.
- **Why the lowest rank first.** Encoding must replay training. Applying merges in the order they were learned reproduces the pieces training would have made, so the same word always gets the same tokens.
- **The hard step.** Merging is not left to right. In " Ishmael" the first merge is e + l, at the *end* of the word, because rank 45 beats every other pair present.
- **Parameter.** The only knob is how many merges the list holds (the vocabulary size). Fewer merges → longer sequences of smaller pieces.

Reconstruction prompt: *bytes first → cut at spaces/punctuation → repeatedly merge the lowest-ranked neighbouring pair → look up each piece's ID.*

## Symbols

| Symbol | Meaning | Shape | In the example |
|---|---|---|---|
| Ġ (drawn ␣) | the printable stand-in for the space byte | one character | ␣me, ␣Ish |
| rank(a, b) | position of merge a + b in the list | integer | e + l → 45 |
| K | merge budget: only ranks below K may fire | integer | the sentence needs 56349 |
| ID | row of the vocabulary | integer | ␣Ish → 56604 |

## Shapes

Scalars and lists only. The output is a list of `n_tokens` integers; inside the model it becomes an `(n_tokens, d_model)` matrix by looking up rows of the embedding table.

## Worked numbers

All from `tokenization.lab.py`:

1. **Cut.** "Call me Ishmael." (16 bytes) → `Call`, `␣me`, `␣Ishmael`, `.` The space stays at the front of the next word.
2. **Merge " Ishmael".** Starting from 8 bytes, the lowest-ranked pair merges each time: e + l (45), ␣ + I (102), s + h (671), m + a (1472), ␣I + sh (56348). Then no neighbouring pair is in the list, so it stops at `␣Ish | ma | el`.
3. **The other chunks** merge all the way: `Call`, `␣me`; `.` is a single byte.
4. **IDs.** [7220, 752, 56604, 1728, 301, 13]. Check: ␣Ish = 256 + 56348 = 56604; `.` is byte 13.
5. **The paragraph.** 301 characters (305 bytes) → 69 tokens, 4.4 characters per token.
6. **The budget.** With the first 0 / 100 / 1000 merges the sentence is 16 / 13 / 9 tokens; it reaches 6 with the first 56349.
7. **Characters vs bytes.** "—" is 1 character but 3 UTF-8 bytes (226 128 148), which is why the paragraph has 301 characters and 305 bytes.
8. **Every candidate, round 1 of " Ishmael".** ␣+I 102, I+s 3616, s+h 671, h+m 34045, m+a 1472, a+e 5662, e+l 45. argmin → (e, l). After it, a + el (5635) appears as a new candidate.
9. **Training (toy, this paragraph only).** Round 1's most frequent pair is ␣ + a, 7 times (tied with i + n; the first seen wins). The first toy merges are ␣+a, i+n, t+h, ␣+m: a different list from Qwen's, because the corpus is different.
10. **Transfer.** " Queequeg" → ␣Que | e | que | g, 4 tokens [9418, 68, 591, 70]. **Check.** Without the ␣I + sh merge, " Ishmael" → ␣I | sh | ma | el, 4 tokens [358, 927, 1728, 301].
11. **IDs vs embeddings.** Each ID selects one row of Qwen2.5-0.5B's embedding table, 896 learned numbers. "Some" and " Some" are different rows, yet their cosine similarity is 0.90.

## Mental model

A tokenizer is a **compression dictionary replayed in order**. Bytes are the alphabet, merges are learned abbreviations ranked by how common they were, and the token ID is just where the abbreviation sits in the dictionary. Frequent text compresses into few tokens; rare text falls back toward bytes, but never fails.

Where the analogy breaks: a compression dictionary is decoded back to text, but the model never decodes token IDs. Each ID only selects a learned vector, and everything the model knows about a token lives in that vector, not in the ID. Keep two phases apart: **training** builds the list once by counting pairs; **inference** only looks up ranks, never counts.

## Misconceptions

- **"One token = one word."** "Call me Ishmael." is 3 words but 6 tokens; the paragraph is 69 tokens. Rare words split, punctuation stands alone.
- **"Unknown words become [UNK]."** Not in byte-level BPE: every byte has an ID, so the worst case is many small pieces (the predict beat in chapter 3).
- **"BPE merges left to right."** It merges by rank; e + l fused first in " Ishmael".
- **"Some and  Some are the same token."** 8373 vs 4329: the leading space is part of the token.
- **"Token IDs are arbitrary labels."** In this kind of vocabulary they encode learning order: 256 + rank.
- **"The tokenizer counts pairs when it reads my text."** Counting happens once, at training time. At inference it only looks up ranks in the frozen list.
- **"The token ID is what the model understands."** The ID is an address. Meaning lives in the embedding row it selects, which is learned with the model.
- **"A byte is a character."** Only for ASCII. "—" is 3 bytes, so byte-level pieces can split a character.

## Transfer and limits

- **Numbers.** Qwen's cutting rule splits digits one by one: "in 1851." is 7 tokens. GPT-2's tokenizer does *not* do this (it can make multi-digit tokens), so arithmetic behaves differently across models.
- **No leading space.** "Ishmael" at the start of a text is 4 tokens (`I | sh | ma | el`), not 3: the space changes which merges apply.
- **Limit: spelling.** The model receives three IDs for ␣Ishmael and never the letters, so "how many e's?" must be inferred from what it learned about those tokens.
- **Assumptions.** Everything here is one specific tokenizer (Qwen2.5). Other tokenizers use other cutting rules, vocabulary sizes and merge lists; the algorithm is the same, the numbers are not.

## What the picture simplifies

- Tiles show the printable stand-in for each byte (Ġ for space), which is exactly what the real tokenizer stores; the em dash is 3 such bytes.
- The page embeds only the 375 merges that can fire on this paragraph, not all 151,387; the lab shows the results are identical with the full table.
- The vocabulary ribbon is drawn linearly; its last 22 rows are special tokens (chat markers), not merges.
- The word-table attempt is hypothetical: no real word table is shown, only the failure mode.

## In real systems

- **Context windows and prices are in tokens.** About 4.4 characters per token here for English prose; other languages and code often need more tokens per character.
- **The tokenizer is fixed with the model.** The embedding table has a row per ID, so changing the tokenizer means retraining or adapting the model.
- **Odd failures trace back to tokens:** spelling, digit arithmetic, and the different treatment of a word with or without a leading space.

## Code

- `python3 tokenization.lab.py`: part 1 implements byte mapping, cutting and BPE from scratch; part 2 checks every ID against the real Qwen2.5 tokenizer when it's installed; part 3 runs the merge budget and the transfer cases.
- The code panel (C) in the player shows each scene's lines.

## Active recall

1. Why can't byte-level BPE produce an unknown token?
   <details><summary>Answer</summary>Every text is bytes, and all 256 bytes are in the vocabulary. Merging can only combine pieces, so the worst case is single bytes.</details>
2. State the merge rule from memory.
   <details><summary>Answer</summary>Among all neighbouring pairs in the chunk, merge the one with the lowest rank in the merge list; repeat until no neighbouring pair is in the list.</details>
3. Why the lowest rank, not left to right?
   <details><summary>Answer</summary>Encoding replays training order; rank is the order merges were learned, so this reproduces training's pieces and is deterministic.</details>
4. Compute: ␣Ish has merge rank 56348. What is its ID?
   <details><summary>Answer</summary>256 + 56348 = 56604.</details>
5. Predict: "Some" at the start of a text and " Some" mid-sentence, same ID?
   <details><summary>Answer</summary>No: 8373 vs 4329. The space is part of the token.</details>
6. What happens to the sentence's token count as the merge budget shrinks to 0?
   <details><summary>Answer</summary>It grows to the byte count, 16.</details>
7. Transfer: how does this tokenizer split a year, and why might that matter?
   <details><summary>Answer</summary>One token per digit; arithmetic then works digit by digit, unlike tokenizers that keep multi-digit chunks.</details>
8. Limit: why is counting letters hard for a language model?
   <details><summary>Answer</summary>It receives token IDs (e.g. 56604, 1728, 301), not letters; spelling must be learned indirectly.</details>
9. Connect: why are API prices quoted per token rather than per word?
   <details><summary>Answer</summary>Compute and context are spent per token; words vary from one to many tokens.</details>
10. Reconstruct: write the BPE training loop and the inference loop side by side. What does each one compute?
   <details><summary>Answer</summary>Training: count all neighbouring pairs in the corpus, append the most frequent to the list, merge it everywhere, repeat. Inference: for one chunk, find the neighbouring pair with the lowest rank in the list, merge it, repeat until no pair is in the list.</details>
11. Run it by hand: if the list lost the ␣I + sh merge, what would " Ishmael" become, and why not [UNK]?
   <details><summary>Answer</summary>␣I | sh | ma | el. The earlier merges (el, ␣I, sh, ma) still fire; then no candidate is in the list. Bytes always exist, so nothing becomes unknown.</details>
12. Distinguish: what does token ID 4329 tell the model, and where does its meaning come from?
   <details><summary>Answer</summary>Only which row to select. The meaning is the learned 896-number row of the embedding table (" Some" and "Some" have different rows but similar vectors, cosine 0.90).</details>

## Revision schedule

| When | Activity |
|---|---|
| Immediately | Run the lab; change `SENT` to your own sentence and predict its pieces first |
| Day 1 | Cards; redo question 2 and 4 on paper |
| Day 3 | Replay chapters 3–4 with sound off and narrate the merges yourself |
| Day 7 | Tokenize a line of code and a sentence in another language; compare chars per token |
| Day 14 | Explain to someone why "Ishmael" and " Ishmael" tokenize differently |

## Sources

- Sennrich, Haddow and Birch (2016), *Neural Machine Translation of Rare Words with Subword Units*, ACL: BPE for subword tokenization.
- Radford et al. (2019), *Language Models are Unsupervised Multitask Learners* (GPT-2): byte-level BPE.
- The Qwen2.5 tokenizer (`Qwen/Qwen2.5-0.5B-Instruct`, `tokenizer.json`) on Hugging Face: the merge list and cutting rule used here.
- Herman Melville, *Moby-Dick; or, The Whale* (1851), chapter 1, public domain.
