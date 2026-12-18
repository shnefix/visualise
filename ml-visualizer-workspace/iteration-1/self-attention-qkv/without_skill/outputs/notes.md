# Notes: self-attention walkthrough (baseline, no skill)

## What I built
`self-attention.html`: a single self-contained page (no external dependencies, works offline) that runs a real, tiny single attention head (d_model = 4, d_k = 3) on "the cat sat on the mat" and walks through it in 8 steps:
0 big picture and the formula, 1 embeddings X, 2 Q/K/V projections (tabbed), 3 scores QKᵀ, 4 scaling by √d_k plus a slider demo (d_k = 2…1024) of how unscaled softmax becomes near one-hot, 5 row-wise softmax worked out (e^s, Σ, divide) plus an arc diagram, 6 output = A·V with per-token contributions, 7 recap of shapes, multi-head and residual notes.

Interactions: click a word to follow it as the query; hover any result cell to highlight the input row/column and see the dot product written out; type your own sentence (up to 8 words; unknown words get a deterministic hashed embedding); new random weights / reset; toggle positional encoding (shows why the two "the" rows are identical without it); toggle a causal mask (−∞ before softmax, matrix becomes lower-triangular). Arrow keys step through. Light/dark via prefers-color-scheme.

## Verified, and how
- Recomputed the default attention matrix independently in numpy: identical to the page's values to 2 d.p. (e.g. cat→sat 0.45, sat→mat 0.46, mat→sat 0.46).
- In the browser: every attention row sums to 1; with causal mask on, all entries above the diagonal are exactly 0; with positional encoding on, repeated words get different rows; custom sentence with punctuation, random weights and both toggles on runs with no console errors across all 8 steps.
- Screenshots of steps 2, 3, 4, 5 and 6 at desktop width; fixed the self-attention loop overlapping labels in the arc diagram (now a dot, with percentages under each word).
- Phone width (375px): no page-level horizontal scroll on any step; wide matrices scroll inside their own box. Screenshots in scratch/.

## Unsure about / limitations
- Weights are hand-picked (and embeddings hand-designed with "noun/verb/place/function-word" meanings) so the pattern is readable. The page says this explicitly; real learned heads are messier and the dims are not interpretable.
- The √d_k demo uses i.i.d. unit Gaussian q, k, which is the standard justification, but real activations are not i.i.d.
- Dark mode was not visually checked (only light). Matrices are dense on phones; usable but best on a laptop.
- No multi-head or W_O computation is shown, only described in the recap.
