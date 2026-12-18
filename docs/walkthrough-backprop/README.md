# Walkthrough: "Help me understand backpropagation"

How the improved `ml-explainer` skill handles one request, from the prerequisite assessment to revision material. Everything in this folder except the player itself was produced and checked:

| File | Status |
|---|---|
| `README.md` (this file) | the plan sheet the skill writes before any code (`learning-method.md` § 2) |
| [`backprop.lab.py`](backprop.lab.py) | **runs**: NumPy from scratch plus PyTorch, 54 CHECK lines, every hand gradient asserted against finite differences and autograd |
| [`backprop.study.md`](backprop.study.md) | **checked**: every section present, every decimal backed by the lab (`companion.mjs`: 0 errors) |
| [`backprop.anki.txt`](backprop.anki.txt) | **checked**: 11 cards, Anki headers, MathJax delimiters |
| `backprop.html` (the player) | **not built in this walkthrough.** Building and verifying a 3D player takes its own session (`SKILL.md` steps 3–5). The beat script below is what it would play |

Re-check everything:

```bash
python3 docs/walkthrough-backprop/backprop.lab.py
node .claude/skills/ml-explainer/scripts/companion.mjs docs/walkthrough-backprop/backprop
```

---

## 1. Plan sheet

```
Phenomenon:      one input flows forward through a 2-2-1 network; then the loss's sensitivity flows BACKWARD
                 along the same edges, multiplied by each node's local slope and summed where paths meet, so ONE
                 backward pass yields all nine gradients.
Question:        "This network is wrong by 0.563. Which of its 9 weights should change, and by how much?"
Running example: x = (1.0, 0.5), y = 1.0; W1 = [[0.6, -0.4], [0.3, 0.8]], b1 = (0.1, -0.1); w2 = (0.9, -0.5), b2 = 0.2;
                 sigmoid hidden layer, linear output, L = ½(ŷ − y)². Forward: ŷ = 0.437, L = 0.158.
Naive attempt:   nudge each weight and re-run (finite differences): 18 forward passes for 9 weights; it works,
                 but a million-parameter net needs two million passes per step.
Topic type:      neural networks
Representation:  3D. Layers in space (structure carries meaning); edge thickness = |weight|; during the backward pass
                 the edges carry light whose brightness and colour = the δ flowing through them. Not 2D: the forward
                 vs. backward direction and the "paths meeting" read far better as depth.
Hero:            the network itself, lit by the backward signal.
```

## 2. Prerequisite assessment (`prerequisites.md`)

| Prerequisite | Profile says | Critical? | Rung | Why |
|---|---|---|---|---|
| Derivative as slope | probably fine | yes | 0: assume | basic calculus; the gradient-descent explainer already showed slopes as slices |
| Partial derivatives, gradient | covered | yes | 0: pointer | `ml-viz/v2/gradient-descent.html` exists: "same slices as the gradient-descent explainer" |
| **Chain rule (one path)** | likely trouble | **yes** | **2: bridge beat** | the whole mechanism; shown on the network's own first path, with the 0.01 nudge followed link by link |
| **Multivariable chain rule (sum over paths)** | likely trouble | **yes** | **2: bridge beat** | the source of the transpose; shown where x₀'s two paths meet (−0.071 + 0.019 = −0.052) |
| Sigmoid and its derivative | fine to state | moderately | 1: inline clause | "its slope is h(1 − h), largest (0.25) at the middle" in the caption + tooltip |
| Matrix shapes, outer products | weaker | for the derivation, not for seeing it | 3: notes | the Shapes table in the study notes; the PyTorch lab asserts them |
| Python, NumPy, `nn.Linear` | assumed | – | 0 | never explained |

**Bridge budget:** 2 of 3. **Delivery line:** "Chain rule: two bridge beats on the network itself; partial derivatives: pointer to the gradient-descent explainer; matrix shapes: in the study notes."

If the user says *"my calculus is rusty"* (eval `backprop-weak-calculus`), the chain rule stays on rung 2 but its bridge gets one more beat (3 of 3), and the notes' *Before you start* adds the nudge table. If they say *"I know the chain rule, show me the matrix form"*, the bridges drop to rung 1, and the vectorised δ recursion with shapes moves into the player as derive beats.

## 3. Maths plan (`mathematical-reasoning.md`)

**Central equations (full treatment):** δ_l = (W_{l+1}ᵀ δ_{l+1}) ⊙ σ′(z_l) and ∂L/∂W_l = δ_l a_{l−1}ᵀ. **Supporting:** the sigmoid derivative and the ½ in the loss (one line each).

**The derivation's spine in the player, one picture per step:**
1. Output error δ₂ = ŷ − y lights up the output node (−0.563).
2. Output weight gradient = δ₂ × h_j: the edge glows by the product (−0.350, −0.363).
3. Back through an edge: δ₂ × w2_j arrives at h_j (−0.506, +0.281; the sign flip is visible).
4. Through the node: × σ′(z) shrinks it (0.235, 0.229) → δ1 = (−0.119, 0.064).
5. Into the first layer: δ1_j × x_k fills the 2×2 grid of W1 gradients.
6. Morph: the edge labels fly into δ_l = (Wᵀδ) ⊙ σ′(z), with the colours kept.

**The full argument** (each step's rule, the hard step = the sum over k giving the transpose) is in the study notes.

## 4. Beat script outline (26 beats; `role` in brackets)

| Ch | Beat | On screen | Numbers (all from the lab) |
|---|---|---|---|
| 1 Question | 0 | title | |
| | 1 | the 2-2-1 network fills the stage; the input lights it, values flow forward | z1 = (0.500, 0.600), h = (0.622, 0.646) |
| | 2 | ŷ arrives; the miss to the target is a pink gap | ŷ = 0.437, L = 0.158 |
| | 3 | "9 weights. Which should change, and by how much?" | |
| 2 Naive | 4 | nudge W1₀₀ by 0.01, re-run, watch L move | ΔL = −0.0012 |
| | 5 | a counter runs through all 9 weights × 2 passes; then a 1M-parameter readout | 18 passes |
| 3 Mechanism | 6 [bridge] | zoom onto one path W1₀₀ → z₀ → h₀ → ŷ → L; the nudge shrinks or grows link by link | 0.0100 → 0.0023 → 0.0021 → −0.0012 |
| | 7 [bridge] | each link's local slope appears; multiply them = end-to-end slope | 1.000 × 0.235 × 0.900 × (−0.563) = −0.119 |
| | 8 | predict: "to get all 9 slopes, do we need 9 of these chains?" | |
| | 9 [derive] | the output node lights with δ₂ | −0.563 |
| | 10 [derive] | output edges glow: δ₂ × h_j | (−0.350, −0.363) |
| | 11 [derive] | light flows back along w2 into h; one turns positive | (−0.506, 0.281) |
| | 12 [derive] | through the sigmoid nodes the light dims by σ′ | (0.235, 0.229) → (−0.119, 0.064) |
| | 13 | the first layer's four edges light: δ1_j × x_k | (−0.119, −0.059, 0.064, 0.032) |
| | 14 [bridge] | camera on x₀: two lit paths meet; their contributions add | −0.071 + 0.019 = −0.052 |
| | 15 | predict: "what does the backward pass reuse?"; answer: each node's δ, computed once | |
| 4 The rule | 16 | rewind to beats 11–12 | |
| | 17 | morph: edge labels → δ_l = (Wᵀδ) ⊙ σ′(z) | |
| | 18 | morph: ∂L/∂W = δ aᵀ, with the 2×2 grid as the outer product | |
| | 19 | colours explained; "one forward, one backward: all 9" | |
| 5 Stress it | 20 [limit] | the network stretches into a 10-layer sigmoid chain; the light fades layer by layer | 0.235 → 0.000607986 → 0.000000348 |
| | 21 | your turn: the knob is the depth n (1–10), with a sigmoid/ReLU toggle; the verdict is computed from the product of slopes | |
| | 22 [transfer] | ReLU: the light passes undimmed; then a negative input → every slope 0 → dark | 1.0 / 0.0 |
| 6 Zoom out | 23 | pull back: a deep net's layers; one `loss.backward()` call | |
| | 24 | "residual paths keep a slope-1 route": an identity edge stays lit | |
| | 25 | recap: slopes multiply along paths; contributions add where paths meet; reuse each δ once | |

Two pause-and-predicts (beats 8 and 15), one tweak (beat 21), roles: 3 bridge, 4 derive, 1 limit, 1 transfer.

## 5. The code panel (player) vs. the lab (companion)

| Code panel key (4–8 lines each) | Lab section it points to |
|---|---|
| `forward`: z1, h, ŷ, L | Part 1, forward |
| `naive`: the nudge loop and its pass count | Part 1, finite differences |
| `chain`: the four local slopes, multiplied | Part 1, bridge |
| `backward`: δ₂, gw2, δ1, gW1 = outer(δ1, x) | Part 1, backward pass + vectorised form |
| `torch`: `L.backward()`; `W1.grad` equals gW1 | Part 2 |

## 6. What this walkthrough verified, and what it didn't

**Verified by running:** every number above and in the notes (54 CHECK lines); every hand-derived gradient equals finite differences and PyTorch autograd (raw tensors and `nn.Linear`); all shapes; the chain-rule product equals the end-to-end slope; the two input paths sum to the finite-difference input gradient; one SGD step lowers the loss (0.158 → 0.059); the depth and activation transfer.

**Not verified:** the player. Its beats, camera, frame score and predict/tweak mechanics would go through `lint.mjs`, `beats.sh`, `frame.mjs` and `probe.mjs` once built, and `companion.mjs` would then also check that all 54 CHECK values appear in it.
