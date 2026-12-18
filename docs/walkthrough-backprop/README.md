# Walkthrough: "Help me understand backpropagation"

How the improved `ml-explainer` skill handled one request, from the prerequisite assessment to revision material. The plan below was written first; the player and its companion now live together in `ml-viz/`:

| File | Status |
|---|---|
| `README.md` (this file) | the plan sheet the skill writes before any code (`learning-method.md` § 2) |
| [`ml-viz/backprop.html`](../../ml-viz/backprop.html) | **built and verified**: 27 beats, 0 lint errors; frame score 25% fill, 16% colour, 21.7 change (the bar: 20 / 12 / 8); both predict beats pause and resume; the tweak's verdicts match the lab ([▶ play it](https://shnefix.github.io/visualise/ml-viz/backprop.html)) |
| [`ml-viz/backprop.lab.py`](../../ml-viz/backprop.lab.py) | **runs**: NumPy from scratch plus PyTorch, 54 CHECK lines, every hand gradient asserted against finite differences and autograd |
| [`ml-viz/backprop.study.md`](../../ml-viz/backprop.study.md) | **checked**: every section present, every decimal backed by the lab |
| [`ml-viz/backprop.anki.txt`](../../ml-viz/backprop.anki.txt) | **checked**: 11 cards, Anki headers, MathJax delimiters |

Re-check everything:

```bash
python3 ml-viz/backprop.lab.py
node .claude/skills/ml-explainer/scripts/companion.mjs ml-viz/backprop
node .claude/skills/ml-explainer/scripts/lint.mjs ml-viz/backprop.html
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

## 4. Beat script (as built: 27 beats; `role` in brackets)

The outline was planned at 26 beats. Building it moved the tweak after the ReLU beats (so the viewer has seen both activations before playing with them) and split ReLU into "live" and "dead".

| Ch | Beat | On screen | Numbers (all from the lab) |
|---|---|---|---|
| 1 Question | 0 | title over the faint network | |
| | 1 | x lights the inputs; green pulses run along the blue weight edges (thickness = \|w\|) | z1 = (0.500, 0.600), h = (0.622, 0.646) |
| | 2 | ŷ arrives; a pink rod joins it to a ring at the target height | ŷ = 0.437, ŷ − y = −0.563, L = 0.158 |
| | 3 | all 9 parameters pulse; the ledger panel lists their values | 0.6, −0.4, 0.3, 0.8, 0.1, −0.1, 0.9, −0.5, 0.2 |
| 2 Nudge everything | 4 | W1₀₀ glows orange; one full forward pass replays | ΔL = −0.0012, slope ≈ −0.12 |
| | 5 | the replay runs for each parameter in turn; the ledger fills row by row; cost card | 18 passes; 2,000,000 for 1M parameters |
| 3 Mechanism | 6 [bridge] | the rest of the net dims; an orange nudge travels W1₀₀ → h₀ → ŷ → L, resized at every link | 0.0100 → 0.0023 → 0.0021 → −0.0012 |
| | 7 [bridge] | teal local slopes under each link; chain-rule card | 1.000 × 0.235 × 0.900 × (−0.563) = −0.119 |
| | 8 | predict: "do we need 9 separate chains?" | |
| | 9 [derive] | the output lights purple (negative); the ledger restarts in backward mode | δ₂ = −0.563 |
| | 10 [derive] | output edges glow; their ledger rows fill | (−0.350, −0.363) |
| | 11 [derive] | pulses run back into h; h₁ turns yellow (the sign flip through w2₁ = −0.5) | (−0.506, +0.281) |
| | 12 [derive] | teal σ′ rings around the hidden nodes; the light dims | (0.235, 0.229) → δ₁ = (−0.119, 0.064) |
| | 13 | the four first-layer edges light | (−0.119, −0.059, 0.064, 0.032) |
| | 14 [bridge] | camera at x₀: its two paths glow by their contribution; card | −0.071 + 0.019 = −0.052 |
| | 15 | predict: "what made the backward sweep so cheap?" (each δ computed once) | |
| 4 The rule | 16 | rewind to the hidden layer; symbol labels appear on the edges and nodes | |
| | 17 | morph: the labels fly into δ_l = (W_{l+1}ᵀ δ_{l+1}) ⊙ σ′(z_l) and ∂L/∂W_l = δ_l a_{l−1}ᵀ | |
| | 18 | outer-product card: δ₁ xᵀ is the 2 × 2 grid of first-layer slopes | |
| | 19 | one SGD step: edges and biases resize, the loss node shrinks, the ledger shows new values | lr = 0.2, L 0.158 → 0.059 |
| 5 Stress it | 20 [limit] | the net becomes a 10-layer sigmoid chain; yellow light fades layer by layer (log brightness) | 0.235, 0.000607986, 0.000000348 |
| | 21 [transfer] | ReLU: the light crosses every layer undimmed | 1.0 |
| | 22 | ReLU fed −0.5: every unit off, the chain stays dark | 0.0 |
| | 23 | your turn: depth 1–10 × {sigmoid, ReLU +0.5, ReLU −0.5}; verdict from the product of slopes | |
| 6 Zoom out | 24 | a 7-layer net; one backward wave fades toward the input; code: `loss.backward()` | |
| | 25 | teal residual arcs: the wave now reaches the first layers | |
| | 26 | recap: slopes multiply along paths; contributions add where paths meet; each δ computed once | |

Two pause-and-predicts (beats 8 and 15), one tweak (beat 23); roles: 3 bridge, 4 derive, 1 limit, 1 transfer. Colours: blue = weights, green = forward values, pink = loss, yellow / purple = positive / negative gradient, teal = local slopes, orange = a nudge or the step.

## 5. The code panel (player) vs. the lab (companion)

| Code panel key (4–8 lines each) | Lab section it points to |
|---|---|
| `forward`: z1, h, ŷ, L | Part 1, forward |
| `naive`: the nudge loop and its pass count | Part 1, finite differences |
| `chain`: the four local slopes, multiplied | Part 1, bridge |
| `backward`: δ₂, gw2, δ1, gW1 = outer(δ1, x) | Part 1, backward pass + vectorised form |
| `torch`: `L.backward()`; `W1.grad` equals gW1 | Part 2 |

## 6. What was verified, and what wasn't

**Verified by running:** every number in the notes and the player (54 CHECK lines; `companion.mjs` finds all 38 player-scoped values in the player and backs all 103 decimals in the notes); every hand-derived gradient equals finite differences and PyTorch autograd (raw tensors and `nn.Linear`); all shapes; the chain-rule product equals the end-to-end slope; the two input paths sum to the finite-difference input gradient; one SGD step lowers the loss (0.158 → 0.059); the depth and activation transfer. The player: `lint.mjs` (0 errors; the remaining warnings are labels near the screen edge on a 390 px phone), `beats.sh` at 1440 × 900 and 390 × 844, `frame.mjs` (pass), and a `probe.mjs` run that answers both predicts and drives the tweak through depths 1, 5, 10 and all three activations.

**Not verified:** how it reads to a learner (the REVIEW rubric in `evals/evals.json` needs a person), WebGL performance on a low-end phone, and an actual Anki import.
