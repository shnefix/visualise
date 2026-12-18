# Backpropagation: study notes

**Player:** `backprop.html` (planned; see `README.md`) · **Lab:** `python3 backprop.lab.py` · **Cards:** import `backprop.anki.txt` into Anki (File → Import)

## Core idea

Training needs the slope of the loss with respect to every weight. Nudging each weight and re-running the network gives those slopes, but it costs two forward passes per weight. Backpropagation gets all of them from one forward pass and one backward pass. The loss's sensitivity starts at the output and flows backwards through the network. At each node it's multiplied by that node's local slope, and wherever a value fed several later nodes, the contributions are summed. It isn't a learning rule: it's the chain rule, applied in the order that reuses every intermediate result.

## Before you start

**Partial derivatives and the gradient** are assumed from the gradient-descent explainer (rung 0). **The chain rule** is taught in the player as a bridge (rung 2), and this is the same worked example. Nudge the first weight W1₀₀ by 0.01 and follow the nudge along one path:

| link | local slope | nudge after the link |
|---|---|---|
| W1₀₀ → z₀ | ∂z₀/∂W1₀₀ = x₀ = 1.000 | 0.0100 |
| z₀ → h₀ | σ′(z₀) = h₀(1 − h₀) = 0.235 | 0.0023 |
| h₀ → ŷ | w2₀ = 0.900 | 0.0021 |
| ŷ → L | ŷ − y = −0.563 | −0.0012 |

The product of the local slopes, 1.000 × 0.235 × 0.900 × (−0.563) = −0.119, is the end-to-end slope ∂L/∂W1₀₀. The 0.01 nudge, measured end to end, agrees within 2%; in the limit of a tiny nudge it agrees exactly. *That's the chain rule: slopes along a path multiply.*

**Matrix shapes** for the vectorised form are on rung 3: see Shapes below.

## The central equation

For a layer l with pre-activation z_l = W_l a_{l−1} + b_l and activation a_l = σ(z_l), define the **error signal** δ_l = ∂L/∂z_l. Backprop is three lines:

$$\delta_{\text{out}} = \frac{\partial L}{\partial \hat y}\,\sigma'_{\text{out}}, \qquad \delta_l = \left(W_{l+1}^{\top}\,\delta_{l+1}\right) \odot \sigma'(z_l), \qquad \frac{\partial L}{\partial W_l} = \delta_l\, a_{l-1}^{\top},\quad \frac{\partial L}{\partial b_l} = \delta_l$$

**Meaning.** δ_l is how much the loss would change per unit nudge of each pre-activation in layer l. The middle equation passes it one layer back. The last turns it into weight gradients.

**Origin.** Finite differences cost two forward passes per parameter: 18 for this 9-parameter network, two million for a million-parameter one, *per training step*. But every path from an early weight to the loss passes through later nodes whose sensitivities are shared. Compute each node's sensitivity once, from the output backwards, and reuse it.

**Derivation** (each line, then the rule that allows it):

1. Output layer (here linear, so σ′_out = 1, with L = ½(ŷ − y)²): δ₂ = ∂L/∂ŷ = ŷ − y. *Power rule. The ½ exists only to cancel the 2; it doesn't move the minimum.*
2. Output weights: ∂L/∂w2_j = (∂L/∂ŷ)(∂ŷ/∂w2_j) = δ₂ h_j. *Chain rule; ŷ = Σ_j w2_j h_j + b2 is linear in w2_j.*
3. **The hard step:** a hidden activation h_j affects L only through ŷ here, but in general through **every** unit of the next layer. The multivariable chain rule sums over those routes: ∂L/∂h_j = Σ_k (∂L/∂z_{next,k}) (∂z_{next,k}/∂h_j) = Σ_k δ_{next,k} W_{next,kj}. *That sum over k is exactly row j of Wᵀδ, which is where the transpose comes from: the backward pass walks the same edges in reverse.*
4. Through the activation: δ1_j = ∂L/∂z1_j = (∂L/∂h_j) σ′(z1_j). *Chain rule; σ acts element-wise, hence ⊙, not a matrix product.* For the sigmoid, σ′(z) = σ(z)(1 − σ(z)) = h(1 − h). *Differentiate 1/(1 + e^(−z)).*
5. Hidden weights: ∂L/∂W1_jk = δ1_j x_k, i.e. the outer product δ1 xᵀ. *z1_j = Σ_k W1_jk x_k + b1_j is linear in W1_jk, with slope x_k.*

**The same sum over paths at the input.** x₀ reaches L through both hidden units: the path via h₀ contributes −0.071 and the path via h₁ contributes 0.019, so ∂L/∂x₀ = −0.052. The lab checks it against a finite difference.

**Parameters.** The learning rate doesn't enter backprop at all: backprop computes the gradient, and the optimiser decides the step. What does enter is the **activation's slope**: every layer multiplies δ by σ′(z) ≤ 0.25 for a sigmoid. That's the transfer below.

**Reconstruct it from:** "the loss's sensitivity flows backwards; multiply by local slopes along a path; sum where paths meet; a weight's gradient is the signal arriving at its output times the value at its input."

## Symbols

| Symbol | Meaning | Shape | In the example |
|---|---|---|---|
| x | input | (2,) | (1.0, 0.5) |
| y | target | scalar | 1.0 |
| W1, b1 | hidden weights and biases | (2, 2) = (out, in), (2,) | rows (0.6, −0.4), (0.3, 0.8); (0.1, −0.1) |
| z1, h | hidden pre-activation, activation σ(z1) | (2,), (2,) | (0.500, 0.600) → (0.622, 0.646) |
| w2, b2 | output weights and bias | (2,), scalar | (0.9, −0.5), 0.2 |
| ŷ, L | prediction, loss ½(ŷ − y)² | scalars | 0.437, 0.158 |
| δ₂, δ1 | error signals ∂L/∂ŷ, ∂L/∂z1 | scalar, (2,) | −0.563, (−0.119, 0.064) |

## Shapes

| Quantity | Shape | Why |
|---|---|---|
| z1 = W1 x + b1 | (2,2)·(2,) → (2,) | inner dimensions match (2 inputs), the outer one survives (2 units) |
| ŷ = w2 · h + b2 | (2,)·(2,) → scalar | a dot product |
| ∂L/∂w2 = δ₂ h | scalar × (2,) → (2,) | same shape as w2, as every gradient must be |
| δ1 = (w2 δ₂) ⊙ h(1 − h) | (2,) ⊙ (2,) → (2,) | element-wise: each unit's own slope |
| ∂L/∂W1 = δ1 xᵀ | (2,1)·(1,2) → (2,2) | outer product; same shape as W1 |

The rule (a, **b**)·(**b**, c) → (a, c) also checks your derivation: if ∂L/∂W doesn't come out with W's shape, a transpose is missing. In PyTorch, `nn.Linear(2, 2)` stores `weight` as (out, in) = (2, 2) and computes x Wᵀ + b on a batch (1, 2). The lab asserts every one of these shapes.

## Worked numbers

**Forward.** z1 = (0.6·1.0 − 0.4·0.5 + 0.1, 0.3·1.0 + 0.8·0.5 − 0.1) = (0.500, 0.600). h = σ(z1) = (0.622, 0.646). ŷ = 0.9·0.622 − 0.5·0.646 + 0.2 = 0.437. L = ½(0.437 − 1.0)² = 0.158.

**Backward, node by node.**
- δ₂ = ŷ − y = −0.563
- ∂L/∂w2 = δ₂ h = (−0.350, −0.363)
- ∂L/∂h = δ₂ w2 = (−0.506, 0.281). The second is *positive* because w2₁ is negative.
- σ′(z1) = h(1 − h) = (0.235, 0.229)
- δ1 = (−0.506 × 0.235, 0.281 × 0.229) = (−0.119, 0.064)
- ∂L/∂W1 = δ1 xᵀ: row 0 (−0.119, −0.059), row 1 (0.064, 0.032)

All nine gradients match the naive finite differences and PyTorch's `.backward()`. One gradient step with η = 0.2 lowers the loss from 0.158 to 0.059.

## Mental model

Run the network forward and keep every intermediate value. Then put a "blame" signal of ŷ − y at the output and send it backwards. Each edge passes on blame × weight, each node scales it by its activation's slope, and blame arriving from several directions adds up. A weight's gradient is the blame arriving at its output end times the value it carried forward. Three facts rebuild the equations: *slopes multiply along a path; contributions add where paths meet; reuse each node's result once.*

## Misconceptions

- **"Backprop is the learning algorithm."** Backprop only computes gradients. Gradient descent, Adam and the rest use them to change the weights. They're separate pieces, which is why `loss.backward()` and `optimizer.step()` are separate calls.
- **"Each weight's gradient needs its own backward pass."** One backward pass gives all of them, by reusing δ at every node. That's the entire saving over nudging (18 passes here).
- **"Gradients flow back through the network like errors being corrected."** Nothing is corrected during the backward pass; it only measures sensitivities. The weights change only when the optimiser steps.
- **"A negative output error makes every gradient negative."** Signs flip with negative weights: ∂L/∂h₁ is +0.281 because w2₁ < 0.
- **"The transpose in Wᵀδ is a notational trick."** It's the sum over outgoing edges: walking the forward edges in reverse.

## Transfer and limits

**Change the activation and the depth.** Take a chain one unit wide, every weight 1, n layers deep, starting from input 0.5 (lab part 3). *Predict first: what happens to the gradient at the input as n grows?*

| n | sigmoid: product of slopes | ReLU (positive inputs) |
|---|---|---|
| 1 | 0.235003712 | 1.0 |
| 5 | 0.000607986 | 1.0 |
| 10 | 0.000000348 | 1.0 |

Each sigmoid layer multiplies the signal by σ′(z) ≤ 0.25, so it shrinks geometrically: the **vanishing gradient**. ReLU's slope is exactly 1 for positive inputs, so the signal passes unchanged. But give the same ReLU chain a negative input and every slope is 0, so the gradient is exactly 0.0: a **dead unit**. The mechanism is identical in every case (multiply local slopes). Only the slopes changed, and that changes everything about training deep networks.

**Assumptions.** Every operation must be differentiable, or have a usable subgradient (ReLU at 0). Backprop gives the exact gradient *of the graph you built*. If the loss or the model is wrong, it faithfully computes the wrong thing. Memory grows with depth, because every forward value is kept for the backward pass.

## What the picture simplifies

- **Actual model:** the 2-2-1 network, its numbers and every gradient are exact.
- **Simplified model:** one example instead of a batch (a batch averages the same gradients); one hidden layer instead of many. The recursion is identical for every layer.
- **Analogy:** "blame flowing backwards" and "gradient as light along the edges" are pictures of the δ signal, not physical flows.

## In real systems

- **Autograd is backprop, generalised.** PyTorch records the forward computation as a graph and runs reverse-mode automatic differentiation over it. Any differentiable program, not just layered networks, gets gradients from one backward call (lab part 2).
- **Vanishing and exploding gradients shaped modern architectures.** ReLU-family activations, careful initialisation, normalisation layers and residual connections (whose identity path has slope 1) all exist to keep the δ products from shrinking or blowing up over depth.
- **Memory, not arithmetic, is often the limit.** Storing activations for the backward pass dominates training memory. Gradient checkpointing trades recomputation for memory.

## Code

`python3 backprop.lab.py`. **Part 1** runs the forward pass, the naive finite differences (counting their cost), the chain-rule bridge, the backward pass node by node and the vectorised form with shapes, and asserts every hand gradient against the finite differences. **Part 2** builds the same network as raw tensors (with `retain_grad()` to see ∂L/∂h) and as `nn.Linear` layers, and asserts autograd matches. **Part 3** takes one gradient step and runs the depth/activation transfer.

## Active recall

1. Explain why one backward pass is enough for all nine gradients, while nudging needs 18 forward passes.
   <details><summary>Answer</summary>Each node's sensitivity δ is computed once and reused by every weight feeding into it. Nudging recomputes the whole network for each weight separately, twice for a central difference.</details>
2. Reconstruct δ1 = (W2ᵀ δ₂) ⊙ σ′(z1) from the chain rule. Where does the transpose come from?
   <details><summary>Answer</summary>∂L/∂h_j sums over every next-layer unit k that h_j feeds: Σ_k δ_k W_kj, which is row j of Wᵀδ. Then multiply element-wise by σ′(z1_j) for the activation.</details>
3. Compute ∂L/∂w2₀ for the example. What two numbers does it multiply?
   <details><summary>Answer</summary>δ₂ × h₀ = −0.563 × 0.622 = −0.350: the signal arriving at the output times the value w2₀ carried forward.</details>
4. Why is ∂L/∂h₁ positive when the output error is negative?
   <details><summary>Answer</summary>∂L/∂h₁ = δ₂ w2₁, and w2₁ = −0.5 is negative, so the two negatives give +0.281.</details>
5. Predict: x₀ feeds both hidden units. How do you combine the two paths, and what's ∂L/∂x₀?
   <details><summary>Answer</summary>Add them (the multivariable chain rule): −0.071 via h₀ plus 0.019 via h₁ gives −0.052.</details>
6. Transfer: what happens to the input gradient of a 10-layer sigmoid chain, and why?
   <details><summary>Answer</summary>It shrinks to about 0.000000348: each layer multiplies by σ′ ≤ 0.25, so the product decays geometrically. This is the vanishing gradient.</details>
7. Limit: name a case where ReLU gives a zero gradient, and its consequence.
   <details><summary>Answer</summary>When a unit's pre-activation is ≤ 0, its slope is 0, so no gradient passes through it and its incoming weights stop learning (a dead unit).</details>
8. In PyTorch, what's the shape of `nn.Linear(2, 2).weight.grad`, and why must it be that?
   <details><summary>Answer</summary>(2, 2), the weight's own (out, in) shape. A gradient has one entry per parameter. For the hidden layer it's the outer product δ1 xᵀ.</details>
9. Connect: why do residual connections help deep networks train, in terms of this recursion?
   <details><summary>Answer</summary>The identity path adds a term with slope exactly 1 to δ's backward product, so the signal can't vanish however many layers multiply small slopes.</details>

## Revision schedule

| When | Activity |
|---|---|
| Immediately | Write the three backprop equations from memory, then derive the middle one from the multivariable chain rule. |
| Day 1 | Answer the recall questions. Redo the forward and backward numbers by hand for the 2-2-1 network. |
| Day 3 | Change the activation to tanh in the lab (σ′ = 1 − h²), predict the new δ1, then run it. |
| Day 7 | Explain backprop aloud with no notes, including the transpose, the sum over paths and the vanishing gradient. |
| Day 14 | Connect it to gradient descent and Adam: which part computes, which part steps, and what each needs from the other. |

## Sources

- Rumelhart, D. E., Hinton, G. E., Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature*, 323, 533–536.
- Goodfellow, I., Bengio, Y., Courville, A. (2016). *Deep Learning*, chapter 6 (Deep feedforward networks: back-propagation). MIT Press. https://www.deeplearningbook.org
- Baydin, A. G., Pearlmutter, B. A., Radul, A. A., Siskind, J. M. (2018). Automatic differentiation in machine learning: a survey. *JMLR*, 18. arXiv:1502.05767.
- PyTorch documentation, Autograd mechanics: https://pytorch.org/docs/stable/notes/autograd.html
