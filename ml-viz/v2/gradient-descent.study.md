# Gradient descent: study notes

**Player:** `gradient-descent.html` · **Lab:** `python3 gradient-descent.lab.py` · **Cards:** import `gradient-descent.anki.txt` into Anki (File → Import)

## Core idea

A model can't see its loss surface; drawing it would mean trying every parameter combination. What it *can* compute cheaply is the loss and its slope at the one point where it stands. Gradient descent turns that local information into a step: move a small distance in the direction where the loss falls fastest, then measure again. Because the slope shrinks as the surface flattens, the steps shrink by themselves near a minimum. The learning rate η decides whether that process crawls, converges cleanly, bounces or blows up, and the curvature of the surface decides where those boundaries are.

## Before you start

Nothing beyond the player. Its slice beats are the bridge for **partial derivatives**: freezing b and varying w cuts the surface into a parabola, and the slope of that parabola *is* ∂L/∂w. If that step felt fast, rewatch chapter 3 before reading the derivation below.

## The central equation

$$\theta_{t+1} = \theta_t - \eta\,\nabla L(\theta_t)$$

**Meaning.** θ = (w, b) is the current parameter vector. L(θ) is the loss, a single number measuring how bad the line is. ∇L(θ) = (∂L/∂w, ∂L/∂b) is the gradient: one slope per parameter, stacked into a vector. η > 0 is the learning rate, the step size.

**Origin.** The naive approach, grid search, costs 20ᵈ loss evaluations for d parameters, so it's hopeless beyond toy problems. We need a rule that uses only what's available at the current point: L and its slopes. The question becomes: *of all small steps, which one lowers L the most?*

**Derivation.**

1. Near θ, a smooth function looks like its tangent plane (first-order Taylor approximation):
   $L(\theta + \delta) \approx L(\theta) + \nabla L(\theta)\cdot\delta$.
   *Why it's allowed:* this is the definition of the gradient for a differentiable L. The error is second order in |δ|: halve the step and the error drops about four-fold. The lab confirms this (10× smaller step, 100× smaller error).
2. So the change in loss is approximately the dot product ∇L·δ = |∇L| |δ| cos φ, where φ is the angle between the step and the gradient.
   *Why:* the geometric form of the dot product.
3. **The hard step.** For a fixed step length |δ|, cos φ is smallest (−1) when φ = π, so the loss falls fastest when δ points exactly opposite ∇L. Equivalently, ∇L points in the direction of steepest *increase*. The lab checks this by brute force: of 3600 unit directions around the start, the one with the most negative slope is −∇L/|∇L|.
4. Choose δ = −η ∇L. Then ΔL ≈ ∇L·(−η∇L) = −η |∇L|² < 0 whenever ∇L ≠ 0.
   *Why:* a squared length is positive, so a small enough step always goes downhill.
5. The approximation in step 1 only holds for small steps, and that is the whole reason η exists. A big η takes the tangent plane's word at a distance where the surface has already curved away.

**For this loss specifically**, with residuals rᵢ = w xᵢ + b − yᵢ and L = (1/3)Σ rᵢ²:

$$\frac{\partial L}{\partial w} = \frac{1}{3}\sum_i 2 r_i \cdot \frac{\partial r_i}{\partial w} = \frac{2}{3}\sum_i r_i x_i, \qquad \frac{\partial L}{\partial b} = \frac{2}{3}\sum_i r_i$$

*Rules used:* linearity of the derivative over the sum; the chain rule on each square, d(u²)/dw = 2u · du/dw; and ∂rᵢ/∂w = xᵢ, ∂rᵢ/∂b = 1.

**What η does (layer G).** This loss is quadratic, so its curvature (second derivative) is constant: λ_w = (2/3)Σxᵢ² = 4/3 along w and λ_b = 2 along b. The cross term (2/3)Σxᵢ is zero because the x values are centred, so the two directions behave independently. Along each one, the distance to the minimum is multiplied by **(1 − ηλ)** every step:

| η | factor along b | factor along w | behaviour |
|---|---|---|---|
| 0.02 | 0.96 | 0.97 | each step removes only a few percent: slow |
| 0.3 | 0.40 | 0.60 | shrinks fast, same side: smooth |
| 0.9 | −0.80 | −0.20 | negative: flips side every step (bounces) but shrinks |
| 1.2 | −1.40 | −0.60 | \|factor\| > 1 along b: grows every step, diverges |

So bouncing starts at η > 1/λ_b = 0.5 and divergence at η > 2/λ_b = 1.0. The steepest direction breaks first.

**Reconstruct it from:** "the loss is locally a plane → the plane falls fastest against its gradient → step a little that way, because the plane is only right nearby."

## Symbols

| Symbol | Meaning | Shape | In the example |
|---|---|---|---|
| x, y | inputs and targets | (3,) | x = (−1, 0, 1), y = (0, 3, 3) |
| w, b | slope and intercept of the line (θ = (w, b)) | scalars; θ is (2,) | start at (−1, 4.5) |
| rᵢ | miss of point i, ŷᵢ − yᵢ | (3,) | (5.5, 1.5, 0.5) at the start |
| L | mean squared error | scalar | 10.92 at the start, 0.50 at best |
| ∇L | gradient, one slope per parameter | same as θ: (2,) | (−3.33, 5.00) at the start |
| η | learning rate | scalar | 0.3 in the main run |
| λ | curvature along a direction | scalar | λ_w = 1.33, λ_b = 2 |

## Shapes

Scalars and short vectors only: θ and ∇L both have shape (2,). This is the fact that generalises. For a network with d parameters, θ ∈ ℝᵈ and ∇L ∈ ℝᵈ have the same shape, and the update is element-wise: one slope and one step per parameter. In PyTorch's `nn.Linear(1, 1)` (lab part 2), the input is a batch X of shape (3, 1), `weight` is (1, 1) (stored as out × in), `bias` is (1,), and the output is (3, 1). The gradient of every parameter tensor has that tensor's shape.

## Worked numbers

Start at w = −1, b = 4.5. Predictions ŷ = (5.5, 4.5, 3.5), so the misses are r = (5.5, 1.5, 0.5) and L = (5.5² + 1.5² + 0.5²)/3 = 10.92.

- ∂L/∂w = (2/3)(5.5·(−1) + 1.5·0 + 0.5·1) = (2/3)(−5) = −3.33
- ∂L/∂b = (2/3)(5.5 + 1.5 + 0.5) = (2/3)(7.5) = 5.00
- |∇L| = 6.01: the steepest slope available at that point.
- Step with η = 0.3: w ← −1 − 0.3·(−3.33) = 0.0 and b ← 4.5 − 0.3·5.00 = 3.0. The loss drops from 10.92 to 3.00.
- After 12 steps the loss is 0.50, the minimum: w* = 1.5, b* = 2. It isn't zero because the three points aren't on one line.
- η = 1.2: the loss goes 10.9 → 14.3 → 25.1 → 47.8 and keeps growing. η = 0.02: still 1.86 after 30 steps.

## Mental model

A blindfolded walker on a hillside feels the slope under their feet, takes a step downhill proportional to how steep it is, and repeats. Steepness shrinks near the bottom, so the steps shrink on their own. Too long a stride overshoots the valley floor along the steepest direction first. The equation follows from three facts: *the loss is locally a plane; a plane falls fastest against its gradient; the plane is only trustworthy nearby.*

## Misconceptions

- **"The gradient points at the minimum."** It points steepest *uphill locally*. From the start, −∇L is 11.3° away from the direction to the minimum, because the bowl curves more along b than along w. On long, narrow valleys that angle can approach 90° and plain gradient descent zig-zags.
- **"A bigger learning rate always gets there faster."** Only up to 1/λ along the steepest direction. Beyond that it bounces, and beyond 2/λ it diverges (chapter 5 of the player).
- **"Gradient descent slows down because η decays."** η is fixed in the player. The steps shrink because |∇L| shrinks near the minimum.
- **"Like a real ball, it builds speed."** Plain gradient descent has no momentum: each step uses only the current slope. Momentum is a separate method that adds exactly that.
- **"It finds the best parameters."** It finds a point where ∇L = 0. On a convex bowl like this one, that's the global minimum. In general it can be a local minimum or a saddle point (next section).

## Transfer and limits

**Change the surface.** Take a non-convex 1-D function, f(u) = u⁴ − 3u² + u, and run the same rule (η = 0.02, 200 steps; lab part 3). *Predict first: does the start matter?*

| start u₀ | ends at | f there |
|---|---|---|
| 2.0 | 1.13 | −1.07 (local minimum) |
| −2.0 | −1.30 | −3.51 (global minimum) |
| 0.1 | −1.30 | −3.51 |

The rule is the same, but the answer now depends on the start. Gradient descent only ever uses local slope information. Here the slope is zero at a local maximum near u = 0.17, so a start just left of it rolls left and a start just right of it rolls right. On the 3-point MSE this can't happen: the loss is a convex quadratic with a single stationary point.

**Assumptions (layer H).** L is differentiable; the step is small enough for the first-order approximation; and for "finds the global minimum", L is convex. The (1 − ηλ) thresholds are exact only for quadratic losses. For a general loss they hold locally, with λ taken from the local curvature (the Hessian's eigenvalues).

**The honest limit.** When curvatures differ a lot between directions (ill-conditioning), one η can't suit them all. Here λ_b/λ_w is only 1.5. In real networks the ratio can be enormous, which is part of why methods like momentum and Adam exist.

## What the picture simplifies

- **Actual model:** the surface, slopes, path and every number are the exact 3-point MSE.
- **Simplified model:** 2 parameters instead of millions, so the loss can be drawn as a surface. The rule is identical in d dimensions; only the picture isn't possible.
- **Visual scaling:** the gradient arrow is drawn at 0.3× length and loss heights are scaled to fit the stage.
- **Analogy:** "a ball rolling downhill". A real ball has momentum and follows the surface continuously. Gradient descent takes discrete hops using only the current slope.

## In real systems

- **Stochastic gradient descent.** Real training computes ∇L on a minibatch, not the whole dataset, so every step uses a noisy estimate of the slope. It is far cheaper per step, and the noise can help escape poor stationary points. The update rule is unchanged.
- **Momentum and Adam.** Both modify the step to deal with the curvature problem from the player: momentum averages recent gradients so zig-zags cancel, and Adam scales each parameter's step by a running estimate of its gradient's magnitude. `torch.optim.SGD(momentum=…)` and `torch.optim.Adam` are what you'll actually call.
- **Learning-rate schedules.** Warm-up and decay are practical answers to "η must be small near sharp regions but large enough to make progress". The loss curve (the player's last chapter) is how you diagnose it: divergence shows up as a NaN or a sudden spike.

## Code

`python3 gradient-descent.lab.py` prints CHECK lines for every number above and asserts the derivation numerically. **Part 1** (NumPy) computes the loss, both slopes, one step and the full runs, and checks the slope formula against finite differences, the second-order Taylor error, the steepest-direction claim and the (1 − ηλ) factor. **Part 2** (PyTorch) shows that `.backward()` gives the same slopes, `torch.optim.SGD` gives the same path, and `nn.Linear` + `nn.MSELoss` give the same gradients with the shapes asserted. **Part 3** runs the learning-rate regimes and the non-convex transfer.

## Active recall

1. Explain, without the player, why the steps shrink near the bottom even though η never changes.
   <details><summary>Answer</summary>The step is η∇L. Near the minimum the surface flattens, so |∇L| → 0 and the step shrinks with it. Nothing slows the algorithm down explicitly.</details>
2. Derive ∂L/∂b for L = (1/3)Σ(w xᵢ + b − yᵢ)² and name the rule used in each line.
   <details><summary>Answer</summary>Linearity: (1/3)Σ ∂(rᵢ²)/∂b. Chain rule: 2rᵢ·∂rᵢ/∂b. Since ∂rᵢ/∂b = 1, the result is (2/3)Σrᵢ.</details>
3. Justify why −∇L is the steepest-descent direction. What approximation does the argument need?
   <details><summary>Answer</summary>To first order, ΔL ≈ ∇L·δ = |∇L||δ|cos φ, which is most negative at φ = π, i.e. δ opposite ∇L. It needs the first-order Taylor approximation, so it's only valid for small steps.</details>
4. Compute one step from (w, b) = (0, 0) with η = 0.3 on the same three points.
   <details><summary>Answer</summary>r = (0, −3, −3), so ∂L/∂w = (2/3)(−3) = −2 and ∂L/∂b = (2/3)(−6) = −4. The new point is (0.60, 1.20).</details>
5. Predict: with η = 0.9, which parameter bounces more, w or b? Why?
   <details><summary>Answer</summary>b. Its factor is 1 − 0.9·2 = −0.80 against −0.20 for w, because the curvature along b (2) is larger than along w (4/3).</details>
6. Where exactly does this loss start to diverge, and where does the number come from?
   <details><summary>Answer</summary>At η > 2/λ_b = 1.0. The factor (1 − ηλ_b) then has magnitude above 1, so the distance to the minimum along b grows every step.</details>
7. Transfer: on f(u) = u⁴ − 3u² + u, where does gradient descent end from u₀ = 2.0? Is that the best answer?
   <details><summary>Answer</summary>At u ≈ 1.13 with f = −1.07, a local minimum. The global minimum is at −1.30 (f = −3.51). The start decides which basin you're in.</details>
8. Name one assumption the (1 − ηλ) analysis makes, and what happens when it fails.
   <details><summary>Answer</summary>That the loss is quadratic (constant curvature). For general losses the thresholds only hold locally, using the local curvature (the Hessian's eigenvalues), which changes as training moves.</details>
9. Connect: which failure in the player is momentum designed to reduce, and how?
   <details><summary>Answer</summary>The zig-zag bouncing across the steep direction. Momentum averages successive gradients, so the alternating components cancel while the consistent downhill component builds up.</details>

## Revision schedule

| When | Activity |
|---|---|
| Immediately | Close everything. Write θ ← θ − η∇L, then the three facts it follows from. Derive ∂L/∂w for the 3 points. |
| Day 1 | Answer the recall questions without the player. Rewatch only chapter 3 (the slices) or 5 (step size) if you missed one. |
| Day 3 | Run the lab. Change the data so it isn't centred (e.g. x = (0, 1, 2)) and see what happens to the cross term and the thresholds. |
| Day 7 | Explain gradient descent aloud for five minutes with no notes, including the learning-rate thresholds and one limit. |
| Day 14 | Connect it to backpropagation: backprop is how ∇L is computed for a network; gradient descent is what you do with it. |

## Sources

- Goodfellow, I., Bengio, Y., Courville, A. (2016). *Deep Learning*, chapter 4 (Numerical Computation: gradient-based optimisation). MIT Press. https://www.deeplearningbook.org
- Boyd, S., Vandenberghe, L. (2004). *Convex Optimization*, chapter 9 (Unconstrained minimization). Cambridge University Press.
- Robbins, H., Monro, S. (1951). A stochastic approximation method. *Annals of Mathematical Statistics*, 22(3).
- Kingma, D. P., Ba, J. (2014). Adam: A method for stochastic optimization. arXiv:1412.6980.
