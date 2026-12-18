# Bias and variance: study notes

**Player:** `bias-variance.html` · **Lab:** `python3 bias-variance.lab.py` · **Cards:** import `bias-variance.anki.txt` into Anki (File → Import)

## Core idea

A model's test error has three causes, and you can only see them if you imagine training the *same* model on *many* training sets. **Bias** is how far the average model sits from the truth: a straight line can't bend into a sine, however many datasets you give it. **Variance** is how much the fitted model changes when the training set changes: a degree-15 polynomial chases each set's noise, so it lands somewhere different every time. **Noise** (σ²) is the part of a new measurement no model can predict. For squared error these three add *exactly*, because the cross terms average to zero. Making a model more flexible usually moves error from bias to variance, so the best model sits where their sum is smallest. That's the trade-off.

## Before you start

Two ideas appear as bridge beats in the player (beats 11 and 16). Here they are on the player's own numbers.

**Average over datasets.** E_D[·] means: draw a training set D, fit, record the result, repeat, average. At x₀ = 0.5 the 200 degree-1 lines predict between 0.33 and 0.69, with mean 0.477. The truth is f(0.5) = 1.00.

**Variance = mean squared distance from the mean.** Take the first 5 runs at x₀. Degree 1 (group A): mean 0.49, variance 0.0037. Degree 15 (group B): mean 0.94, variance 0.162. Subtract each group's own mean, square, average. Group B is far more spread out, even though its mean is closer to the truth.

## The central equation

At a fixed input x₀, with a new measurement Y = f(x₀) + ε that the model never saw:

$$ \mathbb{E}_{D,\varepsilon}\big[(Y-\hat f_D(x_0))^2\big] = \underbrace{\big(\bar f(x_0)-f(x_0)\big)^2}_{\text{bias}^2} + \underbrace{\mathbb{E}_D\big[(\hat f_D(x_0)-\bar f(x_0))^2\big]}_{\text{variance}} + \underbrace{\sigma^2}_{\text{noise}}, \qquad \bar f(x_0)=\mathbb{E}_D[\hat f_D(x_0)] $$

**What it says.** The expected squared miss on a new point splits into a systematic miss (where the average model lands), a wobble (how far one fit strays from that average) and an irreducible floor.

**Where it comes from.** We want to know *why* a model misses. Write the miss as a sum of three gaps, each with its own cause, and square.

**Derivation.** Write f = f(x₀), f̂ = f̂_D(x₀), f̄ = E_D[f̂]. Assume E[ε] = 0, Var(ε) = σ², and ε independent of D (the new point's noise has nothing to do with the training set).

1. Y − f̂ = ε + (f − f̂). *Substitute Y = f + ε.*
2. (Y − f̂)² = ε² + 2ε(f − f̂) + (f − f̂)². *Expand (a + b)².*
3. E[2ε(f − f̂)] = 2·E[ε]·E[f − f̂] = 0. *Independence lets the expectation split; E[ε] = 0.* **This is the step to watch:** it fails if the test noise is correlated with the training data, for example when you test on the training points.
4. So E[(Y − f̂)²] = σ² + E[(f − f̂)²]. The second term is the error **against the truth**; the first is what the measurement adds.
5. f − f̂ = (f − f̄) + (f̄ − f̂). *Add and subtract f̄.*
6. (f − f̂)² = (f − f̄)² + 2(f − f̄)(f̄ − f̂) + (f̄ − f̂)².
7. E_D[2(f − f̄)(f̄ − f̂)] = 2(f − f̄)·E_D[f̄ − f̂] = 0. *(f − f̄) is a constant, not random over D, and deviations from a mean average to zero.* This one is zero **exactly**, even on a finite set of runs.
8. So E_D[(f − f̂)²] = (f − f̄)² + E_D[(f̂ − f̄)²] = bias² + variance. Put this into step 4.

To get the test error over all inputs, average the pointwise identity over x. The player averages over 101 evenly spaced x in [−1, 1].

**Parameters.** Model flexibility (degree, λ, k, tree depth) moves bias and variance in opposite directions. The training-set size n mostly lowers variance. The noise level σ sets the floor and also raises variance, since there is more noise to chase.

*Reconstruct it:* start from Y − f̂, insert f, then f̄; two cross terms vanish, for two different reasons.

## Symbols

| Symbol | Meaning | Shape | In the example |
|---|---|---|---|
| f(x) | the true function, hidden from the model | scalar per x | sin(πx); f(0.5) = 1.00 |
| ε, σ | measurement noise and its standard deviation | scalar | σ = 0.2, so σ² = 0.04 |
| D | one training set of n points | n pairs | n = 18 |
| f̂_D(x₀) | the prediction at x₀ of the model fitted on D | scalar | run #15, degree 1: 0.606 |
| f̄(x₀) | average prediction over training sets | scalar | degree 1: 0.477 |
| bias | f̄(x₀) − f(x₀) | scalar | degree 1: −0.523 |
| variance | E_D[(f̂ − f̄)²] | scalar | degree 1: 0.0046; degree 15: 0.083 |
| T | number of simulated training sets | count | 200 |

## Shapes

At one x₀ everything is a scalar. The lab stores all predictions as P with shape (T, G) = (200, 101): one row per training set, one column per grid point. `P.mean(0)` is f̄ on the grid, `P.var(0)` is the variance at each x, and averaging those over the columns gives the curve-level bias² and variance.

## Worked numbers

**One dataset, three models** (n = 18, σ = 0.2; 40 new test points):

| degree | training error | test error |
|---|---|---|
| 1 | 0.303 | 0.237 |
| 5 | 0.037 | 0.054 |
| 15 | 0.004 | 3066.0 |

**At x₀ = 0.5, degree 1, 200 training sets:**
- f̄ = 0.477, so bias = −0.523 and bias² = 0.274.
- Standard deviation of the predictions = 0.068, so variance = 0.0046.
- Noise σ² = 0.04.
- Sum: 0.274 + 0.0046 + 0.04 = 0.318.
- Measured directly against fresh noisy points: 0.318. The noise cross term measures 0.000 on this run.

**One miss, decomposed** (run #15): the new measurement is Y = 1.116, the line predicts 0.606, a miss of 0.510. That is the noise (Y − f), plus the bias (f − f̄), plus this run's wander (f̄ − f̂).

**Across degrees** (averaged over x, 200 runs):

| degree | expected test (bias² + variance + σ²) | measured on fresh points |
|---|---|---|
| 1 | 0.249 | 0.247 |
| 3 | 0.055 | 0.054 |
| 5 | 0.056 | 0.055 |
| 15 | 2195.6 | 2195.8 |

Degree 1's error is mostly bias² (0.2034). Degree 5 has almost no bias left and variance 0.016. Degree 15 is mostly variance (2161.1), with a bias² estimate of 34.48 (see misconception 8). The best degree is 3, with degree 5 almost tied. The lab prints the full 16-row table.

## Mental model

- Picture a **fan of curves**, one per training set. Bias is how far the fan's centre is from the truth; variance is how wide the fan is; noise is the blur on every new point.
- Flexibility narrows the gap and widens the fan; more data narrows the fan; more noise blurs everything and widens the fan.
- For squared error the three add up, because cross terms with a zero-mean factor vanish.

## Misconceptions

1. **"Low training error means a good model."** Degree 15 has training error 0.0043 and expected test error 2195.6 (beats 5–9).
2. **"Variance is the variance of the data."** The y values vary by 0.601. The degree-1 *model* varies at x₀ by 0.0046. Model variance is spread across training sets (beat 16).
3. **"Bias and variance are properties of the data."** They belong to a learning procedure *and* a data distribution: the same data gives a different split for degree 1 and degree 15.
4. **"More data fixes everything."** With n = 200, degree 1's bias² is still 0.2034. Degree 15's variance falls to 0.0039 (beats 35–36).
5. **"Each step up in degree trades bias for variance."** Degree 2 has the same bias² as degree 1 (0.2034, because sin is odd) and only adds variance: 0.252 vs 0.249.
6. **"The test-error curve is a clean U."** Degree 3 (0.055) and degree 5 (0.056) are nearly tied. The curve has flats and bumps, and with heavy-tailed fits even the estimate is noisy.
7. **"Noise is a modelling failure."** σ² = 0.04 is the floor for *every* model, including the true f.
8. **"Bias² for degree 15 is 34.48."** That is Monte Carlo error. The bias² estimate picks up roughly variance/T, and degree 15's variance is huge. At T = 2000 the estimate drops to 1.61 (beat 28).
9. **"Regularisation only lowers variance."** Ridge on degree 15: at λ = 0.3, bias² is 0.0050 and variance 0.022. At λ = 10, bias² climbs to 0.242. Ridge moves along the same trade-off.
10. **"The decomposition works for any loss."** The clean three-way sum is specific to squared error. For 0-1 loss, bias and variance interact and don't simply add.

## Transfer and limits

**Other model families, same data.** k-NN with k = 1 has bias² 0.0016 and variance 0.046; with k = 9, bias² is 0.084 and variance 0.0062. Larger k means more averaging: higher bias, lower variance. That's the same trade-off with the flexibility axis reversed. A full regression tree has variance 0.046, and a depth-1 stump has bias² 0.074. **Bagging** 50 full trees halves the variance to 0.022 while bias² stays low at 0.0054. Averaging lowers variance and does almost nothing to bias, the same mechanism as a larger n.

**More noise** (σ = 0.5, degree 5): noise rises to 0.25 and variance to 0.099. Bias² barely moves (0.0008). Variance grows by 6.25×, exactly (0.5/0.2)², because a least-squares fit is linear in y, so its variance scales with σ².

**The honest limit.** The decomposition is an identity for squared error; the *trade-off* is a tendency, not a law. Heavily over-parameterised models (wide neural nets, interpolating kernels) can show test error falling again past the interpolation point ("double descent"). The decomposition still holds there; it's the U shape that fails.

**Assumptions:** squared error; zero-mean noise independent of the training set; test inputs drawn from the same distribution as the training inputs; expectations over training sets of a fixed size n.

## What the picture simplifies

- **Actual model:** least-squares polynomials on Legendre features, fitted with a stable solver. The same functions as 1, x, …, x^d, just better conditioned.
- **Simplified:** training x are *stratified* (one point in each of 18 equal slots). Fully uniform x sometimes leaves gaps that make degree 15 explode far beyond the numbers shown. The qualitative story holds; the extremes would be wilder.
- **Simplified:** "expected test error" is averaged over a grid of 101 x values rather than integrated, and expectations over D use 200 simulated sets (2000 for one check). Monte Carlo error is visible for degree 15.
- **Projection:** the chart uses a log scale because degree 15's error spans five orders of magnitude.

## In real systems

- **Model selection.** You never know f, so you can't compute bias directly. Cross-validation estimates the test-error curve from held-out data and picks the degree, λ or depth near the bottom.
- **Ensembles.** Bagging and random forests exist to cut variance (tree 0.046 → bag 0.022 here). Boosting mainly attacks bias by adding weak learners in sequence.
- **Large models.** Modern deep nets are trained far past interpolation and still generalise. Weight decay, early stopping, data augmentation and more data are all variance controls, and the double-descent findings are why "fewer parameters" isn't the only lever.

## Code

- `python3 bias-variance.lab.py` (about 15 s) rebuilds every number in the player from scratch: the same seeded generator, so the same 200 training sets.
- Part 1 checks the decomposition with asserts: the exact empirical identity, both cross terms, and that training error never rises with degree.
- Part 3 runs sample size, noise, the ridge sweep (table), k-NN, trees and bagging, plus Monte Carlo convergence. It prints the full degree table at the end.
- `--plot` draws training and test error vs degree with matplotlib, if it's installed.

## Active recall

1. Explain bias and variance in one sentence each, without formulas.
   <details><summary>Answer</summary>Bias: how far the average model (over many training sets) is from the truth. Variance: how much one fitted model strays from that average when you change the training set.</details>
2. Reconstruct the decomposition from Y − f̂. Which two quantities do you add and subtract?
   <details><summary>Answer</summary>Insert f to split off the noise: Y − f̂ = ε + (f − f̂). Then insert f̄: f − f̂ = (f − f̄) + (f̄ − f̂). Square, take expectations, drop the cross terms.</details>
3. Justify why E[ε(f − f̂)] = 0. When does it fail?
   <details><summary>Answer</summary>The test noise ε is independent of the training set, so the expectation factors into E[ε]·E[f − f̂] = 0·… = 0. It fails if the evaluation points are the training points, where the model has already fitted their noise.</details>
4. Why is the second cross term zero exactly, even for 200 runs, while the first is only zero on average?
   <details><summary>Answer</summary>(f − f̄) is a constant and the deviations f̄ − f̂ average to exactly zero by the definition of the mean. The first cross term depends on random noise draws, so a finite sample only gets close (0.000 at x₀ here).</details>
5. Compute the expected test error at x₀ for degree 1 from bias = −0.523, standard deviation 0.068 and σ = 0.2.
   <details><summary>Answer</summary>bias² = 0.274, variance = 0.0046, noise = 0.04; total 0.318, matching the direct measurement of 0.318.</details>
6. Predict what happens to degree 1's bias² and degree 15's variance when n goes from 18 to 200.
   <details><summary>Answer</summary>Degree 1's bias² stays at 0.2034, because a line still can't bend. Degree 15's variance falls to 0.0039.</details>
7. Transfer: in k-NN, which way does k move bias and variance? Where's the "flexible" end?
   <details><summary>Answer</summary>Small k is flexible: k = 1 gives bias² 0.0016 and variance 0.046. Large k averages more: k = 9 gives bias² 0.084 and variance 0.0062.</details>
8. Limit: name two situations where "more flexible means worse past a point" can mislead you.
   <details><summary>Answer</summary>Over-parameterised models showing double descent, and losses other than squared error, where bias and variance don't add. Also small Monte Carlo samples, where heavy-tailed variance distorts the estimated curve (degree 15's bias² of 34.48).</details>
9. Connect: why does bagging help a deep tree but not a straight line?
   <details><summary>Answer</summary>Averaging cuts variance, not bias. A deep tree's error is mostly variance (0.046 → 0.022 bagged). A straight line's error here is mostly bias (0.2034), which averaging can't remove.</details>

## Revision schedule

| When | Activity |
|---|---|
| Immediately | Replay chapter 5 with captions off and say each derivation step aloud before it appears. |
| Day 1 | Do the recall questions; import the cards. |
| Day 3 | Re-derive the decomposition on paper from Y − f̂, with each step's justification. |
| Day 7 | In the lab, change `f` to a different function and predict the best degree before running. |
| Day 14 | Explain to someone why bagging helps trees, using the fan picture. Then do the cards. |

## Sources

- Hastie, T., Tibshirani, R., Friedman, J. *The Elements of Statistical Learning*, 2nd ed., Springer, 2009. Section 7.3, "The Bias–Variance Decomposition".
- James, G., Witten, D., Hastie, T., Tibshirani, R. *An Introduction to Statistical Learning*. Springer, 2013. Section 2.2.2, "The Bias-Variance Trade-Off".
- Geman, S., Bienenstock, E., Doursat, R. "Neural Networks and the Bias/Variance Dilemma." *Neural Computation* 4(1), 1992.
- Breiman, L. "Bagging Predictors." *Machine Learning* 24, 1996.
- Belkin, M., Hsu, D., Ma, S., Mandal, S. "Reconciling modern machine-learning practice and the classical bias–variance trade-off." *PNAS* 116(32), 2019.
