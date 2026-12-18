# Bias and variance: study notes

**Player:** `bias-variance.html` · **Lab:** `python3 bias-variance.lab.py` · **Cards:** import `bias-variance.anki.txt` into Anki (File → Import)

## Core idea

A model's test error has three causes, and you only see them if you imagine training the *same* procedure on *many* training sets. **Bias** is how far the average model sits from the truth: a straight line can't bend into a sine, however many datasets you give it. **Variance** is how much the fitted model changes when the training set changes: a degree-15 polynomial chases each set's noise, so it lands somewhere different every time. **Noise** (σ²) is the part of a new measurement no model can predict. For squared error the three add *exactly*, because the cross terms average to zero. More flexibility usually moves error from bias to variance, so the best model sits where their sum is smallest. That's the trade-off: a tendency, not a law.

## Before you start

Two ideas appear as bridge beats in the player (beats 11 and 16), on the player's own numbers.

**Average over datasets.** E_D[·] means: draw a training set D, fit, record the result, repeat, average. At x₀ = 0.5 the 200 degree-1 lines predict between 0.33 and 0.69, with mean 0.477. The truth is f(0.5) = 1.00.

**Variance = mean squared distance from the mean.** First 5 runs at x₀: degree 1 (group A) has mean 0.49 and variance 0.0037; degree 15 (group B) has mean 0.94 and variance 0.162. Group B is far more spread out, even though its mean is closer to the truth.

## Important distinctions

| Term | What it is | Not to be confused with |
|---|---|---|
| **Bias** f̄(x₀) − f(x₀) | signed miss of the *average* model | the miss of one fitted model on one point |
| **Squared bias** | (bias)², averaged over x for the curve | bias itself, which can be negative (−0.523 here) |
| **Variance** E_D[(f̂ − f̄)²] | spread of one model's predictions across training sets | the variance of the y values (0.601) |
| **Irreducible noise** σ² | spread of a new Y around f(x₀) | variance: σ² is there even for the true f |
| **Underfitting** | error dominated by bias² (degree 1) | "low training error": an underfit model has high training error too |
| **Overfitting** | error dominated by variance (degree 15) | "complex model": a regularised degree 15 is not overfit |
| **Training error** | average squared miss on the points the model was fitted to | test error: it falls at every degree, to 0.0043 |
| **Expected test error** | E over D and a new Y of (Y − f̂)² | one test set's error: one draw from that expectation |

## The central equation

At a fixed input x₀, with a new measurement Y = f(x₀) + ε that the model never saw:

$$ \mathbb{E}_{D,\varepsilon}\big[(Y-\hat f_D(x_0))^2\big] = \underbrace{\big(\bar f(x_0)-f(x_0)\big)^2}_{\text{bias}^2} + \underbrace{\mathbb{E}_D\big[(\hat f_D(x_0)-\bar f(x_0))^2\big]}_{\text{variance}} + \underbrace{\sigma^2}_{\text{noise}}, \qquad \bar f(x_0)=\mathbb{E}_D[\hat f_D(x_0)] $$

**What it says.** The expected squared miss on a new point splits into a systematic miss (where the average model lands), a wobble (how far one fit strays from that average) and an irreducible floor.

**Derivation.** Write f = f(x₀), f̂ = f̂_D(x₀), f̄ = E_D[f̂]. Assume E[ε] = 0, Var(ε) = σ², ε independent of D.

1. Y − f̂ = ε + (f − f̂). *Substitute Y = f + ε.*
2. (Y − f̂)² = ε² + 2ε(f − f̂) + (f − f̂)². *Expand.*
3. E[2ε(f − f̂)] = 2·E[ε]·E[f − f̂] = 0. *Independence factors the expectation; E[ε] = 0.* **Watch this step:** it fails when you test on the training points, whose noise the model has fitted.
4. So E[(Y − f̂)²] = σ² + E[(f − f̂)²]: error against the truth, plus what the measurement adds.
5. f − f̂ = (f − f̄) + (f̄ − f̂). *Add and subtract f̄.*
6. Square: (f − f̄)² + 2(f − f̄)(f̄ − f̂) + (f̄ − f̂)².
7. E_D[2(f − f̄)(f̄ − f̂)] = 2(f − f̄)·E_D[f̄ − f̂] = 0. *(f − f̄) is a constant over D, and deviations from a mean average to zero.* Exactly zero, even on a finite set of runs.
8. So E_D[(f − f̂)²] = bias² + variance. Put this into step 4. Averaging over x gives the curve-level version (the player uses 101 evenly spaced x).

*Reconstruct it:* start from Y − f̂, insert f, then f̄; two cross terms vanish, for two different reasons.

**Theory vs simulation.** The equation is about true expectations. The player estimates them from T = 200 simulated training sets, so every bias² and variance on screen carries Monte Carlo error. It is tiny for degree 1 and large for degree 15.

## Symbols

| Symbol | Meaning | Shape | In the example |
|---|---|---|---|
| f(x) | the true function, hidden from the model | scalar per x | sin(πx); f(0.5) = 1.00 |
| ε, σ | measurement noise and its standard deviation | scalar | σ = 0.2, so σ² = 0.04 |
| D | one training set of n points | n pairs | n = 18 |
| f̂_D(x₀) | prediction at x₀ of the model fitted on D | scalar | run #15, degree 1: 0.606 |
| f̄(x₀) | average prediction over training sets | scalar | degree 1: 0.477 |
| bias | f̄(x₀) − f(x₀) | scalar | degree 1: −0.523 |
| variance | E_D[(f̂ − f̄)²] | scalar | degree 1: 0.0046; degree 15: 0.083 |
| λ | ridge penalty on the squared coefficients | scalar | 0 to 10 |
| T | number of simulated training sets | count | 200 |

## Shapes

At one x₀ everything is a scalar. The lab stores all predictions as P with shape (T, G) = (200, 101): one row per training set, one column per grid point. `P.mean(0)` is f̄ on the grid, `P.var(0)` the variance at each x; averaging those over the columns gives the curve-level bias² and variance.

## Worked numbers

**One dataset, three models** (n = 18, σ = 0.2; 40 new test points): training error 0.303, 0.037, 0.004 for degrees 1, 5, 15; test error 0.237, 0.054, 3066.0.

**At x₀ = 0.5, degree 1, 200 training sets:** f̄ = 0.477, so bias = −0.523 and bias² = 0.274. Standard deviation 0.068, so variance 0.0046. Noise 0.04. Sum 0.318; measured directly on fresh noisy points, 0.318. The noise cross term measures 0.000.

**One miss, decomposed** (run #15): Y = 1.116, the line predicts 0.606, a miss of 0.510 = noise (Y − f) + bias (f − f̄) + this run's wander (f̄ − f̂).

**Across degrees** (averaged over x, 200 runs): expected test error 0.249 (degree 1), 0.055 (3), 0.056 (5), 2195.6 (15); measured on fresh points 0.247, 0.054, 0.055, 2195.8. Degree 1 is mostly bias² (0.2034); degree 5 has almost none (0.0002) and variance 0.016; degree 15 is mostly variance (2161.1).

**Why degree 15 is so extreme.** 16 coefficients, 18 points. The lab rules out floating-point trouble: the Legendre design is well conditioned, and a 60-digit solve agrees with float64 to about 1e-10. The instability is statistical. Inside |x| ≤ 0.8 its variance is only 0.52; 97% of its variance comes from beyond each run's outermost training point, where nothing pins the curve. So 2195.6 mostly measures edge extrapolation by a near-interpolating fit: severe overfitting in a deliberately harsh setting.

## Mental model

- Picture a **fan of curves**, one per training set. Bias: how far the fan's centre is from the truth. Variance: how wide the fan is. Noise: the blur on every new point.
- Flexibility narrows the gap and widens the fan; more data narrows the fan; more noise blurs everything and widens the fan, but doesn't move its centre.
- A leash (ridge) narrows the fan. On a wild fan, narrowing also re-centres it; past that, it starts dragging the centre away from the truth.

## Misconceptions

1. **"Low training error means a good model."** Degree 15: training error 0.0043, expected test error 2195.6.
2. **"Variance is the variance of the data."** The y values vary by 0.601; the degree-1 *model* varies at x₀ by 0.0046.
3. **"Bias and variance are properties of the data."** They belong to a learning procedure *and* a data distribution.
4. **"More data fixes everything."** With n = 200, degree 1's bias² is still 0.2034. Degree 15's variance falls to 0.0039.
5. **"Each step up in degree trades bias for variance."** Degree 2 has the same bias² as degree 1 (sin is odd) and only adds variance: 0.252 vs 0.249.
6. **"More noise makes the model biased."** Zero-mean noise doesn't shift the expected fit of a least-squares procedure. At σ = 0.5 degree 5's *estimated* bias² goes 0.0002 → 0.0008: Monte Carlo wobble, not a real shift. Variance (0.016 → 0.099) and σ² (0.04 → 0.25) are what grow.
7. **"Bias² for degree 15 is 34.48."** That is mostly Monte Carlo error: the estimate picks up roughly variance/T. At T = 2000 it drops to 1.61.
8. **"Regularisation always trades bias for variance."** Not from a wild start. On degree 15, λ = 0.0001 cuts variance 2161.1 → 13.6 *and* estimated bias² 34.5 → 0.11. Bias² bottoms out at 0.0019 (λ = 0.03), then rises: 0.0050 at λ = 0.3, 0.242 at λ = 10. These are this simulation's numbers, not a monotone law.
9. **"Complex models are bad."** Degree 15 with λ = 0.3 has test error 0.067, close to degree 5. Unchecked freedom is the problem.
10. **"The decomposition works for any loss."** The clean sum is specific to squared error.

## Transfer and limits

**Other model families, same data.** k-NN: k = 1 has bias² 0.0016 and variance 0.046; k = 9 has bias² 0.084 and variance 0.0062. A full regression tree has variance 0.046; a depth-1 stump has bias² 0.074. **Bagging** grows 50 trees, each on a *bootstrap sample*: n indices drawn with replacement, so every tree sees a full-size resample (about 63% distinct points, some repeated). Averaging them halves the variance to 0.022 while bias² stays low at 0.0054.

**More noise** (σ = 0.5, degree 5): variance grows about 6.25×, i.e. (0.5/0.2)². A least-squares fit is linear in y, so the noise part of its variance scales with σ².

**The honest limit.** The decomposition is an identity for squared error; the *trade-off* is a tendency. Over-parameterised models can show test error falling again past interpolation ("double descent").

**Assumptions:** squared error; zero-mean noise independent of the training set; test inputs from the training distribution; expectations over training sets of fixed size n.

## What the picture simplifies

- **Actual model:** least-squares polynomials on Legendre features, fitted by Householder QR. The same functions as 1, x, …, x^d, better conditioned.
- **Simplified:** training x are *stratified* (one point per equal slot). Fully uniform x leaves bigger edge gaps, and degree 15 would explode further.
- **Simplified:** "expected test error" is averaged over 101 grid points, and expectations over D use 200 simulated sets.
- **Projection:** the chart is log-scaled because degree 15's error spans five orders of magnitude.

## In real systems

- **You never see bias or variance directly.** You don't know f and have one dataset. Cross-validation estimates the test-error curve and picks the degree, λ or depth near its bottom.
- **Diagnose from the gap.** High training *and* validation error: bias-limited (more flexibility, better features). Low training but high validation error: variance-limited (more data, regularisation, averaging).
- **Tune the leash on validation data.** The best λ depends on the data and model; a sweep like the lab's is what libraries do internally.
- **Ensembles.** Bagging and random forests cut variance; boosting mainly attacks bias.
- **Large models.** Deep nets trained past interpolation still generalise; weight decay, early stopping, augmentation and data are their variance controls.

## Code

- `python3 bias-variance.lab.py` (under 10 s) is the complete, runnable implementation: imports, the same seeded generator, data generation, fits, the decomposition with asserts, and every number in the player as a CHECK line.
- The player's code panel shows short **excerpts**. They use the lab's helpers (`make_data`, `fit_run`, `fresh_noise`, `tree`), and run in order against them with the numbers in their comments.
- Part 3 also checks the numerics (condition numbers, a 60-digit comparison when mpmath is installed) and prints the ridge and degree tables. `--plot` draws the curves.

## Active recall

1. Why can a model have very low training error but high expected test error?
   <details><summary>Answer</summary>Training error is measured on the points the model was fitted to, so a flexible model can fit their noise. Expected test error averages over new training sets and new noise: the fitted noise becomes variance. Degree 15: 0.0043 vs 2195.6.</details>
2. What is the difference between bias and variance?
   <details><summary>Answer</summary>Bias: how far the average prediction over many training sets is from the truth (a systematic miss). Variance: how far one run's prediction strays from that average when the training set changes.</details>
3. Why do we need many independent training sets to understand model variance?
   <details><summary>Answer</summary>Variance is spread across training sets. One dataset gives one fitted model, so no spread can be seen; the spread of the y values is a different quantity.</details>
4. Why can more training data reduce variance?
   <details><summary>Answer</summary>With more points per coefficient, each dataset's noise averages out in the fit, so different training sets give nearly the same curve. It doesn't fix bias: a line still can't bend.</details>
5. Why does more noise raise variance and irreducible error, but not bias?
   <details><summary>Answer</summary>σ² is the noise term by definition. The fits chase more noise, so they spread more. Bias doesn't move because zero-mean noise doesn't shift the expected least-squares fit; the simulation's estimate only wobbles.</details>
6. Why can a little ridge improve both bias² and variance for an unstable degree-15 model?
   <details><summary>Answer</summary>A few runs swing to huge values beyond the outermost points, which inflates the spread and drags the average off the truth. Constraining the coefficients removes those swings, improving both; only stronger penalties start flattening the curve and adding bias.</details>
7. Reconstruct the decomposition from Y − f̂. Which two cross terms vanish, and why?
   <details><summary>Answer</summary>Insert f: Y − f̂ = ε + (f − f̂); the cross term vanishes because ε has mean zero and is independent of D. Insert f̄: f − f̂ = (f − f̄) + (f̄ − f̂); its cross term vanishes because deviations from a mean average to zero.</details>
8. Where does degree 15's huge expected test error actually come from in this simulation?
   <details><summary>Answer</summary>Variance beyond each run's outermost training point (97% of it). Inside |x| ≤ 0.8 the variance is only 0.52, and the numerics are verified clean.</details>
9. Why does bagging help a deep tree but not a straight line?
   <details><summary>Answer</summary>Averaging cuts variance, not bias. A deep tree is variance-limited (0.046 → 0.022); a line is bias-limited (0.2034).</details>

## Revision schedule

| When | Activity |
|---|---|
| Immediately | Replay "Where the formula comes from" with captions off; say each step before it appears. |
| Day 1 | Recall questions; import the cards. |
| Day 3 | Re-derive the decomposition on paper, with each step's justification. |
| Day 7 | In the lab, change `f` and predict the best degree and λ before running. |
| Day 14 | Explain the ridge result (both terms falling first) using the fan picture. Then the cards. |

## Sources

- Hastie, T., Tibshirani, R., Friedman, J. *The Elements of Statistical Learning*, 2nd ed., Springer, 2009. Section 7.3, "The Bias–Variance Decomposition".
- James, G., Witten, D., Hastie, T., Tibshirani, R. *An Introduction to Statistical Learning*. Springer, 2013. Section 2.2.2.
- Geman, S., Bienenstock, E., Doursat, R. "Neural Networks and the Bias/Variance Dilemma." *Neural Computation* 4(1), 1992.
- Breiman, L. "Bagging Predictors." *Machine Learning* 24, 1996.
- Belkin, M., Hsu, D., Ma, S., Mandal, S. "Reconciling modern machine-learning practice and the classical bias–variance trade-off." *PNAS* 116(32), 2019.
