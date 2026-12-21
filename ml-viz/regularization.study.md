# L1 and L2 regularization: study notes

**Player:** `regularization.html` · **Lab:** `python3 regularization.lab.py` · **Cards:** import `regularization.anki.txt` into Anki (File → Import)

## Core idea

A flexible model that only minimises its training error will use any weight, however large, that shaves off a little more error, including error that is pure luck. Regularization puts a price on weight size, so a weight only stays large if the data pays for it. **L2** (ridge) charges the square of each weight: it leans hard on big weights and barely touches small ones, so weights shrink and stay. **L1** (lasso) charges the absolute value: it leans equally hard on every weight, however small, so a weight the data hardly needs is pushed all the way to exactly zero.

## Before you start

One idea appears as a bridge in the player: **the loss as a landscape**. Each pair of weights is a place on a map, and the height is the training error there. For the two-feature house model the lowest place is (3, −2). Training walks downhill; regularization changes the landscape it walks on.

A slope is all the calculus you need: the slope of w² is 2w, and the slope of |w| is +1 for positive w, −1 for negative w, and undefined at 0, where the graph has a corner.

## The central equation

$$ J(\mathbf w, b) = \underbrace{\frac1n\sum_{i=1}^n (\hat y_i - y_i)^2}_{L_{\text{data}}} + \lambda\,P(\mathbf w), \qquad P_{L2}=\sum_j w_j^2, \quad P_{L1}=\sum_j |w_j| $$

**What it says.** Training now minimises two costs at once: how badly the model predicts the training data, and how big its weights are. λ is the exchange rate between them. λ = 0 is ordinary training. The baseline b is left out of P, because penalising it would only drag the average prediction away from the average price.

**Derivation: where the solution lands.** Take one standardised feature, whose best weight without a penalty is z. Up to a constant, its data loss is (w − z)².

1. J(w) = (w − z)² + λP(w). *Data loss plus price.*
2. At the lowest point the slope is zero, or changes sign. *Otherwise a small step would lower J.*
3. **L2:** 2(w − z) + 2λw = 0. *Slope of a square, twice.*
4. So w = z / (1 + λ). *Collect w.* The weight is **divided** by something: it is zero only if z is zero.
5. **L1, if w > 0:** 2(w − z) + λ = 0, so w = z − λ/2. *The slope of |w| is 1.* This only makes sense while z > λ/2.
6. **L1, if w < 0:** by symmetry w = z + λ/2, valid while z < −λ/2.
7. **L1, otherwise** (|z| ≤ λ/2): no point on either side works, so the lowest point is the corner, w = 0. **Watch this step.** Just right of 0 the slope is λ − 2z ≥ 0; just left it is −λ − 2z ≤ 0. Both sides climb away from 0.
8. Together: w = sign(z) · max(|z| − λ/2, 0). A fixed amount is **subtracted**, and the result stops at zero. This is the *soft threshold*.

With λ = 1: a weight of z = 3.0 becomes 1.5 under L2 and 2.5 under L1. A weight of z = 0.4 becomes 0.2 under L2 and exactly 0 under L1. L1 is gentler on the big one and fatal to the small one.

With several features, L2 has a direct formula, (G + λI)w = c. L1 has none, so the lab applies step 8 to one weight at a time until nothing changes (coordinate descent).

*Reconstruct it:* write J for one weight, set the slope to zero, and ask what is different at w = 0.

## Symbols

| Symbol | Meaning | Shape | In the example |
|---|---|---|---|
| **w** | the weights, one per feature | (p,) | (3, −2, 1.5, −0.8) |
| b | baseline, never penalised | scalar | 20, in units of €10,000 |
| λ | strength of the penalty, chosen on validation data | scalar ≥ 0 | 0.22 is best for L2 on the curve |
| L_data | mean squared miss on the training data | scalar | 0.28 with no penalty |
| P(**w**) | size of the weights | scalar | 13 (L2) or 5 (L1) for (3, −2) |
| G | average product of each pair of centred features | (p, p) | 4 × 4 for the four-feature model |
| c | average product of each centred feature with the centred price | (p,) | length 4 |

## Shapes

| Quantity | Shape | Rule |
|---|---|---|
| X | (n, p) | 14 × 11 for the curve, 40 × 4 for the bars |
| X @ w + b | (n,) | (n, p) times (p,) |
| Xᵀ(X @ w + b − y) | (p,) | one slope per weight |
| penalty slope: 2λw or λ·sign(w) | (p,) | same shape as w, so the two add |

## Worked numbers

**Penalties.** For (3, −2): L2 = 9 + 4 = 13 and L1 = 3 + 2 = 5. Shrinking the first weight from 3 to 2 saves 5 under L2; shrinking a weight from 1 to 0 saves only 1.

**Same training accuracy given up (6.52 each), different result:**

| | area | distance | condition | noise |
|---|---|---|---|---|
| no penalty | 3 | −2 | 1.5 | −0.8 |
| L2, λ = 2.96 | 0.53 | −0.19 | 0.38 | −0.20 |
| L1, λ = 2.4 | 0.80 | 0 | 0.30 | 0 |

**The budget picture.** Inside a circle of radius 1.5 the best point is (1.34, −0.67). Inside a diamond of size 1 it is (1.00, 0): a corner.

**The wiggly curve, 11 weights, average squared miss:**

| | training | unseen | weights in use |
|---|---|---|---|
| no penalty | 0.28 | 31.60 | 11 |
| best L2, λ = 0.22 | 8.87 | 8.90 | 11 |
| best L1, λ = 1.78 | 10.12 | 6.06 | 3 |
| L2 far too strong, λ = 30 | 74.95 | 45.33 | 11 |

Each best λ was chosen on these same unseen houses, so 8.90 and 6.06 are slightly flattering. An honest final score needs a third, untouched set.

## Mental model

A price on weight size, paid out of training accuracy. Square price: the pull fades near zero, so everything shrinks and stays (circle, no corners). Absolute price: the pull never fades, so weak weights reach zero (diamond, corners on the axes). λ sets the price; unseen data tells you which price is right.

## Misconceptions

- **"L1 always makes some weights zero."** Only if the pull beats the data's tug on some feature. With a generous budget the ring touches an edge of the diamond and both weights survive (chapter 9).
- **"L2 can never give a zero."** It can if z happens to be exactly zero. It just doesn't *produce* zeros: z / (1 + λ) is nonzero whenever z is.
- **"A high penalty means bad predictions."** The penalty never looks at a prediction. (3, −2) has the highest accuracy *and* a penalty of 13.
- **"Regularization improves training accuracy."** Training error can only rise with λ. The lab asserts it for every λ in the sweep.
- **"The same λ means the same strength for L1 and L2."** They charge in different units. The fair comparison above needed 2.4 for one and 2.96 for the other.

## Transfer and limits

**Many features, few examples.** With 20 features, 30 examples and only 3 weights that matter, the unseen error is 12.24 with no penalty, 6.07 with L2 (all 20 kept) and 4.76 with L1 (10 kept, including the right 3). L1 wins because its assumption, that few features matter, is true here. It still kept 7 useless ones: the λ that predicts best is usually too weak to select perfectly.

**Twin features.** With a correlation of 0.95, L1 lands on (2.40, 0) and L2 on (1.12, 0.92). Is L1's choice reliable? Redrawing the houses 200 times, L1 favours living area in 97% of the draws when it really is the better twin, but in 46% when both matter equally. A dropped feature is not proof of a useless one.

**Scale.** Write area in a unit ten times smaller and, with the same λ, its weight stays at 2.04 instead of 0.80 (converted back), and distance returns at −0.32, because the penalty only sees the now tiny number. Standardise first.

**Assumptions.** Linear model, squared error, standardised features. In a neural network the loss is not a bowl, so the exact-zero argument holds for one weight near its optimum, not for the whole network.

## What the picture simplifies

- The bowl shows two weights. Real models have thousands, and the diamond becomes a shape with far more corners and edges, which makes zeros more common, not less.
- The one-weight scene keeps the data's tug constant at 0.6. In reality it weakens as the weight grows towards its best value; the conclusion at zero is the same.
- All data is synthetic, and the seed was picked so that overfitting is easy to see. The sizes of the improvements are specific to it. The direction of the λ effects on training error is not.

## In real systems

- **Weight decay** is L2 inside the optimiser. With plain SGD the two are the same; with Adam they are not, which is why AdamW exists.
- **Wide data** (genes, words, one-hot categories) is where L1 is most useful: a model with few active features is cheaper to collect data for and easier to explain.
- **Elastic net** mixes both penalties: zeros from L1, and twins kept together by L2.

## Code

`python3 regularization.lab.py` runs in about ten seconds. Part 1 rebuilds the houses and both fits in NumPy and checks the optimality conditions. Part 2 trains the same models in PyTorch, with `weight_decay` for L2 and `softshrink` for L1, and shows that adding λ|w| to the loss under plain SGD never lands on exact zeros. Part 3 runs the λ sweep, the twins, the scaling trap and the 20-feature problem. `regularization.practice.py` is the same lab with the key lines blank.

## Active recall

1. **Explain** without formulas why L1 can give an exact zero and L2 usually can't.
   <details><summary>Answer</summary>L2's pull is proportional to the weight, so it fades as the weight shrinks, and any small tug from the data balances it before zero. L1's pull stays the same size right up to zero, so a tug weaker than that pull can't move the weight out of the corner.</details>
2. **Reconstruct** the one-weight solutions for both penalties, starting from (w − z)² + λP(w).
   <details><summary>Answer</summary>L2: 2(w − z) + 2λw = 0, so w = z/(1 + λ). L1: w = sign(z)·max(|z| − λ/2, 0), because for |z| ≤ λ/2 the slope is upwards on both sides of 0.</details>
3. **Compute**: z = 0.4 and λ = 1. What does each penalty give?
   <details><summary>Answer</summary>L2: 0.4/2 = 0.2. L1: 0.4 is below λ/2, so exactly 0.</details>
4. **Predict**: you double λ from its best value. What happens to the training error and the unseen error?
   <details><summary>Answer</summary>Training error rises (it never falls with λ). Unseen error rises too, because you are past the sweet spot and moving towards underfitting.</details>
5. **Justify** leaving b out of the penalty.
   <details><summary>Answer</summary>b sets the average level, not the wiggliness. Shrinking it would push all predictions towards zero, and the result would depend on where you put the zero of the target.</details>
6. **Transfer**: a colleague's lasso keeps "income in euros" and drops "age in years". What do you ask first?
   <details><summary>Answer</summary>Whether the features were standardised. Income has huge numbers, so it needs a tiny weight and almost escapes the penalty.</details>
7. **Limit**: lasso dropped a feature. Name a reason it may still matter.
   <details><summary>Answer</summary>It may have a strongly correlated twin that was kept instead. With equally useful twins, the choice depends on the sample.</details>
8. **Connect**: what is weight decay, and when does it differ from L2?
   <details><summary>Answer</summary>Shrinking every weight by a small fraction at each step. It equals an L2 penalty under plain SGD, but not under Adam, which rescales the penalty's gradient per weight.</details>

## Revision schedule

| When | Activity |
|---|---|
| Immediately | Draw the circle and the diamond with a ring touching each. Write J and both penalties from memory. |
| Day 1 | Answer the recall questions without the player. Rewatch only the chapters you missed. |
| Day 3 | Fill in `regularization.practice.py`, then change the 20-feature problem so that all 20 matter a little. Which penalty wins now? |
| Day 7 | Derive the soft threshold again and explain it aloud, including the scaling trap. |
| Day 14 | Connect it to bias and variance: which one does λ raise, and which does it lower? |

## Sources

- R. Tibshirani, "Regression Shrinkage and Selection via the Lasso", *Journal of the Royal Statistical Society, Series B*, 1996.
- A. E. Hoerl and R. W. Kennard, "Ridge Regression: Biased Estimation for Nonorthogonal Problems", *Technometrics*, 1970.
- T. Hastie, R. Tibshirani and J. Friedman, *The Elements of Statistical Learning*, 2nd edition, Springer, 2009, section 3.4.
- I. Loshchilov and F. Hutter, "Decoupled Weight Decay Regularization", ICLR 2019.
