# Notes: self-attention lesson

## What I built
`self-attention.html`: a single-file, nine-section lesson built from the skill's template. It runs real scaled dot-product self-attention on "the cat sat on the mat".

- **Simulation:** 4-feature hand-designed embeddings [noun, verb, func, animate], plus hand-designed 4×3 W_Q, W_K and W_V. The code computes Q, K, V, raw QKᵀ, ÷√d_k, an optional causal mask, a row softmax and Z = AV. One `state` object drives the lab, the stepper, the live math and the readouts.
- **Lab (section 3):** an SVG stage. On the left, the query row sits above the key/value row, joined by curves whose width and opacity show the weights. The curves tween when the selection changes. On the right is a 6×6 heatmap that can show weights, raw scores or scaled+masked scores, with hover tooltips that give the full arithmetic. Controls: query select (or click a word or heatmap row), the √d_k toggle, the causal-mask toggle, the heatmap view select, a "Sweep queries" animation and live readouts.
- **"Why divide by √d_k?" panel:** seeded random N(0,1) query and keys with a d_k slider from 1 to 512. It shows the unscaled and scaled softmax bars side by side, the empirical std of q·k (about √d_k), and the largest p(1−p) as a proxy for gradient size.
- **Stepper (section 4):** 9 steps. X → Q=XW_Q → K, V → QKᵀ (with the worked dot product) → ÷√d_k → mask → softmax (s, eˢ, a rows plus bars) → a⊙V summed to z → Z=AV. The steps follow the lab's query, scaling and mask settings.
- **Math:** the equations, a symbol table, shapes, and live equations that use the selected query's real numbers.
- **Try it:** an editable sentence with a vocabulary of about 50 words. Unknown words get a seeded random embedding and are flagged. It recomputes the heatmap, the per-query bars and the strongest link per word.
- **Also included:** applications (6 cards), takeaways with a recap SVG, and a 5-question quiz with one prediction question and one numeric question.

## What I verified and how
- `scripts/check_html.py --screenshots`: PASS, 0 errors and 0 warnings. That run covered desktop and phone loads, 42 control interactions plus the theme toggle, and a check for horizontal overflow at 390px.
- I looked at the screenshots (desktop dark, desktop light, phone, a stepper step 4 shot and a phone stage shot) and fixed what they showed: labels with subscripts splitting apart because of flex, weight labels sitting on the curves, a truncated select option, cramped arcs on the phone stage that collided with the heatmap title, and equations clipping on the phone.
- I checked these claims with `probe.mjs` against the running page:
  - Query "sat" puts 0.49 on "cat" with scaling and 0.75 without (quiz Q2).
  - With the causal mask on, the first token puts 1.00 on itself and its row sums to 1.000 (quiz Q4).
  - In the √d_k demo, the std of q·k tracks √d_k: 0.96 / 1.68 / 2.87 / 8.10 / 16.08 for d_k = 1 / 3 / 8 / 64 / 256. At d_k = 256 the unscaled max weight is 1.000 and the scaled one is 0.427, matching the prose. The unscaled p(1−p) falls to 0.000.
- I prototyped the attention numbers in `node -e` before writing the prose. The live math shows s = 3.00/1.732 = 1.73, then a = 5.65/11.43 = 0.494, and z = [0.650, 0.114, 0.494]. I checked these by hand: e^1.73 = 5.65 and 4·1 + 5.65 + e^0.577 = 11.43.
- Quiz Q3: e²/(e²+2) = 0.787, with tolerance 0.01.

## Unsure / not verified
- The weights are hand-designed so the pattern can be read. The page says so in two places, but a learner could still over-read them as what a trained model does.
- The quiz's 5 options were spot-checked by reading, not clicked through in the browser. The checker's interaction pass did click the quiz buttons with no errors.
- Hover tooltips on SVG elements are in the code through `data-tip`, but I didn't look at them in a screenshot.
- KaTeX and fonts load from a CDN, so offline the math falls back to raw TeX. I didn't test this by blocking the CDN.
- The scratch build pieces (`lesson.js`, `lesson.css`, `main.html`, `assemble.py`) are in `scratch/`. The HTML deliverable is the assembled result.
