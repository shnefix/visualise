# Notes: k-means clustering lesson

## What I built
`kmeans-clustering.html` is a single self-contained file built from the skill template, with all nine sections. KaTeX is the only CDN dependency; everything else is plain Canvas and SVG.

- **Lab (section 03):** a 2-D scatter on a 10×10 world with seeded data.
  - Controls: dataset (4 blobs, 1 big + 2 small blobs, two moons, uniform), k slider (1–8), start method (random data points, k-means++, custom), and a "Random start #" slider (1–40).
  - Buttons: Back, Step (its label names the next move, "Step: assign" or "Step: update"), Play/Pause, To end, Reset.
  - Toggles for nearest-centroid (Voronoi) shading and centroid trails.
  - The run is precomputed as snapshots (init, then assign/update pairs, ending with an assign where 0 points switch), so Back and jumping are exact.
  - Update steps tween the centroids and draw orange arrows from the old to the new position. Points that switched at an assign step get orange rings.
  - Hovering a point draws its distance lines and lists ‖x−μj‖² for every centroid. At iteration 0 you can drag the centroids to make a custom start. Clicking empty space adds a point.
  - Readouts: iteration, last move, J, points switched, largest centroid move, converged status.
  - Two mini charts: J per step (dots after an assign, squares after an update) and an elbow chart (best final J over 10 k-means++ starts for k = 1–8, with a ring showing where the current run ends).
- **Stepper (section 04):** a fixed run (4 blobs, k = 4, random start #1), 9 steps. All step text is generated from the simulation numbers (points switched, J values, largest move).
- **Math (section 05):** the objective, assign and update equations, a table of symbols, and why the algorithm must stop. A live card shows the current J and the distances from x₁ to each centroid, read from the lab's state.
- **Try it (section 06):** 10 coffee-shop customers in an editable table (visits per month, spend in €), k from 1 to 4. It runs k-means++ (best of 5 starts) and updates the scatter and the centroid summary live. Inputs are clamped, and NaN is ignored.
- **Other sections:** 6 application cards, takeaways with a recap loop diagram in SVG, and a 5-question quiz. Two quiz questions ask students to predict what the lab will do.

## How I verified it
- `check_html.py --screenshots`: PASS with 0 errors and 0 warnings. That covers about 114 real-time control interactions, the theme toggle and a check for horizontal overflow at 390px.
- I read the screenshots: desktop dark, desktop light and phone, sliced. They led to three fixes:
  - The stage was shorter than the control panel, leaving a large gap, so I moved the legend and charts under the stage.
  - On phones the Step controls came after both charts, so I reordered them with `display: contents` and `order`.
  - The fifth application card sat alone on its row, so I added a sixth card and made it a 3-column grid.
  - I also gave the chart x-axis labels more room.
- I checked claims with `probe.mjs` against the running page:
  - Default run (blobs, k = 4, random #1): converges at iteration 4 with J = 166.90.
  - Start #10: J = 561.48 after 11 iterations. Simulating the same code in Node showed two centroids splitting the top-right blob (15/25 points) and one centroid covering both bottom blobs. This matches quiz question 3.
  - k = 1: after assign and update J = 2029.2 (the centroid is at the mean), and the next assign shows converged. Matches quiz question 1.
  - All 9 stepper texts read back: J goes 1447.5 → 616.3 → 434.1 → 259.8 → 186.9 → 166.9; 31 and then 9 points switch.
  - Customers with k = 3 form {Ana, Ben, Chloe}, {Gus, Hana, Ivo}, {Dev, Eva, Femi, Jun}, J = 33.91.
- Other quiz numbers come from Node runs of the same engine code:
  - Elbow values 2029, 1088, 578, 167, 146, 131.
  - Two moons, k = 2: purity about 76–78% for random starts 1–3, which is the "about a quarter wrong" claim.
- One probe run found a bug: a tween loop error when Step was clicked during an animation. I fixed it and re-ran the probe with clean results.
- I tested pointer interactions with synthetic PointerEvents: centroid tooltip, dragging a centroid (switches to Custom and recomputes), clicking to add a point (n goes from 160 to 161), and the point-hover tooltip with distances.

## Unsure / not verified
- I did not test real touch on a phone. Dragging uses pointer events and should work, but it is untested on a device.
- The moons "about a quarter" claim was checked with random starts 1–3 only. Other starts or k-means++ may give slightly different numbers.
- The reduced-motion path (no tween) and the offline KaTeX fallback come from the template and were not exercised separately.
- The application facts (FAISS IVF uses k-means, HuBERT uses k-means pseudo-labels) are from my own knowledge, not checked against sources in this session.
- The legend's "cluster colours" swatch is a gradient of the first four cluster colours. Cluster identity is also shown by the numbered centroid discs and the tooltips, not by colour alone.
