# Notes: k-means demo (baseline, no skill)

## What I built
`kmeans-demo.html`: one self-contained HTML file (no libraries, no network), canvas-based.

- k slider (1–8); changing it restarts with new starting centroids.
- Initialisation: random data points (Forgy), k-means++, or click to place centroids yourself.
- Stepping splits each iteration into its two halves: **assignment step** (points recolour to nearest centroid) and **update step** (centroids animate to the mean of their points). Next / Back (full undo history), Play/Pause with speed, Run to convergence, New starting centroids. Keyboard: Right, Left, Space, R.
- Convergence: declared when an assignment step after an update changes zero points. Status pill, iteration counter, inertia, points-changed count, and a plain-language explanation of each step.
- Visuals: dashed centroid trails, optional nearest-centroid region shading, optional point-to-centroid lines, distinct colour + shape per centroid, per-cluster counts, inertia-per-iteration chart, highlighted pseudocode line.
- Datasets: 3 blobs, 5 blobs, uneven sizes, uniform noise, rings, two moons, empty; click on the plot to add points.
- A "Things to try in class" section (local minima, k-means++, elbow, non-convex shapes, empty clusters).
- Light/dark via prefers-color-scheme; responsive single column below 880px.

## What I verified and how
In the built-in browser pane, via JS against a small `window.__km` test hook plus real clicks/keys:
- Default 3-blob run converges; inertia sequence strictly non-increasing; no console errors.
- Fuzz: k=8 on uniform/5 blobs/rings/moons/uneven, 10 random starts each (50 runs): all reached "done", inertia never increased, max 24 iterations.
- Back from Converged returns to the previous update/assign states correctly.
- Empty dataset: Next disabled, explanatory message shown.
- Manual mode: three real clicks placed centroids, Right-arrow stepping worked (screenshot checked).
- Mobile (375px): no horizontal scroll (scrollWidth = 375), layout stacks.
- Fixed during testing: iteration counter and "Converged after N" text were off by one; region shading was blocky (8px -> 4px cells).

## Unsure / not verified
- Dark mode not visually checked: the preview pane renders local files in light mode only.
- No screenshots saved to scratch/ (the browser tool returns them inline only).
- Empty clusters keep their centroid in place rather than re-seeding; documented on the page, but some courses teach re-seeding.
- "Iteration" counts one assignment + update pair; the inertia chart logs inertia after each assignment step.
