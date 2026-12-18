# Notes: activation-functions quick visual

## What I built
`activation-functions.html`, a deliberately light page (the request said "quick... nothing fancy"). It was built from the skill's `assets/template.html`. There are four sections: Overview, Side-by-side plots, Formulas and Quiz. The template's stepper, try-it, applications and summary sections were left out on purpose, per SKILL.md "Match depth to the ask".

- There are three canvas plots in a row (ReLU, sigmoid, tanh) on **identical axes** (x from −5 to 5, y from −1.25 to 1.75), so the shapes compare directly. On phones they stack.
- The function is a solid violet line (hidden/activation role). The derivative is a dashed orange line (gradient role). The probe input is cyan.
- One shared x slider moves a probe through all three plots at once. Hovering a plot (mouse) or dragging on it (touch) also moves it. Each plot shows f(x) and f′(x) readouts.
- A "Show derivatives" checkbox hides or shows the dashed curves.
- The formulas are in KaTeX, with a live "Now: x = …" line under each one. There is one note on tanh(x) = 2σ(2x) − 1.
- The quiz has 2 questions: the peak of σ′, and a predict question about which derivative is exactly 0 at x = −3.

## Verification
- `scripts/check_html.py --screenshots`: PASS, 0 errors. Its one warning is the expected "missing lesson sections" for a light page. There was no phone overflow, and 7 control interactions plus the theme toggle ran without errors.
- I viewed the screenshots in dark, light and phone (390px) modes. The curves recolor in light mode, labels don't overlap, and the plots stack on phone.
- `scripts/probe.mjs` set the slider to x = 1.5, 0, 3, −3, −5 and 5 and read all the readouts. The results matched values computed independently in `node -e`:
  - σ′(0) = 0.25
  - tanh′(0) = 1
  - At x = −3: ReLU′ = 0, σ′ = 0.0452, tanh′ = 0.0099. These are the numbers quoted in the quiz explanation.
  - At x = 3: tanh′ (0.0099) < σ′ (0.0452). This supports the "tanh flattens faster" note.
- I changed the default x from 1 to 1.5 after the first screenshot. At x = 1, ReLU's f and f′ dots sat on top of each other.
- After toggling the derivatives checkbox, `data-errors` was empty.

## Unsure / not verified
- ReLU′(0) is shown as 0, following the usual framework convention. The formula card says it is undefined there.
- For x > 1.75 the ReLU line runs off the top of the plot, so its f-dot is hidden there; the readout still shows the value. The card notes that the line continues above the plot.
- I did not test the real touch-drag feel on a physical phone. Headless Chrome's minimum width is 500px for loading; overflow was checked at 390px.
- In the full-page desktop screenshot, a darker band appears behind the section heading. I believe this is an artifact of the fixed background in full-page capture, since the viewport screenshot (`scratch/plots.png`) looks clean.
