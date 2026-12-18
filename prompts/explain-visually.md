# Prompt: explain something visually (ml-explainer)

Copy everything in the box, fill in the `[...]` parts, and send it. Leave any line as `[you pick]` and Claude will choose.

```
/ml-explainer [TOPIC, e.g. "batch normalisation", "how a decision tree splits", "backprop through one neuron"]

Make this the video my favourite channels haven't uploaded yet: an interactive HTML player in the style of Welch Labs and 3Blue1Brown, explained the way Karpathy would.

The phenomenon (what I should SEE happen): [one sentence, or "you pick the most central one"]
The question it opens with: [a concrete question about the example, or "you pick"]
Running example: [the smallest case, e.g. "3 points", "a 5×5 image", "4 tokens", or "you pick"]
Naive attempt that fails first: [e.g. "plain averaging", "grid search", or "you pick"]
Knob for the "Your turn" tweak: [e.g. learning rate, k, temperature, kernel size, or "you pick"]
Stage: [2D / 3D / you pick]
My level: strong in Python, NumPy and PyTorch; weaker in maths. Don't explain code basics, but bridge any shaky maths (partial derivatives, chain rule, matrix shapes, conditional probability) on the running example. Show the real mechanism and derive the real maths.
Companion: [study notes + lab + Anki cards (default) / just the animation]

Must have:
- one phenomenon on one stage, with no overview, applications or quiz sections
- every number on screen computed by the page's own simulation
- at least one morph from picture to formula, with shared colours
- 2–3 pause-and-predict moments and one live tweak with a computed verdict
- hover for exact values, a chapter map, and a NumPy code panel
- one self-contained file at ml-viz/[slug].html, checked at desktop and phone size
- next to it: [slug].study.md (derivation, recall questions, transfer, sources), [slug].lab.py (NumPy, plus PyTorch if relevant, reproducing every number) and [slug].anki.txt

[Optional extras: "make it a series of N episodes", "also make an offline copy", "keep it under 3 minutes"]
```

## Shortest version

The skill fills in everything else itself:

```
/ml-explainer [TOPIC]
```

## Filled-in example

```
/ml-explainer dropout

The phenomenon: randomly silencing neurons during training stops the network from leaning on any single one, so it generalises.
Running example: a 2-4-1 network fitting 6 noisy points.
Naive attempt that fails first: a bigger network with no regularisation, which overfits.
Knob for the tweak: the drop probability p.
Stage: 2D.
My level: strong code, weaker maths. Bridge the maths I'm likely missing.
```
