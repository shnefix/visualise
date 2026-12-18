# How the best ML explainers make their visuals

The foundation for v2. Each channel gets: what it does, the techniques to copy, and the rule v2 takes from it.

## Why v1 missed

v1 builds a **web page about a topic**: 9 scrolling sections (overview, intuition, lab, steps, math, example, applications, summary, quiz) with sliders. That is a textbook chapter with a dashboard inside it.

None of these channels make that. They make **a story that plays out on one screen**: a single question, one example that stays on screen the whole time, and objects that change shape in front of you instead of being swapped for new ones. You *watch* the idea get built. v2 has to be that, not a page.

---

## 1. Welch Labs: best for visualisation

**What it does**
- Opens with a **concrete mystery** taken from a real model or real data ("how does this network know this is a 7?"). Never "today we'll learn about X".
- Uses **one concrete example the whole way through**: the same image, the same token, the same neuron. You always know what you're looking at.
- **The camera travels through the structure.** It zooms from the whole network into one layer, then one weight, then back out. Scale changes are the transitions.
- **Real numbers from real models.** Actual weights and actual activations, not made-up ones.
- 3D only where depth means something (loss surfaces, decision boundaries bending in space). It's lit softly and nothing else on screen competes with it.
- Dark background, very few colours, and each colour means one thing for the whole video.
- **History as the story:** "In 1958 Rosenblatt tried… it failed because… so then…" The ideas appear in the order people discovered them.

**v2 rules**
- Start with a question about a concrete thing.
- Pick **one running example** and never drop it.
- Move between levels by zooming, not by cutting to a new scene.
- Every number on screen gets computed.

## 2. 3Blue1Brown

**What it does**
- **Objects never pop in or out. They transform.** A term in an equation slides over and *becomes* the arrow in the picture, and a matrix column *becomes* a basis vector. This is the signature move.
- **Colour links the symbol to the picture.** If x is yellow in the equation, x is yellow in the diagram. You can read the formula off the picture.
- **The picture comes first and the formula last.** By the time the formula shows up, it feels like shorthand for something you already saw.
- **"You could have invented this."** It asks the question, pauses, lets you guess, then shows the answer.
- Black background, Manim palette (blue, teal, yellow, a touch of red), a clean serif font for maths, nothing decorative.
- A slow pace with real pauses. One new thing on screen at a time, and everything else dims.

**v2 rules**
- Morph, don't replace, even across scenes.
- Each symbol has one colour shared by the equation and the visual.
- Intuition first, then the formula.
- Highlight one thing at a time and dim the rest.

## 3. StatQuest

**What it does**
- **Tiny datasets**: 3 to 6 points, small round numbers. Every calculation fits on screen.
- **No skipped steps.** It does the arithmetic out loud, line by line: "0.5 times 2 is 1, plus 0.3…".
- **Heavy signposting**: "First we…, then…, now that we know X, we can…". It recaps constantly.
- Simple, almost hand-drawn shapes, so the visuals never get in the way of the logic.
- It repeats the same procedure 2 or 3 times with different numbers until the pattern sticks.
- Small rewards ("BAM!") when a step lands.

**v2 rules**
- Use a small example with numbers you can compute in your head.
- Show the arithmetic explicitly the first time, then speed up on later passes.
- Put a visible signpost or progress map so the viewer always knows where they are.

## 4. Reducible

**What it does**
- **Problem-driven.** It states a hard problem, tries the obvious solution, **shows exactly where it breaks**, then fixes it. The algorithm comes out of a chain of failures and fixes.
- Manim style like 3b1b but more diagrammatic, with soft pastel colours and clean boxes and arrows.
- Good at algorithms and data structures: it shows the state of the data at each step (arrays filling, trees growing).

**v2 rules**
- Show a **naive attempt and its failure** before the real method, so the viewer can see why each design choice exists.
- For algorithms, show the data structure changing step by step.

## 5. Andrej Karpathy: best for explanation

**What it does**
- **Builds it from scratch.** It starts from nothing and adds one piece at a time until it works (micrograd, makemore, nanoGPT).
- **The smallest example that still works**, then scales up.
- **Ties every concept to real code.** "This is literally just these 3 lines."
- Checks as it goes: run it, print the number, confirm it matches.
- Honest about what's a detail and what's the core idea.

**v2 rules**
- Build up from zero, one component at a time.
- Optionally show the few lines of code that produce what's on screen.
- Every claim gets checked against the running simulation.

---

## Combined recipe for one v2 explainer

| Beat | From | What happens on screen |
|---|---|---|
| 1. Hook | Welch Labs | A concrete question about a concrete example |
| 2. Naive attempt | Reducible | The obvious approach, and where it fails |
| 3. Build it up | Karpathy + StatQuest | The mechanism added piece by piece on the running example, with real arithmetic and tiny numbers |
| 4. Morph to maths | 3b1b | Visual pieces slide into the equation, with matching colours |
| 5. Zoom out | Welch Labs | Pull back to the full-size model and show it working at scale |
| 6. Recap | StatQuest | A 3-line summary over the final frame |

**Medium:** a full-screen animated player (scenes, beats, play/pause/scrub, captions), **not** a scrolling page.

**Scope:** an explainer shows **one phenomenon and how it looks**, and nothing else. It has no fixed length. It runs as long as the phenomenon needs and stops there: no applications lists, no quizzes, no padding.

**Viewer:** knows the basics and wants depth, so it goes all the way into the mechanism and the real maths.

**Player features:** a chapter map you can click to jump to any beat. Hover any point, weight or cell for its exact value. Pause-and-predict beats wait for your guess before revealing the answer. At "tweak" beats you can change the running example and the scene re-runs live. A code panel (Python/NumPy) for the current scene is hidden by default.

**3D you can explore:** when a scene has real depth (loss surfaces, decision boundaries, embedding spaces, the layers of a network), it renders in 3D (Three.js). The viewer can **orbit, pan and zoom in or out at any moment**, whether the animation is playing or paused. The scripted camera moves (the Welch Labs fly-through) run unless the viewer grabs control. A "reset view" button hands the camera back to the script. Scenes with no depth stay flat 2D.
