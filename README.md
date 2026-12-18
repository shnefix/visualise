<div align="center">

<img src="docs/logo.png" width="96" alt="visualise logo">

# visualise

**Machine learning ideas, explained the way the best YouTube channels do it, as interactive players you can pause, orbit and poke.**

Every explainer here is a single HTML file that plays like a video: one question, one running example and one stage.<br>
Each number on screen is computed live by the page's own simulation, and you can stop at any moment to drag, zoom, hover and tweak.

<br>

![Explainers](https://img.shields.io/badge/explainers-6-F4D345?style=flat-square&labelColor=0b0d10)
![Single file](https://img.shields.io/badge/format-single%20HTML%20file-5fd4b4?style=flat-square&labelColor=0b0d10)
![3D](https://img.shields.io/badge/stage-Three.js%20%2F%20SVG-a78bfa?style=flat-square&labelColor=0b0d10)
![Narration](https://img.shields.io/badge/narration-Kokoro%20TTS%20(local)-f472b6?style=flat-square&labelColor=0b0d10)
![Built with](https://img.shields.io/badge/built%20with-Claude%20Code-d97757?style=flat-square&labelColor=0b0d10)

### [▶&nbsp; Open the live gallery](https://shnefix.github.io/visualise/ml-viz/)

<sub>Runs in your browser: nothing to install. Best on a desktop with WebGL.</sub>

<br>

<img src="docs/screenshots/gradient-descent.png" alt="Gradient descent explainer: a ball rolls down a 3D loss surface, with the fitted line and loss curve in side panels" width="860">

<sub><i>Gradient descent, chapter 3: the steps shrink by themselves as the bowl flattens. The loss curve and fitted line on the right update with the ball.</i></sub>

</div>

<br>

## Contents

- [The idea](#the-idea)
- [Gallery](#gallery)
- [Every HTML example](#every-html-example)
- [Inside the player](#inside-the-player)
- [Quick start](#quick-start)
- [Make your own](#make-your-own)
- [How an explainer is built](#how-an-explainer-is-built)
- [Repository layout](#repository-layout)
- [From v1 to v2](#from-v1-to-v2)
- [Evaluation](#evaluation)
- [Credits](#credits)

<br>

## The idea

Most "interactive ML tutorials" are textbook chapters with a slider bolted on: an overview, some intuition, a lab, a quiz. The explainers people actually remember, from **Welch Labs**, **3Blue1Brown**, **StatQuest**, **Reducible** and **Andrej Karpathy**, work differently. They tell **one story on one screen**, and you *watch* the idea being built.

These explainers follow the same rules:

| | Rule | Where it comes from |
|---|---|---|
| 🎯 | **Open with a concrete question**, never "today we'll learn about X" | Welch Labs |
| 🧩 | **One small running example** that stays on screen the whole time (3 points, 4 tokens, a 7×7 image) | StatQuest |
| 🔢 | **Every number is computed by the page**, never typed in by hand | Welch Labs |
| 🔀 | **Objects morph instead of being swapped**. Labels fly off the picture into the formula and keep their colours | 3Blue1Brown |
| 🎨 | **Each colour means one thing** in the picture and the equation alike | 3Blue1Brown |
| ❌ | **The naive attempt fails first**, so the real method has a reason to exist | Reducible |
| 🐍 | **The code is the formula.** A NumPy panel shows the same maths you just watched | Karpathy |
| ✋ | **Pause and predict**, then a live **"your turn"** tweak with a computed verdict | All of them |

<br>

## Gallery

All six explainers live in [`ml-viz/`](ml-viz) and are hosted on GitHub Pages, so every **▶ Play it** link opens the running explainer in your browser. The [launcher page](https://shnefix.github.io/visualise/ml-viz/) lists them all, and [every HTML file](#every-html-example) is listed further down.

<table>
<tr>
<td width="50%" valign="top">

### 📉 [Gradient descent](https://shnefix.github.io/visualise/ml-viz/v2/gradient-descent.html)
**3D · 30 beats · ~5 min**<br>
[**▶ Play it**](https://shnefix.github.io/visualise/ml-viz/v2/gradient-descent.html) · [view source](ml-viz/v2/gradient-descent.html)

Three points and a terrible line. Grid search is too slow, so the grid dots lift into a loss surface and a ball walks downhill. Then you see η = 0.9 overshoot, η = 1.2 blow up and η = 0.02 crawl.

*The quality bar the other explainers are measured against.*

</td>
<td width="50%" valign="top">

<img src="docs/screenshots/gradient-descent.png" alt="Gradient descent">

</td>
</tr>
<tr>
<td width="50%" valign="top">

<img src="docs/screenshots/attention.png" alt="Attention">

</td>
<td width="50%" valign="top">

### 🔍 [Attention](https://shnefix.github.io/visualise/ml-viz/attention.html)
**3D · 31 beats · ~7 min · 🔊 narrated**<br>
[**▶ Play it**](https://shnefix.github.io/visualise/ml-viz/attention.html) · [view source](ml-viz/attention.html)

*"the muddy river bank"*: is it a riverbank or a money bank? Watch bank's query score every key, see softmax bend the ramp into weights (river 49%), and the value vectors chain head to tail until bank turns from 45° to 26° and leans toward water.

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 🧱 [Convolution](https://shnefix.github.io/visualise/ml-viz/cnn.html)
**2D · 24 beats · ~4 min**<br>
[**▶ Play it**](https://shnefix.github.io/visualise/ml-viz/cnn.html) · [view source](ml-viz/cnn.html)

A dense neuron learns a template for a vertical stroke and scores **0** the moment the stroke moves. Nine shared weights fix it: the kernel slides, the feature map peaks at 6, and the peak follows the stroke wherever it goes (translation equivariance).

</td>
<td width="50%" valign="top">

<img src="docs/screenshots/convolution.png" alt="Convolution">

</td>
</tr>
<tr>
<td width="50%" valign="top">

<img src="docs/screenshots/rag.png" alt="Retrieval-augmented generation">

</td>
<td width="50%" valign="top">

### 📚 [Retrieval-augmented generation](https://shnefix.github.io/visualise/ml-viz/rag.html)
**3D · 29 beats · ~5 min**<br>
[**▶ Play it**](https://shnefix.github.io/visualise/ml-viz/rag.html) · [view source](ml-viz/rag.html)

*"I opened my laptop 3 weeks ago. Can I still return it?"* Keyword matching fails ("return" ≠ "refunds"). Words become arrows, chunks land on a sphere, and a top‑k cone catches exactly the two chunks the answer needs. Then you find out why a fixed k is a guess.

</td>
</tr>
</table>

### 🎓 Series: *RAG over statistical yearbooks*

A two-episode series built around a real internship project (PFE): answering questions **exactly, with a source for every figure**, from five years of official statistical yearbooks that each print the same table differently.

<table>
<tr>
<td width="50%" valign="top">

<img src="docs/screenshots/pfe-rag-pipeline.png" alt="Episode 1: From yearbooks to answers">

#### Episode 1 · [From yearbooks to answers](https://shnefix.github.io/visualise/ml-viz/pfe-rag-pipeline.html)
**3D · 33 beats · ~7 min · 🔊 narrated**<br>
[**▶ Play it**](https://shnefix.github.io/visualise/ml-viz/pfe-rag-pipeline.html) · [view source](ml-viz/pfe-rag-pipeline.html)

Parse, harmonise and merge five inconsistent yearbooks into one SQL grid with full lineage. Embed chunks for search, route the question to SQL for exact figures, and let the LLM write the sentence without ever typing a digit itself. Includes a chunk-size experiment you can drive.

</td>
<td width="50%" valign="top">

<img src="docs/screenshots/pfe-search-labels-finetune.png" alt="Episode 2: Find, match, teach">

#### Episode 2 · [Find, match, teach](https://shnefix.github.io/visualise/ml-viz/pfe-search-labels-finetune.html)
**3D · 31 beats · ~8 min · 🔊 narrated**<br>
[**▶ Play it**](https://shnefix.github.io/visualise/ml-viz/pfe-search-labels-finetune.html) · [view source](ml-viz/pfe-search-labels-finetune.html)

Embeddings against BM25, merged with reciprocal rank fusion. Label matching with a confidence threshold you set. Rebasing a price index, contrastive fine-tuning on analyst jargon, and why LoRA trains 0.39% of the weights.

</td>
</tr>
</table>

> [!NOTE]
> The narrated explainers are ~4 MB because the voice-over is baked in as MP3 clips, so the file still plays offline. The silent ones are under 100 KB.

<br>

## Every HTML example

Every page made in this project, playable live. Each one is a single self-contained HTML file: open it, and that's the whole app.

#### The explainers

| | Explainer | Stage | Size | |
|---|---|---|---|---|
| 📉 | **Gradient descent** (v2, the quality bar) | 3D | 68 KB | [▶ Play](https://shnefix.github.io/visualise/ml-viz/v2/gradient-descent.html) · [source](ml-viz/v2/gradient-descent.html) |
| 🔁 | **Backpropagation** (+ study notes, lab, Anki cards) | 3D | 90 KB | [▶ Play](https://shnefix.github.io/visualise/ml-viz/backprop.html) · [source](ml-viz/backprop.html) · [notes](ml-viz/backprop.study.md) · [lab](ml-viz/backprop.lab.py) · [cards](ml-viz/backprop.anki.txt) |
| 🎯 | **Bias and variance** 🔊 (+ study notes, lab, Anki cards) | 2D | 6.6 MB | [▶ Play](https://shnefix.github.io/visualise/ml-viz/bias-variance.html) · [source](ml-viz/bias-variance.html) · [notes](ml-viz/bias-variance.study.md) · [lab](ml-viz/bias-variance.lab.py) · [cards](ml-viz/bias-variance.anki.txt) |
| 🔍 | **Attention** 🔊 | 3D | 3.7 MB | [▶ Play](https://shnefix.github.io/visualise/ml-viz/attention.html) · [source](ml-viz/attention.html) |
| 🧱 | **Convolution** | 2D | 68 KB | [▶ Play](https://shnefix.github.io/visualise/ml-viz/cnn.html) · [source](ml-viz/cnn.html) |
| 📚 | **Retrieval-augmented generation** | 3D | 84 KB | [▶ Play](https://shnefix.github.io/visualise/ml-viz/rag.html) · [source](ml-viz/rag.html) |
| 🎓 | **PFE ep. 1: From yearbooks to answers** 🔊 | 3D | 3.7 MB | [▶ Play](https://shnefix.github.io/visualise/ml-viz/pfe-rag-pipeline.html) · [source](ml-viz/pfe-rag-pipeline.html) |
| 🎓 | **PFE ep. 2: Find, match, teach** 🔊 | 3D | 4.0 MB | [▶ Play](https://shnefix.github.io/visualise/ml-viz/pfe-search-labels-finetune.html) · [source](ml-viz/pfe-search-labels-finetune.html) |
| 🗂️ | **Launcher page** for all of the above | | 4 KB | [▶ Open](https://shnefix.github.io/visualise/ml-viz/) · [source](ml-viz/index.html) |

#### Earlier work

Kept for comparison. These are the scrolling, lesson-style pages that came before the video-style player (see [From v1 to v2](#from-v1-to-v2)).

| | Page | What it is | |
|---|---|---|---|
| 🕰️ | **Gradient descent & optimizers (v1)** | The first attempt: 9 sections, SGD/Momentum/RMSProp/Adam racing on 3D surfaces | [▶ Open](https://shnefix.github.io/visualise/ml-viz/v1/gradient-descent.html) · [source](ml-viz/v1/gradient-descent.html) |
| 🧪 | **Eval review** | Every eval output below, side by side, with grades | [▶ Open](https://shnefix.github.io/visualise/ml-visualizer-workspace/review-iteration-1.html) · [source](ml-visualizer-workspace/review-iteration-1.html) |

#### Eval outputs: with the skill vs. without

The same three prompts built twice, once with the (lesson-style) skill and once by plain Claude Code. See [Evaluation](#evaluation) for the scores.

| Prompt | With skill | Without skill |
|---|---|---|
| **Activation functions** (quick) | [▶ ReLU vs Sigmoid vs Tanh](https://shnefix.github.io/visualise/ml-visualizer-workspace/iteration-1/activation-functions-quick/with_skill/outputs/activation-functions.html) | [▶ Activation Functions](https://shnefix.github.io/visualise/ml-visualizer-workspace/iteration-1/activation-functions-quick/without_skill/outputs/activation-functions.html) |
| **k-means clustering** | [▶ k-means clustering](https://shnefix.github.io/visualise/ml-visualizer-workspace/iteration-1/kmeans-clustering/with_skill/outputs/kmeans-clustering.html) | [▶ K-Means Step by Step](https://shnefix.github.io/visualise/ml-visualizer-workspace/iteration-1/kmeans-clustering/without_skill/outputs/kmeans-demo.html) |
| **Self-attention (Q, K, V)** | [▶ Self-Attention, Step by Step](https://shnefix.github.io/visualise/ml-visualizer-workspace/iteration-1/self-attention-qkv/with_skill/outputs/self-attention.html) | [▶ Self-Attention, Step by Step](https://shnefix.github.io/visualise/ml-visualizer-workspace/iteration-1/self-attention-qkv/without_skill/outputs/self-attention.html) |

> [!TIP]
> GitHub shows `.html` files as source code. Use the **▶** links to run them, or clone the repo and open any file locally.

<br>

## Inside the player

Every explainer shares the same engine, so the controls work the same way in all of them.

```
+--------------------------------------------------------------------------+
| +- worked numbers -+                               +- side panels -----+ |
| | q.k = (0.52, ..) |                               | data, loss curve, | |
| +------------------+         THE STAGE             | pipeline map      | |
|                    3D (Three.js) or 2D (SVG)       +-------------------+ |
|                orbit . zoom . pan . hover for values                     |
|                                                                          |
|                         3 . QUERY, KEY, VALUE                            |
|          caption with live numbers, coloured to match the stage          |
|                                                                          |
| |< > >|  The question ==|== Naive mixing ==|== Query, key... ==  1x V CC |
+--------------------------------------------------------------------------+
```

| Key | Action |
|---|---|
| <kbd>Space</kbd> | Play / pause |
| <kbd>←</kbd> <kbd>→</kbd> | Previous / next beat |
| <kbd>Home</kbd> <kbd>End</kbd> | Jump to start / end |
| <kbd>C</kbd> | Show the NumPy code panel |
| <kbd>T</kbd> | Hide / show the transcript |
| <kbd>V</kbd> | Narration on / off (narrated explainers) |
| <kbd>R</kbd> | Reset the camera to the script's view |

- **Chapter map**: the segmented timeline along the bottom, labelled by chapter. Click or drag along it to scrub to any moment.
- **Pause and predict**: at key beats the video stops and asks you a question, then carries on once you answer.
- **Your turn**: a live control (learning rate, softmax scale, k, stroke position, threshold…). The page computes a verdict for whatever you choose.
- **Works on phones**: each layout is checked at desktop and phone sizes.

<br>

## Quick start

The quickest way is the **[live gallery](https://shnefix.github.io/visualise/ml-viz/)**: nothing to install. To run them locally, clone the repo and open a file:

```bash
git clone --recurse-submodules https://github.com/shnefix/visualise.git
```

```bash
xdg-open visualise/ml-viz/index.html
```

On macOS use `open`. The 3D explainers need a browser with WebGL, and the online versions load Three.js and KaTeX from a CDN. For a fully offline copy, see [below](#offline-copies-series-and-narration).

<br>

## Make your own

The explainers are made with **[ml-explainer](https://github.com/shnefix/ml-explainer)**, a Claude Code skill included here as a submodule in [`.claude/skills/ml-explainer`](.claude/skills/ml-explainer). Open this folder in Claude Code and ask:

```
/ml-explainer batch normalisation
```

or just say *"explain backprop visually"* or *"make a Welch Labs style animation of PCA"*. The result is written to `ml-viz/<topic>.html`, with three small companion files next to it:

| File | What it's for |
|---|---|
| `<topic>.study.md` | The full derivation (every step justified), symbols and shapes, misconceptions, a transfer scenario and the honest limit, real-system connections, active-recall questions, a revision schedule and sources |
| `<topic>.lab.py` | NumPy from scratch, then PyTorch where the topic lives there, reproducing every number in the player and asserting the derivation numerically |
| `<topic>.anki.txt` | 6–15 conceptual flashcards; Anki → File → Import, no setup |

The skill plans prerequisites adaptively: maths the explainer depends on gets a bridge on the running example only when it's likely to be missing, never a separate course. See the skill's [`references/learning-method.md`](.claude/skills/ml-explainer/references/learning-method.md). A worked example of the whole arc, for *"help me understand backpropagation"*, is in [`docs/walkthrough-backprop/`](docs/walkthrough-backprop): the plan sheet and prerequisite decisions, then the finished player [`ml-viz/backprop.html`](ml-viz/backprop.html) with its notes, lab and cards.

For more control, [`prompts/explain-visually.md`](prompts/explain-visually.md) is a fill-in-the-blanks prompt. You can choose the phenomenon, the opening question, the running example, the naive attempt that fails, the knob for the "your turn" tweak, and 2D or 3D:

```
/ml-explainer dropout

The phenomenon: randomly silencing neurons during training stops the network from leaning on any single one, so it generalises.
Running example: a 2-4-1 network fitting 6 noisy points.
Naive attempt that fails first: a bigger network with no regularisation, which overfits.
Knob for the tweak: the drop probability p.
Stage: 2D.
```

### Offline copies, series and narration

```bash
# Inline Three.js, KaTeX and fonts → ml-viz/attention.offline.html
node .claude/skills/ml-explainer/scripts/bundle-offline.mjs ml-viz/attention.html
```

```bash
# Link episodes (next/previous buttons) and rebuild ml-viz/index.html
node .claude/skills/ml-explainer/scripts/series-index.mjs ml-viz --link
```

```bash
# Bake a spoken narration into an explainer (Kokoro TTS, runs locally)
node .claude/skills/ml-explainer/scripts/voice.mjs ml-viz/cnn.html --voice am_michael
```

Narration uses [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) running locally. The voice was picked by ear from the four samples in [`voice-samples/`](voice-samples): 🔈 [US female](voice-samples/1-us-female-heart.mp3) · 🔈 **[US male (chosen)](voice-samples/2-us-male-michael.mp3)** · 🔈 [UK female](voice-samples/3-uk-female-emma.mp3) · 🔈 [UK male](voice-samples/4-uk-male-george.mp3).

<br>

## How an explainer is built

```mermaid
flowchart LR
    A["🎯 Pin the phenomenon<br/><sub>one question, one example</sub>"] --> B["🧮 Simulate it<br/><sub>real maths, in the page</sub>"]
    B --> C["📝 Beat script<br/><sub>~30 beats in 6 chapters</sub>"]
    C --> D["🎬 Build the player<br/><sub>shared engine + stage</sub>"]
    D --> E{"🔍 Verify"}
    E -- "lint · frame score<br/>screenshots · probe" --> D
    E --> F["🔊 Narrate<br/><sub>optional</sub>"]
    F --> G["📦 Single HTML file"]
```

Each explainer follows a six-chapter arc: **the question → the naive attempt → the mechanism → the rule (picture morphs into formula) → the knob (your turn) → zoom out**.

Nothing ships until it passes automatic checks in headless Chromium:

- **`lint.mjs`** checks state keys, caption length and timing, hand-typed numbers that should be computed, and labels that overlap, clip or sit under a card, at desktop and phone sizes.
- **`frame.mjs`** scores every beat's screenshot for how much of the stage is filled, how much vivid colour it has and how much changes from beat to beat, then names the thin, grey or static beats.
- **`beats.sh` / `probe.mjs`** screenshot every beat, dump the computed captions and drive the interactions, including `--offline` and `--reduced-motion` runs.

<br>

## Repository layout

```
visualise/
├── index.html                      ← site root (redirects to ml-viz/)
├── ml-viz/                         ← the explainers (open these)
│   ├── index.html                    launcher page
│   ├── attention.html                🔊 narrated
│   ├── backprop.html                 + backprop.study.md, .lab.py, .anki.txt (the companion)
│   ├── bias-variance.html            🔊 narrated + bias-variance.study.md, .lab.py, .anki.txt
│   ├── cnn.html
│   ├── rag.html
│   ├── pfe-rag-pipeline.html         🔊 series ep. 1
│   ├── pfe-search-labels-finetune.html  🔊 series ep. 2
│   ├── v1/gradient-descent.html      the rejected first attempt
│   └── v2/
│       ├── gradient-descent.html     the quality bar
│       └── style-analysis.md         what each channel does, and the rules v2 takes from it
├── .claude/
│   ├── skills/ml-explainer/        ← the skill (git submodule)
│   ├── hooks/autosync.sh             commits + pushes after every Claude turn
│   └── settings.json                 registers the hook
├── prompts/explain-visually.md     ← fill-in-the-blanks prompt
├── docs/walkthrough-backprop/      ← how the skill planned the backprop explainer, from request to checked companion
├── voice-samples/                  ← the 4 narration voices compared
├── ml-visualizer-workspace/        ← eval run: with skill vs. without
└── docs/                           ← README images
```

<br>

## From v1 to v2

The first version, [`ml-viz/v1/gradient-descent.html`](ml-viz/v1/gradient-descent.html), was a **web page about a topic**: nine scrolling sections (overview, intuition, lab, steps, maths, example, applications, summary, quiz) with sliders. It was correct, polished and complete, and it felt like homework.

[`ml-viz/v2/style-analysis.md`](ml-viz/v2/style-analysis.md) takes apart what Welch Labs, 3Blue1Brown, StatQuest, Reducible and Karpathy actually do on screen and turns each habit into a rule. The result, [`v2/gradient-descent.html`](ml-viz/v2/gradient-descent.html), is **a story that plays out on one screen**, and every later explainer is held to its standard of frame fill, colour and motion.

<br>

## Evaluation

[`ml-visualizer-workspace/iteration-1/`](ml-visualizer-workspace/iteration-1) holds a with-skill vs. without-skill comparison on three prompts (activation functions, k-means, self-attention). Each run has its outputs, its grading and desktop/phone screenshots. [`review-iteration-1.html`](ml-visualizer-workspace/review-iteration-1.html) shows them side by side.

| Metric | With skill | Without skill |
|---|---|---|
| Pass rate | 95% ± 8% | 93% ± 6% |
| Time | 475 s ± 267 s | 157 s ± 89 s |
| Tokens | 152k ± 33k | 79k ± 17k |

Since then the evals have been rebuilt for the video-style skill: 10 prompts across maths, statistics, ML, deep learning, vision, programming and prerequisite handling, graded in three separate layers. **Technical** (does the player work and look like the video), **educational, automatic** (do the lab, notes and cards exist and show the same numbers), and **educational, reviewed** (a 0–2 rubric on concept, derivation, prerequisites, numbers, implementation, transfer, accuracy, relevance and retention). None of these claims to measure learning; that takes the learner. See the skill's [`references/evaluation-guide.md`](.claude/skills/ml-explainer/references/evaluation-guide.md).

The honest reading of iteration 1, from [`benchmark.md`](ml-visualizer-workspace/iteration-1/benchmark.md): both setups produced correct, error-free pages, so most assertions didn't tell them apart. The skill's extra time mostly went into its verification loop, which caught real bugs (such as a crash mid-animation in k-means). This round evaluated the earlier lesson-style skill. Moving to the video-style v2 player came out of it.

<br>

## Credits

Inspired by the teaching of [Welch Labs](https://www.youtube.com/@WelchLabsVideo), [3Blue1Brown](https://www.youtube.com/@3blue1brown), [StatQuest](https://www.youtube.com/@statquest), [Reducible](https://www.youtube.com/@Reducible) and [Andrej Karpathy](https://www.youtube.com/@AndrejKarpathy). None of their material is reproduced here; only the techniques are borrowed.

Built with [Three.js](https://threejs.org), [KaTeX](https://katex.org), [Kokoro TTS](https://huggingface.co/hexgrad/Kokoro-82M) and [Claude Code](https://claude.com/claude-code).

<div align="center">
<br>
<sub>Pick a topic, press play, and pause whenever you want to look closer.</sub>
</div>
