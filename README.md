<div align="center">

<img src="docs/logo.png" width="96" alt="visualise logo">

# visualise

**Machine learning ideas as videos you can pause, orbit and poke.**

Each explainer is a single HTML file that tells one story with one running example.<br>
Stop it at any moment to drag, zoom, hover or change the numbers.

![Format](https://img.shields.io/badge/format-single%20HTML%20file-5fd4b4?style=flat-square&labelColor=0b0d10)
![Stage](https://img.shields.io/badge/stage-Three.js%20%2F%20SVG-a78bfa?style=flat-square&labelColor=0b0d10)
![Built with](https://img.shields.io/badge/built%20with-Claude%20Code-d97757?style=flat-square&labelColor=0b0d10)

### [▶&nbsp; Open the live gallery](https://shnefix.github.io/visualise/ml-viz/)

<a href="https://shnefix.github.io/visualise/ml-viz/v2/gradient-descent.html"><img src="docs/screenshots/gradient-descent.png" alt="Gradient descent: a ball rolls down a 3D loss surface" width="860"></a>

</div>

## Highlights

<sub>Click a picture to play it.</sub>

<table>
<tr>
<td width="33%" align="center"><a href="https://shnefix.github.io/visualise/ml-viz/transformer-2-attention.html"><img src="docs/screenshots/transformer.png" alt="Transformer attention scores as 3D blocks"></a><br><b>The Transformer</b><br><sub>Built piece by piece</sub></td>
<td width="33%" align="center"><a href="https://shnefix.github.io/visualise/ml-viz/backprop.html"><img src="docs/screenshots/backprop.png" alt="Gradients flowing back through a small network"></a><br><b>Backpropagation</b><br><sub>Every slope in one backward pass</sub></td>
<td width="33%" align="center"><a href="https://shnefix.github.io/visualise/ml-viz/regularization.html"><img src="docs/screenshots/regularization.png" alt="A loss surface reshaped by a weight penalty"></a><br><b>L1 vs L2 regularization</b><br><sub>A penalty reshapes the landscape</sub></td>
</tr>
<tr>
<td width="33%" align="center"><a href="https://shnefix.github.io/visualise/ml-viz/attention.html"><img src="docs/screenshots/attention.png" alt="Attention weights as pillars under a surface"></a><br><b>Attention</b><br><sub>Which kind of “bank” is it?</sub></td>
<td width="33%" align="center"><a href="https://shnefix.github.io/visualise/ml-viz/cnn.html"><img src="docs/screenshots/convolution.png" alt="A kernel sliding over an image"></a><br><b>Convolution</b><br><sub>Nine weights that find a stroke anywhere</sub></td>
<td width="33%" align="center"><a href="https://shnefix.github.io/visualise/ml-viz/rag.html"><img src="docs/screenshots/rag.png" alt="Text chunks as points on a sphere"></a><br><b>RAG</b><br><sub>Finding text by what it means</sub></td>
</tr>
</table>

## All explainers

| Topic | Explainers |
|---|---|
| 📉 **Training** | [Gradient descent](https://shnefix.github.io/visualise/ml-viz/v2/gradient-descent.html) · [Backpropagation](https://shnefix.github.io/visualise/ml-viz/backprop.html) · [Momentum and Adam](https://shnefix.github.io/visualise/ml-viz/momentum-adam.html) · [Cross-entropy](https://shnefix.github.io/visualise/ml-viz/cross-entropy.html) |
| 🎯 **Fundamentals** | [Bias and variance](https://shnefix.github.io/visualise/ml-viz/bias-variance.html) · [L1 vs L2 regularization](https://shnefix.github.io/visualise/ml-viz/regularization.html) · [PCA](https://shnefix.github.io/visualise/ml-viz/pca.html) · [Merge sort](https://shnefix.github.io/visualise/ml-viz/merge-sort.html) |
| 🔍 **Models** | [Attention](https://shnefix.github.io/visualise/ml-viz/attention.html) · [Convolution](https://shnefix.github.io/visualise/ml-viz/cnn.html) · [Tokenization](https://shnefix.github.io/visualise/ml-viz/tokenization.html) · [RAG](https://shnefix.github.io/visualise/ml-viz/rag.html) |
| 🤖 **The Transformer** | [1 Words to vectors](https://shnefix.github.io/visualise/ml-viz/transformer-1-words-to-vectors.html) · [2 Attention](https://shnefix.github.io/visualise/ml-viz/transformer-2-attention.html) · [3 Masks and heads](https://shnefix.github.io/visualise/ml-viz/transformer-3-masks-and-heads.html) · [4 Encoder block](https://shnefix.github.io/visualise/ml-viz/transformer-4-encoder-block.html) · [5 Decoder](https://shnefix.github.io/visualise/ml-viz/transformer-5-decoder.html) · [6 Generating and training](https://shnefix.github.io/visualise/ml-viz/transformer-6-generating-and-training.html) · [7 KV cache](https://shnefix.github.io/visualise/ml-viz/transformer-7-kv-cache.html) · [8 Families and variants](https://shnefix.github.io/visualise/ml-viz/transformer-8-families-and-variants.html) · [Lab](https://shnefix.github.io/visualise/ml-viz/transformer-9-lab.html) |
| 🎓 **RAG over yearbooks** | [1 From yearbooks to answers](https://shnefix.github.io/visualise/ml-viz/pfe-rag-pipeline.html) · [2 Find, match, teach](https://shnefix.github.io/visualise/ml-viz/pfe-search-labels-finetune.html) |

Most are narrated. Many also come with study notes, a Python lab and Anki cards, next to the HTML file in [`ml-viz/`](ml-viz).

## Controls

<kbd>Space</kbd> play / pause &nbsp;·&nbsp; <kbd>←</kbd> <kbd>→</kbd> step &nbsp;·&nbsp; <kbd>C</kbd> code &nbsp;·&nbsp; <kbd>V</kbd> voice &nbsp;·&nbsp; <kbd>R</kbd> reset camera

## Make your own

Clone the repo with its [ml-explainer](https://github.com/shnefix/ml-explainer) skill:

```bash
git clone --recurse-submodules https://github.com/shnefix/visualise.git
```

Then open the folder in Claude Code and ask for a topic:

```
/ml-explainer batch normalisation
```

## Credits

Inspired by [Welch Labs](https://www.youtube.com/@WelchLabsVideo), [3Blue1Brown](https://www.youtube.com/@3blue1brown), [StatQuest](https://www.youtube.com/@statquest), [Reducible](https://www.youtube.com/@Reducible) and [Andrej Karpathy](https://www.youtube.com/@AndrejKarpathy).<br>
Made with [Three.js](https://threejs.org), [KaTeX](https://katex.org), [Kokoro TTS](https://huggingface.co/hexgrad/Kokoro-82M) and [Claude Code](https://claude.com/claude-code).
