---
title: CGAN Polymer Fingerprints
emoji: 🧪
colorFrom: blue
colorTo: green
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Conditional WGAN-GP for polymer fingerprints, in-browser
---

# Synthetic polymer fingerprints on demand

A conditional WGAN-GP generates 2048-bit Morgan fingerprints of polymer repeat units for the
glass-transition temperature and density you pick. The model runs **in your browser**: the
PyTorch generator and the frozen property oracles are exported to ONNX and executed with
ONNX Runtime Web, so there is no server.

The page shows how the samples compare with the real training set: the property each
sample's oracle recovers, bit statistics, and a PCA projection over the real polymers.

Fingerprints are hashed and non-invertible, so no molecule can be drawn from them. They are
meant to augment small training sets for property regression.

This Space is assembled by `scripts/deploy_space.py` from the source repository's `web/`
folder and the promoted model. Edit the source repository, not this Space.
