---
title: CGAN Polymer Fingerprints
emoji: 🧪
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Conditional WGAN-GP generating polymer Morgan fingerprints
---

# Synthetic polymer fingerprints on demand

A conditional WGAN-GP generates 2048-bit Morgan fingerprints of polymer repeat units for the
glass-transition temperature and density you pick. The app shows how the samples compare
with the real training set: bit statistics, the property a frozen oracle recovers from each
sample, and a UMAP overlay.

Fingerprints are hashed and non-invertible, so no molecule can be drawn from them. They are
meant to augment small training sets for property regression.

The model, its evaluation and the code that built this Space are described in the model
card and the source repository. This Space is assembled by `scripts/deploy_space.py`; edit
the source repository, not this Space.
