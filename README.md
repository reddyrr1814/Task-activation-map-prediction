# Task Activation Map Prediction

This repository contains the implementation of a two-stage framework for predicting task activation maps from resting-state fMRI data using diffusion-based temporal feature extraction and Conditional GAN refinement.

The datasets used in this study are publicly available HCP and CHCP datasets.

The framework consists of:

- **Updated_TADM.py** – Temporal Attention Diffusion Model (TADM) for extracting subject-specific latent temporal representations from rs-fMRI signals.
- **Updated_CGAN.py** – Conditional GAN (CGAN) refinement framework for improving predicted activation maps using adversarial learning in PCA space.
