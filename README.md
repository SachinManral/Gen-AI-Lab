# Generative AI Laboratory

A curated collection of practical laboratory implementations, exploratory data analysis, and generative deep learning architectures built using PyTorch, torchvision, and standard scientific computing libraries.

---

## Repository Overview

This repository contains practical experiments progressing from foundational data wrangling and exploratory data analysis to building and training Generative Adversarial Networks (GANs).

| Assignment | Topic & Focus | Key Concepts & Technologies |
| :--- | :--- | :--- |
| **Lab 01A** | Data Wrangling & Exploratory Analysis | Data cleaning, handling missing values, deduplication, Pandas, NumPy, Matplotlib |
| **Lab 01B** | Titanic Passenger Analysis | Demographics exploration, survival correlations, feature preprocessing |
| **Lab 01 (Iris)** | Multi-Class Classification & EDA | Feature distributions, pair plots, exploratory visual analytics |
| **Lab 04** | GAN Implementation & Training | End-to-end training of Generator and Discriminator, Minimax objective, Binary Cross Entropy (`BCELoss`), Adam optimizer, 10-epoch training dynamics, synthetic handwritten digit generation |
| **Lab 05** | GAN Architecture & Forward Testing | Generator and Discriminator neural design, layer-by-layer dimension mapping ($100 \to 1 \times 28 \times 28 \to 1$), parameter calculations, baseline prediction analysis |

---

## Technical Highlights

* **Deep Generative Architectures:** Custom Multi-Layer Perceptron (MLP) Generator and Discriminator networks implemented in PyTorch (`torch.nn`).
* **Adversarial Training Dynamics:** Gradient isolation (`detach()`), stability tuning with LeakyReLU and Dropout, and tracking minimax equilibrium through loss visualization.
* **Reproducible Workflows:** Standalone, fully executed Jupyter Notebooks with inline figures, tensor shape verifications, and markdown documentation.

---

## Environment & Setup

To run the notebooks locally, install the necessary dependencies:

```bash
pip install torch torchvision matplotlib numpy pandas seaborn jupyter
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```
