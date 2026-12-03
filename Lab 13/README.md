# Lab 13 — Vision Transformer (ViT) vs. CNN

**Inductive Bias, Patch Shuffling & Self-Attention Dynamics**: a comparison of a CNN and a Mini Vision Transformer in PyTorch on a CIFAR-10 subset, and how each one reacts when the spatial structure of an image is scrambled.

| Roll No. | d1 | d2 | Random Seed = (d1 × 10) + d2 |
|---|---|---|---|
| 053 | 5 | 3 | **53** |

---

## Overview

The goal is to see how the inductive bias of each architecture affects robustness. Both models are trained on normal images. They are then tested on:
1. **Test Set 1:** the original (unshuffled) test images
2. **Test Set 2:** patch-shuffled test images. Each image is cut into a 4 × 4 grid of 16 blocks (8 × 8 pixels each), and the block positions are randomly permuted.

## Dataset

- **CIFAR-10, 2-class subset:** Airplane (class 0) and Automobile (class 1)
- **2,000 training images** and **500 test images**
- Preprocessing: `ToTensor()` and `Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))`

## Models

### Model A: Standard CNN
```
Conv2d(3→16, 3×3) → ReLU → MaxPool(2)     # 32×32 → 16×16
Conv2d(16→32, 3×3) → ReLU → MaxPool(2)    # 16×16 → 8×8
Conv2d(32→64, 3×3) → ReLU → MaxPool(2)    # 8×8  → 4×4
Flatten → Linear(64·4·4 → 2)
```

### Model B: Mini-ViT
| Component | Setting |
|---|---|
| Patch size | 4 × 4, which gives 8 × 8 = **64 patches** |
| Patch embedding | Linear(4·4·3 = 48 → 32) |
| Embedding dimension D | 32 |
| Transformer encoder blocks | 2 |
| Attention heads | 2 |
| Feed-forward dimension | 64 |
| Extras | Learnable `[CLS]` token and learnable positional embeddings (65 × 32) |
| Classifier | Linear(32 → 2) on the `[CLS]` output |

## Training Setup

| Setting | Value |
|---|---|
| Epochs | 10 |
| Batch size | 64 |
| Optimizer | Adam, lr = 0.001 |
| Loss | Cross-Entropy |
| Seed | 53 (Python, NumPy, PyTorch, CUDA) |

## Results

| Evaluation Metric / Experimental Condition | Model A (CNN) | Model B (Mini-ViT) |
|---|---|---|
| Total Trainable Parameters | 25,634 | 20,834 |
| Training Time (10 Epochs) | 19.41 s | 27.52 s |
| Accuracy on Original Test Set (%) | **90.20** | 86.20 |
| Accuracy on Patch-Shuffled Test Set (%) | 76.80 | **84.20** |
| Accuracy Drop (Δ%) | 13.40 | **2.00** |

## Key Findings

1. **The CNN wins on clean data (90.2% vs 86.2%).** With only 2,000 images, the CNN benefits from its built-in inductive biases, **locality** and **translation equivariance**. The ViT has to learn these from data, which takes much larger datasets.

2. **The ViT is far more robust to patch shuffling (−2.0% vs −13.4%).**
   - Each shuffled 8 × 8 block covers exactly 2 × 2 ViT patches, so shuffling only **reorders whole tokens**. Self-attention works on tokens as a set, and on a small dataset the ViT learns only weak dependence on its positional embeddings, so reordering barely affects it.
   - The CNN's **Flatten → Linear** head gives each of the 4 × 4 final feature-map positions its own weights. These positions line up with the 16 shuffled blocks, so the head is **position-sensitive**. Shuffling also breaks edges and textures at the block borders.

3. **Efficiency:** the ViT has fewer parameters (20,834 vs 25,634) but trains more slowly (27.5 s vs 19.4 s). This is because self-attention costs grow quadratically with the number of tokens (65² attention entries per head, per layer).


## Repository Structure
```
├── CV_BAI_053_LAB_13.ipynb   # Full code: data, models, training, shuffled evaluation, results table
└── README.md
```

## Tech Stack
Python · PyTorch · Torchvision · NumPy · Pandas · Google Colab

