# GAN for Aesthetic Surgery Outcomes — Phase 2

**Generative Adversarial Networks for Predicting and Simulating Aesthetic Surgical Outcomes**

> Master's Research · Muhammad Anas · Spring 2025

---

## Overview

This project implements and compares two GAN architectures — **Pix2Pix** and **CycleGAN** — for simulating post-operative facial appearances across three surgical procedures:

- 👃 **Nose (Rhinoplasty)**
- 👁️ **Eyelid (Blepharoplasty)**
- 🦴 **Facial Bones Correction**

The system includes a fully interactive web application where users can upload a before image, select a surgical procedure, choose a model, and receive a simulated post-operative result with facial harmony scoring.

---

## Key Features

- **Pix2Pix model** — U-Net Generator + PatchGAN Discriminator (paired image-to-image translation)
- **CycleGAN model** — ResNet Generator + 2 PatchGAN Discriminators (unpaired image translation)
- **Region-aware masking** — MediaPipe Face Mesh (468 landmarks) constrains transformations to the anatomically relevant surgical region
- **Facial harmony scoring** — Symmetry (40%), Golden Ratio φ=1.618 (35%), Smoothness (25%)
- **Interactive Gradio UI** — model toggle, region mask preview, harmony score card
- **Quantitative evaluation** — SSIM, PSNR, L1 (full face vs masked region)

---

## Results

### Quantitative Evaluation (GPU — RTX 4050, fp16, Batch 4)

| Model | Procedure | Pairs | Full SSIM | Full PSNR | Full L1 | Mask SSIM | Mask PSNR | Mask L1 |
|-------|-----------|-------|-----------|-----------|---------|-----------|-----------|---------|
| Pix2Pix | Nose | 174 | 0.7071 | 25.00 | 9.12 | 0.7569 | 26.06 | 8.08 |
| Pix2Pix | Eyelid | 130 | 0.6672 | 24.68 | 9.60 | 0.7125 | 25.40 | 9.08 |
| Pix2Pix | Facial Bones | 106 | 0.7052 | 24.81 | 9.21 | 0.7073 | 24.88 | 9.21 |
| CycleGAN | Nose | 174 | 0.4503 | 15.34 | 32.15 | 0.4973 | 17.14 | 26.80 |
| CycleGAN | Eyelid | 130 | 0.3928 | 15.37 | 32.01 | 0.4108 | 17.25 | 27.69 |
| CycleGAN | Facial Bones | 106 | 0.3835 | 14.63 | 35.58 | 0.3788 | 14.65 | 35.59 |

**Key finding:** Pix2Pix outperforms CycleGAN on all quantitative metrics due to paired supervision. However, CycleGAN produces more perceptually realistic outputs on unseen faces — a classic quantitative vs qualitative tradeoff in GAN research. Region masking improved Pix2Pix SSIM by ~7% and PSNR by ~4% in the surgical area.

---

## Project Structure

```
GAN-Aesthetic-Surgery-Phase2/
│
├── app.py                  ← Interactive Gradio web app (main entry point)
├── dataset.py              ← Paired dataset loader (Pix2Pix)
├── model.py                ← U-Net Generator + PatchGAN Discriminator (Pix2Pix)
├── model_cyclegan.py       ← ResNet Generator + PatchGAN Discriminators (CycleGAN)
├── train.py                ← Pix2Pix training script (fp16 + gradient accumulation)
├── train_cyclegan.py       ← CycleGAN training script (fp16 + gradient accumulation)
├── evaluate.py             ← SSIM, PSNR, L1 evaluation (both models)
├── region_mask.py          ← MediaPipe region masking module
├── facial_analysis.py      ← Facial harmony scoring
└── evaluation_results.csv  ← Quantitative results
```

---

## Dataset

**HDA Plastic Surgery Face Database** (Rathgeb et al., 2020)

| Procedure | Pairs |
|-----------|-------|
| Nose (Rhinoplasty) | 174 |
| Eyelid (Blepharoplasty) | 131 |
| Facial Bones Correction | 106 |

Images are named with `_b` (before) and `_a` (after) suffixes. Organized into:
```
Dataset/
├── Nose Dataset/train/before/     ← *_b images
│                     /after/      ← *_a images
├── Eyelid Dataset/train/before/
│                       /after/
└── Facial Bones Dataset/train/before/
                              /after/
```

---

## Installation

```bash
pip install torch torchvision pillow opencv-python gradio mediapipe scikit-image tqdm
```

**GPU support (recommended):**
```bash
pip uninstall torch torchvision -y
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

---

## Training

**Pix2Pix** (paired):
```bash
python train.py --procedure nose --epochs 800 --fp16 --batch 4
python train.py --procedure eyelid --epochs 800 --fp16 --batch 4
python train.py --procedure facial_bones --epochs 800 --fp16 --batch 4
```

**CycleGAN** (unpaired):
```bash
python train_cyclegan.py --procedure nose --epochs 300 --fp16 --batch 4
python train_cyclegan.py --procedure eyelid --epochs 300 --fp16 --batch 4
python train_cyclegan.py --procedure facial_bones --epochs 300 --fp16 --batch 4
```

**Run all at once (PowerShell):**
```powershell
python train.py --procedure nose --epochs 800 --fp16 --batch 4; python train.py --procedure eyelid --epochs 800 --fp16 --batch 4; python train.py --procedure facial_bones --epochs 800 --fp16 --batch 4; python train_cyclegan.py --procedure nose --epochs 300 --fp16 --batch 4; python train_cyclegan.py --procedure eyelid --epochs 300 --fp16 --batch 4; python train_cyclegan.py --procedure facial_bones --epochs 300 --fp16 --batch 4
```

Trained weights are saved to:
```
models/<procedure>/G_best.pt              ← Pix2Pix
models_cyclegan/<procedure>/G_AB_best.pt  ← CycleGAN
```

---

## Evaluation

```bash
# Pix2Pix only
python evaluate.py --model pix2pix --all

# CycleGAN only
python evaluate.py --model cyclegan --all

# Both models
python evaluate.py --all
```

Results saved to `evaluation_results.csv`.

---

## Running the App

```bash
python app.py
```

Open `http://localhost:7860` in your browser.

**App features:**
1. Select surgical procedure (Nose / Eyelid / Facial Bones)
2. Choose model (Pix2Pix or CycleGAN)
3. Upload a frontal before face photo
4. Toggle region masking on/off
5. Click Generate → view predicted post-op result
6. See facial harmony scores (Symmetry, Golden Ratio, Smoothness)

---

## Architecture

### Pix2Pix
- **Generator:** U-Net with 8-level encoder-decoder and skip connections
- **Discriminator:** PatchGAN (70×70 patch scoring)
- **Loss:** Adversarial (BCEWithLogits) + L1 reconstruction (λ=100)
- **Training:** Paired before/after images, direct supervision

### CycleGAN
- **Generators:** G_AB (before→after) + G_BA (after→before), ResNet-9 blocks
- **Discriminators:** D_A (judges before) + D_B (judges after), PatchGAN
- **Loss:** Adversarial (MSE/LSGAN) + Cycle consistency (λ=10) + Identity (λ=5)
- **Training:** Unpaired images, learns domain translation

### Region Masking
- MediaPipe Face Mesh detects 468 facial landmarks per image
- Procedure-specific landmark subsets define the surgical region
- Gaussian feathering creates soft mask edges
- Generated content blended back using convex hull masking

---

## Facial Harmony Metrics

| Metric | Description | Weight |
|--------|-------------|--------|
| Symmetry | Left/right facial balance via mirrored pixel comparison | 40% |
| Golden Ratio | Facial proportions vs φ = 1.618 | 35% |
| Smoothness | Skin texture quality via high-frequency content analysis | 25% |
| Structural Similarity | SSIM between before/after (change magnitude) | Info only |

All scores: 0–100 (higher = more harmonious)

---

## Hardware

- **GPU:** NVIDIA GeForce RTX 4050 Laptop GPU
- **CUDA:** 13.0
- **Training:** fp16 mixed precision, batch size 4

---

## Citation

If you use the HDA Plastic Surgery Face Database, please cite:

> Christian Rathgeb, Didem Dogan, Fabian Stockhardt, Maria De Marsico, Christoph Busch, "Plastic Surgery: An Obstacle for Deep Face Recognition?", in 15th IEEE Computer Society Workshop on Biometrics (CVPRW), pp. 3510-3517, 2020.

---

## References

- Isola, P. et al. "Image-to-Image Translation with Conditional Adversarial Networks." CVPR 2017.
- Zhu, J.Y. et al. "Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks." ICCV 2017.
- Rathgeb, C. et al. "Plastic Surgery: An Obstacle for Deep Face Recognition?" CVPRW 2020.
