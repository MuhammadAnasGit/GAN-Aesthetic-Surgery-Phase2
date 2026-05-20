"""
train_cyclegan.py — CycleGAN Training Script
=============================================
Trains unpaired image-to-image translation for surgical outcome simulation.

Unlike Pix2Pix, CycleGAN does NOT need matched before/after pairs.
It learns from two separate pools of images:
    Domain A (before) : all _b images
    Domain B (after)  : all _a images

Losses:
    Adversarial loss  : G_AB fools D_B, G_BA fools D_A
    Cycle loss        : G_BA(G_AB(before)) ≈ before  (λ=10)
    Identity loss     : G_AB(after) ≈ after           (λ=5)

Run:
    python train_cyclegan.py --procedure nose
    python train_cyclegan.py --procedure eyelid
    python train_cyclegan.py --procedure facial_bones

With GPU + fp16:
    python train_cyclegan.py --procedure nose --epochs 300 --fp16 --batch 4

Results saved to:
    models_cyclegan/<procedure>/G_AB_best.pt   ← before→after generator
    models_cyclegan/<procedure>/G_BA_best.pt   ← after→before generator
    models_cyclegan/<procedure>/samples/       ← training progress images
"""

import os
import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import Dataset, DataLoader
from torchvision.utils import save_image
import torchvision.transforms as T
from PIL import Image
from tqdm import tqdm

from model_cyclegan import ResNetGenerator, PatchDiscriminator, init_weights, ImageBuffer


# ── Device ────────────────────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── Procedure → folder mapping ────────────────────────────────────────────────
PROCEDURE_FOLDERS = {
    "nose":         "Dataset/Nose Dataset",
    "eyelid":       "Dataset/Eyelid Dataset",
    "facial_bones": "Dataset/Facial Bones Dataset",
}


# ── Unpaired Dataset ──────────────────────────────────────────────────────────
class UnpairedDataset(Dataset):
    """
    Loads before (_b) and after (_a) images as SEPARATE unpaired pools.
    CycleGAN samples randomly from each pool — no matching needed.

    Structure expected:
        <root>/train/before/   ← all _b images
        <root>/train/after/    ← all _a images
    """

    def __init__(self, root, image_size=256, augment=True):
        before_dir = Path(root) / "train" / "before"
        after_dir  = Path(root) / "train" / "after"

        extensions = {".jpg", ".jpeg", ".png", ".bmp"}

        self.before_imgs = sorted([
            f for f in before_dir.iterdir()
            if f.suffix.lower() in extensions
        ])
        self.after_imgs = sorted([
            f for f in after_dir.iterdir()
            if f.suffix.lower() in extensions
        ])

        if len(self.before_imgs) == 0:
            raise ValueError(f"No before images found in {before_dir}")
        if len(self.after_imgs) == 0:
            raise ValueError(f"No after images found in {after_dir}")

        print(f"[CycleGAN Dataset] {Path(root).name}")
        print(f"  Domain A (before): {len(self.before_imgs)} images")
        print(f"  Domain B (after) : {len(self.after_imgs)} images")

        if augment:
            self.transform = T.Compose([
                T.Resize((image_size, image_size), Image.BICUBIC),
                T.RandomHorizontalFlip(p=0.5),
                T.ColorJitter(brightness=0.1, contrast=0.1),
                T.ToTensor(),
                T.Normalize([0.5]*3, [0.5]*3),
            ])
        else:
            self.transform = T.Compose([
                T.Resize((image_size, image_size), Image.BICUBIC),
                T.ToTensor(),
                T.Normalize([0.5]*3, [0.5]*3),
            ])

    def __len__(self):
        # Length is the larger of the two domains
        return max(len(self.before_imgs), len(self.after_imgs))

    def __getitem__(self, idx):
        # Cycle through each domain independently
        before_path = self.before_imgs[idx % len(self.before_imgs)]
        after_path  = self.after_imgs[idx  % len(self.after_imgs)]

        before = self.transform(Image.open(before_path).convert("RGB"))
        after  = self.transform(Image.open(after_path).convert("RGB"))

        return before, after


# ── Helpers ───────────────────────────────────────────────────────────────────
def denorm(t):
    return (t * 0.5 + 0.5).clamp(0, 1)

def real_labels(shape, device):
    return torch.ones(shape, device=device)

def fake_labels(shape, device):
    return torch.zeros(shape, device=device)


# ── Training function ─────────────────────────────────────────────────────────
def train_cyclegan(procedure, image_size=256, epochs=300,
                   batch_size=4, lr=2e-4, lambda_cycle=10.0,
                   lambda_identity=5.0, save_every=25,
                   fp16=False, grad_accum=1):

    if procedure not in PROCEDURE_FOLDERS:
        raise ValueError(f"Unknown procedure. Choose: {list(PROCEDURE_FOLDERS.keys())}")

    data_root = PROCEDURE_FOLDERS[procedure]
    out_dir   = os.path.join("models_cyclegan", procedure)
    sample_dir = os.path.join(out_dir, "samples")
    weights_dir = os.path.join(out_dir, "weights")
    os.makedirs(sample_dir, exist_ok=True)
    os.makedirs(weights_dir, exist_ok=True)

    print(f"\n{'='*58}")
    print(f"  CycleGAN Training: {procedure.upper()}")
    print(f"  Device     : {DEVICE}")
    print(f"  Epochs     : {epochs}  Batch: {batch_size}  LR: {lr}")
    print(f"  fp16       : {'ON' if fp16 else 'OFF'}")
    print(f"  λ cycle    : {lambda_cycle}  λ identity: {lambda_identity}")
    print(f"{'='*58}\n")

    # ── Data ──────────────────────────────────────────────────────────────────
    dataset = UnpairedDataset(data_root, image_size=image_size, augment=True)
    loader  = DataLoader(dataset, batch_size=batch_size,
                         shuffle=True, num_workers=0)

    # ── Models ────────────────────────────────────────────────────────────────
    G_AB = init_weights(ResNetGenerator()).to(DEVICE)  # before → after
    G_BA = init_weights(ResNetGenerator()).to(DEVICE)  # after  → before
    D_A  = init_weights(PatchDiscriminator()).to(DEVICE)  # judges before
    D_B  = init_weights(PatchDiscriminator()).to(DEVICE)  # judges after

    # ── Optimisers ────────────────────────────────────────────────────────────
    opt_G   = torch.optim.Adam(
        list(G_AB.parameters()) + list(G_BA.parameters()),
        lr=lr, betas=(0.5, 0.999)
    )
    opt_D_A = torch.optim.Adam(D_A.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_D_B = torch.optim.Adam(D_B.parameters(), lr=lr, betas=(0.5, 0.999))

    # LR decay: constant for first half, linear decay for second half
    def lr_lambda(epoch):
        if epoch < epochs // 2:
            return 1.0
        return 1.0 - (epoch - epochs // 2) / float(epochs - epochs // 2)

    sched_G   = torch.optim.lr_scheduler.LambdaLR(opt_G,   lr_lambda)
    sched_D_A = torch.optim.lr_scheduler.LambdaLR(opt_D_A, lr_lambda)
    sched_D_B = torch.optim.lr_scheduler.LambdaLR(opt_D_B, lr_lambda)

    # ── Loss functions ────────────────────────────────────────────────────────
    criterion_GAN      = nn.MSELoss()   # LSGAN (more stable than BCE)
    criterion_cycle    = nn.L1Loss()
    criterion_identity = nn.L1Loss()

    # Image buffers for training stability
    buffer_A = ImageBuffer(50)
    buffer_B = ImageBuffer(50)

    scaler = GradScaler() if (fp16 and DEVICE == "cuda") else None

    best_g_loss = float("inf")

    # ── Training loop ─────────────────────────────────────────────────────────
    for epoch in range(1, epochs + 1):
        G_AB.train(); G_BA.train(); D_A.train(); D_B.train()
        pbar = tqdm(loader, desc=f"[{procedure}] Epoch {epoch}/{epochs}")

        epoch_g, epoch_d = 0.0, 0.0

        for step, (real_A, real_B) in enumerate(pbar):
            real_A = real_A.to(DEVICE)  # before images
            real_B = real_B.to(DEVICE)  # after images

            # ── Train Generators G_AB and G_BA ────────────────────────────────
            opt_G.zero_grad(set_to_none=True)

            if scaler:
                with autocast():
                    # Forward pass
                    fake_B = G_AB(real_A)   # before → fake after
                    fake_A = G_BA(real_B)   # after  → fake before

                    # Cycle pass
                    rec_A  = G_BA(fake_B)   # fake after → reconstructed before
                    rec_B  = G_AB(fake_A)   # fake before → reconstructed after

                    # Identity pass
                    idt_A  = G_BA(real_A)   # before should stay before
                    idt_B  = G_AB(real_B)   # after should stay after

                    # Adversarial loss (fool discriminators)
                    loss_G_AB = criterion_GAN(D_B(fake_B), real_labels(D_B(fake_B).shape, DEVICE))
                    loss_G_BA = criterion_GAN(D_A(fake_A), real_labels(D_A(fake_A).shape, DEVICE))

                    # Cycle consistency loss
                    loss_cycle_A = criterion_cycle(rec_A, real_A) * lambda_cycle
                    loss_cycle_B = criterion_cycle(rec_B, real_B) * lambda_cycle

                    # Identity loss
                    loss_idt_A = criterion_identity(idt_A, real_A) * lambda_identity
                    loss_idt_B = criterion_identity(idt_B, real_B) * lambda_identity

                    loss_G = (loss_G_AB + loss_G_BA +
                              loss_cycle_A + loss_cycle_B +
                              loss_idt_A + loss_idt_B)

                scaler.scale(loss_G / grad_accum).backward()
                if (step + 1) % grad_accum == 0:
                    scaler.step(opt_G)
                    scaler.update()
                    opt_G.zero_grad(set_to_none=True)

            else:
                fake_B = G_AB(real_A)
                fake_A = G_BA(real_B)
                rec_A  = G_BA(fake_B)
                rec_B  = G_AB(fake_A)
                idt_A  = G_BA(real_A)
                idt_B  = G_AB(real_B)

                loss_G_AB    = criterion_GAN(D_B(fake_B), real_labels(D_B(fake_B).shape, DEVICE))
                loss_G_BA    = criterion_GAN(D_A(fake_A), real_labels(D_A(fake_A).shape, DEVICE))
                loss_cycle_A = criterion_cycle(rec_A, real_A) * lambda_cycle
                loss_cycle_B = criterion_cycle(rec_B, real_B) * lambda_cycle
                loss_idt_A   = criterion_identity(idt_A, real_A) * lambda_identity
                loss_idt_B   = criterion_identity(idt_B, real_B) * lambda_identity

                loss_G = (loss_G_AB + loss_G_BA +
                          loss_cycle_A + loss_cycle_B +
                          loss_idt_A + loss_idt_B)

                (loss_G / grad_accum).backward()
                if (step + 1) % grad_accum == 0:
                    opt_G.step()
                    opt_G.zero_grad(set_to_none=True)

            # ── Train Discriminators ──────────────────────────────────────────
            # D_A: judges before images
            opt_D_A.zero_grad(set_to_none=True)
            fake_A_buf = buffer_A.push_and_pop(fake_A.detach())

            if scaler:
                with autocast():
                    loss_D_A = 0.5 * (
                        criterion_GAN(D_A(real_A), real_labels(D_A(real_A).shape, DEVICE)) +
                        criterion_GAN(D_A(fake_A_buf), fake_labels(D_A(fake_A_buf).shape, DEVICE))
                    )
                scaler.scale(loss_D_A).backward()
                scaler.step(opt_D_A)
                scaler.update()
            else:
                loss_D_A = 0.5 * (
                    criterion_GAN(D_A(real_A), real_labels(D_A(real_A).shape, DEVICE)) +
                    criterion_GAN(D_A(fake_A_buf), fake_labels(D_A(fake_A_buf).shape, DEVICE))
                )
                loss_D_A.backward()
                opt_D_A.step()

            # D_B: judges after images
            opt_D_B.zero_grad(set_to_none=True)
            fake_B_buf = buffer_B.push_and_pop(fake_B.detach())

            if scaler:
                with autocast():
                    loss_D_B = 0.5 * (
                        criterion_GAN(D_B(real_B), real_labels(D_B(real_B).shape, DEVICE)) +
                        criterion_GAN(D_B(fake_B_buf), fake_labels(D_B(fake_B_buf).shape, DEVICE))
                    )
                scaler.scale(loss_D_B).backward()
                scaler.step(opt_D_B)
                scaler.update()
            else:
                loss_D_B = 0.5 * (
                    criterion_GAN(D_B(real_B), real_labels(D_B(real_B).shape, DEVICE)) +
                    criterion_GAN(D_B(fake_B_buf), fake_labels(D_B(fake_B_buf).shape, DEVICE))
                )
                loss_D_B.backward()
                opt_D_B.step()

            epoch_g += loss_G.item()
            epoch_d += (loss_D_A.item() + loss_D_B.item()) / 2

            pbar.set_postfix({
                "G": f"{loss_G.item():.3f}",
                "D_A": f"{loss_D_A.item():.3f}",
                "D_B": f"{loss_D_B.item():.3f}",
                "cyc": f"{(loss_cycle_A + loss_cycle_B).item():.2f}",
            })

        sched_G.step(); sched_D_A.step(); sched_D_B.step()

        avg_g = epoch_g / len(loader)
        avg_d = epoch_d / len(loader)
        print(f"  Avg G: {avg_g:.4f}  |  Avg D: {avg_d:.4f}")

        # ── Save samples ──────────────────────────────────────────────────────
        if epoch == 1 or epoch % save_every == 0:
            G_AB.eval(); G_BA.eval()
            with torch.no_grad():
                for i, (rA, rB) in enumerate(loader):
                    if i >= 3: break
                    rA = rA.to(DEVICE); rB = rB.to(DEVICE)
                    fB = G_AB(rA)   # before → fake after
                    fA = G_BA(rB)   # after  → fake before
                    # Grid: real_before | fake_after | real_after | fake_before
                    grid = torch.cat([denorm(rA[:1]), denorm(fB[:1]),
                                      denorm(rB[:1]), denorm(fA[:1])], dim=0)
                    save_image(grid, os.path.join(sample_dir, f"epoch{epoch:04d}_{i}.png"), nrow=2)
            G_AB.train(); G_BA.train()

            torch.save(G_AB.state_dict(), os.path.join(weights_dir, f"G_AB_epoch{epoch:04d}.pt"))
            torch.save(G_BA.state_dict(), os.path.join(weights_dir, f"G_BA_epoch{epoch:04d}.pt"))

            if avg_g < best_g_loss:
                best_g_loss = avg_g
                torch.save(G_AB.state_dict(), os.path.join(out_dir, "G_AB_best.pt"))
                torch.save(G_BA.state_dict(), os.path.join(out_dir, "G_BA_best.pt"))
                print(f"  ★ Best model saved (G loss: {avg_g:.4f})")

    print(f"\n✅ CycleGAN training complete: {procedure}")
    print(f"   G_AB weights : models_cyclegan/{procedure}/G_AB_best.pt")
    print(f"   Samples      : models_cyclegan/{procedure}/samples/")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CycleGAN for a surgical procedure")
    parser.add_argument("--procedure",  required=True, choices=["nose", "eyelid", "facial_bones"])
    parser.add_argument("--epochs",     type=int,   default=300)
    parser.add_argument("--batch",      type=int,   default=4)
    parser.add_argument("--lr",         type=float, default=2e-4)
    parser.add_argument("--lambda_cycle",    type=float, default=10.0)
    parser.add_argument("--lambda_identity", type=float, default=5.0)
    parser.add_argument("--save_every", type=int,   default=25)
    parser.add_argument("--image_size", type=int,   default=256)
    parser.add_argument("--fp16",       action="store_true")
    parser.add_argument("--grad_accum", type=int,   default=1)
    args = parser.parse_args()

    train_cyclegan(
        procedure       = args.procedure,
        image_size      = args.image_size,
        epochs          = args.epochs,
        batch_size      = args.batch,
        lr              = args.lr,
        lambda_cycle    = args.lambda_cycle,
        lambda_identity = args.lambda_identity,
        save_every      = args.save_every,
        fp16            = args.fp16,
        grad_accum      = args.grad_accum,
    )