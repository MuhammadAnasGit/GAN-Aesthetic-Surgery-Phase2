"""
Pix2Pix Training Script — Multi-Procedure Version
===================================================
Trains on any of your 3 procedure datasets by passing --procedure flag.

Your folder structure:
    Dataset/
        Nose Dataset/train/before/         + after/
        Eyelid Dataset/train/before/       + after/
        Facial Bones Dataset/train/before/ + after/

Run:
    python train.py --procedure nose
    python train.py --procedure eyelid
    python train.py --procedure facial_bones

Results saved to:
    models/nose/samples/         + weights/
    models/eyelid/samples/       + weights/
    models/facial_bones/samples/ + weights/
"""

import os
import argparse
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from torchvision.utils import save_image


# ── Device ────────────────────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ── Procedure → Folder Mapping ────────────────────────────────────────────────
# Edit these paths if your Dataset folder is located somewhere else
PROCEDURE_FOLDERS = {
    "nose":         "Dataset/Nose Dataset",
    "eyelid":       "Dataset/Eyelid Dataset",
    "facial_bones": "Dataset/Facial Bones Dataset",
}


# ── Dataset ───────────────────────────────────────────────────────────────────
class PairedDataset(Dataset):
    """
    Loads matched before/after image pairs from:
        <root>/train/before/    e.g. 01_b.jpg, 02_b.jpg ...
        <root>/train/after/     e.g. 01_a.jpg, 02_a.jpg ...

    Pairs matched by number: 01_b.jpg  ←→  01_a.jpg
    """

    def __init__(self, root, image_size=256, augment=False):
        self.before_dir = os.path.join(root, "train", "before")
        self.after_dir  = os.path.join(root, "train", "after")

        if not os.path.exists(self.before_dir):
            raise FileNotFoundError(f"'before' folder not found:\n  {self.before_dir}")
        if not os.path.exists(self.after_dir):
            raise FileNotFoundError(f"'after' folder not found:\n  {self.after_dir}")

        self.pairs   = self._find_pairs()
        self.augment = augment

        if len(self.pairs) == 0:
            raise ValueError(
                f"No matched pairs found in {root}.\n"
                "Check that before/ and after/ filenames follow the _b / _a pattern."
            )

        print(f"[Dataset] {os.path.basename(root)} — {len(self.pairs)} pairs found")

        # Basic transform (resize + normalize)
        self.base = T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])

        # Augmentation transform (same applied to both images via seed)
        self.aug = T.Compose([
            T.Resize((image_size, image_size)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(5),
            T.ColorJitter(brightness=0.10, contrast=0.10),
            T.ToTensor(),
            T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])

    def _find_pairs(self):
        """Scan before/ for _b files and match each with its _a counterpart in after/."""
        pairs      = []
        extensions = {".jpg", ".jpeg", ".png", ".bmp"}

        for fname in sorted(os.listdir(self.before_dir)):
            stem, ext = os.path.splitext(fname)
            if ext.lower() not in extensions:
                continue
            if not stem.endswith("_b"):
                continue

            base    = stem[:-2]   # "01_b" → "01"
            matched = None

            for try_ext in [ext] + list(extensions - {ext}):
                candidate = os.path.join(self.after_dir, f"{base}_a{try_ext}")
                if os.path.exists(candidate):
                    matched = candidate
                    break

            if matched is None:
                print(f"  [Warning] No after match for {fname} — skipping")
            else:
                pairs.append((os.path.join(self.before_dir, fname), matched))

        return pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        before_path, after_path = self.pairs[idx]

        before = Image.open(before_path).convert("RGB")
        after  = Image.open(after_path).convert("RGB")

        if self.augment:
            # Same seed → identical random transforms on both images
            seed = torch.randint(0, 10_000_000, (1,)).item()
            torch.manual_seed(seed); before = self.aug(before)
            torch.manual_seed(seed); after  = self.aug(after)
        else:
            before = self.base(before)
            after  = self.base(after)

        return before, after, os.path.basename(before_path)


# ── Generator: U-Net ──────────────────────────────────────────────────────────
def down_block(in_c, out_c, norm=True):
    layers = [nn.Conv2d(in_c, out_c, 4, 2, 1, bias=False)]
    if norm:
        layers.append(nn.BatchNorm2d(out_c))
    layers.append(nn.LeakyReLU(0.2, inplace=True))
    return nn.Sequential(*layers)

def up_block(in_c, out_c, dropout=False):
    layers = [
        nn.ConvTranspose2d(in_c, out_c, 4, 2, 1, bias=False),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
    ]
    if dropout:
        layers.append(nn.Dropout(0.5))
    return nn.Sequential(*layers)

class UNetGenerator(nn.Module):
    def __init__(self, in_c=3, out_c=3):
        super().__init__()
        self.d1 = down_block(in_c, 64,  norm=False)
        self.d2 = down_block(64,  128)
        self.d3 = down_block(128, 256)
        self.d4 = down_block(256, 512)
        self.d5 = down_block(512, 512)
        self.d6 = down_block(512, 512)
        self.d7 = down_block(512, 512)
        self.d8 = down_block(512, 512, norm=False)
        self.u1 = up_block(512,  512, dropout=True)
        self.u2 = up_block(1024, 512, dropout=True)
        self.u3 = up_block(1024, 512, dropout=True)
        self.u4 = up_block(1024, 512)
        self.u5 = up_block(1024, 256)
        self.u6 = up_block(512,  128)
        self.u7 = up_block(256,   64)
        self.out = nn.Sequential(
            nn.ConvTranspose2d(128, out_c, 4, 2, 1),
            nn.Tanh()
        )

    def forward(self, x):
        d1 = self.d1(x);  d2 = self.d2(d1); d3 = self.d3(d2); d4 = self.d4(d3)
        d5 = self.d5(d4); d6 = self.d6(d5); d7 = self.d7(d6); d8 = self.d8(d7)
        u1 = self.u1(d8)
        u2 = self.u2(torch.cat([u1, d7], 1))
        u3 = self.u3(torch.cat([u2, d6], 1))
        u4 = self.u4(torch.cat([u3, d5], 1))
        u5 = self.u5(torch.cat([u4, d4], 1))
        u6 = self.u6(torch.cat([u5, d3], 1))
        u7 = self.u7(torch.cat([u6, d2], 1))
        return self.out(torch.cat([u7, d1], 1))


# ── Discriminator: PatchGAN ───────────────────────────────────────────────────
class PatchDiscriminator(nn.Module):
    def __init__(self, in_c=6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, 64,  4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64,  128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 512, 4, 1, 1, bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(512, 1,   4, 1, 1)
        )
    def forward(self, x):
        return self.net(x)


# ── Helper ────────────────────────────────────────────────────────────────────
def denorm(x):
    return (x * 0.5 + 0.5).clamp(0, 1)


# ── Training function ─────────────────────────────────────────────────────────
def train_pix2pix(procedure, image_size=256, epochs=300,
                  batch_size=4, lr=2e-4, lambda_L1=100.0, save_every=25, fp16=False, grad_accum=1):

    if procedure not in PROCEDURE_FOLDERS:
        raise ValueError(f"Unknown procedure '{procedure}'. "
                         f"Choose: {list(PROCEDURE_FOLDERS.keys())}")

    data_root = PROCEDURE_FOLDERS[procedure]
    out_dir   = os.path.join("models", procedure)

    print(f"\n{'='*55}")
    print(f"  Procedure : {procedure.upper()}")
    print(f"  Data      : {data_root}")
    print(f"  Output    : {out_dir}")
    print(f"  Device    : {DEVICE}")
    print(f"  Epochs    : {epochs}  Batch: {batch_size}  LR: {lr}")
    print(f"{'='*55}\n")

    samples_dir = os.path.join(out_dir, "samples")
    weights_dir = os.path.join(out_dir, "weights")
    os.makedirs(samples_dir, exist_ok=True)
    os.makedirs(weights_dir, exist_ok=True)

    # ── Data ──────────────────────────────────────────────────────────────────
    dataset = PairedDataset(data_root, image_size=image_size, augment=True)
    loader  = DataLoader(dataset, batch_size=batch_size,
                         shuffle=True, num_workers=0)

    # ── Models ────────────────────────────────────────────────────────────────
    G = UNetGenerator().to(DEVICE)
    D = PatchDiscriminator().to(DEVICE)

    opt_G = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_D = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))

    bce    = nn.BCEWithLogitsLoss()
    l1     = nn.L1Loss()
    scaler = GradScaler() if (fp16 and DEVICE == 'cuda') else None

    best_g_loss = float("inf")

    # ── Epoch loop ─────────────────────────────────────────────────────────────
    for epoch in range(1, epochs + 1):
        G.train(); D.train()
        pbar = tqdm(loader, desc=f"[{procedure}] Epoch {epoch}/{epochs}")
        epoch_d, epoch_g = 0.0, 0.0

        opt_G.zero_grad(set_to_none=True)
        opt_D.zero_grad(set_to_none=True)

        for step, (before, after, _) in enumerate(pbar):
            before = before.to(DEVICE)
            after  = after.to(DEVICE)

            # Train Discriminator
            with torch.no_grad():
                with (autocast() if scaler else torch.no_grad()):
                    fake_after = G(before)
            real_pair = torch.cat([before, after],      dim=1)
            fake_pair = torch.cat([before, fake_after], dim=1)

            opt_D.zero_grad(set_to_none=True)
            if scaler:
                with autocast():
                    loss_D = 0.5 * (
                        bce(D(real_pair), torch.ones_like(D(real_pair))) +
                        bce(D(fake_pair), torch.zeros_like(D(fake_pair)))
                    )
                scaler.scale(loss_D / grad_accum).backward()
                if (step + 1) % grad_accum == 0:
                    scaler.step(opt_D)
                    scaler.update()
                    opt_D.zero_grad(set_to_none=True)
            else:
                loss_D = 0.5 * (
                    bce(D(real_pair), torch.ones_like(D(real_pair))) +
                    bce(D(fake_pair), torch.zeros_like(D(fake_pair)))
                )
                (loss_D / grad_accum).backward()
                if (step + 1) % grad_accum == 0:
                    opt_D.step()
                    opt_D.zero_grad(set_to_none=True)

            # Train Generator
            opt_G.zero_grad(set_to_none=True)
            if scaler:
                with autocast():
                    fake_after = G(before)
                    fake_pair  = torch.cat([before, fake_after], dim=1)
                    adv_loss   = bce(D(fake_pair), torch.ones_like(D(fake_pair)))
                    l1_loss    = l1(fake_after, after) * lambda_L1
                    loss_G     = adv_loss + l1_loss
                scaler.scale(loss_G / grad_accum).backward()
                if (step + 1) % grad_accum == 0:
                    scaler.step(opt_G)
                    scaler.update()
                    opt_G.zero_grad(set_to_none=True)
            else:
                fake_after = G(before)
                fake_pair  = torch.cat([before, fake_after], dim=1)
                adv_loss   = bce(D(fake_pair), torch.ones_like(D(fake_pair)))
                l1_loss    = l1(fake_after, after) * lambda_L1
                loss_G     = adv_loss + l1_loss
                (loss_G / grad_accum).backward()
                if (step + 1) % grad_accum == 0:
                    opt_G.step()
                    opt_G.zero_grad(set_to_none=True)

            epoch_d += loss_D.item()
            epoch_g += loss_G.item()
            pbar.set_postfix({
                "D": f"{loss_D.item():.3f}",
                "G": f"{loss_G.item():.3f}",
                "L1": f"{l1_loss.item():.1f}",
            })

        avg_g = epoch_g / len(loader)
        avg_d = epoch_d / len(loader)
        print(f"  Avg D: {avg_d:.4f}  |  Avg G: {avg_g:.4f}")

        # ── Save samples & weights ────────────────────────────────────────────
        if epoch == 1 or epoch % save_every == 0:
            G.eval()
            with torch.no_grad():
                for i, (b, a, fname) in enumerate(loader):
                    if i >= 4: break
                    b = b.to(DEVICE); a = a.to(DEVICE); f = G(b)
                    stack = torch.cat([denorm(b), denorm(f), denorm(a)], dim=0)
                    save_image(stack,
                               os.path.join(samples_dir, f"epoch{epoch:04d}_{fname[0]}"),
                               nrow=1)
            G.train()

            torch.save(G.state_dict(),
                       os.path.join(weights_dir, f"G_epoch{epoch:04d}.pt"))
            torch.save(D.state_dict(),
                       os.path.join(weights_dir, f"D_epoch{epoch:04d}.pt"))

            if avg_g < best_g_loss:
                best_g_loss = avg_g
                torch.save(G.state_dict(), os.path.join(out_dir, "G_best.pt"))
                print(f"  ★ Best model saved (G loss: {avg_g:.4f})")

    print(f"\n✅ Done: {procedure}")
    print(f"   Best weights : models/{procedure}/G_best.pt")
    print(f"   Samples      : models/{procedure}/samples/")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--procedure", required=True,
                        choices=["nose", "eyelid", "facial_bones"],
                        help="nose | eyelid | facial_bones")
    parser.add_argument("--epochs",     type=int,   default=300)
    parser.add_argument("--batch",      type=int,   default=4,  help="Batch size (try 4 or 8 with fp16)")
    parser.add_argument("--grad_accum",  type=int,   default=1,  help="Gradient accumulation steps")
    parser.add_argument("--lr",         type=float, default=2e-4)
    parser.add_argument("--lambda_l1",  type=float, default=100.0)
    parser.add_argument("--save_every", type=int,   default=25)
    parser.add_argument("--image_size", type=int,   default=256)
    parser.add_argument("--fp16",       action="store_true", help="Enable mixed precision training (GPU only)")
    args = parser.parse_args()

    train_pix2pix(
        procedure  = args.procedure,
        image_size = args.image_size,
        epochs     = args.epochs,
        batch_size = args.batch,
        lr         = args.lr,
        lambda_L1  = args.lambda_l1,
        save_every = args.save_every,
        fp16       = args.fp16,
        grad_accum = args.grad_accum,
    )