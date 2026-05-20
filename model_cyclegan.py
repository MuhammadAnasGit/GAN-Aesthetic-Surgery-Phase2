"""
model_cyclegan.py — CycleGAN Architecture
==========================================
Two Generators:
    G_AB : before → after  (simulates surgery)
    G_BA : after → before  (reverse mapping)

Two Discriminators:
    D_A : judges real vs fake "before" images
    D_B : judges real vs fake "after" images

Generator uses ResNet architecture (better than U-Net for style transfer).
Discriminator uses PatchGAN (same as Pix2Pix).

Key difference from Pix2Pix:
    Pix2Pix  : paired images, direct supervision
    CycleGAN : unpaired images, cycle consistency loss
               G_BA(G_AB(before)) ≈ before  (cycle consistency)
               G_AB(G_BA(after))  ≈ after   (cycle consistency)

Usage:
    from model_cyclegan import ResNetGenerator, PatchDiscriminator, init_weights
    G_AB = ResNetGenerator()
    G_BA = ResNetGenerator()
    D_A  = PatchDiscriminator()
    D_B  = PatchDiscriminator()

Quick test:
    python model_cyclegan.py
"""

import torch
import torch.nn as nn


# ── ResNet building blocks ────────────────────────────────────────────────────

class ResNetBlock(nn.Module):
    """
    Residual block used in the ResNet Generator.
    Input passes through 2 conv layers and is added back to itself.
    This helps preserve facial identity while applying style changes.
    """
    def __init__(self, channels, dropout=False):
        super().__init__()
        layers = [
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, bias=False),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True),
        ]
        if dropout:
            layers.append(nn.Dropout(0.5))
        layers += [
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, bias=False),
            nn.InstanceNorm2d(channels),
        ]
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.block(x)   # skip connection


# ── ResNet Generator ──────────────────────────────────────────────────────────

class ResNetGenerator(nn.Module):
    """
    ResNet Generator for CycleGAN.

    Architecture:
        Encoder   : 3 downsampling conv layers (256 → 64)
        Transformer: 9 ResNet blocks (feature transformation)
        Decoder   : 3 upsampling conv layers (64 → 256)

    Uses InstanceNorm (not BatchNorm) — better for single-image style transfer.
    Uses ReflectionPad to avoid border artifacts.

    Input  : [B, 3, 256, 256]
    Output : [B, 3, 256, 256]  (Tanh, range [-1, 1])
    """

    def __init__(self, in_ch=3, out_ch=3, ngf=64, n_blocks=9):
        super().__init__()

        # ── Initial conv ──────────────────────────────────────────────────────
        model = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_ch, ngf, kernel_size=7, bias=False),
            nn.InstanceNorm2d(ngf),
            nn.ReLU(inplace=True),
        ]

        # ── Encoder: downsample ───────────────────────────────────────────────
        # 256×256 → 128×128 → 64×64
        for i in range(2):
            mult = 2 ** i
            model += [
                nn.Conv2d(ngf * mult, ngf * mult * 2,
                          kernel_size=3, stride=2, padding=1, bias=False),
                nn.InstanceNorm2d(ngf * mult * 2),
                nn.ReLU(inplace=True),
            ]

        # ── Transformer: ResNet blocks ────────────────────────────────────────
        mult = 2 ** 2   # = 4  → ngf*4 = 256 channels
        for _ in range(n_blocks):
            model.append(ResNetBlock(ngf * mult))

        # ── Decoder: upsample ─────────────────────────────────────────────────
        # 64×64 → 128×128 → 256×256
        for i in range(2):
            mult = 2 ** (2 - i)
            model += [
                nn.ConvTranspose2d(ngf * mult, ngf * mult // 2,
                                   kernel_size=3, stride=2,
                                   padding=1, output_padding=1, bias=False),
                nn.InstanceNorm2d(ngf * mult // 2),
                nn.ReLU(inplace=True),
            ]

        # ── Output conv ───────────────────────────────────────────────────────
        model += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(ngf, out_ch, kernel_size=7),
            nn.Tanh(),
        ]

        self.model = nn.Sequential(*model)

    def forward(self, x):
        return self.model(x)


# ── PatchGAN Discriminator ────────────────────────────────────────────────────

class PatchDiscriminator(nn.Module):
    """
    PatchGAN Discriminator (same as Pix2Pix but with InstanceNorm).

    Takes a single image (not a pair) and outputs patch-level real/fake scores.
    Used for both D_A (judges before images) and D_B (judges after images).

    Input  : [B, 3, 256, 256]
    Output : [B, 1, 30, 30]
    """

    def __init__(self, in_ch=3, ndf=64):
        super().__init__()

        self.model = nn.Sequential(
            # No norm on first layer
            nn.Conv2d(in_ch, ndf,     kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ndf,    ndf*2,  kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(ndf*2),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ndf*2,  ndf*4,  kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(ndf*4),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ndf*4,  ndf*8,  kernel_size=4, stride=1, padding=1, bias=False),
            nn.InstanceNorm2d(ndf*8),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ndf*8,  1,      kernel_size=4, stride=1, padding=1),
        )

    def forward(self, x):
        return self.model(x)


# ── Weight initialisation ─────────────────────────────────────────────────────

def init_weights(model):
    """Normal(0, 0.02) for Conv, Normal(1, 0.02) for InstanceNorm."""
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.InstanceNorm2d) and m.weight is not None:
            nn.init.normal_(m.weight, 1.0, 0.02)
            nn.init.zeros_(m.bias)
    return model


# ── Image buffer (for training stability) ────────────────────────────────────

class ImageBuffer:
    """
    Stores a history of generated images.
    During training, discriminator is sometimes shown old generated images
    instead of the latest ones — this stabilizes GAN training.
    Standard technique from the original CycleGAN paper.
    """
    def __init__(self, max_size=50):
        self.max_size = max_size
        self.data     = []

    def push_and_pop(self, images):
        result = []
        for img in images:
            img = img.unsqueeze(0)
            if len(self.data) < self.max_size:
                self.data.append(img)
                result.append(img)
            else:
                import random
                if random.random() > 0.5:
                    idx = random.randint(0, self.max_size - 1)
                    tmp = self.data[idx].clone()
                    self.data[idx] = img
                    result.append(tmp)
                else:
                    result.append(img)
        return torch.cat(result, dim=0)


# ── Quick sanity check ────────────────────────────────────────────────────────
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nRunning on: {device}\n")

    G_AB = init_weights(ResNetGenerator()).to(device)
    G_BA = init_weights(ResNetGenerator()).to(device)
    D_A  = init_weights(PatchDiscriminator()).to(device)
    D_B  = init_weights(PatchDiscriminator()).to(device)

    before = torch.randn(1, 3, 256, 256).to(device)
    after  = torch.randn(1, 3, 256, 256).to(device)

    fake_after  = G_AB(before)
    fake_before = G_BA(after)
    rec_before  = G_BA(fake_after)    # cycle: before → after → before
    rec_after   = G_AB(fake_before)   # cycle: after → before → after

    score_A = D_A(fake_before)
    score_B = D_B(fake_after)

    print(f"G_AB  : {before.shape} → {fake_after.shape}")
    print(f"G_BA  : {after.shape}  → {fake_before.shape}")
    print(f"Cycle : before → after → before: {rec_before.shape}")
    print(f"D_A output : {score_A.shape}")
    print(f"D_B output : {score_B.shape}")

    g_params = sum(p.numel() for p in G_AB.parameters()) / 1e6
    d_params = sum(p.numel() for p in D_A.parameters())  / 1e6
    print(f"\nGenerator params     : {g_params:.1f}M")
    print(f"Discriminator params : {d_params:.1f}M")
    print("\nCycleGAN model OK!")