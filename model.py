"""
model.py — Pix2Pix Neural Network Architecture
================================================
Two networks:

1) UNetGenerator
   - Takes a BEFORE face image [3 x 256 x 256]
   - Outputs a predicted AFTER face image [3 x 256 x 256]
   - Architecture: U-Net (encoder → bottleneck → decoder with skip connections)
   - Skip connections preserve fine facial details (eyes, nose shape, skin texture)

2) PatchDiscriminator
   - Takes a (before + after) image pair [6 x 256 x 256]
   - Outputs a grid of real/fake scores [1 x 30 x 30]
   - Each score judges a 70×70 patch — forces realistic local textures

Usage:
    from model import UNetGenerator, PatchDiscriminator
    G = UNetGenerator()
    D = PatchDiscriminator()

Quick test:
    python model.py
"""

import torch
import torch.nn as nn


# ── Building blocks ───────────────────────────────────────────────────────────

def down_block(in_c, out_c, norm=True):
    """
    Encoder block: Conv2d → (BatchNorm) → LeakyReLU
    Halves spatial size: 256→128, 128→64, etc.

    Args:
        in_c  : input channels
        out_c : output channels
        norm  : apply BatchNorm (disabled on first encoder layer — standard in Pix2Pix)
    """
    layers = [nn.Conv2d(in_c, out_c, kernel_size=4, stride=2, padding=1, bias=False)]
    if norm:
        layers.append(nn.BatchNorm2d(out_c))
    # LeakyReLU: allows small gradients for negative values (prevents dead neurons)
    layers.append(nn.LeakyReLU(0.2, inplace=True))
    return nn.Sequential(*layers)


def up_block(in_c, out_c, dropout=False):
    """
    Decoder block: ConvTranspose2d → BatchNorm → ReLU → (Dropout)
    Doubles spatial size: 1→2, 2→4, etc.

    Args:
        in_c    : input channels (doubled due to skip connection concat)
        out_c   : output channels
        dropout : apply 50% dropout (used in first 3 decoder layers for regularization)
    """
    layers = [
        nn.ConvTranspose2d(in_c, out_c, kernel_size=4, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
    ]
    if dropout:
        layers.append(nn.Dropout(0.5))
    return nn.Sequential(*layers)


# ── Generator: U-Net ──────────────────────────────────────────────────────────

class UNetGenerator(nn.Module):
    """
    U-Net Generator for 256×256 image-to-image translation.

    Encoder compresses the before image down to a 1×1 bottleneck,
    capturing high-level features (face shape, surgery type).

    Decoder reconstructs the image back to 256×256,
    with skip connections pulling in fine details from each encoder level.

    Input  : [B, 3, 256, 256]  — before image, normalised to [-1, 1]
    Output : [B, 3, 256, 256]  — predicted after image, Tanh output [-1, 1]
    """

    def __init__(self, in_c=3, out_c=3):
        super().__init__()

        # ── Encoder (Downsampling) ─────────────────────────────────────────
        # Each block halves spatial size and increases channel depth
        self.d1 = down_block(in_c, 64,  norm=False)  # 256×256 → 128×128  (no BN on first)
        self.d2 = down_block(64,  128)               # 128×128 → 64×64
        self.d3 = down_block(128, 256)               # 64×64   → 32×32
        self.d4 = down_block(256, 512)               # 32×32   → 16×16
        self.d5 = down_block(512, 512)               # 16×16   → 8×8
        self.d6 = down_block(512, 512)               # 8×8     → 4×4
        self.d7 = down_block(512, 512)               # 4×4     → 2×2
        self.d8 = down_block(512, 512, norm=False)   # 2×2     → 1×1  (bottleneck)

        # ── Decoder (Upsampling) ───────────────────────────────────────────
        # Each block doubles spatial size
        # Input channels are doubled because skip connections concatenate encoder features
        self.u1 = up_block(512,  512, dropout=True)   # 1×1   → 2×2
        self.u2 = up_block(1024, 512, dropout=True)   # 2×2   → 4×4   (512 + 512 skip)
        self.u3 = up_block(1024, 512, dropout=True)   # 4×4   → 8×8
        self.u4 = up_block(1024, 512)                 # 8×8   → 16×16
        self.u5 = up_block(1024, 256)                 # 16×16 → 32×32
        self.u6 = up_block(512,  128)                 # 32×32 → 64×64
        self.u7 = up_block(256,   64)                 # 64×64 → 128×128

        # Final layer: 128×128 → 256×256, output 3-channel RGB image
        self.out = nn.Sequential(
            nn.ConvTranspose2d(128, out_c, kernel_size=4, stride=2, padding=1),
            nn.Tanh()   # output range [-1, 1] — matches normalized targets
        )

    def forward(self, x):
        # ── Encode ────────────────────────────────────────────────────────
        d1 = self.d1(x)    # 256→128
        d2 = self.d2(d1)   # 128→64
        d3 = self.d3(d2)   # 64→32
        d4 = self.d4(d3)   # 32→16
        d5 = self.d5(d4)   # 16→8
        d6 = self.d6(d5)   # 8→4
        d7 = self.d7(d6)   # 4→2
        d8 = self.d8(d7)   # 2→1  (bottleneck)

        # ── Decode with skip connections ──────────────────────────────────
        # torch.cat([decoder_output, encoder_features], dim=1)
        # This passes fine details from early encoder layers to late decoder layers
        u1 = self.u1(d8)
        u2 = self.u2(torch.cat([u1, d7], dim=1))
        u3 = self.u3(torch.cat([u2, d6], dim=1))
        u4 = self.u4(torch.cat([u3, d5], dim=1))
        u5 = self.u5(torch.cat([u4, d4], dim=1))
        u6 = self.u6(torch.cat([u5, d3], dim=1))
        u7 = self.u7(torch.cat([u6, d2], dim=1))

        return self.out(torch.cat([u7, d1], dim=1))


# ── Discriminator: PatchGAN ───────────────────────────────────────────────────

class PatchDiscriminator(nn.Module):
    """
    PatchGAN Discriminator.

    Instead of one real/fake score for the whole image,
    it outputs a 30×30 grid — each cell scores a 70×70 patch.
    This forces the generator to produce realistic textures everywhere,
    not just in the center.

    Input  : [B, 6, 256, 256]  — before image + after image concatenated (3+3=6 channels)
    Output : [B, 1, 30, 30]    — patch-level real/fake logits (no sigmoid — BCEWithLogitsLoss handles it)
    """

    def __init__(self, in_c=6):
        super().__init__()

        self.net = nn.Sequential(
            # Layer 1 — no BatchNorm on first layer (standard)
            nn.Conv2d(in_c, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            # Layer 2
            nn.Conv2d(64,  128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            # Layer 3
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),

            # Layer 4 — stride=1 to keep spatial size
            nn.Conv2d(256, 512, kernel_size=4, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),

            # Output — patch-level logits (no activation)
            nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=1),
        )

    def forward(self, before, after):
        """
        Args:
            before : [B, 3, 256, 256] — input before image
            after  : [B, 3, 256, 256] — real or generated after image
        Returns:
            [B, 1, 30, 30] patch scores
        """
        # Concatenate along channel axis before passing through the network
        x = torch.cat([before, after], dim=1)   # [B, 6, 256, 256]
        return self.net(x)


# ── Quick sanity check ────────────────────────────────────────────────────────
# Run this file directly to verify model shapes are correct:
#   python model.py
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nRunning on: {device}\n")

    G = UNetGenerator().to(device)
    D = PatchDiscriminator().to(device)

    # Dummy batch
    before = torch.randn(1, 3, 256, 256).to(device)
    fake   = G(before)
    scores = D(before, fake)

    print(f"Generator")
    print(f"  Input  : {before.shape}")
    print(f"  Output : {fake.shape}")
    print(f"  Output range: [{fake.min():.3f}, {fake.max():.3f}]  (should be within [-1, 1])\n")

    print(f"Discriminator")
    print(f"  Input  : before {before.shape} + after {fake.shape}")
    print(f"  Output : {scores.shape}  (patch grid)\n")

    total_G = sum(p.numel() for p in G.parameters()) / 1e6
    total_D = sum(p.numel() for p in D.parameters()) / 1e6
    print(f"Parameters")
    print(f"  Generator     : {total_G:.1f}M")
    print(f"  Discriminator : {total_D:.1f}M")
    print(f"\nModel OK!")