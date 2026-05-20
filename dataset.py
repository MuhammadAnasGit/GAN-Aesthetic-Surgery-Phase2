"""
dataset.py — Paired Dataset Loader
====================================
Loads matched before/after image pairs for Pix2Pix training.

YOUR folder structure:
    Dataset/
        Nose Dataset/train/
            before/   ← 01_b.jpg, 02_b.jpg ...
            after/    ← 01_a.jpg, 02_a.jpg ...
        Eyelid Dataset/train/
            before/
            after/
        Facial Bones Dataset/train/
            before/
            after/

Pairs are matched by number:
    before/01_b.jpg  ←→  after/01_a.jpg
    before/02_b.jpg  ←→  after/02_a.jpg

Usage:
    from dataset import PairedDataset, get_dataloader
    loader = get_dataloader("Dataset/Nose Dataset", batch_size=1)

Quick test (run directly to verify all 3 datasets load):
    python dataset.py
"""

import os
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T


class PairedDataset(Dataset):
    """
    Loads before/after image pairs from separate before/ and after/ subfolders.
    Applies identical augmentations to both images in each pair using a shared seed.
    """

    def __init__(self, root, image_size=256, augment=False):
        """
        Args:
            root       : path to dataset root, e.g. "Dataset/Nose Dataset"
                         Must contain train/before/ and train/after/ subfolders.
            image_size : resize images to this square size (default 256)
            augment    : if True, apply random flip/rotation/jitter during training
        """
        self.before_dir = os.path.join(root, "train", "before")
        self.after_dir  = os.path.join(root, "train", "after")

        # Validate that both folders exist
        if not os.path.exists(self.before_dir):
            raise FileNotFoundError(
                f"'before' folder not found:\n  {self.before_dir}\n"
                f"Check your folder structure."
            )
        if not os.path.exists(self.after_dir):
            raise FileNotFoundError(
                f"'after' folder not found:\n  {self.after_dir}\n"
                f"Check your folder structure."
            )

        self.augment = augment
        self.pairs   = self._find_pairs()

        if len(self.pairs) == 0:
            raise ValueError(
                f"No matched pairs found in:\n  {root}\n"
                f"Make sure files follow the naming convention:\n"
                f"  before/01_b.jpg  ←→  after/01_a.jpg"
            )

        print(f"[Dataset] {os.path.basename(root):<25} {len(self.pairs)} pairs found")

        # Basic transform — resize + tensor + normalize to [-1, 1]
        self.base_transform = T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])

        # Augmentation transform — includes random operations
        # Applied with shared seed so both images get identical transforms
        self.aug_transform = T.Compose([
            T.Resize((image_size, image_size)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(5),
            T.ColorJitter(brightness=0.10, contrast=0.10),
            T.ToTensor(),
            T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])

    def _find_pairs(self):
        """
        Scan before/ for files ending in _b, then look for the matching _a file in after/.
        Returns list of (before_path, after_path) tuples.
        """
        pairs      = []
        extensions = {".jpg", ".jpeg", ".png", ".bmp"}

        for fname in sorted(os.listdir(self.before_dir)):
            stem, ext = os.path.splitext(fname)

            # Only process image files ending in _b
            if ext.lower() not in extensions:
                continue
            if not stem.endswith("_b"):
                continue

            base = stem[:-2]   # "01_b" → "01"

            # Try to find matching _a file (same extension first, then others)
            matched = None
            for try_ext in [ext] + [e for e in extensions if e != ext]:
                candidate = os.path.join(self.after_dir, f"{base}_a{try_ext}")
                if os.path.exists(candidate):
                    matched = candidate
                    break

            if matched is None:
                print(f"  [Warning] No after/ match for {fname} — skipping")
            else:
                pairs.append((
                    os.path.join(self.before_dir, fname),
                    matched
                ))

        return pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        before_path, after_path = self.pairs[idx]

        # Load images as RGB
        before = Image.open(before_path).convert("RGB")
        after  = Image.open(after_path).convert("RGB")

        if self.augment:
            # Use the same random seed for both images so transforms stay aligned
            # (e.g. if before is flipped, after is also flipped the same way)
            seed = torch.randint(0, 10_000_000, (1,)).item()
            torch.manual_seed(seed)
            before = self.aug_transform(before)
            torch.manual_seed(seed)
            after  = self.aug_transform(after)
        else:
            before = self.base_transform(before)
            after  = self.base_transform(after)

        return before, after, os.path.basename(before_path)


def get_dataloader(root, image_size=256, batch_size=1, augment=True, num_workers=0):
    """
    Creates and returns a DataLoader for the given procedure dataset.

    Args:
        root        : e.g. "Dataset/Nose Dataset"
        image_size  : resize target (default 256)
        batch_size  : images per batch (default 1 — best for small datasets)
        augment     : apply data augmentation (default True for training)
        num_workers : parallel loading workers (use 0 on Windows)

    Returns:
        torch.utils.data.DataLoader
    """
    dataset = PairedDataset(root, image_size=image_size, augment=augment)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )


# ── Quick test ────────────────────────────────────────────────────────────────
# Run this file directly to verify all 3 datasets load correctly:
#   python dataset.py
if __name__ == "__main__":
    print("\nTesting all 3 procedure datasets...\n")

    datasets = {
        "nose":         "Dataset/Nose Dataset",
        "eyelid":       "Dataset/Eyelid Dataset",
        "facial_bones": "Dataset/Facial Bones Dataset",
    }

    all_ok = True
    for name, path in datasets.items():
        try:
            loader = get_dataloader(path, batch_size=1, augment=False)
            before, after, fname = next(iter(loader))
            print(f"  [{name}]")
            print(f"    Before shape : {before.shape}")
            print(f"    After  shape : {after.shape}")
            print(f"    Pixel range  : [{before.min():.2f}, {before.max():.2f}]")
            print(f"    Sample file  : {fname[0]}")
            print(f"    OK\n")
        except Exception as e:
            print(f"  [{name}] ERROR: {e}\n")
            all_ok = False

    if all_ok:
        print("All datasets loaded successfully. Ready to train!")
    else:
        print("Some datasets failed. Fix the errors above before training.")