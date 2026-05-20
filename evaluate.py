"""
evaluate.py — SSIM, PSNR, L1 Evaluation Script
================================================
Evaluates both Pix2Pix and CycleGAN models.
Computes metrics for:
  1. Full face  : generated output vs real after image
  2. Masked region only : generated output vs real after (surgical area only)

Run:
    python evaluate.py --all                        # both models, all procedures
    python evaluate.py --model pix2pix --all        # Pix2Pix only
    python evaluate.py --model cyclegan --all       # CycleGAN only
    python evaluate.py --model pix2pix --procedure nose
"""

import os
import csv
import argparse
import numpy as np
from PIL import Image
from pathlib import Path

import torch
import torchvision.transforms as T

from model import UNetGenerator
from model_cyclegan import ResNetGenerator
from region_mask import RegionMasker, REGION_LANDMARKS

try:
    from skimage.metrics import structural_similarity as sk_ssim
    from skimage.metrics import peak_signal_noise_ratio as sk_psnr
    SKIMAGE = True
except ImportError:
    SKIMAGE = False
    print("[Eval] Install scikit-image for accurate metrics: pip install scikit-image")

# ── Config ────────────────────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

PROCEDURE_FOLDERS = {
    "nose":         "Dataset/Nose Dataset",
    "eyelid":       "Dataset/Eyelid Dataset",
    "facial_bones": "Dataset/Facial Bones Dataset",
}

IMAGE_SIZE = 256
masker     = RegionMasker()


# ── Metrics ───────────────────────────────────────────────────────────────────
def compute_ssim(img1, img2):
    if SKIMAGE:
        return sk_ssim(img1, img2, channel_axis=2, data_range=255)
    img1 = img1.astype(float); img2 = img2.astype(float)
    mu1, mu2 = img1.mean(), img2.mean()
    s1,  s2  = img1.std(),  img2.std()
    s12      = np.mean((img1 - mu1) * (img2 - mu2))
    C1, C2   = 6.5025, 58.5225
    return float(((2*mu1*mu2+C1)*(2*s12+C2)) / ((mu1**2+mu2**2+C1)*(s1**2+s2**2+C2)))

def compute_psnr(img1, img2):
    if SKIMAGE:
        return sk_psnr(img1, img2, data_range=255)
    mse = np.mean((img1.astype(float) - img2.astype(float))**2)
    return float("inf") if mse == 0 else float(20 * np.log10(255.0 / np.sqrt(mse)))

def compute_l1(img1, img2):
    return float(np.mean(np.abs(img1.astype(float) - img2.astype(float))))


# ── Model loading ─────────────────────────────────────────────────────────────
def load_pix2pix(procedure):
    for name in ["G_best.pt", "G_latest.pt"]:
        path = os.path.join("models", procedure, name)
        if os.path.exists(path):
            G = UNetGenerator().to(DEVICE)
            G.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=False))
            G.eval()
            print(f"[Eval] Pix2Pix loaded: {path}")
            return G
    raise FileNotFoundError(f"No Pix2Pix weights for '{procedure}'")

def load_cyclegan(procedure):
    for name in ["G_AB_best.pt", "G_AB_latest.pt"]:
        path = os.path.join("models_cyclegan", procedure, name)
        if os.path.exists(path):
            G = ResNetGenerator().to(DEVICE)
            G.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=False))
            G.eval()
            print(f"[Eval] CycleGAN loaded: {path}")
            return G
    raise FileNotFoundError(f"No CycleGAN weights for '{procedure}'")

def generate(G, pil_img):
    transform = T.Compose([
        T.Resize((IMAGE_SIZE, IMAGE_SIZE), Image.BICUBIC),
        T.ToTensor(),
        T.Normalize([0.5]*3, [0.5]*3),
    ])
    x = transform(pil_img.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        out = G(x)
    out = (out.squeeze(0).cpu() * 0.5 + 0.5).clamp(0, 1)
    return T.ToPILImage()(out)


# ── Masked region metrics ─────────────────────────────────────────────────────
def get_masked_metrics(before_np, gen_np, real_np, procedure):
    try:
        import cv2
        size  = (IMAGE_SIZE, IMAGE_SIZE)
        b_cv  = cv2.cvtColor(before_np, cv2.COLOR_RGB2BGR)
        pts   = masker._get_landmarks(b_cv)
        if pts is None:
            return None, None, None

        indices = REGION_LANDMARKS[procedure]
        mask    = masker._build_mask(pts, indices, b_cv.shape, procedure)
        mask_flat = mask[:, :, 0]
        region_idx = mask_flat > 0.3

        if region_idx.sum() < 100:
            return None, None, None

        # L1 on masked pixels
        ml1 = float(np.mean(np.abs(
            gen_np[region_idx].astype(float) - real_np[region_idx].astype(float)
        )))

        # SSIM/PSNR on bounding box crop of masked region
        rows = np.where(region_idx.any(axis=1))[0]
        cols = np.where(region_idx.any(axis=0))[0]
        r0, r1 = rows[0], rows[-1] + 1
        c0, c1 = cols[0], cols[-1] + 1
        gc = gen_np[r0:r1, c0:c1]
        rc = real_np[r0:r1, c0:c1]

        if gc.shape[0] > 8 and gc.shape[1] > 8:
            return compute_ssim(gc, rc), compute_psnr(gc, rc), ml1
    except Exception as e:
        print(f"  [Mask metrics] Error: {e}")
    return None, None, None


# ── Evaluate one procedure + model ────────────────────────────────────────────
def evaluate_procedure(procedure, model_name):
    data_root  = PROCEDURE_FOLDERS[procedure]
    before_dir = Path(data_root) / "train" / "before"
    after_dir  = Path(data_root) / "train" / "after"

    print(f"\n{'─'*58}")
    print(f"  {model_name.upper()} — {procedure.upper()}")
    print(f"{'─'*58}")

    G = load_pix2pix(procedure) if model_name == "pix2pix" else load_cyclegan(procedure)

    extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    pairs = []
    for f in sorted(before_dir.iterdir()):
        if f.suffix.lower() not in extensions or not f.stem.endswith("_b"):
            continue
        base = f.stem[:-2]
        for ext in extensions:
            candidate = after_dir / f"{base}_a{ext}"
            if candidate.exists():
                pairs.append((f, candidate))
                break

    if not pairs:
        print(f"  No pairs found.")
        return None

    print(f"  Evaluating {len(pairs)} pairs...")

    resize = T.Resize((IMAGE_SIZE, IMAGE_SIZE), Image.BICUBIC)
    full_ssim, full_psnr, full_l1 = [], [], []
    mask_ssim, mask_psnr, mask_l1 = [], [], []

    for before_path, after_path in pairs:
        before_pil = Image.open(before_path).convert("RGB")
        real_pil   = Image.open(after_path).convert("RGB")
        gen_pil    = generate(G, before_pil)

        before_np = np.array(resize(before_pil))
        real_np   = np.array(resize(real_pil))
        gen_np    = np.array(resize(gen_pil))

        # Full face metrics
        full_ssim.append(compute_ssim(gen_np, real_np))
        full_psnr.append(compute_psnr(gen_np, real_np))
        full_l1.append(compute_l1(gen_np, real_np))

        # Masked region metrics
        ms, mp, ml = get_masked_metrics(before_np, gen_np, real_np, procedure)
        if ms is not None:
            mask_ssim.append(ms)
            mask_psnr.append(mp)
            mask_l1.append(ml)

    return {
        "model":        model_name,
        "procedure":    procedure,
        "n_pairs":      len(pairs),
        "full_ssim":    round(float(np.mean(full_ssim)), 4),
        "full_psnr":    round(float(np.mean(full_psnr)), 2),
        "full_l1":      round(float(np.mean(full_l1)),   2),
        "masked_ssim":  round(float(np.mean(mask_ssim)), 4) if mask_ssim else None,
        "masked_psnr":  round(float(np.mean(mask_psnr)), 2) if mask_psnr else None,
        "masked_l1":    round(float(np.mean(mask_l1)),   2) if mask_l1   else None,
    }


# ── Print results table ───────────────────────────────────────────────────────
def print_results(all_results):
    print(f"\n{'='*80}")
    print(f"  EVALUATION RESULTS — GPU Training (fp16, Batch 4)")
    print(f"{'='*80}")
    print(f"  {'Model':<12} {'Procedure':<15} {'N':>4}  "
          f"{'Full SSIM':>9}  {'Full PSNR':>9}  {'Full L1':>7}  "
          f"{'Mask SSIM':>9}  {'Mask PSNR':>9}  {'Mask L1':>7}")
    print(f"  {'─'*76}")

    for r in all_results:
        if r is None: continue
        ms = f"{r['masked_ssim']:.4f}" if r['masked_ssim'] else "   N/A "
        mp = f"{r['masked_psnr']:.2f}" if r['masked_psnr'] else "   N/A "
        ml = f"{r['masked_l1']:.2f}"   if r['masked_l1']   else "  N/A "
        print(f"  {r['model']:<12} {r['procedure']:<15} {r['n_pairs']:>4}  "
              f"{r['full_ssim']:>9.4f}  {r['full_psnr']:>9.2f}  {r['full_l1']:>7.2f}  "
              f"{ms:>9}  {mp:>9}  {ml:>7}")

    print(f"  {'─'*76}")
    print(f"\n  SSIM 0–1 (higher = more similar)  "
          f"PSNR dB (higher = better)  "
          f"L1 (lower = better)")
    print(f"{'='*80}\n")


# ── Save CSV ──────────────────────────────────────────────────────────────────
def save_csv(all_results, path="evaluation_results.csv"):
    fields = ["model", "procedure", "n_pairs",
              "full_ssim", "full_psnr", "full_l1",
              "masked_ssim", "masked_psnr", "masked_l1"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in all_results:
            if r: w.writerow(r)
    print(f"  Saved → {path}")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",     choices=["pix2pix", "cyclegan", "both"], default="both")
    parser.add_argument("--procedure", choices=["nose", "eyelid", "facial_bones"])
    parser.add_argument("--all",       action="store_true", help="Evaluate all procedures")
    parser.add_argument("--csv",       default="evaluation_results.csv")
    args = parser.parse_args()

    if not args.procedure and not args.all:
        parser.print_help()
        print("\nExample:  python evaluate.py --all")
        print("          python evaluate.py --model pix2pix --all")
        exit(0)

    procedures = list(PROCEDURE_FOLDERS.keys()) if args.all else [args.procedure]
    models     = ["pix2pix", "cyclegan"] if args.model == "both" else [args.model]

    all_results = []
    for model_name in models:
        for proc in procedures:
            try:
                result = evaluate_procedure(proc, model_name)
                all_results.append(result)
            except FileNotFoundError as e:
                print(f"\n  Skipping {model_name}/{proc}: {e}")

    if all_results:
        print_results(all_results)
        save_csv(all_results, args.csv)