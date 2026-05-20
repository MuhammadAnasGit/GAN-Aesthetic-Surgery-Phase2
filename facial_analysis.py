"""
facial_analysis.py — Facial Harmony & Symmetry Scoring
========================================================
Computes objective metrics comparing before and after images.

Metrics (all scored 0–100, higher = better):

1. Symmetry Score     — left/right facial balance
2. Golden Ratio Score — proportions vs φ = 1.618
3. Smoothness Score   — skin texture quality
4. Overall Score      — weighted combination of above

Also computes:
5. SSIM               — structural similarity (measures how much face changed)

No landmark detection needed — works on raw face images using
standard image processing (OpenCV + NumPy).

Usage:
    from facial_analysis import FacialAnalyzer
    analyzer = FacialAnalyzer()
    results  = analyzer.analyze(before_pil_image, after_pil_image)
    print(analyzer.format_report(results))

Quick test:
    python facial_analysis.py
"""

import numpy as np
from PIL import Image
import cv2


class FacialAnalyzer:
    """
    Computes facial harmony scores for before/after surgical images.
    All individual metric scores are 0–100 (higher = better/more harmonious).
    """

    # ── Metric 1: Bilateral Symmetry ─────────────────────────────────────────
    def symmetry_score(self, pil_img):
        """
        Measures left-right facial symmetry.

        Method: Split the face in half vertically, mirror the left side,
        then compare it pixel-by-pixel with the right side.
        A perfectly symmetric face scores 100.

        Returns: float 0–100
        """
        gray = self._to_gray(pil_img)
        h, w = gray.shape

        left  = gray[:, :w // 2].astype(float)
        right = gray[:, w // 2:].astype(float)

        # Mirror the left half so it aligns with the right half
        left_flipped = np.fliplr(left)

        # Handle odd widths
        min_w        = min(left_flipped.shape[1], right.shape[1])
        left_flipped = left_flipped[:, :min_w]
        right        = right[:, :min_w]

        # Mean absolute difference, normalised to [0,1]
        diff       = np.abs(left_flipped - right)
        similarity = 1.0 - (diff.mean() / 255.0)

        return round(float(similarity * 100), 2)

    # ── Metric 2: Golden Ratio Score ─────────────────────────────────────────
    def golden_ratio_score(self, pil_img):
        """
        Estimates how close facial proportions are to the Golden Ratio (φ ≈ 1.618).

        Method:
        - Divides face into thirds (forehead / midface / lower face)
        - Measures brightness-based ratios between regions as a proxy for proportion
        - Also checks width-to-height ratio of the face bounding area

        Returns: float 0–100
        """
        gray = self._to_gray(pil_img).astype(float)
        h, w = gray.shape
        PHI  = 1.618

        third = h // 3
        t = gray[:third,        :].mean() + 1e-6   # top third (forehead)
        m = gray[third:2*third, :].mean() + 1e-6   # mid third (nose/eyes)
        b = gray[2*third:,      :].mean() + 1e-6   # bottom third (mouth/chin)

        # Ratio of adjacent thirds — ideally close to phi
        ratio1 = m / t
        ratio2 = b / m

        dev1 = abs(ratio1 - PHI) / PHI
        dev2 = abs(ratio2 - PHI) / PHI
        proportion_score = max(0.0, 1.0 - (dev1 + dev2) / 2.0) * 100

        # Face width/height ratio — ideally close to phi
        v_dev   = abs((w / h) - PHI) / PHI
        v_score = max(0.0, 1.0 - v_dev) * 100

        combined = proportion_score * 0.6 + v_score * 0.4
        return round(combined, 2)

    # ── Metric 3: Skin Smoothness ─────────────────────────────────────────────
    def smoothness_score(self, pil_img):
        """
        Measures skin texture smoothness using high-frequency content.

        Method: Compare the image against its blurred version.
        Low difference = smooth skin = higher score.

        Returns: float 0–100
        """
        gray    = self._to_gray(pil_img).astype(float)
        blurred = cv2.GaussianBlur(gray.astype(np.uint8), (5, 5), 0).astype(float)
        diff    = np.abs(gray - blurred)

        max_expected = 50.0
        roughness    = min(diff.mean(), max_expected) / max_expected
        score        = (1.0 - roughness) * 100

        return round(score, 2)

    # ── Metric 4: Structural Similarity (SSIM) ────────────────────────────────
    def ssim_score(self, before_pil, after_pil):
        """
        Measures structural similarity between before and after images.

        A score of 100 means the images are identical (no change).
        A lower score means the predicted result has changed the face more.
        Useful to understand magnitude of simulated change.

        Returns: float 0–100
        """
        size = (256, 256)

        before = np.array(before_pil.convert("L").resize(size)).astype(float)
        after  = np.array(after_pil.convert("L").resize(size)).astype(float)

        mu1, mu2     = before.mean(), after.mean()
        sig1, sig2   = before.std(),  after.std()
        sig12        = np.mean((before - mu1) * (after - mu2))

        C1, C2 = 6.5025, 58.5225   # standard SSIM stability constants
        ssim   = ((2*mu1*mu2 + C1) * (2*sig12 + C2)) / \
                 ((mu1**2 + mu2**2 + C1) * (sig1**2 + sig2**2 + C2))

        return round(float(np.clip(ssim, 0, 1) * 100), 2)

    # ── Full analysis pipeline ────────────────────────────────────────────────
    def analyze(self, before_pil, after_pil):
        """
        Run all metrics on a before/after image pair.

        Args:
            before_pil : PIL Image — pre-operative face
            after_pil  : PIL Image — predicted (or real) post-operative face

        Returns:
            dict with structure:
            {
                "before":      { "symmetry": float, "golden_ratio": float,
                                 "smoothness": float, "overall": float },
                "after":       { same keys },
                "improvement": { delta for each key },
                "structural_similarity": float
            }
        """
        results = {
            "before": {
                "symmetry":     self.symmetry_score(before_pil),
                "golden_ratio": self.golden_ratio_score(before_pil),
                "smoothness":   self.smoothness_score(before_pil),
            },
            "after": {
                "symmetry":     self.symmetry_score(after_pil),
                "golden_ratio": self.golden_ratio_score(after_pil),
                "smoothness":   self.smoothness_score(after_pil),
            },
            "structural_similarity": self.ssim_score(before_pil, after_pil),
        }

        # Weighted overall harmony score
        def overall(d):
            return round(
                d["symmetry"]     * 0.40 +
                d["golden_ratio"] * 0.35 +
                d["smoothness"]   * 0.25,
                2
            )

        results["before"]["overall"] = overall(results["before"])
        results["after"]["overall"]  = overall(results["after"])

        # Delta: how much each score improved (positive = better after surgery)
        results["improvement"] = {
            k: round(results["after"][k] - results["before"][k], 2)
            for k in ["symmetry", "golden_ratio", "smoothness", "overall"]
        }

        return results

    def format_report(self, results, procedure=""):
        """
        Returns a nicely formatted text report of analysis results.

        Args:
            results   : output from analyze()
            procedure : optional label to include in header

        Returns:
            str
        """
        tag = f" — {procedure}" if procedure else ""
        lines = [
            f"\n{'─'*48}",
            f"  FACIAL HARMONY ANALYSIS{tag}",
            f"{'─'*48}",
            f"  {'Metric':<22} {'Before':>7}  {'After':>7}  {'Change':>8}",
            f"  {'─'*44}",
        ]

        metrics = [
            ("Symmetry",         "symmetry"),
            ("Golden Ratio",     "golden_ratio"),
            ("Smoothness",       "smoothness"),
            ("OVERALL",          "overall"),
        ]

        for label, key in metrics:
            b = results["before"][key]
            a = results["after"][key]
            d = results["improvement"][key]
            arrow = "▲" if d >= 0 else "▼"
            lines.append(f"  {label:<22} {b:>7.1f}  {a:>7.1f}  {arrow} {abs(d):>5.1f}")

        lines += [
            f"\n  Structural Similarity : {results['structural_similarity']:.1f}/100",
            f"  (measures how much the face changed — lower = more change)",
            f"{'─'*48}\n",
        ]

        return "\n".join(lines)

    # ── Internal helpers ──────────────────────────────────────────────────────
    def _to_gray(self, pil_img):
        """Convert PIL Image → grayscale NumPy array."""
        return np.array(pil_img.convert("L"))


# ── Quick test ────────────────────────────────────────────────────────────────
# Run directly to verify scoring works:
#   python facial_analysis.py
if __name__ == "__main__":
    print("\nRunning facial analysis test with dummy images...\n")

    before = Image.fromarray(
        np.random.randint(100, 180, (256, 256, 3), dtype=np.uint8)
    )
    after = Image.fromarray(
        np.random.randint(120, 200, (256, 256, 3), dtype=np.uint8)
    )

    analyzer = FacialAnalyzer()
    results  = analyzer.analyze(before, after)
    print(analyzer.format_report(results, procedure="Test"))
    print("facial_analysis.py OK!")