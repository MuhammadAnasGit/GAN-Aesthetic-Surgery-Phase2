"""
region_mask.py — Surgical Region Detection & Masking
======================================================
Uses MediaPipe Face Mesh (468 landmarks) to detect and isolate
the anatomically relevant region for each surgical procedure.

Pipeline:
    1. Detect 468 facial landmarks using MediaPipe
    2. Extract landmarks for the target procedure region
    3. Create a soft feathered mask around that region
    4. Apply Pix2Pix only to the masked region
    5. Blend the generated region back onto the original face

Procedure → Region mapping:
    nose         → nose tip, bridge, nostrils, surrounding area
    eyelid       → upper/lower eyelids, orbital area (both eyes)
    facial_bones → jawline, cheekbones, chin, forehead structure

Install:
    pip install mediapipe opencv-python

Usage:
    from region_mask import RegionMasker
    masker = RegionMasker()
    result = masker.apply(before_pil, generated_pil, procedure="nose")
"""

import cv2
import numpy as np
from PIL import Image

try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    print("[RegionMask] Warning: mediapipe not installed.")
    print("  Install with: pip install mediapipe")
    print("  Falling back to full-face mode (no region masking).")


# ── MediaPipe landmark indices per procedure ──────────────────────────────────
# Reference: https://mediapipe.dev/images/mobile/face_mesh_468.jpg

REGION_LANDMARKS = {

    "nose": [
        # Nose tip and bridge
        1, 2, 3, 4, 5, 6,
        # Nose sides
        19, 20, 94, 125, 141, 218, 237, 44, 45, 51, 48,
        # Nostrils
        102, 203, 204, 206, 207, 209, 210,
        331, 358, 423, 426, 427, 429, 430,
        # Upper lip / philtrum boundary
        0, 267, 269, 270, 409,
    ],

    "eyelid": [
        # Left eye — upper and lower lids
        33, 7, 163, 144, 145, 153, 154, 155, 133,
        246, 161, 160, 159, 158, 157, 173,
        # Left eye corners + brow
        130, 247, 30, 29, 27, 28, 56, 190,
        # Right eye — upper and lower lids
        362, 382, 381, 380, 374, 373, 390, 249,
        466, 388, 387, 386, 385, 384, 398,
        # Right eye corners + brow
        359, 467, 260, 259, 257, 258, 286, 414,
        # Under-eye area
        111, 117, 118, 119, 120, 121, 128,
        340, 346, 347, 348, 349, 350, 357,
    ],

    "facial_bones": [
        # Jawline
        172, 136, 150, 149, 176, 148, 152, 377, 400, 378,
        379, 365, 397, 288, 361, 323,
        # Chin
        175, 152, 377, 396, 369, 395, 394,
        # Cheekbones left
        116, 117, 118, 119, 120, 121, 128, 234, 227, 137,
        177, 215, 138, 135, 169, 170,
        # Cheekbones right
        345, 346, 347, 348, 349, 350, 357, 454, 447, 366,
        401, 435, 367, 364, 394, 395,
        # Forehead / temples
        10, 338, 297, 332, 284, 251, 389, 356, 454,
        162, 127, 103,  67, 109,  10,
    ],
}

# Padding multiplier — how much extra area to include around the landmarks
REGION_PADDING = {
    "nose":         0.08,   # tight around nose
    "eyelid":       0.06,   # tight around eyes
    "facial_bones": 0.12,   # wider for jaw/cheek structure
}

# Feather/blur radius for soft mask edges (pixels at 256×256)
FEATHER_RADIUS = {
    "nose":         18,
    "eyelid":       14,
    "facial_bones": 24,
}


class RegionMasker:
    """
    Detects surgical regions using MediaPipe Face Mesh and blends
    the generated output back onto the original face.
    """

    def __init__(self):
        self.available = MEDIAPIPE_AVAILABLE
        if self.available:
            self.mp_face_mesh = mp.solutions.face_mesh
            self.face_mesh    = self.mp_face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
            )
            print("[RegionMask] MediaPipe Face Mesh loaded OK")
        else:
            print("[RegionMask] Running in full-face fallback mode")

    def _get_landmarks(self, cv_img):
        """
        Run MediaPipe on an OpenCV BGR image.
        Returns array of (x, y) pixel coordinates for all 468 landmarks,
        or None if no face detected.
        """
        rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return None

        h, w = cv_img.shape[:2]
        lm    = results.multi_face_landmarks[0].landmark
        pts   = np.array([[int(p.x * w), int(p.y * h)] for p in lm])
        return pts

    def _build_mask(self, pts, indices, img_shape, procedure):
        """
        Build a soft feathered mask from a set of landmark points.

        Args:
            pts       : all 468 landmark coordinates
            indices   : which landmark indices to use for this procedure
            img_shape : (h, w) of the image
            procedure : used to get padding and feather settings

        Returns:
            mask as float32 numpy array [0.0–1.0], shape (h, w, 1)
        """
        h, w = img_shape[:2]

        # Get the selected landmark points
        region_pts = pts[indices]

        # Compute bounding box with padding
        pad    = REGION_PADDING[procedure]
        x_min  = max(0, int(region_pts[:, 0].min() - pad * w))
        x_max  = min(w, int(region_pts[:, 0].max() + pad * w))
        y_min  = max(0, int(region_pts[:, 1].min() - pad * h))
        y_max  = min(h, int(region_pts[:, 1].max() + pad * h))

        # Create convex hull mask from the landmark points
        hull  = cv2.convexHull(region_pts)
        mask  = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(mask, hull, 255)

        # Also fill the bounding box slightly to avoid gaps at edges
        cv2.rectangle(mask,
                      (x_min + 5, y_min + 5),
                      (x_max - 5, y_max - 5),
                      200, -1)

        # Combine convex hull + bounding box
        mask = cv2.bitwise_or(mask,
                              cv2.rectangle(np.zeros_like(mask),
                                            (x_min, y_min),
                                            (x_max, y_max), 255, -1))

        # Soft feathering — Gaussian blur to create smooth edges
        feather = FEATHER_RADIUS[procedure]
        # Kernel must be odd
        k = feather * 2 + 1
        mask = cv2.GaussianBlur(mask.astype(np.float32), (k, k), feather / 2)

        # Normalize to [0, 1]
        mask = (mask / 255.0).clip(0, 1)

        return mask[:, :, np.newaxis]   # shape: (h, w, 1)

    def apply(self, before_pil, generated_pil, procedure):
        """
        Blend the generated image back onto the original using a region mask.

        Only the surgical region (nose / eyelid / facial bones) is replaced
        with the generated content. Everything else stays original.

        Args:
            before_pil    : PIL Image — original before face
            generated_pil : PIL Image — full-face generated output from model
            procedure     : "nose" | "eyelid" | "facial_bones"

        Returns:
            PIL Image — blended result (only surgery region modified)
        """
        # If MediaPipe not available, return generated image as-is
        if not self.available:
            return generated_pil

        # Resize both to same size for processing
        size       = (256, 256)
        before_pil = before_pil.resize(size, Image.BICUBIC)
        gen_pil    = generated_pil.resize(size, Image.BICUBIC)

        before_cv  = cv2.cvtColor(np.array(before_pil), cv2.COLOR_RGB2BGR)
        gen_cv     = cv2.cvtColor(np.array(gen_pil),    cv2.COLOR_RGB2BGR)

        # Detect landmarks on the BEFORE image
        pts = self._get_landmarks(before_cv)

        if pts is None:
            # No face detected — return full generated image
            print("[RegionMask] No face detected — using full generated image")
            return gen_pil

        # Build soft mask for the procedure region
        indices = REGION_LANDMARKS[procedure]
        mask    = self._build_mask(pts, indices, before_cv.shape, procedure)

        # Blend: result = generated * mask + original * (1 - mask)
        before_f = before_cv.astype(np.float32) / 255.0
        gen_f    = gen_cv.astype(np.float32)    / 255.0

        blended  = gen_f * mask + before_f * (1.0 - mask)
        blended  = (blended * 255).clip(0, 255).astype(np.uint8)

        # Convert back to PIL
        result_pil = Image.fromarray(cv2.cvtColor(blended, cv2.COLOR_BGR2RGB))
        return result_pil

    def get_mask_preview(self, before_pil, procedure):
        """
        Returns a visualization of the detected region mask overlaid on the face.
        Useful for debugging — shows exactly what area will be transformed.

        Args:
            before_pil : PIL Image
            procedure  : "nose" | "eyelid" | "facial_bones"

        Returns:
            PIL Image with colored region overlay, or None if no face detected
        """
        if not self.available:
            return None

        size      = (256, 256)
        img_pil   = before_pil.resize(size, Image.BICUBIC)
        img_cv    = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

        pts = self._get_landmarks(img_cv)
        if pts is None:
            return None

        indices = REGION_LANDMARKS[procedure]
        mask    = self._build_mask(pts, indices, img_cv.shape, procedure)

        # Create colored overlay
        colors = {
            "nose":         (0, 120, 255),    # blue
            "eyelid":       (0, 200, 100),    # green
            "facial_bones": (180, 0, 255),    # purple
        }
        color   = colors.get(procedure, (0, 150, 255))
        overlay = np.zeros_like(img_cv, dtype=np.float32)
        overlay[:] = color

        # Blend overlay with original using mask
        img_f   = img_cv.astype(np.float32)
        preview = img_f * (1 - mask * 0.5) + overlay * (mask * 0.5)
        preview = preview.clip(0, 255).astype(np.uint8)

        return Image.fromarray(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB))

    def close(self):
        """Release MediaPipe resources."""
        if self.available:
            self.face_mesh.close()


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python region_mask.py <image_path> [procedure]")
        print("       procedure: nose | eyelid | facial_bones (default: nose)")
        sys.exit(0)

    img_path  = sys.argv[1]
    procedure = sys.argv[2] if len(sys.argv) > 2 else "nose"

    masker  = RegionMasker()
    img_pil = Image.open(img_path).convert("RGB")

    preview = masker.get_mask_preview(img_pil, procedure)
    if preview:
        out_path = f"mask_preview_{procedure}.png"
        preview.save(out_path)
        print(f"Mask preview saved to: {out_path}")
    else:
        print("No face detected in image.")

    masker.close()