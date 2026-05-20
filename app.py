"""
app.py — Aesthetic Surgery Outcome Simulator
=============================================
Single clean interface:
  - Select surgical procedure
  - Switch between Pix2Pix and CycleGAN
  - Upload before image
  - Get predicted post-op result + region mask + harmony scores

Run:
    python app.py
    Open: http://localhost:7860
"""

import os
import numpy as np
import torch
import torchvision.transforms as T
import gradio as gr
from PIL import Image

from model import UNetGenerator
from model_cyclegan import ResNetGenerator
from facial_analysis import FacialAnalyzer
from region_mask import RegionMasker


# ── Config ────────────────────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

PROCEDURES = {
    "👃  Nose (Rhinoplasty)":        "nose",
    "👁️  Eyelid (Blepharoplasty)":   "eyelid",
    "🦴  Facial Bones Correction":   "facial_bones",
}

MODELS_DIR          = "models"
MODELS_CYCLEGAN_DIR = "models_cyclegan"
IMAGE_SIZE          = 256

analyzer    = FacialAnalyzer()
masker      = RegionMasker()
model_cache = {}


# ── Model loading ─────────────────────────────────────────────────────────────
def load_model(procedure_key, model_type):
    cache_key = f"{model_type}_{procedure_key}"
    if cache_key in model_cache:
        return model_cache[cache_key]

    if model_type == "pix2pix":
        for name in ["G_best.pt", "G_latest.pt"]:
            path = os.path.join(MODELS_DIR, procedure_key, name)
            if os.path.exists(path):
                G = UNetGenerator().to(DEVICE)
                G.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=False))
                G.eval()
                model_cache[cache_key] = G
                print(f"[App] Loaded Pix2Pix: {path}")
                return G
        raise FileNotFoundError(
            f"No Pix2Pix weights for '{procedure_key}'.\n"
            f"Train: python train.py --procedure {procedure_key} --epochs 800 --fp16 --batch 4"
        )
    else:
        for name in ["G_AB_best.pt", "G_AB_latest.pt"]:
            path = os.path.join(MODELS_CYCLEGAN_DIR, procedure_key, name)
            if os.path.exists(path):
                G = ResNetGenerator().to(DEVICE)
                G.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=False))
                G.eval()
                model_cache[cache_key] = G
                print(f"[App] Loaded CycleGAN: {path}")
                return G
        raise FileNotFoundError(
            f"No CycleGAN weights for '{procedure_key}'.\n"
            f"Train: python train_cyclegan.py --procedure {procedure_key} --epochs 300 --fp16 --batch 4"
        )


# ── Inference ─────────────────────────────────────────────────────────────────
def run_inference(pil_img, procedure_key, model_type):
    G = load_model(procedure_key, model_type)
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


# ── Main callback ─────────────────────────────────────────────────────────────
def predict(procedure_label, model_label, input_image, use_region_mask):
    if input_image is None:
        return None, None, "", "⚠️  Please upload a before image first."

    procedure_key = PROCEDURES[procedure_label]
    model_type    = "pix2pix" if "Pix2Pix" in model_label else "cyclegan"

    # ── Generate ──────────────────────────────────────────────────────────────
    try:
        before_pil    = Image.fromarray(input_image).convert("RGB")
        generated_pil = run_inference(before_pil, procedure_key, model_type)
    except FileNotFoundError as e:
        return None, None, "", f"❌  Model not trained yet.\n\n{e}"
    except Exception as e:
        return None, None, "", f"❌  Error: {e}"

    # ── Region masking ────────────────────────────────────────────────────────
    if use_region_mask:
        try:
            final_pil = masker.apply(before_pil, generated_pil, procedure_key)
            mask_note = f"✅ Region mask applied"
        except Exception as e:
            final_pil = generated_pil
            mask_note = f"⚠️  Mask failed — showing full image"
    else:
        final_pil = generated_pil
        mask_note = "ℹ️  Region mask OFF"

    # ── Mask preview ──────────────────────────────────────────────────────────
    try:
        preview     = masker.get_mask_preview(before_pil, procedure_key)
        preview_arr = np.array(preview) if preview else None
    except:
        preview_arr = None

    # ── Facial harmony analysis ───────────────────────────────────────────────
    try:
        results    = analyzer.analyze(before_pil, final_pil)
        report     = analyzer.format_report(results, procedure=procedure_label.split("  ", 1)[1])
        report     = f"Model: {model_label}\n{mask_note}\n{report}"
        score_html = _build_score_html(results, procedure_label, model_label)
    except Exception as e:
        score_html = ""
        report     = f"Analysis error: {e}"

    return np.array(final_pil), preview_arr, score_html, report


# ── Score HTML card ───────────────────────────────────────────────────────────
def _build_score_html(results, procedure_label, model_label):
    b   = results["before"]
    a   = results["after"]
    imp = results["improvement"]

    model_type = "pix2pix" if "Pix2Pix" in model_label else "cyclegan"
    model_color = "#3b82f6" if model_type == "pix2pix" else "#22c55e"
    model_tag   = "🔵 Pix2Pix" if model_type == "pix2pix" else "🟢 CycleGAN"

    def bar(score, color="#4ade80"):
        return (
            f'<div style="background:#1e293b;border-radius:6px;overflow:hidden;margin:3px 0">'
            f'<div style="width:{max(2,int(score))}%;background:{color};height:12px;border-radius:6px"></div></div>'
        )

    def metric_row(label, b_val, a_val, delta):
        color = "#4ade80" if delta >= 0 else "#f87171"
        arrow = "▲" if delta >= 0 else "▼"
        return f"""
        <tr>
          <td style="padding:10px 14px;color:#94a3b8;font-size:0.85rem">{label}</td>
          <td style="padding:10px 8px;text-align:center;color:#cbd5e1;font-size:0.9rem">{b_val:.1f}</td>
          <td style="padding:10px 8px;text-align:center;color:#e2e8f0;font-weight:600;font-size:0.9rem">{a_val:.1f}</td>
          <td style="padding:10px 8px;text-align:center;color:{color};font-weight:700;font-size:0.9rem">{arrow} {abs(delta):.1f}</td>
        </tr>
        <tr><td colspan="4" style="padding:0 14px 8px">{bar(a_val, color)}</td></tr>"""

    proc_name = procedure_label.split("  ", 1)[1] if "  " in procedure_label else procedure_label

    return f"""
    <div style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
                background:#0f172a;border-radius:14px;padding:22px;color:#e2e8f0;
                border:1px solid #1e293b">

      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:18px">
        <div>
          <h3 style="margin:0 0 4px;color:#f8fafc;font-size:1.05rem;font-weight:700">
            🔬 Facial Harmony Analysis
          </h3>
          <div style="color:#64748b;font-size:0.8rem">{proc_name}</div>
        </div>
        <div style="background:{model_color}22;border:1px solid {model_color}55;
                    border-radius:8px;padding:6px 14px;font-size:0.85rem;
                    font-weight:700;color:{model_color}">
          {model_tag}
        </div>
      </div>

      <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:18px">
        <div style="background:#1e293b;border-radius:10px;padding:16px;
                    text-align:center;border:1px solid #334155">
          <div style="color:#94a3b8;font-size:0.75rem;margin-bottom:6px;
                      text-transform:uppercase;letter-spacing:0.05em">Overall Before</div>
          <div style="font-size:2.4rem;font-weight:800;color:#f87171;line-height:1">
            {b["overall"]:.1f}
          </div>
          <div style="color:#64748b;font-size:0.75rem;margin-top:4px">/ 100</div>
        </div>
        <div style="background:#1e293b;border-radius:10px;padding:16px;
                    text-align:center;border:1px solid #334155">
          <div style="color:#94a3b8;font-size:0.75rem;margin-bottom:6px;
                      text-transform:uppercase;letter-spacing:0.05em">Overall After</div>
          <div style="font-size:2.4rem;font-weight:800;color:#4ade80;line-height:1">
            {a["overall"]:.1f}
          </div>
          <div style="color:#64748b;font-size:0.75rem;margin-top:4px">/ 100</div>
        </div>
      </div>

      <table style="width:100%;border-collapse:collapse;margin-bottom:16px">
        <thead>
          <tr style="border-bottom:1px solid #1e293b">
            <th style="padding:8px 14px;text-align:left;color:#475569;font-size:0.75rem;
                       text-transform:uppercase;letter-spacing:0.05em;font-weight:600">Metric</th>
            <th style="padding:8px;text-align:center;color:#475569;font-size:0.75rem;
                       text-transform:uppercase;letter-spacing:0.05em;font-weight:600">Before</th>
            <th style="padding:8px;text-align:center;color:#475569;font-size:0.75rem;
                       text-transform:uppercase;letter-spacing:0.05em;font-weight:600">After</th>
            <th style="padding:8px;text-align:center;color:#475569;font-size:0.75rem;
                       text-transform:uppercase;letter-spacing:0.05em;font-weight:600">Change</th>
          </tr>
        </thead>
        <tbody>
          {metric_row("Symmetry",     b["symmetry"],     a["symmetry"],     imp["symmetry"])}
          {metric_row("Golden Ratio", b["golden_ratio"],  a["golden_ratio"],  imp["golden_ratio"])}
          {metric_row("Smoothness",   b["smoothness"],   a["smoothness"],   imp["smoothness"])}
        </tbody>
      </table>

      <div style="background:#1e293b;border-radius:8px;padding:12px 14px;border:1px solid #334155">
        <div style="display:flex;justify-content:space-between;align-items:center">
          <div>
            <div style="color:#94a3b8;font-size:0.75rem">Structural Similarity</div>
            <div style="color:#64748b;font-size:0.7rem;margin-top:2px">
              Lower = more change simulated
            </div>
          </div>
          <div style="font-size:1.4rem;font-weight:700;color:#818cf8">
            {results["structural_similarity"]:.1f}
          </div>
        </div>
        {bar(results["structural_similarity"], "#818cf8")}
      </div>

      <div style="margin-top:14px;color:#334155;font-size:0.7rem;text-align:center">
        Scores 0–100 · Higher = more harmonious · Region masking constrains to surgical area
      </div>
    </div>"""


# ── Free port finder ──────────────────────────────────────────────────────────
def find_free_port(start=7860, end=7900):
    import socket
    for port in range(start, end):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("0.0.0.0", port))
                return port
            except OSError:
                continue
    return start


# ── Gradio UI ─────────────────────────────────────────────────────────────────
def build_ui():
    with gr.Blocks(title="Aesthetic Surgery Outcome Simulator") as demo:

        gr.Markdown("# 🏥 Aesthetic Surgery Outcome Simulator")
        gr.Markdown(
            "Select a procedure · Choose a model · "
            "Upload a frontal face photo · Generate post-op prediction"
        )

        with gr.Row(equal_height=False):

            # ── Left: inputs ──────────────────────────────────────────────────
            with gr.Column(scale=1):

                procedure = gr.Radio(
                    choices=list(PROCEDURES.keys()),
                    value=list(PROCEDURES.keys())[0],
                    label="Surgical Procedure",
                )

                model_choice = gr.Radio(
                    choices=["🔵  Pix2Pix (Paired)", "🟢  CycleGAN (Unpaired)"],
                    value="🔵  Pix2Pix (Paired)",
                    label="Model",
                )

                input_img = gr.Image(
                    label="Upload Before Image  (frontal face, neutral expression)",
                    type="numpy",
                    height=260,
                )

                use_mask = gr.Checkbox(
                    value=True,
                    label="🎯  Apply Region Masking  (surgical area only)",
                )

                generate_btn = gr.Button(
                    "🔮  Generate Post-Op Prediction",
                    variant="primary",
                    size="lg",
                )

            # ── Right: outputs ────────────────────────────────────────────────
            with gr.Column(scale=1):

                output_img = gr.Image(
                    label="Predicted Post-Op Result",
                    type="numpy",
                    height=260,
                    interactive=False,
                )

                mask_preview = gr.Image(
                    label="Region Mask Preview  (coloured area = transformed region)",
                    type="numpy",
                    height=200,
                    interactive=False,
                )

        # ── Scores ────────────────────────────────────────────────────────────
        score_display = gr.HTML()

        with gr.Accordion("📋  Detailed Text Report", open=False):
            report_box = gr.Textbox(
                label="Full Analysis",
                lines=14,
                interactive=False,
            )

        gr.Markdown("""
---
**💡 Tips**
- Use a clear **frontal face photo** with neutral expression and even lighting
- **Pix2Pix** — trained on paired before/after images, direct mapping
- **CycleGAN** — trained on unpaired images, style transfer approach
- Switch models to compare results on the same image
- CycleGAN requires `train_cyclegan.py` to be run first
        """)

        generate_btn.click(
            fn=predict,
            inputs=[procedure, model_choice, input_img, use_mask],
            outputs=[output_img, mask_preview, score_display, report_box],
        )

    return demo


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = find_free_port()
    print(f"\n{'='*55}")
    print(f"  Aesthetic Surgery Outcome Simulator")
    print(f"  Device         : {DEVICE}")
    print(f"  Region Masking : {'ON — MediaPipe loaded' if masker.available else 'OFF — pip install mediapipe'}")
    print(f"  URL            : http://localhost:{port}")
    print(f"{'='*55}\n")

    demo = build_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        share=False,
        show_error=True,
    )