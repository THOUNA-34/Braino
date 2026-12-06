# ==========================================================================
# Enhanced Grad-CAM = Grad-CAM++ (sharper localization) + approximate
# anatomical region overlay (named regions, not pixel coordinates).
#
# IMPORTANT LIMITATION — read before presenting this:
# This is NOT true clinical atlas registration (e.g., AAL/MNI space).
# True registration needs 3D NIfTI volumes with spatial headers (voxel
# size, orientation). Kaggle MRI datasets are plain 2D JPG/PNG slices with
# no spatial metadata, so real registration isn't possible with this data.
#
# What this DOES do: maps a fixed, normalized-coordinate region template
# (calibrated to a typical axial slice at hippocampal/mid-brain level) onto
# whatever image size you give it, then computes overlap between that
# template and the Grad-CAM++ heatmap. It's an approximation for
# explainability, not a diagnostic-grade spatial registration.
# ==========================================================================

import numpy as np
import torch
import torch.nn.functional as F
import cv2


# --------------------------------------------------------------------------
# 1. Grad-CAM++ — sharper, more complete localization than vanilla Grad-CAM
# Reference: Chattopadhyay et al. (2018), "Grad-CAM++: Generalized
# Gradient-Based Visual Explanations for Deep Convolutional Networks"
# --------------------------------------------------------------------------
class GradCAMPlusPlus:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, image_tensor, target_class=None):
        self.model.eval()
        x = image_tensor.unsqueeze(0).requires_grad_(True)
        logits = self.model(x)

        if target_class is None:
            target_class = logits.argmax(dim=1).item()

        self.model.zero_grad()
        score = logits[:, target_class]
        score.backward(retain_graph=True)

        grads = self.gradients            # [1, C, H, W]
        activations = self.activations    # [1, C, H, W]

        grads_power_2 = grads ** 2
        grads_power_3 = grads_power_2 * grads
        sum_activations = activations.sum(dim=(2, 3), keepdim=True)

        eps = 1e-8
        alpha = grads_power_2 / (2 * grads_power_2 + sum_activations * grads_power_3 + eps)
        weights = (alpha * F.relu(grads)).sum(dim=(2, 3))  # [1, C]

        cam = (weights[:, :, None, None] * activations).sum(dim=1)  # [1, H, W]
        cam = F.relu(cam).squeeze(0).cpu().numpy()

        cam = cam - cam.min()
        cam = cam / (cam.max() + eps)
        return cam, target_class  # cam is normalized [0,1], same spatial size as target_layer output


def resize_cam_to_image(cam, image_size):
    """image_size = (H, W) of the original input image."""
    return cv2.resize(cam, (image_size[1], image_size[0]))


def overlay_heatmap(original_img_rgb, cam, alpha=0.45):
    """original_img_rgb: uint8 HxWx3. cam: float [0,1], same HxW."""
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlaid = (alpha * heatmap + (1 - alpha) * original_img_rgb).astype(np.uint8)
    return overlaid


# --------------------------------------------------------------------------
# 2. Approximate anatomical region template (normalized coordinates)
#    Calibrated roughly for a centered axial slice at hippocampal level —
#    the level most Alzheimer's MRI datasets are cropped/centered around.
#    Boxes are (x0, y0, x1, y1) as fractions of image width/height.
# --------------------------------------------------------------------------
REGION_TEMPLATE = {
    "Left Hippocampus":                (0.30, 0.52, 0.47, 0.66),
    "Right Hippocampus":               (0.53, 0.52, 0.70, 0.66),
    "Left Temporal Lobe":              (0.15, 0.45, 0.35, 0.70),
    "Right Temporal Lobe":             (0.65, 0.45, 0.85, 0.70),
    "Lateral Ventricles":              (0.40, 0.38, 0.60, 0.55),
    "Frontal Lobe":                    (0.25, 0.10, 0.75, 0.35),
    "Basal Ganglia / Substantia Nigra": (0.38, 0.55, 0.62, 0.72),
}


def compute_region_overlap(cam, region_template=REGION_TEMPLATE, threshold=0.5, min_pct=5.0):
    """
    cam: float [0,1] array, same H x W as the original image.
    Returns a list of {"region": name, "overlap_pct": float}, sorted
    descending, filtered to overlaps >= min_pct.
    """
    h, w = cam.shape
    activated_mask = (cam >= threshold)
    total_activated = activated_mask.sum()

    if total_activated == 0:
        return []

    results = []
    for region_name, (x0, y0, x1, y1) in region_template.items():
        px0, px1 = int(x0 * w), int(x1 * w)
        py0, py1 = int(y0 * h), int(y1 * h)

        region_mask = np.zeros((h, w), dtype=bool)
        region_mask[py0:py1, px0:px1] = True

        overlap = np.logical_and(activated_mask, region_mask).sum()
        overlap_pct = 100.0 * overlap / total_activated

        if overlap_pct >= min_pct:
            results.append({"region": region_name, "overlap_pct": round(float(overlap_pct), 1)})

    results.sort(key=lambda r: r["overlap_pct"], reverse=True)
    return results


# --------------------------------------------------------------------------
# 3. Full pipeline — use this in your Streamlit app
# --------------------------------------------------------------------------
def explain_prediction(model, target_layer, image_tensor, original_img_rgb, target_class=None):
    """
    Returns:
      overlaid_image: uint8 HxWx3, Grad-CAM++ heatmap over the original image
      atlas_regions: list of {"region": ..., "overlap_pct": ...} — feed this
                      straight into DiagnosisContext.atlas_regions from
                      llm_explainer_assistant.py
      predicted_class: int
    """
    gradcam_pp = GradCAMPlusPlus(model, target_layer)
    cam, predicted_class = gradcam_pp.generate(image_tensor, target_class)

    h, w = original_img_rgb.shape[:2]
    cam_resized = resize_cam_to_image(cam, (h, w))

    overlaid_image = overlay_heatmap(original_img_rgb, cam_resized)
    atlas_regions = compute_region_overlap(cam_resized)

    return overlaid_image, atlas_regions, predicted_class


# --------------------------------------------------------------------------
# Example usage:
# --------------------------------------------------------------------------
# from enhanced_gradcam import explain_prediction
#
# target_layer = model.backbone.features[-1]   # last conv block of EfficientNetV2-S
# overlaid, regions, pred_class = explain_prediction(
#     model, target_layer, image_tensor, original_img_rgb
# )
# # regions -> [{"region": "Left Hippocampus", "overlap_pct": 68.0}, ...]
# # feed `regions` directly into DiagnosisContext(atlas_regions=regions, ...)
