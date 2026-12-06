"""
Approximate region localization for the Grad-CAM heatmap (numpy only, no PyTorch needed).

IMPORTANT LIMITATIONS (say these out loud if asked):
  * This is NOT atlas registration. The boxes below are a fixed template for a typical,
    centred axial slice. Your Kaggle images are plain JPG slices with no spatial metadata,
    so true registration (AAL / MNI space) is impossible with this data.
  * Left/Right follow the IMAGE, not a verified patient orientation. Many radiology
    images are shown with the patient's left on the viewer's right.
  * Boxes overlap (e.g. hippocampus sits inside the temporal and basal-ganglia boxes), so
    the percentages do not add up to 100.
"""
import numpy as np

# (x0, y0, x1, y1) as fractions of image width / height
REGION_TEMPLATE = {
    "Left Hippocampus":                 (0.30, 0.52, 0.47, 0.66),
    "Right Hippocampus":                (0.53, 0.52, 0.70, 0.66),
    "Left Temporal Lobe":               (0.15, 0.45, 0.35, 0.70),
    "Right Temporal Lobe":              (0.65, 0.45, 0.85, 0.70),
    "Lateral Ventricles":               (0.40, 0.38, 0.60, 0.55),
    "Frontal Lobe":                     (0.25, 0.10, 0.75, 0.35),
    "Basal Ganglia / Substantia Nigra": (0.38, 0.55, 0.62, 0.72),
}


def compute_region_overlap(cam, template=REGION_TEMPLATE, threshold=0.5, min_pct=5.0):
    """cam: float array in [0,1], already resized to the image size (H x W).
    Returns [{"region": name, "overlap_pct": float}, ...] sorted by overlap, >= min_pct only.
    overlap_pct = share of the strongly activated pixels that fall inside that region's box."""
    h, w = cam.shape
    active = cam >= threshold
    total = int(active.sum())
    if total == 0:
        return []
    out = []
    for name, (x0, y0, x1, y1) in template.items():
        box = np.zeros((h, w), dtype=bool)
        box[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = True
        pct = 100.0 * np.logical_and(active, box).sum() / total
        if pct >= min_pct:
            out.append({"region": name, "overlap_pct": round(float(pct), 1)})
    out.sort(key=lambda r: r["overlap_pct"], reverse=True)
    return out
