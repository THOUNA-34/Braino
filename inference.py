# PROJECT LOCATION: keep this inference.py in the NeuroView project root, OUTSIDE Models/.
"""
Inference helpers for the Brain MRI app (no Streamlit imports, so they can be tested alone).

Everything that must match training lives here:
  * preprocess_image()  -> same CLAHE + resize + 0-255 range as train_keras_kaggle_v2.py
  * class names         -> read from <model>_class_names.json (never hardcoded)
  * Grad-CAM            -> works with the nested EfficientNetV2 backbone
"""
import io
import json
import os

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image

IMG_SIZE = 224

# Accepts either the names saved by the training script or the old app's names.
MODEL_FILES = {
    "gate": ["gate.keras", "model_gate.keras"],
    "tumor": ["tumor.keras", "model_tumor.keras"],
    "alzheimer": ["alzheimer.keras", "model_alzheimer.keras", "model_alzheimers.keras"],
    "parkinson": ["parkinson.keras", "model_parkinson.keras", "model_parkinsons.keras"],
}


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def _first_existing(model_dir, names):
    for n in names:
        p = os.path.join(model_dir, n)
        if os.path.isfile(p):
            return p
    return None


def load_bundles(model_dir):
    """Returns {key: {"model", "classes", "T"}} for gate/tumor/alzheimer/parkinson.

    Raises a clear error if a file is missing or if the number of classes in the
    JSON does not match the model's output layer (this catches label-order mistakes).
    """
    bundles = {}
    for key, candidates in MODEL_FILES.items():
        model_path = _first_existing(model_dir, candidates)
        if model_path is None:
            raise FileNotFoundError(f"No model file for '{key}' in '{model_dir}'. Looked for: {candidates}")

        json_path = _first_existing(model_dir, [f"{key}_class_names.json", f"model_{key}_class_names.json"])
        if json_path is None:
            raise FileNotFoundError(
                f"Missing '{key}_class_names.json' in '{model_dir}'. Copy it from Kaggle's /kaggle/working "
                f"next to the .keras file - labels must come from training, never be retyped.")
        with open(json_path, "r", encoding="utf-8") as f:
            classes = json.load(f)

        model = tf.keras.models.load_model(model_path, compile=False)
        n_out = int(model.output_shape[-1])
        if n_out != len(classes):
            raise ValueError(f"'{key}': model has {n_out} outputs but class_names.json has {len(classes)} entries.")

        temp = 1.0
        t_path = _first_existing(model_dir, [f"{key}_temperature.json"])
        if t_path:
            with open(t_path, "r", encoding="utf-8") as f:
                temp = float(json.load(f)["temperature"])
            if not np.isfinite(temp) or temp <= 0:
                raise ValueError(
                    f"Invalid temperature in {t_path}: expected a finite value greater than zero."
                )

        bundles[key] = {"model": model, "classes": classes, "T": temp}
    return bundles


# --------------------------------------------------------------------------
# Preprocessing - MUST match training
# --------------------------------------------------------------------------
def preprocess_image(image_bytes):
    """Image bytes -> float32 (224,224,3) in the 0-255 range.
    EfficientNetV2 rescales internally, so never divide by 255 here."""
    gray = np.array(Image.open(io.BytesIO(image_bytes)).convert("L"))
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    gray = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))
    return np.stack([gray] * 3, axis=-1).astype("float32")


# --------------------------------------------------------------------------
# Probabilities / decisions
# --------------------------------------------------------------------------
def apply_temperature(probs, T):
    """Optional temperature transform. It is not proof of calibration unless T was fitted and evaluated."""
    if not np.isfinite(T) or T <= 0:
        raise ValueError("Temperature T must be a finite positive number.")
    if abs(T - 1.0) < 1e-6:
        return probs
    q = np.power(np.clip(probs, 1e-12, 1.0), 1.0 / T)
    total = q.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Temperature transform produced invalid scores.")
    return q / total


def decide(probs, classes, min_conf=0.50, margin=0.15):
    order = np.argsort(probs)[::-1]
    i1 = int(order[0])
    c1 = float(probs[i1])
    out = {"label": classes[i1], "conf": c1, "runner_up": None, "runner_conf": None,
           "low_conf": c1 < min_conf, "ambiguous": False}
    if len(order) > 1:
        i2 = int(order[1])
        c2 = float(probs[i2])
        out.update(runner_up=classes[i2], runner_conf=c2, ambiguous=(c1 - c2) < margin)
    return out


def route_for(gate_label):
    l = gate_label.lower()
    if l.startswith("tumor"):
        return "tumor"
    if l.startswith("alz"):
        return "alzheimer"
    if l.startswith("park"):
        return "parkinson"
    return None  # Healthy


def _probs_dict(classes, probs):
    return {c: float(p) for c, p in zip(classes, probs)}


# --------------------------------------------------------------------------
# Grad-CAM (handles a nested backbone such as EfficientNetV2 inside the model)
# --------------------------------------------------------------------------
def _last_4d_layer_index(layers):
    for i in range(len(layers) - 1, -1, -1):
        try:
            if len(layers[i].output.shape) == 4:
                return i
        except Exception:
            continue
    return None


def make_gradcam(model, x):
    """x: float32 (224,224,3), 0-255. Returns a heatmap in [0,1] (spatial size of the last conv map)."""
    try:
        nested = [i for i, l in enumerate(model.layers) if isinstance(l, tf.keras.Model)]
        if nested:                                   # backbone -> GAP -> Dropout -> Dense
            base = model.layers[nested[0]]
            j = _last_4d_layer_index(base.layers)
            conv_model = tf.keras.Model(base.inputs, base.layers[j].output)
            head_layers = model.layers[nested[0] + 1:]
        else:                                        # flat model
            j = _last_4d_layer_index(model.layers)
            conv_model = tf.keras.Model(model.inputs, model.layers[j].output)
            head_layers = model.layers[j + 1:]

        inp = tf.convert_to_tensor(x[None])
        conv_out = conv_model(inp, training=False)
        with tf.GradientTape() as tape:
            tape.watch(conv_out)
            h = conv_out
            for layer in head_layers:
                h = layer(h)
            preds = h
            loss = preds[:, tf.argmax(preds[0])]
        grads = tape.gradient(loss, conv_out)
        if grads is None:
            return None
        weights = tf.reduce_mean(grads, axis=(0, 1, 2))
        cam = tf.reduce_sum(conv_out[0] * weights, axis=-1)
        cam = tf.maximum(cam, 0)
        cam = cam / (tf.reduce_max(cam) + 1e-8)
        return cam.numpy()
    except Exception as e:  # never crash the app because of the heatmap
        print("Grad-CAM error:", e)
        return None


def overlay_heatmap(rgb_uint8, cam, alpha=0.4):
    """rgb_uint8: (H,W,3) uint8. Returns an RGB uint8 overlay (no overflow, correct colour order)."""
    cam = cv2.resize(cam, (rgb_uint8.shape[1], rgb_uint8.shape[0]))
    heat_bgr = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(rgb_uint8, 1 - alpha, heat_rgb, alpha, 0)


# --------------------------------------------------------------------------
# Full pipeline: gate -> specialist
# --------------------------------------------------------------------------
def predict_single(bundles, x, gate_threshold=0.70, min_conf=0.50, margin=0.15, with_heatmap=True):
    inp = x[None]
    gate = bundles["gate"]
    g_probs = apply_temperature(gate["model"].predict(inp, verbose=0)[0], gate["T"])
    g = decide(g_probs, gate["classes"], min_conf=gate_threshold, margin=margin)

    result = {
        "gate_label": g["label"], "gate_conf": g["conf"],
        "gate_probs": _probs_dict(gate["classes"], g_probs),
        "status": None, "specialist": None, "heatmap": None, "heatmap_source": None,
    }

    route = route_for(g["label"])
    if g["low_conf"]:
        result["status"] = "inconclusive"          # gate not confident enough to route
    elif route is None:
        result["status"] = "healthy"
    else:
        spec = bundles[route]
        s_probs = apply_temperature(spec["model"].predict(inp, verbose=0)[0], spec["T"])
        s = decide(s_probs, spec["classes"], min_conf=min_conf, margin=margin)
        s.update(key=route, probs=_probs_dict(spec["classes"], s_probs))
        result["status"] = "disease"
        result["specialist"] = s

    if with_heatmap:
        use_key = result["specialist"]["key"] if result["specialist"] else "gate"
        result["heatmap"] = make_gradcam(bundles[use_key]["model"], x)
        result["heatmap_source"] = use_key
    return result
