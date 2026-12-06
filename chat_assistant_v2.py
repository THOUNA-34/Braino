# PROJECT LOCATION: keep this chat_assistant_v2.py in the NeuroView project root, OUTSIDE Models/.
"""Offline chat assistant for the Brain MRI decision-support demo.

This version uses local, rule-based responses only: no API key, network call,
OpenAI package, or downloaded language model is required. It is intentionally
conservative about scan-specific claims. For open-ended generative conversation,
a local LLM and its model weights would be required instead.
"""
from dataclasses import dataclass, field
from typing import Optional
import re
import os
import requests


@dataclass
class DiagnosisContext:
    disease: str = "No prediction available"
    subtype: str = "Not available"
    severity_score: Optional[float] = None
    confidence_pct: float = 0.0
    confidence_tier: str = "Not assessed"
    atlas_regions: list = field(default_factory=list)
    ensemble_agree: Optional[bool] = None
    ensemble_models: Optional[list] = None
    status: str = "not_run"
    gate_label: str = "Not available"
    gate_confidence_pct: Optional[float] = None
    specialist_confidence_pct: Optional[float] = None
    runner_up: Optional[str] = None
    runner_confidence_pct: Optional[float] = None
    low_confidence: bool = False
    ambiguous: bool = False

    def to_prompt_block(self) -> str:
        regions = "; ".join(
            f"{r.get('region', 'Unknown region')} ({r.get('overlap_pct', 0)}% heatmap overlap)"
            for r in self.atlas_regions
        ) or "not computed"
        severity = f"{self.severity_score:.1f}" if self.severity_score is not None else "not assessed"
        return (
            f"Status: {self.status}\nDisease/gate label: {self.gate_label}\n"
            f"Specialist label: {self.subtype}\nModel score (0-1 scale): {self.confidence_pct / 100.0:.4f} ({self.confidence_tier}; calibration not established)\n"
            f"Severity: {severity}\nApproximate heatmap regions: {regions}"
        )


SUGGESTED_QUESTIONS = [
    "Explain this prediction",
    "What does confidence mean?",
    "What is Grad-CAM?",
    "What is this disease?",
    "Can you tell the severity or stage?",
    "Do I need a doctor?",
]


def _context_answer(context: DiagnosisContext, q: str) -> Optional[str]:
    """Answer questions about the current prediction only from supplied fields."""
    if any(k in q for k in ("this scan", "this result", "this prediction", "my scan", "explain this", "what did it predict", "prediction")):
        if context.status == "not_run":
            return "No scan prediction is available yet. Upload an MRI image and run Predict first."
        if context.status == "inconclusive":
            return (f"The gate model's top label was '{context.gate_label}' with "
                    f"model score {context.confidence_pct / 100.0:.4f} on the 0-1 scale, below the routing threshold. "
                    "The app therefore did not run a disease specialist. This is inconclusive, not a confirmed healthy result.")
        if context.status == "healthy":
            return (f"The gate model selected '{context.gate_label}' with model score {context.confidence_pct / 100.0:.4f} on the 0-1 scale. "
                    "The app routed this result as having no disease pattern detected by its classifier. "
                    "This is a model output, not a clinical diagnosis or proof that disease is absent.")
        text = (f"The gate model selected '{context.gate_label}'. The specialist model returned "
                f"'{context.subtype}' with model score {context.confidence_pct / 100.0:.4f} on the 0-1 scale. ")
        if context.low_confidence:
            text += "The specialist model score is below the configured threshold, so treat this result as uncertain. "
        elif context.ambiguous and context.runner_up:
            text += (f"The result is ambiguous: the runner-up was '{context.runner_up}' "
                     f"(model score {context.runner_confidence_pct / 100.0:.4f} on the 0-1 scale). ")
        text += "These are model predictions from the uploaded image, not a medical diagnosis."
        return text

    if any(k in q for k in ("confidence", "certain", "accurate", "probability", "sure")):
        if context.status == "not_run":
            return "Run a prediction first. The chat will then explain the confidence values produced by the models."
        return (f"The model score for the current result is {context.confidence_pct / 100.0:.4f} on the 0-1 scale "
                f"({context.confidence_tier}). It is a model output, not an accuracy percentage or a calibrated probability that the prediction is correct. "
                "Reliability must be measured on representative, held-out data; the score alone does not establish accuracy.")

    if any(k in q for k in ("stage", "severity", "how severe", "grade")):
        if context.severity_score is None:
            return ("A validated severity stage or score has not been produced by this app. "
                    "The current classifier predicts a class, not a clinically validated disease stage. "
                    "Do not infer severity from confidence or from a Grad-CAM heatmap.")
        return (f"The supplied severity score is {context.severity_score:.1f}. "
                "This score should only be interpreted according to a validated staging method; it is not a clinical stage by itself.")

    if any(k in q for k in ("region", "where", "location", "hippocampus", "heatmap area", "highlight")):
        if not context.atlas_regions:
            return ("Approximate anatomical region overlap has not been calculated for this result. "
                    "The Grad-CAM heatmap shows image areas that influenced the model, but it does not identify a lesion's exact anatomical location.")
        region_text = ", ".join(f"{r.get('region', 'Unknown')} ({r.get('overlap_pct', 0)}%)" for r in context.atlas_regions)
        return (f"The approximate template regions overlapping the heatmap are: {region_text}. "
                "These percentages describe overlap with predefined image regions, not disease probability or confirmed anatomical localization.")

    if any(k in q for k in ("agree", "second opinion", "ensemble", "two models", "both models")):
        if context.ensemble_agree is None:
            return "A second independent model has not been run for this image, so model agreement is not available."
        verdict = "agree" if context.ensemble_agree else "disagree"
        models = " and ".join(context.ensemble_models or []) or "The models"
        return f"{models} {verdict} on this prediction. Agreement is not proof of correctness."

    return None


def _general_answer(q: str) -> str:
    # Fully offline educational response set. These answers are intentionally bounded.
    if any(k in q for k in ("doctor", "clinician", "what should i do", "next step", "worried", "treatment", "medicine", "medication")):
        return ("This application is an educational decision-support prototype, not a diagnostic service. "
                "Discuss MRI findings and symptoms with a qualified clinician or radiologist. "
                "Do not start, stop, or change treatment based on this app.")
    if "grad-cam++" in q or "gradcam++" in q:
        return ("Grad-CAM++ is a gradient-based visualization method that assigns importance to spatial locations in a convolutional feature map. "
                "It can produce more detailed class-discriminative visualizations than standard Grad-CAM in some cases. "
                "A heatmap explains aspects of a model's computation; it is not a segmentation mask or proof of pathology.")
    if "grad-cam" in q or "gradcam" in q or "heatmap" in q:
        return ("Grad-CAM uses gradients of a target class score to weight convolutional feature maps, producing a coarse heatmap of image areas that influenced the prediction. "
                "It is an explanation aid, not an exact lesion boundary, anatomical registration, or independent confirmation that the highlighted area is diseased.")
    if "alzheimer" in q or "dementia" in q:
        return ("Alzheimer's disease is a progressive neurodegenerative condition associated with changes in memory and other cognitive functions. "
                "MRI may show structural patterns such as medial temporal or hippocampal atrophy, but these findings are not specific enough to diagnose Alzheimer's on their own. "
                "Clinical assessment and other evidence are needed.")
    if "parkinson" in q:
        return ("Parkinson's disease is a neurological disorder commonly associated with motor features such as slowness of movement, rigidity, and resting tremor. "
                "MRI can help investigate alternative causes, but conventional MRI-based image classification does not directly measure clinical motor severity or establish a diagnosis by itself.")
    if "tumor" in q or "tumour" in q or "glioma" in q or "meningioma" in q or "pituitary" in q:
        return ("A brain tumor is an abnormal growth of cells in or around the brain. Tumor type and grade depend on clinical, imaging, and often pathological evidence. "
                "A 2D image classifier's predicted class does not establish tumor boundaries, WHO grade, or severity.")
    if "healthy" in q or "no tumor" in q or "normal scan" in q:
        return ("A model's 'healthy' or 'no tumor' class means the input resembles examples assigned to that class in its training data. "
                "It cannot rule out every disease or replace radiologist review, especially if image quality or acquisition differs from the training set.")
    if "model" in q or "classifier" in q or "gate" in q or "specialist" in q:
        return ("In this project, the gate model first selects a broad category. If its model score passes the routing threshold, the app sends the image to a disease-specific specialist model. "
                "The specialist returns a more detailed class. Errors in the gate can affect which specialist is used, so both stages need separate evaluation.")
    if "offline" in q or "internet" in q:
        return ("The chat's response logic runs locally and does not call a cloud API or require an API key. "
                "It uses a bounded set of rule-based educational responses, not a full generative language model. "
                "The rest of the app may still need internet if its 3D viewer loads JavaScript from a CDN.")
    if any(k in q for k in ("hello", "hi", "hey")):
        return "Hello. I work offline and can explain the current model output, confidence, Grad-CAM, and general educational information about brain tumors, Alzheimer's disease, and Parkinson's disease."
    return ("I can answer a limited set of questions offline about the current prediction, confidence, Grad-CAM, brain tumors, Alzheimer's disease, Parkinson's disease, and the gate/specialist workflow. "
            "I don't have a general-purpose language model running locally, so I may not understand open-ended questions. Try asking about one of those topics.")


def ask_assistant(context: DiagnosisContext, question: str, history: list = None,
                  model: str = "gemini-2.5-flash", api_key: str = None) -> str:
    """Use Gemini when an API key is provided; otherwise return a bounded offline answer.

    The request sends text context only, never the MRI image or image bytes.
    """
    clean_question = re.sub(r"\s+", " ", (question or "").strip())
    q = clean_question.lower()
    if not clean_question:
        return "Please enter a question."

    key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    if key:
        try:
            context_block = context.to_prompt_block()
            system_instruction = (
                "You are an educational assistant for a brain MRI machine-learning project. "
                "Explain the model output and general neuroscience clearly. Do not diagnose, "
                "claim a heatmap proves a lesion, infer disease severity from confidence, or recommend "
                "starting/stopping medication. Clearly state uncertainty and recommend a qualified "
                "radiologist/clinician for medical interpretation. The app's model outputs are not clinical diagnoses. "
                "Use only the provided prediction context for scan-specific claims."
            )
            contents = []
            for item in (history or [])[-8:]:
                if not isinstance(item, dict):
                    continue
                role = item.get("role")
                text = item.get("content", "")
                if role in ("user", "assistant") and isinstance(text, str) and text.strip():
                    contents.append({"role": "model" if role == "assistant" else "user", "parts": [{"text": text[:4000]}]})
            contents.append({"role": "user", "parts": [{"text": (
                f"Current prediction context (model-generated, not clinical truth):\n{context_block}\n\n"
                f"Question: {clean_question}"
            )}]})
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            response = requests.post(
                url,
                params={"key": key},
                json={
                    "systemInstruction": {"parts": [{"text": system_instruction}]},
                    "contents": contents,
                    "generationConfig": {"temperature": 0.3, "maxOutputTokens": 700},
                },
                timeout=35,
            )
            if response.status_code >= 400:
                try:
                    detail = response.json().get("error", {}).get("message", response.text)
                except Exception:
                    detail = response.text
                return f"Gemini API error ({response.status_code}): {detail}. Check the API key, model name, and API access."
            payload = response.json()
            candidates = payload.get("candidates") or []
            parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
            answer = "\n".join(part.get("text", "") for part in parts if isinstance(part, dict)).strip()
            return answer or "Gemini returned an empty response. Try rephrasing the question."
        except requests.Timeout:
            return "The Gemini request timed out. Check your connection and try again."
        except requests.RequestException as exc:
            return f"Could not connect to Gemini: {exc}"
        except (ValueError, TypeError, KeyError) as exc:
            return f"Could not read the Gemini response: {exc}"

    # Offline fallback if no API key is configured.
    answer = _context_answer(context, q)
    return answer if answer is not None else _general_answer(q)
