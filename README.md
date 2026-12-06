<div align="center">

# 🧠 BRAINO

### Intelligent Brain MRI Analysis & Explainable AI

**A multi-stage MRI analysis platform combining deep learning, explainable AI, confidence-aware predictions and interactive 3D anatomical references.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Application-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

[Explore the Repository](https://github.com/THOUNA-34/Braino) · [Report an Issue](https://github.com/THOUNA-34/Braino/issues)

</div>

---

## 🔬 Overview

**Braino** is an AI-powered brain MRI analysis project developed to explore brain disease classification through deep learning and explainable AI.

It uses a multi-stage inference workflow: an initial gate model evaluates an MRI image and, when routing conditions are met, directs it to a disease-specific specialist model. The application brings model outputs together with Grad-CAM visualizations, confidence and ambiguity handling, prediction history, CSV export, an AI assistant and an interactive 3D anatomical reference.

Braino is an academic and research-oriented project. Its outputs are experimental and are not a substitute for professional medical assessment.

## 🖥️ Application Screenshots

The following screenshots show the application workflow, from image upload through model interpretation and result review.

### 1. Overview Dashboard

![Braino overview dashboard](docs/images/01-dashboard.png)

### 2. MRI Upload, Preview and Analysis

![MRI upload and analysis preview](docs/images/02-mri-upload-analysis.png)

### 3. Gate and Specialist Model Scores

![Gate and specialist model scores](docs/images/03-model-scores.png)

The displayed values are model scores on a 0–1 scale. They are not accuracy percentages or validated diagnostic probabilities.

### 4. Explainable AI — Grad-CAM

![Original MRI and Grad-CAM heatmap overlay](docs/images/04-gradcam-overlay.png)

Grad-CAM provides a visual explanation of image regions that influenced a model output. It is not a lesion segmentation mask or an independent clinical finding.

### 5. Inconclusive Prediction and Warning

![Inconclusive gate result and warning](docs/images/05-inconclusive-result.png)

The application can indicate an inconclusive routing outcome when the configured gate threshold is not met, rather than forcing a specialist prediction.

### 6. Interactive 3D Brain Reference

![Interactive 3D brain anatomical reference](docs/images/06-3d-brain-viewer.png)

The 3D view is an anatomical reference. Highlighted regions are approximate projections from a 2D Grad-CAM map and are not patient-specific 3D anatomy.

### 7. Contextual AI Assistant

![AI assistant contextualized to a selected analysis](docs/images/07-ai-assistant.png)

### 8. Prediction History and Export

![Prediction history and download controls](docs/images/08-prediction-history.png)

---

## ✨ Key Features

| Feature | Description |
|---|---|
| 🧠 Multi-stage AI pipeline | Gate-based classification followed by specialist model inference |
| 🩻 MRI image analysis | Upload and analyse one or more MRI images |
| 🔍 Explainable AI | Grad-CAM heatmaps to visualize regions influencing model predictions |
| 📊 Confidence assessment | Configurable thresholds and inconclusive-result handling |
| 🧬 3D brain reference | Interactive anatomical visualization |
| 💬 AI assistant | Contextual assistant with optional Gemini integration and offline educational mode |
| 📁 Prediction history | Review analysis records within the application |
| 📥 CSV export | Download prediction history and batch summaries |

## ⚙️ System Architecture

```mermaid
flowchart TD
    A["MRI Image Upload"] --> B["Image Preprocessing"]
    B --> C["Gate Classification Model"]
    C --> D{"Routing Decision"}
    D -->|Tumor| E["Tumor Specialist"]
    D -->|Alzheimer's| F["Alzheimer's Specialist"]
    D -->|Parkinson's| G["Parkinson's Specialist"]
    D -->|Healthy / Uncertain| H["Gate Result"]
    E --> I["Confidence & Ambiguity Assessment"]
    F --> I
    G --> I
    H --> J["Result Dashboard"]
    I --> J
    J --> K["Grad-CAM Explanation"]
    J --> L["3D Anatomical Reference"]
    J --> M["AI Assistant"]
    J --> N["Prediction History"]
```

## 🧪 AI and Deep Learning Components

| Component | Purpose |
|---|---|
| Gate model | Initial MRI classification and routing |
| Tumor specialist | Tumor-category classification |
| Alzheimer's specialist | Alzheimer's-category classification |
| Parkinson's specialist | Parkinson's classification |
| Grad-CAM | Visual explanation of model predictions |
| Localization module | Supporting region-overlap analysis |
| 3D brain viewer | Interactive anatomical reference |

Model scores represent outputs from the trained models. They should not be interpreted as independently validated diagnostic probabilities or clinical accuracy measurements.

## 🛠️ Technology Stack

**Application:** Python, Streamlit

**Deep Learning:** TensorFlow / Keras, convolutional neural networks

**Image Processing & Data:** OpenCV, NumPy, Pandas

**Visualization:** Grad-CAM, Plotly / HTML-based interactive visualization, 3D viewer components

**AI Integration:** Google Gemini API (optional), offline educational assistant mode

## 📂 Project Structure

```text
Braino/
├── app.py
├── inference.py
├── enhanced_gradcam.py
├── localization.py
├── brain_3d_viewer.py
├── brain_3d_demo.html
├── chat_assistant_v2.py
├── recreate.py
├── requirements.txt
├── LICENSE
├── README.md
└── docs/
    └── images/
        ├── 01-dashboard.png
        ├── 02-mri-upload-analysis.png
        ├── 03-model-scores.png
        ├── 04-gradcam-overlay.png
        ├── 05-inconclusive-result.png
        ├── 06-3d-brain-viewer.png
        ├── 07-ai-assistant.png
        └── 08-prediction-history.png
```

## 🚀 Installation and Setup

### Prerequisites

- Python 3.10 or later
- Git
- pip
- The trained model files required by the inference pipeline

### 1. Clone the repository

```bash
git clone https://github.com/THOUNA-34/Braino.git
cd Braino
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
```

**Linux / macOS**
```bash
source venv/bin/activate
```

**Windows**
```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure model files

Place the trained model files and their corresponding class metadata in the locations expected by the inference module. Confirm that model paths and class mappings match the training configuration.

### 5. Configure Gemini (optional)

If using Gemini-powered assistant functionality, configure the API key through an environment variable or a local `.env` file:

```env
GEMINI_API_KEY=your_api_key_here
```

Do not commit `.env` files or API credentials to the repository. The assistant can also be used in offline educational mode where supported by the application.

### 6. Launch Braino

```bash
streamlit run app.py
```

Open the local URL printed in the terminal.

## 🔄 Application Workflow

1. Launch the Braino dashboard.
2. Upload one or more brain MRI images.
3. Run the inference pipeline.
4. Review gate and specialist model outputs.
5. Inspect Grad-CAM visualizations.
6. Explore the 3D anatomical reference.
7. Use the assistant to discuss the selected analysis.
8. Review prediction history and export available records.

## 🔍 Explainable AI

Braino integrates Grad-CAM to provide a visual representation of image regions that contribute to a model's output. This can help users inspect model behaviour alongside its predicted class.

Grad-CAM is an interpretability aid. It does not prove that a highlighted region contains a lesion, establish causation, or replace clinical review.

## 🔐 Privacy and Security

- MRI inference is designed to run locally.
- Gemini integration is optional.
- When Gemini is enabled, chat content and relevant analysis context may be sent to Google's API.
- Do not include patient-identifying information in prompts or screenshots.
- Keep API keys in environment variables and out of version control.

## ⚠️ Medical Disclaimer

Braino is an academic and research-oriented project for educational and experimental use. It is not a certified medical device and must not be used to diagnose, treat or make clinical decisions about any medical condition.

Predictions, scores, heatmaps and anatomical visualizations are experimental model outputs. Consult qualified healthcare professionals for medical interpretation.

## 🔮 Future Improvements

- More robust multi-slice MRI aggregation.
- Expanded model calibration and independent validation.
- Improved 3D anatomical visualization.
- Broader disease classification capabilities.
- Further explainability and localization evaluation.
- Testing across larger and more diverse datasets.
- Optimization of local inference performance.

## 🤝 Contributing

Contributions, bug reports and suggestions are welcome.

1. Fork the repository.
2. Create a feature branch.
3. Make and test your changes.
4. Submit a pull request describing the update.

For major changes, open an issue first to discuss the proposal.

## 📜 License

This project is distributed under the MIT License. See [LICENSE](LICENSE) for details.

---

<div align="center">

**Built with 🧠, Python and Deep Learning.**

*BRAINO — Making Brain MRI Analysis More Explainable.*

[GitHub Repository](https://github.com/THOUNA-34/Braino)

</div>
