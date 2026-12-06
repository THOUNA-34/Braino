import json, os
names = {
    "gate":      ["Tumor", "Alzheimer", "Parkinson", "Healthy"],
    "tumor":     ["glioma", "meningioma", "pituitary", "notumor"],
    "alzheimer": ["NonDemented", "VeryMildDemented", "MildDemented", "ModerateDemented"],
    "parkinson": ["normal", "parkinson"],
}
os.makedirs("Models", exist_ok=True)
for key, classes in names.items():
    json.dump(classes, open(f"Models/{key}_class_names.json", "w"))