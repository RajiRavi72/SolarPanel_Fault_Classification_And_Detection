# app.py
import streamlit as st
import torch
from torchvision import transforms
from PIL import Image
import numpy as np
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torchvision import models
import torch.nn as nn

# --- Class Labels ---
class_names = ['Bird-Drop', 'Clean', 'Dusty', 'Electrical-Damage', 'Physical-Damage', 'Snow-Covered']

# --- Load Trained EfficientNet Model ---
@st.cache_resource
def load_model():
   
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 6)  # match num_classes
    model.load_state_dict(torch.load("best_efficientnet_model.pth", map_location=torch.device("cpu")))
    model.eval()

    return model

# --- Image Preprocessing ---
def preprocess_image(image):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),  # Adjust if needed
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)  # Match your training norm
    ])
    return transform(image).unsqueeze(0)  # Add batch dimension

# --- Main Streamlit App ---
def main():
    st.set_page_config(page_title="Solar Panel Condition Classifier", layout="centered")
    st.title("🔍 Solar Panel Condition Classifier")
    st.markdown("Upload a solar panel image to classify its condition using a trained EfficientNet model.")

    uploaded_file = st.file_uploader("📤 Upload an image", type=["jpg", "png", "jpeg"])

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="🖼️ Uploaded Image", use_container_width=True)

        model = load_model()
        input_tensor = preprocess_image(image)

        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = F.softmax(outputs, dim=1).numpy().flatten()
            predicted_idx = np.argmax(probabilities)
            predicted_label = class_names[predicted_idx]

        # --- Prediction Output ---
        st.success(f"✅ **Predicted Condition:** `{predicted_label}`")

        # --- Show Probabilities ---
        st.subheader("📊 Class Probabilities")
        prob_dict = {class_names[i]: float(f"{prob:.4f}") for i, prob in enumerate(probabilities)}
        st.bar_chart(prob_dict)

if __name__ == "__main__":
    main()
