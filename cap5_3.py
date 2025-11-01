import streamlit as st
import torch
from torchvision import models, transforms
from PIL import Image
import torch.nn as nn

# -----------------------------
# Load the full saved model
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# since you saved the entire model using torch.save(model, ...)
model = torch.load("resnet18_binary_transfer_2.pth", map_location=device, weights_only=False)
model = model.to(device)
model.eval()

# -----------------------------
# Define transforms
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# -----------------------------
# Streamlit app
# -----------------------------
st.title("🕊️ Drone vs Bird Classifier (ResNet18 Transfer Learning) 🛸")
uploaded_file = st.file_uploader("📁 Upload an image...", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor)
        prob = torch.sigmoid(output).item()
        # st.write("Raw model output:", output.cpu().numpy(), " | Sigmoid prob:", prob)

    pred = "🛸 Drone" if prob > 0.5 else "🕊️ Bird"
    conf = prob if prob > 0.5 else 1 - prob

    st.markdown(f"### ✅ Prediction: **{pred}**")
    st.markdown(f"#### 🔢 Confidence: `{conf*100:.2f}%`")
    st.progress(conf)
