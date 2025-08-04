""" import streamlit as st
from PIL import Image
from ultralytics import YOLO

# Load model
model = YOLO("best.pt")

st.title("🕵️‍♂️ Object Detection - Bird Drop & Snow")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Run prediction
    results = model.predict(image)

    # Display results
    for r in results:
        im_array = r.plot()  # Plot boxes
        im_array = Image.fromarray(im_array).convert("RGB")  # Ensure it's RGB
        st.image(im_array, caption="Detection Result", use_container_width=True)
 """

import streamlit as st
from PIL import Image
import numpy as np
import cv2
from ultralytics import YOLO

# Load model
model = YOLO("best.pt")

# Define class-specific colors (BGR format)
class_colors = {
    'Bird_drop': (0, 255, 255),   # Yellow
    'snow': (255, 0, 255),        # Purple
    'Electrical_damage': (255, 255, 255),   # Optional: white for unknown
    'Physical_damage': (255, 255, 0)    # Optional: white for unknown
}

st.title("🕵️‍♂️ Object Detection - Bird Drop & Snow")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    img_np = np.array(image)

    # Run prediction
    results = model.predict(img_np)[0]

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        class_id = int(box.cls[0])
        label = results.names[class_id]
        confidence = box.conf[0].item()

        # Get color for this class (fallback to white if class not mapped)
        color = class_colors.get(label, (255, 255, 255))

        # Draw bounding box and label
        cv2.rectangle(img_np, (x1, y1), (x2, y2), color=color, thickness=2)
        cv2.putText(img_np, f'{label} {confidence:.2f}', (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # Show final result
    st.image(img_np, caption="Detection Result", channels="RGB", use_container_width=True)
