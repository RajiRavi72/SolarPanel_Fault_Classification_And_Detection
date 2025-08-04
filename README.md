🌞 Solar Panel Fault Classification and Detection

📅 Project Overview

This project ensures efficient solar panel monitoring by identifying and classifying various faults. It includes:

Fault Classification: Classifies the condition of solar panels.

Fault Detection: Detects and localizes specific types of faults using object detection.

🗃️ Dataset

Source: Annotated using Roboflow

Classification Classes:

Clean

Dusty

Bird Drop

Electrical Damage

Physical Damage

Snow Covered

Detection Classes:

Bird Drop

Snow

Split:

Train: 70%

Validation: 20%

Test: 10%

🔍 Page 1: Fault Classification

✅ Objective

Classify solar panel conditions using CNN models.

🛠️ Model Details

Architecture: CNN (ResNet, EfficientNet, MobileNet variants)

Framework: PyTorch

Preprocessing: Resize, normalize, augmentations (flip, rotate, crop)

🧐 Metrics

Accuracy

Precision, Recall, F1 Score

Confusion Matrix

🖥️ Streamlit App

Upload image

View predicted class and confidence

Visual display

🔍 Page 2: Fault Detection

✅ Objective

Detect and localize Bird Drop and Snow faults in solar panels.

🛠️ Model Details

Model: YOLOv8 (Ultralytics)

Training: 50 epochs (Tesla T4 GPU)

Bounding Box Colors:

Bird Drop: Cyan

Snow: Purple

Physical Damage: White

Electrical Damage : Yellow

📊 Metrics

mAP@0.5: 31.7%

mAP@0.5:0.95: 13%

Class-wise:

Bird Drop: 38.1%

Snow: 23.7%

Electrical Damage: 22.3%

Physical Damage: 42.6%

🖥️ Streamlit App

Upload image

View bounding boxes

Class label + confidence

🔄 Future Improvements

Add video/live camera detection

Faster R-CNN implementation

Alert/notification system

Integration with solar monitoring dashboards

📋 Tech Stack

Python

PyTorch

Ultralytics YOLOv8

Streamlit

OpenCV

Roboflow