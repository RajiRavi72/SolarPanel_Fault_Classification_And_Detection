from ultralytics import YOLO

def main():
    # Load pretrained model
    model = YOLO("yolov8n.pt")  # You can change to yolov8s.pt or yolov8m.pt for better accuracy

    # Train the model
    model.train(
        data="data.yaml",        # Path to your dataset YAML file
        epochs=50,
        imgsz=640,
        batch=16,
        name="bird_snow_objects",
        project="runs/train"
    )

if __name__ == "__main__":
    main()
