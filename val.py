# If you have the YOLOv8 repo installed locally
from ultralytics import YOLO

# Load the trained model
model = YOLO('best.pt')

# Run validation on the validation set
results = model.val(data='data.yaml', batch=16, imgsz=640)

# Print results (optional)
print(results)
