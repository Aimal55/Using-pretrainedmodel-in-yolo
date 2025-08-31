from ultralytics import YOLO
# Load pretrained YOLOv8n model
model = YOLO("yolov8n.pt")

# Run detection on an image
results = model("image.jpeg")
# Show results
for r in results:
    r.show()   # display image with predictions
    # or save
    r.save("output/")  # saves annotated image