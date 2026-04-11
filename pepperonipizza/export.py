# /// script
# dependencies = [
#   "ultralytics",
#   "coremltools>=9.0",
#   "clip @ git+https://github.com/ultralytics/CLIP.git",
# ]
# ///

import os
from ultralytics import YOLOE

MODEL = "yoloe-26m-seg.pt"

def export_model():
    """
    Export YOLOE model to CoreML format with COCO classes baked in.
    """
    # Look for the model in the expected location
    model_path = "pepperonipizza/YOLOE/" + MODEL

    if not os.path.exists(model_path):
        # Try one level up just in case
        model_path = "YOLOE/" + MODEL
        if not os.path.exists(model_path):
            print("Error: yoloe-26[xyz]-seg.pt not found.")
            print("Please ensure your model is at: pepperonipizza/YOLOE/yoloe-26[xyz]-seg.pt")
            return

    print(f"Loading model from {model_path}...")
    model = YOLOE(model_path)

    # You can add ANY classes here! YOLOE is an open-vocabulary model.
    # It understands thousands of concepts (trained on LVIS/Objects365).
    # Just add the words you want to detect to this list.
    coco_classes = [
        # 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
        # 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
        # 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
        # 'umbrella', 'handbag', ' tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
        # 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
        # 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
        # 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
        # 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
        # 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
        # 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
        "price tag"
    ]

    print(f"Setting {len(coco_classes)} COCO classes...")
    model.set_classes(coco_classes)

    print("Exporting to CoreML (imgsz=640)...")
    model.export(format='coreml', imgsz=640, half=True) # FP16 half precision quantisation
    print("\n✅ Export complete!")
    print("Your model is ready at: pepperonipizza/YOLOE/" + MODEL)

if __name__ == "__main__":
    export_model()
