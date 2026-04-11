# /// script
# dependencies = [
#   "ultralytics",
#   "coremltools>=9.0",
#   "clip @ git+https://github.com/ultralytics/CLIP.git",
# ]
# ///

import os
from ultralytics import YOLOE

MODEL = "yoloe-26s-seg.pt"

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

    # YOLOE is an open-vocabulary model trained on LVIS and Objects365.
    # We can add any natural language classes here.
    # This expanded list focuses on items useful for blind/low-vision navigation and daily life.
    coco_classes = [
        # --- Original COCO 80 ---
        'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
        'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
        'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
        'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
        'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
        'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
        'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
        'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
        'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
        'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush',

        # --- Navigation & Structure ---
        'door', 'door handle', 'door knob', 'window', 'stairs', 'staircase', 'steps',
        'escalator', 'elevator', 'elevator button', 'light switch', 'wall plug', 'power outlet',
        'trash can', 'garbage bin', 'fire extinguisher', 'fire alarm', 'smoke detector',
        'exit sign', 'restroom sign', 'bathroom sign', 'crosswalk', 'curb', 'sidewalk', 'ramp',

        # --- Household Items ---
        'cabinet', 'shelf', 'drawer', 'bookshelf', 'rug', 'carpet', 'mirror', 'towel',
        'soap dispenser', 'soap', 'faucet', 'tap', 'kettle', 'coffee maker', 'mug', 'glass',
        'pan', 'pot', 'nightstand', 'dresser', 'lamp', 'air conditioner',
        'fan', 'radiator',

        # --- Personal Belongings ---
        'keys', 'wallet', 'purse', 'credit card', 'eye glasses', 'sunglasses', 'white cane',
        'cane', 'charger', 'charging cable', 'hearing aid',
        'pill bottle', 'medicine bottle',

        # --- Utilities & Toiletries ---
        'toilet paper', 'paper towel', 'tissue box', 'napkin', 'toothpaste', 'razor',
        'shampoo', 'conditioner', 'deodorant', 'hair brush', 'comb', 'lotion', 'sunscreen',
        'trash bag', 'cleaning spray', 'sponge', 'dish soap', 'laundry detergent'
    ]

    print(f"Setting {len(coco_classes)} COCO classes...")
    model.set_classes(coco_classes)

    print("Exporting to CoreML (imgsz=640)...")
    model.export(format='coreml', imgsz=640, half=True) # FP16 half precision quantisation
    print("\n✅ Export complete!")
    print("Your model is ready at: pepperonipizza/YOLOE/" + MODEL)

if __name__ == "__main__":
    export_model()
