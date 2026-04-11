# /// script
# dependencies = [
#   "ultralytics",
#   "coremltools>=9.0",
#   "clip @ git+https://github.com/ultralytics/CLIP.git",
# ]
# ///

import os
import glob
from ultralytics import YOLOE

MODEL = "yoloe-26m-seg.pt"

def export_model():
    """
    Export YOLOE model to CoreML format.
    Supports standard COCO classes and SAVPE (Semantic-Activated Visual Prompt Encoder)
    for one-shot visual detection.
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

    # --- 1. Define Standard COCO Classes ---
    # YOLOE is an open-vocabulary model. This expanded list focuses on
    # items useful for blind/low-vision navigation and daily life.
    coco_classes = [
    #     'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    #     'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
    #     'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
    #     'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    #     'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    #     'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    #     'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
    #     'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
    #     'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
    #     'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush',
    #     'door', 'door handle', 'door knob', 'window', 'stairs', 'staircase', 'steps',
    #     'escalator', 'elevator', 'elevator button', 'light switch', 'wall plug', 'power outlet',
    #     'trash can', 'garbage bin', 'fire extinguisher', 'fire alarm', 'smoke detector',
    #     'exit sign', 'restroom sign', 'bathroom sign', 'crosswalk', 'curb', 'sidewalk', 'ramp',
    #     'cabinet', 'shelf', 'drawer', 'bookshelf', 'rug', 'carpet', 'mirror', 'towel',
    #     'soap dispenser', 'soap', 'faucet', 'tap', 'kettle', 'coffee maker', 'mug', 'glass',
    #     'pan', 'pot', 'nightstand', 'dresser', 'lamp', 'air conditioner',
    #     'fan', 'radiator', 'keys', 'wallet', 'purse', 'credit card', 'eye glasses', 'sunglasses',
    #     'white cane', 'cane', 'charger', 'charging cable', 'hearing aid',
    #     'pill bottle', 'medicine bottle', 'toilet paper', 'paper towel', 'tissue box', 'napkin',
    #     'toothpaste', 'razor', 'shampoo', 'conditioner', 'deodorant', 'hair brush', 'comb',
    #     'lotion', 'sunscreen', 'trash bag', 'cleaning spray', 'sponge', 'dish soap', 'laundry detergent'
    ]

    # --- 2. Process SAVPE Visual Prompts ---
    # Look for reference images in 'visual_prompts/' directory to bake into the model.
    # Each image should be named 'classname.jpg' or 'classname.png'.
    # If a 'classname.txt' exists, it should contain the [x1, y1, x2, y2] bbox.
    visual_prompt_dir = "visual_prompts"
    visual_classes = []
    visual_embeddings = []

    if os.path.exists(visual_prompt_dir):
        print(f"Scanning '{visual_prompt_dir}' for visual prompts...")
        image_files = glob.glob(os.path.join(visual_prompt_dir, "*.jpg")) + \
                      glob.glob(os.path.join(visual_prompt_dir, "*.png"))

        for img_path in image_files:
            class_name = os.path.splitext(os.path.basename(img_path))[0]
            print(f"  Encoding visual prompt for: {class_name}")

            # Look for optional bbox file
            bbox_path = os.path.splitext(img_path)[0] + ".txt"
            bboxes = None
            if os.path.exists(bbox_path):
                with open(bbox_path, 'r') as f:
                    coords = [float(x) for x in f.read().strip().split(',')]
                    bboxes = [coords] # Expected format is list of lists [[x1, y1, x2, y2]]

            # Extract visual embedding using SAVPE branch
            try:
                embedding = model.get_visual_pe(img_path, bboxes=bboxes)
                visual_classes.append(class_name)
                visual_embeddings.append(embedding)
            except AttributeError:
                print(f"  Error: This YOLOE version does not support get_visual_pe(). skipping {class_name}")

    # --- 3. Combine and Set Classes ---
    if visual_classes:
        print(f"Baking in {len(visual_classes)} visual prompts and {len(coco_classes)} text classes...")
        # set_classes accepts list of class names and optional list of visual embeddings
        # For text classes, we provide None or a zero-vector embedding.
        all_classes = visual_classes + coco_classes
        all_embeddings = visual_embeddings + [None] * len(coco_classes)
        model.set_classes(all_classes, all_embeddings)
    else:
        print(f"No visual prompts found. Exporting {len(coco_classes)} standard text classes...")
        model.set_classes(coco_classes)

    # --- 4. Export to CoreML ---
    print("Exporting to CoreML (imgsz=640)...")
    # half=True for FP16 quantization to save space/memory on iOS
    model.export(format='coreml', imgsz=640, half=True)
    print("\n✅ Export complete!")
    print("Your model is ready at: pepperonipizza/YOLOE/" + MODEL.replace(".pt", ".mlpackage"))

if __name__ == "__main__":
    export_model()
