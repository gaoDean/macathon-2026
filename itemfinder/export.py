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
IMGSZ = 640


def export_model():
    """Export YOLOE model to CoreML format with baked text prompt embeddings only."""
    model_path = "pepperonipizza/YOLOE/" + MODEL
    if not os.path.exists(model_path):
        model_path = "YOLOE/" + MODEL
        if not os.path.exists(model_path):
            print("Error: yoloe-26[xyz]-seg.pt not found.")
            print("Please ensure your model is at: pepperonipizza/YOLOE/yoloe-26[xyz]-seg.pt")
            return

    print(f"Loading model from {model_path}...")
    model = YOLOE(model_path)

    # Add whatever always-on text classes you want in the exported model.
    text_classes = ["price", "pricetag", "price tag"]

    if not text_classes:
        raise RuntimeError("No text classes provided.")

    text_pe = model.get_text_pe(text_classes)  # (1, Nt, D)
    print(f"Setting {len(text_classes)} text classes...")
    model.set_classes(text_classes, text_pe)

    print(f"Exporting to CoreML (imgsz={IMGSZ})...")
    model.export(format="coreml", imgsz=IMGSZ, half=True)
    print("\n✅ Export complete!")
    print("Your model is ready at: pepperonipizza/YOLOE/" + MODEL.replace(".pt", ".mlpackage"))


if __name__ == "__main__":
    export_model()
