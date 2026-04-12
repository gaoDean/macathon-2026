# /// script
# dependencies = [
#   "ultralytics",
#   "coremltools>=9.0",
#   "clip @ git+https://github.com/ultralytics/CLIP.git",
# ]
# ///

import os
from pathlib import Path

from ultralytics import YOLOE

MODEL = "yoloe-26m-seg.pt"
IMGSZ = 640
CLASS_FILE = Path("text_classes_1000.txt")


def load_text_classes(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Class file not found: {path}")

    classes: list[str] = []
    seen = set()
    for raw in path.read_text().splitlines():
        c = raw.strip().lower()
        if not c or c.startswith("#"):
            continue
        if c not in seen:
            seen.add(c)
            classes.append(c)

    if len(classes) != 1000:
        raise ValueError(f"Expected 1000 unique classes in {path}, got {len(classes)}")
    return classes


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

    text_classes = load_text_classes(CLASS_FILE)

    text_pe = model.get_text_pe(text_classes)  # (1, Nt, D)
    print(f"Setting {len(text_classes)} text classes...")
    model.set_classes(text_classes, text_pe)

    print(f"Exporting to CoreML (imgsz={IMGSZ})...")
    model.export(format="coreml", imgsz=IMGSZ, half=True)
    print("\n✅ Export complete!")
    print("Your model is ready at: pepperonipizza/YOLOE/" + MODEL.replace(".pt", ".mlpackage"))


if __name__ == "__main__":
    export_model()
