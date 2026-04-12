# /// script
# dependencies = [
#   "ultralytics",
#   "coremltools>=9.0",
#   "clip @ git+https://github.com/ultralytics/CLIP.git",
# ]
# ///

import glob
import os

from PIL import Image
import torch
from ultralytics import YOLOE
from ultralytics.models.yolo.yoloe.predict import YOLOEVPDetectPredictor, YOLOEVPSegPredictor

MODEL = "yoloe-26m-seg.pt"
IMGSZ = 640


def _read_bbox_or_full_image(img_path: str) -> list[float]:
    """Read optional bbox from <image>.txt else fallback to full-image bbox."""
    bbox_path = os.path.splitext(img_path)[0] + ".txt"
    if os.path.exists(bbox_path):
        with open(bbox_path, "r") as f:
            raw = f.read().replace("\n", ",").replace(" ", ",")
        coords = [float(x) for x in raw.split(",") if x.strip()]
        if len(coords) != 4:
            raise ValueError(f"Expected 4 bbox values in {bbox_path}, got {len(coords)}")
        return coords

    with Image.open(img_path) as im:
        w, h = im.size
    return [0.0, 0.0, float(w), float(h)]


def _build_visual_pe(model: YOLOE, img_path: str, bbox_xyxy: list[float]) -> torch.Tensor:
    """Build one class embedding from one reference image + bbox using YOLOE VP predictor."""
    predictor_cls = YOLOEVPSegPredictor if model.model.task == "segment" else YOLOEVPDetectPredictor
    predictor = predictor_cls(
        overrides={
            "task": model.model.task,
            "mode": "predict",
            "save": False,
            "verbose": False,
            "batch": 1,
            "imgsz": IMGSZ,
        }
    )
    predictor.set_prompts({"bboxes": [bbox_xyxy], "cls": [0]})
    predictor.setup_model(model=model.model, verbose=False)
    vpe = predictor.get_vpe(img_path)  # expected shape (1, 1, embed_dim)

    if vpe.ndim != 3:
        raise ValueError(f"Unexpected VPE shape {tuple(vpe.shape)} for {img_path}")
    if vpe.shape[1] != 1:
        vpe = vpe.mean(dim=1, keepdim=True)
    return vpe


def export_model():
    """Export YOLOE model to CoreML format with baked text + visual prompt embeddings."""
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
    coco_classes = ["price", "pricetag", "price tag"]

    visual_prompt_dir = "visual_prompts"
    visual_classes: list[str] = []
    visual_embeddings: list[torch.Tensor] = []

    if os.path.exists(visual_prompt_dir):
        print(f"Scanning '{visual_prompt_dir}' for visual prompts...")
        image_files = (
            glob.glob(os.path.join(visual_prompt_dir, "*.jpg"))
            + glob.glob(os.path.join(visual_prompt_dir, "*.jpeg"))
            + glob.glob(os.path.join(visual_prompt_dir, "*.png"))
            + glob.glob(os.path.join(visual_prompt_dir, "*.webp"))
        )

        for img_path in sorted(image_files):
            class_name = os.path.splitext(os.path.basename(img_path))[0]
            print(f"  Encoding visual prompt for: {class_name}")
            try:
                bbox = _read_bbox_or_full_image(img_path)
                vpe = _build_visual_pe(model, img_path, bbox)
                visual_classes.append(class_name)
                visual_embeddings.append(vpe)
            except Exception as e:
                print(f"  Failed for {class_name}: {e}")

    all_classes = []
    all_embeddings = []

    # if visual_classes:
    #     visual_pe = torch.cat(visual_embeddings, dim=1)  # (1, Nv, D)
    #     all_classes.extend(visual_classes)
    #     all_embeddings.append(visual_pe)

    if coco_classes:
        text_pe = model.get_text_pe(coco_classes)  # (1, Nt, D)
        all_classes.extend(coco_classes)
        all_embeddings.append(text_pe)

    if not all_classes:
        raise RuntimeError("No classes to export. Add text classes or visual prompts.")

    merged_pe = all_embeddings[0] if len(all_embeddings) == 1 else torch.cat(all_embeddings, dim=1)
    print(f"Setting {len(all_classes)} classes ({len(visual_classes)} visual + {len(coco_classes)} text)...")
    model.set_classes(all_classes, merged_pe)

    print(f"Exporting to CoreML (imgsz={IMGSZ})...")
    model.export(format="coreml", imgsz=IMGSZ, half=True)
    print("\n✅ Export complete!")
    print("Your model is ready at: pepperonipizza/YOLOE/" + MODEL.replace(".pt", ".mlpackage"))


if __name__ == "__main__":
    export_model()
