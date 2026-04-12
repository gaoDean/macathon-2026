"""
Compare YOLOE-26n vs 26s on indoor + outdoor scenes.
Goal: determine if nano is good enough for continuous mode.
"""

import time
import os
os.environ["YOLO_VERBOSE"] = "False"

from ultralytics import YOLOE

# Classes for blind navigation
CLASSES = [
    "person", "car", "bus", "bicycle", "dog", "cat",
    "chair", "table", "couch", "door", "tv", "laptop",
    "bottle", "cup", "phone", "book", "backpack",
    "stairs", "traffic light", "stop sign",
    "fork", "knife", "spoon", "bowl", "microwave",
    "refrigerator", "sink", "toilet", "bed", "clock"
]

# Test images
IMAGES = {
    "street":  "https://ultralytics.com/images/bus.jpg",
    "indoor":  "http://images.cocodataset.org/val2017/000000039769.jpg",   # cats on couch
    "kitchen": "http://images.cocodataset.org/val2017/000000397133.jpg",   # kitchen scene
}

MODELS = [
    ("26n (nano)",  "yoloe-26n-seg.pt"),
    ("26s (small)", "yoloe-26s-seg.pt"),
]

def announce(results):
    """Generate a blind-friendly announcement from detections."""
    if results[0].boxes is None or len(results[0].boxes) == 0:
        return "(nothing detected)"
    
    items = {}
    for box in results[0].boxes:
        conf = float(box.conf[0])
        if conf < 0.3:
            continue
        name = results[0].names[int(box.cls[0])]
        x = float(box.xywh[0][0])
        w = results[0].orig_shape[1]
        pos = "left" if x < w/3 else ("center" if x < 2*w/3 else "right")
        if name not in items:
            items[name] = {"n": 0, "pos": set()}
        items[name]["n"] += 1
        items[name]["pos"].add(pos)
    
    parts = []
    for obj, info in items.items():
        p = "+".join(sorted(info["pos"]))
        if info["n"] > 1:
            parts.append(f"{info['n']}x {obj} ({p})")
        else:
            parts.append(f"{obj} ({p})")
    return ", ".join(parts) if parts else "(nothing above 30% confidence)"


def main():
    os.makedirs("test_outputs", exist_ok=True)
    
    for model_name, model_path in MODELS:
        print(f"\n{'='*60}")
        print(f"  Loading {model_name}...")
        model = YOLOE(model_path)
        model.set_classes(CLASSES)
        
        # Warmup
        model.predict(list(IMAGES.values())[0], verbose=False)
        
        for scene_name, url in IMAGES.items():
            # Benchmark 3 runs
            times = []
            for _ in range(3):
                t = time.time()
                results = model.predict(url, verbose=False)
                times.append((time.time() - t) * 1000)
            
            avg = sum(times) / len(times)
            n_det = len(results[0].boxes) if results[0].boxes is not None else 0
            n_mask = len(results[0].masks) if results[0].masks is not None else 0
            ann = announce(results)
            
            # Save annotated image
            out = f"test_outputs/{model_name.split()[0]}_{scene_name}.jpg"
            results[0].save(out)
            
            print(f"\n  {model_name} | {scene_name}")
            print(f"    Speed:  {avg:.0f}ms  |  Detections: {n_det}  |  Masks: {n_mask}")
            print(f"    🔊 \"{ann}\"")
    
    print(f"\n{'='*60}")
    print(f"  VERDICT")
    print(f"{'='*60}")
    print(f"  Check test_outputs/ folder for annotated images.")
    print(f"  Compare detection quality between nano and small.")
    print()

if __name__ == "__main__":
    main()
