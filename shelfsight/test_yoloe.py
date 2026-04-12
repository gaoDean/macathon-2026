"""
YOLOE Testing Script — Macathon
Tests different model sizes with text prompts relevant to a blind assistance app.
"""

import time
import os
import sys

# Suppress excessive logging
os.environ["YOLO_VERBOSE"] = "False"

from ultralytics import YOLOE

# ============================================================
# CONFIG
# ============================================================
# Models to test (smallest → largest)
MODELS = [
    ("yoloe-26s-seg", "yoloe-26s-seg.pt"),   # ~12M params — good balance
]

# Classes relevant to blind navigation
NAV_CLASSES = [
    "person", "car", "bus", "truck", "bicycle", 
    "dog", "cat", "chair", "table", "door",
    "stairs", "traffic light", "stop sign",
    "bench", "backpack", "umbrella", "bottle",
    "phone", "laptop", "book"
]

# Test image (Ultralytics sample — street scene with bus + people)
TEST_IMAGE = "https://ultralytics.com/images/bus.jpg"

# ============================================================
# TEST FUNCTIONS
# ============================================================

def test_model(model_name, model_path, classes, image):
    """Test a single YOLOE model variant."""
    print(f"\n{'='*60}")
    print(f"  TESTING: {model_name}")
    print(f"{'='*60}")
    
    # 1. Load model (simulates app startup)
    print(f"\n  Loading model...")
    load_start = time.time()
    model = YOLOE(model_path)
    load_time = time.time() - load_start
    print(f"  ✓ Model loaded in {load_time:.1f}s")
    
    # 2. Set classes (text prompt)
    print(f"\n  Setting {len(classes)} detection classes...")
    set_start = time.time()
    model.set_classes(classes)
    set_time = time.time() - set_start
    print(f"  ✓ Classes set in {set_time:.1f}s")
    
    # 3. Warmup run (first inference is always slower)
    print(f"\n  Warmup inference...")
    warmup_start = time.time()
    _ = model.predict(image, verbose=False)
    warmup_time = (time.time() - warmup_start) * 1000
    print(f"  ✓ Warmup: {warmup_time:.0f}ms")
    
    # 4. Benchmark (5 runs)
    print(f"\n  Benchmarking (5 runs)...")
    times = []
    for i in range(5):
        start = time.time()
        results = model.predict(image, verbose=False)
        elapsed = (time.time() - start) * 1000
        times.append(elapsed)
        
        # Show detections on first run
        if i == 0:
            print(f"\n  --- Detections ---")
            if results[0].boxes is not None and len(results[0].boxes) > 0:
                for box in results[0].boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    name = results[0].names[cls_id]
                    # Get position (left/center/right)
                    x_center = float(box.xywh[0][0])
                    img_width = results[0].orig_shape[1]
                    if x_center < img_width / 3:
                        pos = "LEFT"
                    elif x_center < 2 * img_width / 3:
                        pos = "CENTER"
                    else:
                        pos = "RIGHT"
                    print(f"    [{pos:6s}] {name}: {conf:.0%}")
            else:
                print(f"    No detections!")
            
            # Check for segmentation masks
            if results[0].masks is not None:
                print(f"\n  ✓ Segmentation masks: YES ({len(results[0].masks)} masks)")
            else:
                print(f"\n  ✗ Segmentation masks: NO")
    
    avg = sum(times) / len(times)
    min_t = min(times)
    max_t = max(times)
    
    print(f"\n  --- Speed Results ---")
    print(f"    Average: {avg:.0f}ms")
    print(f"    Min:     {min_t:.0f}ms")
    print(f"    Max:     {max_t:.0f}ms")
    print(f"    FPS:     {1000/avg:.1f}")
    
    # 5. Save annotated result
    output_dir = "test_outputs"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{model_name}_result.jpg")
    results[0].save(output_path)
    print(f"\n  ✓ Saved annotated image: {output_path}")
    
    # 6. Generate blind-friendly announcement
    print(f"\n  --- Simulated Announcement ---")
    if results[0].boxes is not None and len(results[0].boxes) > 0:
        # Group by class and position
        announcements = {}
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            if conf < 0.3:  # Skip low confidence
                continue
            name = results[0].names[cls_id]
            x_center = float(box.xywh[0][0])
            img_width = results[0].orig_shape[1]
            if x_center < img_width / 3:
                pos = "on your left"
            elif x_center < 2 * img_width / 3:
                pos = "ahead"
            else:
                pos = "on your right"
            
            key = name
            if key not in announcements:
                announcements[key] = {"count": 0, "positions": []}
            announcements[key]["count"] += 1
            if pos not in announcements[key]["positions"]:
                announcements[key]["positions"].append(pos)
        
        # Build natural announcement
        parts = []
        for obj, info in announcements.items():
            if info["count"] == 1:
                parts.append(f"{obj} {info['positions'][0]}")
            else:
                positions = " and ".join(info["positions"])
                parts.append(f"{info['count']} {obj}s, {positions}")
        
        announcement = "I see: " + ". ".join(parts) + "."
        print(f'    🔊 "{announcement}"')
    
    return {
        "model": model_name,
        "load_time": load_time,
        "avg_ms": avg,
        "min_ms": min_t,
        "fps": 1000/avg,
    }


def main():
    print("=" * 60)
    print("  YOLOE TESTING — Macathon Vision Aid")
    print("  Testing object detection for blind assistance app")
    print("=" * 60)
    print(f"\n  Test image: {TEST_IMAGE}")
    print(f"  Detection classes: {len(NAV_CLASSES)} objects")
    print(f"  Classes: {', '.join(NAV_CLASSES[:5])}...")
    
    results_summary = []
    
    for model_name, model_path in MODELS:
        try:
            result = test_model(model_name, model_path, NAV_CLASSES, TEST_IMAGE)
            results_summary.append(result)
        except Exception as e:
            print(f"\n  ✗ ERROR with {model_name}: {e}")
            import traceback
            traceback.print_exc()
    
    # Final summary
    if results_summary:
        print(f"\n\n{'='*60}")
        print(f"  SUMMARY")
        print(f"{'='*60}")
        print(f"  {'Model':<20} {'Load':>8} {'Avg ms':>8} {'FPS':>6}")
        print(f"  {'-'*44}")
        for r in results_summary:
            print(f"  {r['model']:<20} {r['load_time']:>7.1f}s {r['avg_ms']:>7.0f}ms {r['fps']:>5.1f}")
        
        print(f"\n  Note: iPhone with Neural Engine will likely be")
        print(f"  2-5x FASTER than these Mac CPU numbers!")
        print(f"\n  Next step: Run 'python export_coreml.py' to export for iOS")


if __name__ == "__main__":
    main()
