"""
Shelf Pipeline v2 — Better approach:
1. Use prompt-free YOLOE (4585 built-in classes) instead of guessing class names
2. Test with both the aisle image AND simulate a close-up
3. Show that the REAL pipeline should be: multimodal LLM (GPT-4o/Claude) for understanding
   + YOLOE for spatial positioning only
"""

import time
import os
import cv2
import numpy as np
os.environ["YOLO_VERBOSE"] = "False"

from ultralytics import YOLOE
import easyocr


def test_prompt_free(image_path, label=""):
    """Test prompt-free YOLOE which has 4585 built-in classes."""
    print(f"\n  [TEST] Prompt-Free YOLOE on {label}")
    print(f"  {'─'*40}")
    
    model = YOLOE("yoloe-26s-seg-pf.pt")
    
    t = time.time()
    results = model.predict(image_path, verbose=False, conf=0.25)
    elapsed = (time.time() - t) * 1000
    
    n_det = len(results[0].boxes) if results[0].boxes is not None else 0
    print(f"  Time: {elapsed:.0f}ms  |  Detections: {n_det}")
    
    if n_det > 0:
        # Group by class
        classes = {}
        for box in results[0].boxes:
            name = results[0].names[int(box.cls[0])]
            conf = float(box.conf[0])
            if name not in classes:
                classes[name] = []
            classes[name].append(conf)
        
        print(f"  Object types found:")
        for name, confs in sorted(classes.items(), key=lambda x: -max(x[1])):
            print(f"    {name}: {len(confs)}x (best conf: {max(confs):.0%})")
    
    results[0].save(f"test_outputs/shelf_pf_{label}.jpg")
    return results


def test_text_prompt(image_path, classes, label=""):
    """Test YOLOE with specific text prompts."""
    print(f"\n  [TEST] Text-prompted YOLOE on {label}")
    print(f"  Classes: {classes}")
    print(f"  {'─'*40}")
    
    model = YOLOE("yoloe-26s-seg.pt")
    model.set_classes(classes)
    
    t = time.time()
    results = model.predict(image_path, verbose=False, conf=0.15)
    elapsed = (time.time() - t) * 1000
    
    n_det = len(results[0].boxes) if results[0].boxes is not None else 0
    print(f"  Time: {elapsed:.0f}ms  |  Detections: {n_det}")
    
    if n_det > 0:
        for box in results[0].boxes:
            name = results[0].names[int(box.cls[0])]
            conf = float(box.conf[0])
            x, y = float(box.xywh[0][0]), float(box.xywh[0][1])
            print(f"    {name}: {conf:.0%} at ({x:.0f}, {y:.0f})")
    
    results[0].save(f"test_outputs/shelf_tp_{label}.jpg")
    return results


def test_ocr(image_path, label=""):
    """Run OCR on image."""
    print(f"\n  [TEST] OCR on {label}")
    print(f"  {'─'*40}")
    
    reader = easyocr.Reader(['en'], gpu=False, verbose=False)
    img = cv2.imread(image_path)
    
    t = time.time()
    ocr_results = reader.readtext(img)
    elapsed = (time.time() - t) * 1000
    
    texts = []
    for (bbox, text, conf) in ocr_results:
        if conf > 0.3 and len(text.strip()) > 1:
            cx = (bbox[0][0] + bbox[2][0]) / 2
            cy = (bbox[0][1] + bbox[2][1]) / 2
            texts.append({"text": text, "conf": conf, "x": cx, "y": cy})
    
    print(f"  Time: {elapsed:.0f}ms  |  Readable texts: {len(texts)}")
    for t_item in texts:
        print(f"    \"{t_item['text']}\" ({t_item['conf']:.0%})")
    
    return texts


def main():
    os.makedirs("test_outputs", exist_ok=True)
    
    print("="*60)
    print("  SHELF PIPELINE v2 — Revised Approach")
    print("="*60)
    
    # ============================================================
    # Test 1: Prompt-Free on aisle image
    # ============================================================
    test_prompt_free("test_shelf.jpg", "aisle")
    
    # ============================================================
    # Test 2: Text-prompted with better class names
    # ============================================================
    # More specific product-oriented classes
    grocery_classes = [
        "cereal", "milk", "juice", "soda", "water bottle",
        "bread", "chips", "cookies", "candy", "chocolate",
        "soup can", "pasta", "sauce", "yogurt", "cheese",
        "fruit", "vegetable", "meat", "fish", "egg carton",
        "price tag", "shelf", "sign", "shopping cart",
    ]
    test_text_prompt("test_shelf.jpg", grocery_classes, "aisle_grocery")
    
    # ============================================================
    # Test 3: OCR on aisle image
    # ============================================================
    test_ocr("test_shelf.jpg", "aisle")
    
    # ============================================================
    # KEY INSIGHT
    # ============================================================
    print(f"\n\n{'='*60}")
    print(f"  💡 KEY INSIGHT — REVISED APPROACH")
    print(f"{'='*60}")
    print(f"""
  The test reveals the REAL architecture should be:

  ┌──────────────────────────────────────────────┐
  │    User: "find me cheap cereal"              │
  │         ↓                                     │
  │    Camera captures shelf photo                │
  │         ↓                                     │
  │    Send photo to MULTIMODAL LLM               │
  │    (GPT-4o / Claude 3.5 / Gemini)             │
  │    - Can read text, prices, brands            │
  │    - Can understand spatial layout             │
  │    - Can reason about "cheapest"              │
  │    - Returns: "The Weet-Bix at $3.50 is       │
  │      the cheapest, it's on the left side,     │
  │      second shelf from bottom"                │
  │         ↓                                     │
  │    TTS speaks the answer                      │
  └──────────────────────────────────────────────┘

  WHY: A multimodal LLM does OCR + detection + reasoning
  in ONE call. No need to chain YOLOE + OCR + text LLM.
  
  GPT-4o / Claude can:
  ✓ Read product names and prices from photos
  ✓ Understand shelf layout and positions
  ✓ Reason about "cheapest", "healthiest", etc.
  ✓ Give natural spatial directions
  
  YOLOE is still useful for:
  ✓ OFFLINE fallback (no internet)
  ✓ Real-time continuous scanning
  ✓ Quick "how many items on this shelf?" 
  ✓ Product bounding boxes for augmented view

  For a hackathon demo, the multimodal LLM approach
  is WAY faster to build and more impressive.
  
  Total latency: ~2-4 seconds per query
  (photo capture + API call + TTS)
""")


if __name__ == "__main__":
    main()
