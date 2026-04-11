"""
Shelf Pipeline Test — YOLOE + OCR
Tests the two-stage pipeline: detect products + read text
"""

import time
import os
import cv2
import numpy as np
os.environ["YOLO_VERBOSE"] = "False"

from ultralytics import YOLOE
import easyocr


def test_pipeline(image_path):
    print(f"\n{'='*60}")
    print(f"  SHELF PIPELINE TEST")
    print(f"  Image: {image_path}")
    print(f"{'='*60}")
    
    # ============================================================
    # STAGE 1: YOLOE — Detect/segment products on shelf
    # ============================================================
    print(f"\n  [STAGE 1] YOLOE Object Detection")
    print(f"  {'─'*40}")
    
    model = YOLOE("yoloe-26s-seg.pt")
    
    # Shelf-relevant classes
    shelf_classes = [
        "box", "bottle", "can", "jar", "package", "bag",
        "cereal box", "milk", "juice", "snack", "food",
        "container", "carton", "product", "item",
        "price tag", "label", "sign", "shelf",
    ]
    model.set_classes(shelf_classes)
    
    t = time.time()
    results = model.predict(image_path, verbose=False, conf=0.2)
    yolo_time = (time.time() - t) * 1000
    
    n_det = len(results[0].boxes) if results[0].boxes is not None else 0
    n_masks = len(results[0].masks) if results[0].masks is not None else 0
    
    print(f"  Detections: {n_det} objects  |  Masks: {n_masks}")
    print(f"  Time: {yolo_time:.0f}ms")
    
    if n_det > 0:
        print(f"\n  Detected objects:")
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            name = results[0].names[cls_id]
            x, y, w, h = [float(v) for v in box.xywh[0]]
            print(f"    {name}: {conf:.0%} at ({x:.0f}, {y:.0f})")
    
    # Save YOLOE result
    os.makedirs("test_outputs", exist_ok=True)
    results[0].save("test_outputs/shelf_yoloe.jpg")
    print(f"\n  Saved: test_outputs/shelf_yoloe.jpg")
    
    # ============================================================
    # STAGE 2: OCR — Read all text in image
    # ============================================================
    print(f"\n  [STAGE 2] OCR Text Recognition")
    print(f"  {'─'*40}")
    
    reader = easyocr.Reader(['en'], gpu=False, verbose=False)
    
    img = cv2.imread(image_path)
    
    t = time.time()
    ocr_results = reader.readtext(img)
    ocr_time = (time.time() - t) * 1000
    
    print(f"  Text regions found: {len(ocr_results)}")
    print(f"  Time: {ocr_time:.0f}ms")
    
    # Filter and display OCR results
    texts_with_positions = []
    print(f"\n  Readable text (confidence > 30%):")
    for (bbox, text, conf) in ocr_results:
        if conf > 0.3 and len(text.strip()) > 1:
            # Get center position of text
            center_x = (bbox[0][0] + bbox[2][0]) / 2
            center_y = (bbox[0][1] + bbox[2][1]) / 2
            texts_with_positions.append({
                "text": text,
                "conf": conf,
                "x": center_x,
                "y": center_y,
                "bbox": bbox
            })
            print(f"    \"{text}\" ({conf:.0%}) at ({center_x:.0f}, {center_y:.0f})")
    
    # Draw OCR results on image
    img_ocr = img.copy()
    for item in texts_with_positions:
        bbox = item["bbox"]
        pts = np.array(bbox, dtype=np.int32)
        cv2.polylines(img_ocr, [pts], True, (0, 255, 0), 2)
        cv2.putText(img_ocr, item["text"], 
                    (int(bbox[0][0]), int(bbox[0][1]) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.imwrite("test_outputs/shelf_ocr.jpg", img_ocr)
    print(f"\n  Saved: test_outputs/shelf_ocr.jpg")
    
    # ============================================================
    # STAGE 3: Combine — What an LLM would receive
    # ============================================================
    print(f"\n  [STAGE 3] Combined Data (what the LLM would see)")
    print(f"  {'─'*40}")
    
    # Find price-like text
    prices = [t for t in texts_with_positions 
              if any(c in t["text"] for c in ["$", ".", "¢"]) 
              and any(c.isdigit() for c in t["text"])]
    
    # Find product-name-like text (longer strings, not prices)
    products = [t for t in texts_with_positions 
                if len(t["text"]) > 3 
                and not any(c in t["text"] for c in ["$"])
                and t["conf"] > 0.5]
    
    llm_prompt = f"""User query: "What cereals are available and what are the prices?"

Image analysis results:
- YOLOE detected {n_det} product-like objects on the shelf
- OCR found {len(texts_with_positions)} readable text regions

Prices found: {[p['text'] for p in prices]}
Product names/labels found: {[p['text'] for p in products[:15]]}

Full OCR data:
"""
    for t in texts_with_positions[:20]:
        llm_prompt += f"  \"{t['text']}\" at position ({t['x']:.0f}, {t['y']:.0f})\n"
    
    print(f"\n  --- LLM PROMPT ---")
    print(llm_prompt)
    
    # ============================================================
    # SUMMARY
    # ============================================================
    print(f"\n{'='*60}")
    print(f"  PIPELINE SUMMARY")
    print(f"{'='*60}")
    print(f"  YOLOE detection:  {yolo_time:.0f}ms  ({n_det} objects)")
    print(f"  OCR text reading: {ocr_time:.0f}ms  ({len(texts_with_positions)} texts)")
    print(f"  Total pipeline:   {yolo_time + ocr_time:.0f}ms")
    print(f"  Prices detected:  {len(prices)}")
    print(f"  Labels detected:  {len(products)}")
    print(f"\n  On a phone, add ~1-2s for an LLM API call.")
    print(f"  Total user wait: ~{(yolo_time + ocr_time)/1000 + 1.5:.1f}s (very acceptable for one-shot)")


if __name__ == "__main__":
    # Test with the grocery aisle image
    test_pipeline("test_shelf.jpg")
