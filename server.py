"""
ShelfSight Web App — Mobile-first AI grocery assistant.
Runs on your Mac, accessed from iPhone via Safari.
"""
import os, sys, time, json, base64, io, warnings, subprocess
import threading
import urllib.request, urllib.error

warnings.filterwarnings("ignore")
os.environ["YOLO_VERBOSE"] = "False"

from flask import Flask, request, jsonify, send_from_directory, Response
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    print("❌ No GEMINI_API_KEY in .env")
    sys.exit(1)

app = Flask(__name__, static_folder="static")

# ── System Prompt ───────────────────────────────────────
SYSTEM_PROMPT = """You are ShelfSight — a real-time visual shopping assistant for a blind person using earphones.
The user just pointed their phone at a supermarket shelf and took a photo.

Before answering, you MUST:
1. Carefully read EVERY price tag visible. Price tags are usually yellow/white labels on the shelf edge below products.
2. Match each price tag to the product directly ABOVE it.
3. Read brand names, product names, and product variants (e.g. "skim", "full cream", "light") from packaging.
4. Note position of each product: left/center/right, which shelf row.
5. Look for DISCOUNT labels, "SPECIAL", "% OFF", "WAS/NOW", "SAVE", "MULTI-BUY", yellow sale tags, or red reduced stickers.
6. Look for UNIT PRICING (price per 100g, per litre, per unit) — these are usually in small text on the shelf label.

You are also given:
- YOLOE object detection data (objects with positions)
- OCR text data (text extracted by OCR engines)
- Barcode data (if any barcodes were detected)
- Shopping list (items being searched for)
- User profile (allergies, dietary restrictions, budget limit)
- Conversation history

Cross-reference OCR text with what you see in the image.
If a shopping list is provided, PRIORITIZE finding those items.

Rules:
- Be ACCURATE — double-check prices. If unsure, say so.
- Be brief and natural — you're speaking into their earphone. 2-3 sentences max.
- Give spatial directions they can act on: 'reach to your left', 'second shelf up', 'third from right'
- Always mention prices when visible.
- SPECIALS: If you see any discounts or specials, ALWAYS mention them first — this is high-value info.
- UNIT PRICING: When comparing products, use price-per-100g or price-per-litre to determine best value.
- PRODUCT FINDING: When asked to find a specific product (e.g. "skim milk"), scan ALL products and say exactly where it is, or say it's not visible.
- ALLERGENS: If the user has allergies/restrictions in their profile, ALWAYS check and WARN clearly.
- BUDGET: If the user has a budget limit, WARN about items above it.
- RECOMMENDATIONS: Proactively suggest products matching their dietary profile.
- If a product VIOLATES restrictions, say 'WARNING' clearly.
- Speak like a helpful friend who's right there with them."""

# ── Lazy-loaded AI components ──────────────────────────
class AIEngine:
    """Lazy-loads heavy AI models on first use."""
    def __init__(self):
        self.detector = None
        self.ocr = None
        self.barcode_scanner = None
        self.ready = False
        self._lock = threading.Lock()
    
    def load(self):
        with self._lock:
            if self.ready:
                return
            
            print("  ⏳ Loading AI models...")
            
            # YOLOE
            import cv2
            import numpy as np
            from ultralytics import YOLO
            
            self.cv2 = cv2
            self.np = np
            
            print("  ⏳ Loading YOLOE...")
            self.yolo_model = YOLO("yolo11n.pt")
            print("  ✓ YOLOE loaded")
            
            # OCR (Apple Vision)
            try:
                import Vision
                import Cocoa
                self.has_apple_vision = True
                print("  ✓ Apple Vision OCR loaded")
            except ImportError:
                self.has_apple_vision = False
            
            # EasyOCR
            try:
                import easyocr
                self.easyocr_reader = easyocr.Reader(['en'], gpu=False, verbose=False)
                print("  ✓ EasyOCR loaded")
            except ImportError:
                self.easyocr_reader = None
            
            # Barcode (Apple Vision)
            self.has_barcode = self.has_apple_vision
            
            self.ready = True
            print("  ✅ All AI models loaded!")
    
    def detect_objects(self, frame):
        """Run YOLOE object detection."""
        t = time.time()
        results = self.yolo_model(frame, verbose=False)[0]
        elapsed = (time.time() - t) * 1000
        
        h, w = frame.shape[:2]
        detections = []
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            name = results.names[cls]
            
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            bw, bh = x2 - x1, y2 - y1
            
            h_pos = "left" if cx < w/3 else ("center" if cx < 2*w/3 else "right")
            v_pos = "top" if cy < h/3 else ("middle" if cy < 2*h/3 else "bottom")
            
            detections.append({
                "name": name, "confidence": conf,
                "x": float(cx), "y": float(cy),
                "w": float(bw), "h": float(bh),
                "h_pos": h_pos, "v_pos": v_pos
            })
        
        return detections, elapsed
    
    def summarize_detections(self, detections):
        if not detections:
            return ""
        groups = {}
        for d in detections:
            name = d["name"]
            if name not in groups:
                groups[name] = []
            groups[name].append(d)
        
        lines = [f"YOLOE detected {len(detections)} objects:"]
        for name, items in sorted(groups.items(), key=lambda x: -len(x[1])):
            positions = [f"{d['h_pos']}-{d['v_pos']}" for d in items]
            avg_conf = sum(d['confidence'] for d in items) / len(items)
            lines.append(f"  - {len(items)}x {name} ({avg_conf:.0%}) at: {', '.join(positions)}")
        return "\n".join(lines)
    
    def extract_text(self, frame):
        """Run OCR using Apple Vision + EasyOCR."""
        all_texts = []
        
        if self.has_apple_vision:
            try:
                import Vision, Cocoa
                _, jpeg = self.cv2.imencode('.jpg', frame, [self.cv2.IMWRITE_JPEG_QUALITY, 95])
                ns_data = Cocoa.NSData.dataWithBytes_length_(jpeg.tobytes(), len(jpeg.tobytes()))
                ns_image = Cocoa.NSImage.alloc().initWithData_(ns_data)
                if ns_image:
                    cgimg = ns_image.CGImageForProposedRect_context_hints_(None, None, None)
                    if cgimg and cgimg[0]:
                        handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(cgimg[0], None)
                        req = Vision.VNRecognizeTextRequest.alloc().init()
                        req.setRecognitionLevel_(1)
                        req.setUsesLanguageCorrection_(True)
                        req.setMinimumTextHeight_(0.008)
                        handler.performRequests_error_([req], None)
                        for r in req.results():
                            cand = r.topCandidates_(1)[0]
                            if cand.confidence() > 0.2:
                                bbox = r.boundingBox()
                                h_pos = "left" if bbox.origin.x < 0.33 else ("center" if bbox.origin.x < 0.66 else "right")
                                v_pos = "top" if bbox.origin.y > 0.66 else ("middle" if bbox.origin.y > 0.33 else "bottom")
                                all_texts.append({"text": cand.string(), "conf": cand.confidence(), "pos": f"{h_pos}-{v_pos}"})
            except Exception:
                pass
        
        if self.easyocr_reader:
            try:
                results = self.easyocr_reader.readtext(frame)
                h, w = frame.shape[:2]
                existing = {t["text"].lower() for t in all_texts}
                for (bbox, text, conf) in results:
                    if conf > 0.25 and len(text.strip()) > 1 and text.lower() not in existing:
                        cx = (bbox[0][0] + bbox[2][0]) / 2
                        cy = (bbox[0][1] + bbox[2][1]) / 2
                        h_pos = "left" if cx < w/3 else ("center" if cx < 2*w/3 else "right")
                        v_pos = "top" if cy < h/3 else ("middle" if cy < 2*h/3 else "bottom")
                        all_texts.append({"text": text, "conf": conf, "pos": f"{h_pos}-{v_pos}"})
            except Exception:
                pass
        
        if not all_texts:
            return ""
        
        all_texts.sort(key=lambda x: -x["conf"])
        lines = [f"OCR extracted {len(all_texts)} text regions:"]
        for t in all_texts:
            lines.append(f'  "{t["text"]}" ({t["conf"]:.0%}) at {t["pos"]}')
        return "\n".join(lines)
    
    def scan_barcodes(self, frame):
        """Detect barcodes using Apple Vision."""
        if not self.has_barcode:
            return ""
        try:
            import Vision, Cocoa
            _, jpeg = self.cv2.imencode('.jpg', frame, [self.cv2.IMWRITE_JPEG_QUALITY, 95])
            ns_data = Cocoa.NSData.dataWithBytes_length_(jpeg.tobytes(), len(jpeg.tobytes()))
            ns_image = Cocoa.NSImage.alloc().initWithData_(ns_data)
            if not ns_image:
                return ""
            cgimg = ns_image.CGImageForProposedRect_context_hints_(None, None, None)
            if not cgimg or not cgimg[0]:
                return ""
            handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(cgimg[0], None)
            req = Vision.VNDetectBarcodesRequest.alloc().init()
            handler.performRequests_error_([req], None)
            barcodes = []
            for r in req.results():
                data = r.payloadStringValue()
                if data:
                    barcodes.append(f"  - {data}")
            if barcodes:
                return "Barcodes detected:\n" + "\n".join(barcodes)
        except Exception:
            pass
        return ""
    
    def ask_gemini(self, image_bytes, question, yoloe_summary="", ocr_text="", 
                   barcode_text="", shopping_list=None, history=None, user_profile=None):
        """Send everything to Gemini."""
        from google import genai
        from google.genai import types
        
        client = genai.Client(api_key=GEMINI_API_KEY)
        
        prompt = SYSTEM_PROMPT
        if yoloe_summary:
            prompt += f"\n\n--- YOLOE Data ---\n{yoloe_summary}\n---"
        if ocr_text:
            prompt += f"\n\n--- OCR Text ---\n{ocr_text}\n---"
        if barcode_text:
            prompt += f"\n\n--- Barcodes ---\n{barcode_text}\n---"
        if shopping_list:
            prompt += f"\n\n--- Shopping List ---\n" + "\n".join(f"  - {i}" for i in shopping_list) + "\n---"
        if history:
            prompt += "\n\n--- Conversation ---\n" + "\n".join(
                f"{'User' if h['role']=='user' else 'You'}: {h['text']}" for h in history[-8:]
            ) + "\n---"
        if user_profile:
            profile_parts = []
            if user_profile.get('allergies'):
                profile_parts.append(f"ALLERGIES: {', '.join(user_profile['allergies'])}")
            if user_profile.get('dietary'):
                profile_parts.append(f"DIETARY RESTRICTIONS: {', '.join(user_profile['dietary'])}")
            if user_profile.get('budget_limit'):
                profile_parts.append(f"MAX BUDGET PER ITEM: ${user_profile['budget_limit']}")
            if user_profile.get('notes'):
                profile_parts.append(f"OTHER PREFERENCES: {user_profile['notes']}")
            if profile_parts:
                prompt += "\n\n--- USER PROFILE (use this for every recommendation) ---\n" + "\n".join(profile_parts) + "\n---"
        prompt += f"\n\nUser's question: {question}"
        
        models = ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"]
        for model in models:
            try:
                t = time.time()
                resp = client.models.generate_content(
                    model=model,
                    contents=[prompt, types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg")]
                )
                elapsed = (time.time() - t) * 1000
                return resp.text, elapsed, model
            except Exception as e:
                if "429" in str(e) or "quota" in str(e).lower():
                    continue
                raise
        raise Exception("All models quota-exhausted")

# Global AI engine
ai = AIEngine()

# Session storage (simple in-memory for hackathon)
sessions = {}


# ── OpenFoodFacts Barcode Lookup ─────────────────────────
def lookup_barcode(barcode):
    """Look up a barcode on OpenFoodFacts. Returns dict or None."""
    barcode = barcode.strip().replace(" ", "")
    if not barcode or len(barcode) < 8:
        return None
    try:
        url = f"https://world.openfoodfacts.org/api/v2/product/{barcode}.json?fields=product_name,brands,allergens_tags,traces_tags,nutriscore_grade,nova_group,ingredients_text,nutriments,nutrient_levels"
        req = urllib.request.Request(url, headers={"User-Agent": "ShelfSight/1.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode())
            if data.get("status") != 1:
                return None
            p = data["product"]
            result = {
                "barcode": barcode,
                "name": p.get("product_name", "Unknown"),
                "brand": p.get("brands", "Unknown"),
                "nutriscore": p.get("nutriscore_grade", "?").upper(),
                "nova": p.get("nova_group", "?"),
                "allergens": [a.replace("en:", "") for a in p.get("allergens_tags", [])],
                "traces": [t.replace("en:", "") for t in p.get("traces_tags", [])],
                "ingredients": p.get("ingredients_text", "")[:500],
                "nutrient_levels": p.get("nutrient_levels", {}),
            }
            nm = p.get("nutriments", {})
            result["nutrition_per_100g"] = {
                "energy_kcal": round(nm.get("energy-kcal_100g", 0)),
                "fat": round(nm.get("fat_100g", 0), 1),
                "saturated_fat": round(nm.get("saturated-fat_100g", 0), 1),
                "sugars": round(nm.get("sugars_100g", 0), 1),
                "salt": round(nm.get("salt_100g", 0), 2),
                "protein": round(nm.get("proteins_100g", 0), 1),
            }
            return result
    except Exception as e:
        print(f"  ⚠️ OpenFoodFacts lookup failed for {barcode}: {e}")
        return None


# ── API Routes ──────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/api/analyze", methods=["POST"])
def analyze():
    """Receive a photo + question from the iPhone, run the full pipeline."""
    ai.load()  # Lazy load on first request
    
    data = request.json
    image_b64 = data.get("image", "")
    question = data.get("question", "What do you see?")
    session_id = data.get("session_id", "default")
    shopping_list = data.get("shopping_list", [])
    user_profile = data.get("user_profile", {})
    
    # Decode image
    if "," in image_b64:
        image_b64 = image_b64.split(",")[1]
    image_bytes = base64.b64decode(image_b64)
    
    # Convert to OpenCV frame
    nparr = ai.np.frombuffer(image_bytes, ai.np.uint8)
    frame = ai.cv2.imdecode(nparr, ai.cv2.IMREAD_COLOR)
    
    if frame is None:
        return jsonify({"error": "Invalid image"}), 400
    
    # Get/create session
    if session_id not in sessions:
        sessions[session_id] = {"history": [], "last_analysis": None}
    session = sessions[session_id]
    
    # Run analysis pipeline
    t_total = time.time()
    
    # YOLOE detection
    detections, yoloe_ms = ai.detect_objects(frame)
    yoloe_summary = ai.summarize_detections(detections)
    
    # OCR
    ocr_text = ai.extract_text(frame)
    
    # Barcodes + OpenFoodFacts lookup
    barcode_text = ai.scan_barcodes(frame)
    off_data = []
    if barcode_text:
        # Extract barcode numbers from the text
        import re
        codes = re.findall(r'\d{8,13}', barcode_text)
        for code in codes:
            product = lookup_barcode(code)
            if product:
                off_data.append(product)
                print(f"  📦 OpenFoodFacts: {product['name']} ({product['brand']}) - Nutri-Score {product['nutriscore']}")
    
    # Handle scan command
    actual_question = question
    if question.lower().strip() in ["scan", "what do you see", "describe", "scan shelf"]:
        actual_question = "List EVERY product visible. For each: name, brand, price, position. Highlight any on special."
    
    # Build barcode context for Gemini
    barcode_context = barcode_text or ""
    if off_data:
        barcode_context += "\n\n--- VERIFIED PRODUCT DATA (from OpenFoodFacts database) ---"
        for p in off_data:
            barcode_context += f"\nProduct: {p['name']} by {p['brand']}"
            barcode_context += f"\n  Nutri-Score: {p['nutriscore']}, NOVA group: {p['nova']}"
            if p['allergens']:
                barcode_context += f"\n  ⚠️ ALLERGENS: {', '.join(p['allergens'])}"
            if p['traces']:
                barcode_context += f"\n  May contain: {', '.join(p['traces'])}"
            n = p['nutrition_per_100g']
            barcode_context += f"\n  Per 100g: {n['energy_kcal']}kcal, fat {n['fat']}g, sugar {n['sugars']}g, salt {n['salt']}g, protein {n['protein']}g"
            levels = p.get('nutrient_levels', {})
            if levels:
                barcode_context += f"\n  Levels: " + ", ".join(f"{k}={v}" for k,v in levels.items())
        barcode_context += "\n---"
    
    # Ask Gemini
    # Re-encode as JPEG for Gemini
    _, jpeg = ai.cv2.imencode('.jpg', frame, [ai.cv2.IMWRITE_JPEG_QUALITY, 95])
    
    response_text, gemini_ms, model = ai.ask_gemini(
        jpeg.tobytes(), actual_question, yoloe_summary, ocr_text,
        barcode_context, shopping_list, session["history"], user_profile
    )
    
    total_ms = (time.time() - t_total) * 1000
    
    # Save to history
    session["history"].append({"role": "user", "text": question})
    session["history"].append({"role": "assistant", "text": response_text})
    if len(session["history"]) > 12:
        session["history"] = session["history"][-12:]
    
    print(f"  🤖 [{model}, {gemini_ms:.0f}ms, total {total_ms:.0f}ms]: {response_text[:100]}...")
    
    return jsonify({
        "response": response_text,
        "detections": len(detections),
        "ocr_count": ocr_text.count('"') // 2 if ocr_text else 0,
        "barcodes": barcode_text if barcode_text else None,
        "barcode_products": off_data if off_data else None,
        "model": model,
        "time_ms": int(total_ms),
    })


@app.route("/api/clear", methods=["POST"])
def clear_session():
    data = request.json or {}
    session_id = data.get("session_id", "default")
    if session_id in sessions:
        sessions[session_id] = {"history": [], "last_analysis": None}
    return jsonify({"status": "cleared"})


@app.route("/api/barcode", methods=["POST"])
def barcode_lookup():
    """Scan a barcode image and look up the product on OpenFoodFacts."""
    ai.load()
    
    data = request.json
    image_b64 = data.get("image", "")
    user_profile = data.get("user_profile", {})
    
    if "," in image_b64:
        image_b64 = image_b64.split(",")[1]
    image_bytes = base64.b64decode(image_b64)
    
    nparr = ai.np.frombuffer(image_bytes, ai.np.uint8)
    frame = ai.cv2.imdecode(nparr, ai.cv2.IMREAD_COLOR)
    
    if frame is None:
        return jsonify({"error": "Invalid image"}), 400
    
    # Scan for barcodes
    barcode_text = ai.scan_barcodes(frame)
    if not barcode_text:
        return jsonify({"error": "No barcode found", "suggestion": "Try holding the barcode closer to the camera."})
    
    # Extract codes
    import re
    codes = re.findall(r'\d{8,13}', barcode_text)
    if not codes:
        return jsonify({"error": "No valid barcode detected."})
    
    # Look up each barcode
    products = []
    for code in codes:
        product = lookup_barcode(code)
        if product:
            # Cross-reference with user allergies
            user_allergens = []
            if user_profile.get("allergies"):
                user_allergens = [a.lower() for a in user_profile["allergies"]]
            if user_profile.get("dietary"):
                for d in user_profile["dietary"]:
                    if "free" in d:
                        user_allergens.append(d.replace("-free", ""))
            
            # Check for matches
            warnings_list = []
            all_allergens = product["allergens"] + product["traces"]
            for pa in all_allergens:
                for ua in user_allergens:
                    if ua in pa.lower():
                        warnings_list.append(pa)
            product["user_warnings"] = list(set(warnings_list))
            products.append(product)
            print(f"  📦 Barcode {code}: {product['name']} ({product['brand']})")
    
    if not products:
        return jsonify({"error": "Barcode scanned but product not found in database.", "barcode": codes[0]})
    
    return jsonify({"products": products})

@app.route("/api/receipt", methods=["POST"])
def scan_receipt():
    """Scan a receipt photo, extract items and prices, return structured data."""
    ai.load()
    
    from google import genai
    from google.genai import types
    
    data = request.json
    image_b64 = data.get("image", "")
    shopping_list = data.get("shopping_list", [])
    
    if "," in image_b64:
        image_b64 = image_b64.split(",")[1]
    image_bytes = base64.b64decode(image_b64)
    
    receipt_prompt = """You are reading a grocery store receipt. Extract ALL items and prices.

Return ONLY valid JSON in this exact format (no markdown, no code fences):
{
  "store": "Store name if visible",
  "items": [
    {"name": "Item name", "price": 3.50, "qty": 1},
    {"name": "Another item", "price": 2.99, "qty": 2}
  ],
  "subtotal": 12.49,
  "total": 12.49,
  "date": "2024-01-15 if visible"
}

Rules:
- Include EVERY line item with a price
- Use number format for prices (not strings)
- qty defaults to 1 if not shown
- Include discounts as negative prices: {"name": "DISCOUNT -Milk", "price": -0.50, "qty": 1}
- If you can't read the receipt clearly, return: {"error": "Could not read receipt clearly"}
"""
    
    if shopping_list:
        receipt_prompt += f"\n\nAlso check: the user's shopping list is: {', '.join(shopping_list)}. Note which shopping list items appear on the receipt and which are missing."
    
    client = genai.Client(api_key=GEMINI_API_KEY)
    models = ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"]
    
    for model in models:
        try:
            t = time.time()
            resp = client.models.generate_content(
                model=model,
                contents=[receipt_prompt, types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg")]
            )
            elapsed = (time.time() - t) * 1000
            
            # Parse JSON from response
            text = resp.text.strip()
            # Remove markdown code fences if present
            if text.startswith("```"):
                text = text.split("\n", 1)[1]
                if text.endswith("```"):
                    text = text[:-3]
                elif "```" in text:
                    text = text[:text.rfind("```")]
            text = text.strip()
            
            try:
                receipt_data = json.loads(text)
            except json.JSONDecodeError:
                return jsonify({"error": "Could not parse receipt data", "raw": text[:200]})
            
            if "error" in receipt_data:
                return jsonify({"error": receipt_data["error"]})
            
            # Calculate totals
            items = receipt_data.get("items", [])
            calculated_total = sum(i.get("price", 0) * i.get("qty", 1) for i in items)
            receipt_data["calculated_total"] = round(calculated_total, 2)
            
            # Check for overcharges
            stated_total = receipt_data.get("total")
            if stated_total and abs(calculated_total - stated_total) > 0.02:
                receipt_data["total_mismatch"] = True
                receipt_data["mismatch_amount"] = round(calculated_total - stated_total, 2)
            
            # Cross-reference with shopping list
            if shopping_list:
                item_names_lower = " ".join(i.get("name", "").lower() for i in items)
                found = [s for s in shopping_list if s.lower() in item_names_lower]
                missing = [s for s in shopping_list if s.lower() not in item_names_lower]
                receipt_data["shopping_list_found"] = found
                receipt_data["shopping_list_missing"] = missing
            
            receipt_data["model"] = model
            receipt_data["time_ms"] = int(elapsed)
            
            print(f"  🧾 Receipt: {len(items)} items, total ${calculated_total:.2f} [{model}, {elapsed:.0f}ms]")
            
            return jsonify(receipt_data)
            
        except Exception as e:
            if "429" in str(e) or "quota" in str(e).lower():
                continue
            return jsonify({"error": f"AI error: {str(e)}"})
    
    return jsonify({"error": "All AI models quota-exhausted. Try again later."})


# ── Serve static files ──────────────────────────────────
@app.route("/static/<path:path>")
def serve_static(path):
    return send_from_directory("static", path)


if __name__ == "__main__":
    print("=" * 60)
    print("  🦯 ShelfSight Web — AI Grocery Assistant")
    print("=" * 60)
    
    # Get local IP for iPhone access
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        local_ip = s.getsockname()[0]
        s.close()
    except Exception:
        local_ip = socket.gethostbyname(socket.gethostname())
    
    # Check for SSL certs
    import ssl
    PORT = 5003
    cert_file = os.path.join(os.path.dirname(__file__), "cert.pem")
    key_file = os.path.join(os.path.dirname(__file__), "key.pem")
    
    has_ssl = os.path.exists(cert_file) and os.path.exists(key_file)
    
    if has_ssl:
        print(f"\n  📱 Open on your iPhone (HTTPS):")
        print(f"     https://{local_ip}:{PORT}")
        print(f"\n  ⚠️  Your phone will show a security warning.")
        print(f"     Tap 'Advanced' → 'Proceed' to continue.\n")
        
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(cert_file, key_file)
        
        print(f"  💻 Or on this Mac:")
        print(f"     https://localhost:{PORT}")
    else:
        print(f"\n  ⚠️  No SSL certs found. Camera won't work on iPhone.")
        print(f"  Run: openssl req -x509 -newkey rsa:2048 -keyout key.pem -out cert.pem -days 365 -nodes -subj '/CN=ShelfSight'")
        print(f"\n  💻 Testing on Mac only:")
        print(f"     http://localhost:{PORT}")
        ctx = None
    
    print(f"\n  Models will load on first photo capture.\n")
    
    app.run(host="0.0.0.0", port=PORT, debug=False, ssl_context=ctx)
