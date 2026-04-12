"""
ShelfSight Web App — Mobile-first AI grocery assistant.
Deployable on any platform (no macOS dependencies).
"""
import os, sys, time, json, base64, warnings
import threading
import urllib.request, urllib.error

warnings.filterwarnings("ignore")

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
- Shopping list (items being searched for)
- User profile (allergies, dietary restrictions, budget limit)
- Conversation history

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


# ── Gemini Vision Engine ────────────────────────────────
def ask_gemini(image_bytes, question, shopping_list=None, history=None, 
               user_profile=None, extra_context=""):
    """Send image + question to Gemini Vision."""
    from google import genai
    from google.genai import types
    
    client = genai.Client(api_key=GEMINI_API_KEY)
    
    prompt = SYSTEM_PROMPT
    if extra_context:
        prompt += f"\n\n{extra_context}"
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


# Session storage (simple in-memory)
sessions = {}


# ── API Routes ──────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/api/analyze", methods=["POST"])
def analyze():
    """Receive a photo + question, send to Gemini Vision."""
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
    
    # Get/create session
    if session_id not in sessions:
        sessions[session_id] = {"history": [], "last_analysis": None}
    session = sessions[session_id]
    
    # Handle scan command
    actual_question = question
    if question.lower().strip() in ["scan", "what do you see", "describe", "scan shelf"]:
        actual_question = "List EVERY product visible. For each: name, brand, price, position. Highlight any on special."
    
    # Ask Gemini (it handles OCR, object detection, everything)
    t_total = time.time()
    response_text, gemini_ms, model = ask_gemini(
        image_bytes, actual_question, shopping_list, session["history"], user_profile
    )
    total_ms = (time.time() - t_total) * 1000
    
    # Save to history
    session["history"].append({"role": "user", "text": question})
    session["history"].append({"role": "assistant", "text": response_text})
    if len(session["history"]) > 12:
        session["history"] = session["history"][-12:]
    
    print(f"  🤖 [{model}, {gemini_ms:.0f}ms]: {response_text[:100]}...")
    
    return jsonify({
        "response": response_text,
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
def barcode_lookup_endpoint():
    """Use Gemini to read barcode from image, then look up on OpenFoodFacts."""
    from google import genai
    from google.genai import types
    
    data = request.json
    image_b64 = data.get("image", "")
    user_profile = data.get("user_profile", {})
    
    if "," in image_b64:
        image_b64 = image_b64.split(",")[1]
    image_bytes = base64.b64decode(image_b64)
    
    # Use Gemini to read the barcode number
    client = genai.Client(api_key=GEMINI_API_KEY)
    try:
        resp = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=[
                "Read any barcode numbers visible in this image. Return ONLY the barcode digits, nothing else. If multiple barcodes, put each on a new line. If no barcode visible, return 'NONE'.",
                types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg")
            ]
        )
        barcode_text = resp.text.strip()
    except Exception as e:
        return jsonify({"error": f"Failed to read barcode: {str(e)}"})
    
    if not barcode_text or barcode_text.upper() == "NONE":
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
    """Scan a receipt photo, extract items and prices."""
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
    {"name": "Item name", "price": 3.50, "quantity": 1}
  ],
  "subtotal": 0.00,
  "total": 0.00,
  "savings": 0.00
}

Rules:
- Include EVERY item on the receipt
- Prices should be numbers (not strings)
- If quantity isn't shown, assume 1
- Include any discounts as negative prices
- "savings" = total discount amount if shown"""

    if shopping_list:
        receipt_prompt += f"\n\nAlso cross-reference with this shopping list and note which items were found: {', '.join(shopping_list)}"
    
    client = genai.Client(api_key=GEMINI_API_KEY)
    
    models = ["gemini-2.5-flash", "gemini-2.0-flash"]
    for model in models:
        try:
            resp = client.models.generate_content(
                model=model,
                contents=[receipt_prompt, types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg")]
            )
            text = resp.text.strip()
            # Clean markdown fences
            if text.startswith("```"):
                text = text.split("\n", 1)[1] if "\n" in text else text[3:]
                if text.endswith("```"):
                    text = text[:-3]
                text = text.strip()
            
            receipt_data = json.loads(text)
            
            # Cross-reference with shopping list
            if shopping_list:
                found = []
                missing = []
                receipt_items_lower = [item["name"].lower() for item in receipt_data.get("items", [])]
                for sl_item in shopping_list:
                    if any(sl_item.lower() in ri for ri in receipt_items_lower):
                        found.append(sl_item)
                    else:
                        missing.append(sl_item)
                receipt_data["shopping_list_found"] = found
                receipt_data["shopping_list_missing"] = missing
            
            print(f"  🧾 Receipt: {len(receipt_data.get('items', []))} items, total ${receipt_data.get('total', 0):.2f}")
            return jsonify(receipt_data)
        except json.JSONDecodeError:
            continue
        except Exception as e:
            if "429" in str(e) or "quota" in str(e).lower():
                continue
            return jsonify({"error": f"Failed to scan receipt: {str(e)}"})
    
    return jsonify({"error": "Could not parse receipt. Try a clearer photo."})


# ── Main ────────────────────────────────────────────────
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
    PORT = int(os.environ.get("PORT", 8443))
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
    
    print(f"\n  🚀 Ready to go!\n")
    
    app.run(host="0.0.0.0", port=PORT, debug=False, ssl_context=ctx)
