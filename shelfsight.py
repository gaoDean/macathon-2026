"""
🦯 ShelfSight v3 — Hybrid YOLOE + Gemini Grocery Assistant
YOLOE detects objects + positions → Gemini reads text + reasons → TTS speaks
Features: voice I/O, conversation memory, live camera, object detection.
Say "end" or "terminate" to quit.
"""

import os
import sys
import time
import subprocess
import warnings
import cv2
import numpy as np
from dotenv import load_dotenv

# Suppress noisy deprecation warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*NotOpenSSLWarning.*")

# ── Config ──────────────────────────────────────────────
load_dotenv()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

if not GEMINI_API_KEY or GEMINI_API_KEY == "YOUR_KEY_HERE":
    print("  ❌ No API key found! Edit .env file.")
    sys.exit(1)

SYSTEM_PROMPT = """You are a grocery shopping assistant for a blind person.
The user is pointing their camera at a store shelf and asking you a question.

IMPORTANT — Before answering, you MUST:
1. Carefully read EVERY price tag visible in the image. Price tags are usually yellow/white labels on the shelf edge below products. Read the dollar amount AND the cents.
2. Match each price tag to the product directly ABOVE it on the shelf.
3. Read brand names and product names from the packaging.
4. Note the position of each product (left/center/right, which shelf row).

You are also given:
- YOLOE object detection data (objects with grid positions)
- OCR text data (text extracted from the image by an OCR engine)
- Conversation history (previous Q&A for follow-up context)

Cross-reference the OCR text with what you can see in the image. The OCR data may contain price numbers and product names that are hard to read visually.

Rules:
- Be ACCURATE — double-check prices before stating them. If unsure, say so.
- Be brief — 2-3 sentences max (this is spoken aloud via TTS)
- Give spatial directions: "left side", "top shelf", "third from the right"
- Always mention prices when visible
- Speak naturally like a helpful friend
- If you're not confident about a price or product name, say 'I think' or 'it looks like'"""

# YOLOE classes for grocery/navigation
SHELF_CLASSES = [
    "bottle", "box", "can", "bag", "package", "container",
    "person", "shopping cart", "basket", "shelf", "sign",
    "price tag", "product", "food", "snack", "cereal",
    "drink", "fruit", "vegetable",
]

# Known product sizes in cm (width) for distance estimation
PRODUCT_SIZES_CM = {
    "bottle": 8, "box": 20, "can": 7, "bag": 25,
    "cereal": 20, "package": 15, "product": 15, "snack": 12,
    "person": 45, "shopping cart": 60, "shelf": 120, "sign": 30,
}

NAV_CLASSES = [
    "person", "shopping cart", "chair", "door", "stairs",
    "bench", "dog", "bicycle", "car", "obstacle",
    "table", "counter", "aisle", "sign", "exit",
]


# ── YOLOE Detection ────────────────────────────────────
class YOLOEDetector:
    def __init__(self):
        self.model = None
        self.loaded = False
    
    def load(self, mode="shelf"):
        """Load YOLOE model (lazy load on first use)."""
        if self.loaded:
            return
        
        print("  ⏳ Loading YOLOE model...")
        os.environ["YOLO_VERBOSE"] = "False"
        from ultralytics import YOLOE
        
        self.model = YOLOE("yoloe-26s-seg.pt")
        classes = SHELF_CLASSES if mode == "shelf" else NAV_CLASSES
        self.model.set_classes(classes)
        self.loaded = True
        print("  ✓ YOLOE loaded")
    
    def detect(self, frame, conf=0.2):
        """Run detection on a frame. Returns structured data."""
        if not self.loaded:
            return []
        
        t = time.time()
        results = self.model.predict(frame, verbose=False, conf=conf)
        elapsed = (time.time() - t) * 1000
        
        detections = []
        if results[0].boxes is not None:
            h, w = frame.shape[:2]
            for box in results[0].boxes:
                cls_id = int(box.cls[0])
                confidence = float(box.conf[0])
                name = results[0].names[cls_id]
                
                # Get position
                x, y, bw, bh = [float(v) for v in box.xywh[0]]
                
                # Horizontal position
                if x < w / 3:
                    h_pos = "left"
                elif x < 2 * w / 3:
                    h_pos = "center"
                else:
                    h_pos = "right"
                
                # Vertical position
                if y < h / 3:
                    v_pos = "top"
                elif y < 2 * h / 3:
                    v_pos = "middle"
                else:
                    v_pos = "bottom"
                
                # Relative size (proxy for distance/prominence)
                size_pct = (bw * bh) / (w * h) * 100
                
                detections.append({
                    "name": name,
                    "confidence": confidence,
                    "h_pos": h_pos,
                    "v_pos": v_pos,
                    "size_pct": size_pct,
                    "x": x, "y": y, "w": bw, "h": bh,
                })
        
        return detections, elapsed
    
    def estimate_distance(self, det, frame_width, fov_degrees=70):
        """Estimate distance to object using bounding box width and known object sizes.
        Uses pinhole camera model: distance = (real_width * focal_length) / pixel_width
        """
        real_width_cm = PRODUCT_SIZES_CM.get(det["name"], 15)  # default 15cm
        focal_length_px = frame_width / (2 * np.tan(np.radians(fov_degrees / 2)))
        
        if det["w"] > 0:
            distance_cm = (real_width_cm * focal_length_px) / det["w"]
            return distance_cm / 100  # return in meters
        return None
    
    def draw(self, frame, detections):
        """Draw bounding boxes + distance estimates on frame."""
        h_frame, w_frame = frame.shape[:2]
        for det in detections:
            x, y, w, h = int(det["x"] - det["w"]/2), int(det["y"] - det["h"]/2), int(det["w"]), int(det["h"])
            
            # Color by distance
            dist = self.estimate_distance(det, w_frame)
            if dist and dist < 0.5:
                color = (0, 0, 255)  # red = very close
            elif dist and dist < 1.5:
                color = (0, 200, 255)  # orange = medium
            else:
                color = (0, 255, 100)  # green = far
            
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            
            label = f"{det['name']} {det['confidence']:.0%}"
            if dist:
                label += f" ~{dist:.1f}m"
            cv2.putText(frame, label, (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        return frame
    
    def summarize(self, detections):
        """Create a text summary of detections for the LLM."""
        if not detections:
            return "YOLOE detected no specific objects."
        
        # Group by class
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
            # Include distance estimates
            dists = [d.get('distance_m') for d in items if d.get('distance_m')]
            dist_str = f", ~{sum(dists)/len(dists):.1f}m away" if dists else ""
            lines.append(f"  - {len(items)}x {name} ({avg_conf:.0%} avg conf) at: {', '.join(positions)}{dist_str}")
        
        return "\n".join(lines)


# ── OCR Pre-Processing ──────────────────────────────────
class OCRProcessor:
    """Extracts text from images. Uses Apple Vision (fast) + EasyOCR (thorough)."""
    def __init__(self):
        self.use_apple_vision = False
        self.easyocr_reader = None
    
    def load(self):
        # Try Apple Vision first (macOS native, much faster)
        try:
            import Vision
            import Cocoa
            self.use_apple_vision = True
            print("  ✓ OCR: Apple Vision framework loaded")
        except ImportError:
            pass
        
        # Also load EasyOCR as supplement
        try:
            import easyocr
            print("  ⏳ Loading EasyOCR engine...")
            self.easyocr_reader = easyocr.Reader(['en'], gpu=False, verbose=False)
            print("  ✓ OCR: EasyOCR loaded")
        except ImportError:
            if not self.use_apple_vision:
                print("  ⚠ No OCR engine available")
    
    def _apple_vision_ocr(self, frame):
        """Run Apple Vision text recognition on an OpenCV frame."""
        import Vision
        import Cocoa
        
        # Convert OpenCV frame (BGR numpy) to NSImage
        h, w = frame.shape[:2]
        _, jpeg_data = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        ns_data = Cocoa.NSData.dataWithBytes_length_(jpeg_data.tobytes(), len(jpeg_data.tobytes()))
        ns_image = Cocoa.NSImage.alloc().initWithData_(ns_data)
        
        if ns_image is None:
            return []
        
        cgimg = ns_image.CGImageForProposedRect_context_hints_(None, None, None)
        if cgimg is None or cgimg[0] is None:
            return []
        
        handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(cgimg[0], None)
        request = Vision.VNRecognizeTextRequest.alloc().init()
        request.setRecognitionLevel_(1)  # 1 = accurate
        request.setUsesLanguageCorrection_(True)
        request.setMinimumTextHeight_(0.008)  # Catch small price tags
        
        t = time.time()
        success, error = handler.performRequests_error_([request], None)
        elapsed = (time.time() - t) * 1000
        
        if not success:
            return []
        
        texts = []
        for r in request.results():
            candidate = r.topCandidates_(1)[0]
            text = candidate.string()
            conf = candidate.confidence()
            
            if conf > 0.2 and len(text.strip()) > 0:
                bbox = r.boundingBox()
                # Vision uses bottom-left origin, flip Y
                h_pos = "left" if bbox.origin.x < 0.33 else ("center" if bbox.origin.x < 0.66 else "right")
                v_pos = "top" if bbox.origin.y > 0.66 else ("middle" if bbox.origin.y > 0.33 else "bottom")
                
                texts.append({
                    "text": text, "conf": conf,
                    "position": f"{h_pos}-{v_pos}",
                    "source": "apple_vision"
                })
        
        return texts, elapsed
    
    def _easyocr_extract(self, frame):
        """Run EasyOCR text recognition."""
        if self.easyocr_reader is None:
            return [], 0
        
        t = time.time()
        results = self.easyocr_reader.readtext(frame)
        elapsed = (time.time() - t) * 1000
        
        texts = []
        h, w = frame.shape[:2]
        for (bbox, text, conf) in results:
            if conf > 0.25 and len(text.strip()) > 1:
                cx = (bbox[0][0] + bbox[2][0]) / 2
                cy = (bbox[0][1] + bbox[2][1]) / 2
                h_pos = "left" if cx < w/3 else ("center" if cx < 2*w/3 else "right")
                v_pos = "top" if cy < h/3 else ("middle" if cy < 2*h/3 else "bottom")
                texts.append({
                    "text": text, "conf": conf,
                    "position": f"{h_pos}-{v_pos}",
                    "source": "easyocr"
                })
        
        return texts, elapsed
    
    def extract(self, frame):
        """Extract text from frame using all available engines. Returns summary string."""
        all_texts = []
        total_ms = 0
        
        # Apple Vision (fast pass)
        if self.use_apple_vision:
            try:
                texts, ms = self._apple_vision_ocr(frame)
                all_texts.extend(texts)
                total_ms += ms
            except Exception:
                pass
        
        # EasyOCR (thorough pass — catches things Vision misses)
        if self.easyocr_reader is not None:
            texts, ms = self._easyocr_extract(frame)
            # Only add texts not already found by Vision
            existing = {t["text"].lower().strip() for t in all_texts}
            for t in texts:
                if t["text"].lower().strip() not in existing:
                    all_texts.append(t)
            total_ms += ms
        
        if not all_texts:
            return ""
        
        # Sort by confidence
        all_texts.sort(key=lambda x: -x["conf"])
        
        lines = [f"OCR extracted {len(all_texts)} text regions ({total_ms:.0f}ms):"]
        for t_item in all_texts:
            src = f" [{t_item['source']}]" if 'source' in t_item else ""
            lines.append(f"  \"{t_item['text']}\" ({t_item['conf']:.0%}) at {t_item['position']}{src}")
        
        return "\n".join(lines)


# ── Conversation Memory ─────────────────────────────────
class ConversationMemory:
    """Keeps track of previous Q&A so the LLM can handle follow-ups."""
    def __init__(self, max_turns=6):
        self.history = []  # list of {"role": "user"/"assistant", "text": ...}
        self.max_turns = max_turns
    
    def add(self, role, text):
        self.history.append({"role": role, "text": text})
        # Keep only recent turns to avoid token limits
        if len(self.history) > self.max_turns * 2:
            self.history = self.history[-self.max_turns * 2:]
    
    def format(self):
        if not self.history:
            return ""
        lines = ["\n--- Conversation History ---"]
        for turn in self.history:
            prefix = "User" if turn["role"] == "user" else "You"
            lines.append(f"{prefix}: {turn['text']}")
        lines.append("---")
        return "\n".join(lines)
    
    def clear(self):
        self.history = []


# ── Gemini API ──────────────────────────────────────────
def ask_gemini(image_bytes, question, yoloe_summary="", memory=None):
    """Send image + question + YOLOE data + conversation history to Gemini."""
    from google import genai
    from google.genai import types
    
    client = genai.Client(api_key=GEMINI_API_KEY)
    
    prompt = SYSTEM_PROMPT
    if yoloe_summary:
        prompt += f"\n\n--- YOLOE Detection Data ---\n{yoloe_summary}\n---"
    if memory:
        prompt += memory.format()
    prompt += f"\n\nUser's current question: {question}"
    
    models_to_try = [
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.0-flash",
        "gemini-2.0-flash-lite",
    ]
    
    for model_name in models_to_try:
        try:
            t = time.time()
            response = client.models.generate_content(
                model=model_name,
                contents=[
                    prompt,
                    types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                ],
            )
            elapsed = (time.time() - t) * 1000
            return response.text, elapsed, model_name
        except Exception as e:
            if "429" in str(e) or "quota" in str(e).lower():
                continue
            raise e
    
    raise Exception("All models quota-exhausted. Wait a minute and try again.")


def ask_gemini_with_ocr(image_bytes, question, yoloe_summary="", ocr_summary="", memory=None):
    """Enhanced version that includes OCR data."""
    from google import genai
    from google.genai import types
    
    client = genai.Client(api_key=GEMINI_API_KEY)
    
    prompt = SYSTEM_PROMPT
    if yoloe_summary:
        prompt += f"\n\n--- YOLOE Detection Data ---\n{yoloe_summary}\n---"
    if ocr_summary:
        prompt += f"\n\n--- OCR Text Data ---\n{ocr_summary}\n---"
    if memory:
        prompt += memory.format()
    prompt += f"\n\nUser's current question: {question}"
    
    models_to_try = [
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.0-flash",
    ]
    
    for model_name in models_to_try:
        try:
            t = time.time()
            response = client.models.generate_content(
                model=model_name,
                contents=[
                    prompt,
                    types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                ],
            )
            elapsed = (time.time() - t) * 1000
            return response.text, elapsed, model_name
        except Exception as e:
            if "429" in str(e) or "quota" in str(e).lower():
                continue
            raise e
    
    raise Exception("All models quota-exhausted. Wait a minute and try again.")


# ── Audio ───────────────────────────────────────────────
def speak(text):
    subprocess.run(["say", "-r", "190", text], check=True)


def chime():
    """Play a short chime to indicate listening started."""
    subprocess.Popen(["afplay", "/System/Library/Sounds/Tink.aiff"])


def listen():
    import speech_recognition as sr
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        recognizer.adjust_for_ambient_noise(source, duration=0.3)
        try:
            audio = recognizer.listen(source, timeout=8, phrase_time_limit=15)
            return recognizer.recognize_google(audio)
        except (sr.WaitTimeoutError, sr.UnknownValueError):
            return None
        except sr.RequestError:
            return None


# ── UI ──────────────────────────────────────────────────
def draw_status(frame, status, subtitle="", det_count=0):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    
    # Bottom bar
    cv2.rectangle(overlay, (0, h - 100), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    
    colors = {
        "READY": (0, 255, 100),
        "LISTENING": (0, 200, 255),
        "DETECTING": (255, 255, 0),
        "THINKING": (255, 200, 0),
        "SPEAKING": (255, 100, 255),
    }
    color = colors.get(status, (255, 255, 255))
    
    cv2.putText(frame, f"  {status}", (20, h - 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
    
    if det_count > 0:
        cv2.putText(frame, f"YOLOE: {det_count} objects", (w - 200, h - 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 255, 100), 1)
    
    if subtitle:
        if len(subtitle) > 70:
            subtitle = subtitle[:67] + "..."
        cv2.putText(frame, f"  {subtitle}", (20, h - 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    return frame


# ── Camera Selection ────────────────────────────────────
def select_camera():
    """Detect available cameras, prefer iPhone Continuity Camera."""
    try:
        import AVFoundation
        devices = AVFoundation.AVCaptureDevice.devicesWithMediaType_(
            AVFoundation.AVMediaTypeVideo
        )
        print(f"\n  📷 Found {len(devices)} cameras:")
        iphone_idx = None
        for i, d in enumerate(devices):
            name = d.localizedName()
            model = d.modelID()
            marker = ""
            if 'iphone' in name.lower() or 'iphone' in model.lower():
                iphone_idx = i
                marker = " ← iPhone"
            print(f"    [{i}] {name} ({model}){marker}")
        
        if iphone_idx is not None:
            print(f"\n  📱 Auto-selecting iPhone camera (device {iphone_idx})")
            return iphone_idx
        else:
            print(f"\n  💻 No iPhone found, using built-in camera (device 0)")
            print(f"  Tip: Connect your iPhone to use it as a camera (Continuity Camera)")
            return 0
    except Exception:
        return 0


# ── Main ────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  🦯 ShelfSight v4 — iPhone Camera + AI Vision")
    print("=" * 60)
    
    # Init conversation memory
    memory = ConversationMemory(max_turns=6)
    
    # Init YOLOE
    detector = YOLOEDetector()
    detector.load("shelf")
    
    # Init OCR
    ocr = OCRProcessor()
    ocr.load()
    
    # Parse args
    static_image = None
    camera_idx = None
    
    for arg in sys.argv[1:]:
        if arg.startswith("--camera="):
            camera_idx = int(arg.split("=")[1])
        elif os.path.exists(arg):
            static_image = arg
    
    # Image source
    if static_image:
        static_frame = cv2.imread(static_image)
        h, w = static_frame.shape[:2]
        if w > 900:
            scale = 900 / w
            static_frame = cv2.resize(static_frame, (int(w * scale), int(h * scale)))
        print(f"  📸 Image: {static_image}")
    else:
        # Select camera — prefer iPhone
        if camera_idx is None:
            camera_idx = select_camera()
        
        cap = cv2.VideoCapture(camera_idx)
        if not cap.isOpened():
            print(f"  ❌ Can't open camera {camera_idx}. Trying camera 0...")
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                print("  ❌ No camera available.")
                sys.exit(1)
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        # Reduce buffer so we always get the latest frame (reduces lag)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"  📹 Camera ready: {actual_w}x{actual_h}")
    
    # Get an initial frame (with retries for Continuity Camera startup)
    current_frame = None
    for _ in range(30):
        if static_image:
            current_frame = static_frame.copy()
            break
        ret, current_frame = cap.read()
        if ret and current_frame is not None:
            break
        time.sleep(0.1)
    
    if current_frame is None:
        print("  ❌ Could not get a frame from camera.")
        sys.exit(1)
    
    # Initial detection on first frame
    print("  ⏳ Running initial detection...")
    detections, yoloe_ms = detector.detect(current_frame)
    yoloe_summary = detector.summarize(detections)
    print(f"  ✓ YOLOE: {len(detections)} objects in {yoloe_ms:.0f}ms")
    
    ocr_summary = ""  # OCR runs on-demand per question, not upfront
    
    print(f"\n  🎤 Ask me anything. Say 'end' to quit.")
    print(f"  💬 I remember our conversation — ask follow-up questions!")
    speak("ShelfSight is ready. Point the camera and ask me anything.")
    
    # ── Threaded voice listener ──
    # Runs voice recognition in background so camera preview stays live
    import threading
    
    voice_result = {"text": None, "ready": True, "quit": False}
    voice_lock = threading.Lock()
    
    def voice_listener_thread():
        """Continuously listen for voice in background."""
        while not voice_result["quit"]:
            with voice_lock:
                if not voice_result["ready"]:
                    continue
            
            chime()
            text = listen()
            
            with voice_lock:
                voice_result["text"] = text
                voice_result["ready"] = False
    
    listener = threading.Thread(target=voice_listener_thread, daemon=True)
    listener.start()
    
    status = "LISTENING"
    subtitle = "Speak now..."
    det_count = 0
    
    while True:
        # ── Live camera preview (runs every frame, ~30fps) ──
        if static_image:
            current_frame = static_frame.copy()
        else:
            ret, current_frame = cap.read()
            if not ret or current_frame is None:
                continue
        
        display = draw_status(current_frame.copy(), status, subtitle, det_count)
        cv2.imshow("ShelfSight", display)
        key = cv2.waitKey(16) & 0xFF  # ~60fps
        
        if key == ord('q'):
            voice_result["quit"] = True
            break
        elif key == ord(' '):
            # Type mode
            status = "READY"
            subtitle = "Type your question in terminal..."
            display = draw_status(current_frame.copy(), status, subtitle, 0)
            cv2.imshow("ShelfSight", display)
            cv2.waitKey(1)
            try:
                question = input("  ⌨️  > ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if question:
                # Process typed question (same as voice)
                voice_result["text"] = question
                voice_result["ready"] = False
        
        # ── Check if voice listener got something ──
        question = None
        with voice_lock:
            if not voice_result["ready"] and voice_result["text"] is not None:
                question = voice_result["text"]
        
        if question is None:
            # Check if listener returned None (didn't catch speech)
            with voice_lock:
                if not voice_result["ready"] and voice_result["text"] is None:
                    # Reset listener to try again
                    voice_result["ready"] = True
            continue
        
        print(f"  🎤 \"{question}\"")
        
        # Check exit commands
        if question.lower().strip() in ["end", "terminate", "stop", "quit", "exit", "bye"]:
            speak("Goodbye! Happy shopping.")
            voice_result["quit"] = True
            break
        
        # Handle reset
        if question.lower().strip() in ["new", "reset", "clear", "start over", "new shelf"]:
            memory.clear()
            speak("Got it, starting fresh.")
            with voice_lock:
                voice_result["ready"] = True
                voice_result["text"] = None
            status = "LISTENING"
            subtitle = "Speak now..."
            continue
        
        # ── SNAPSHOT + ANALYZE ──
        status = "THINKING"
        subtitle = f'"{question}"'
        
        # Get freshest frame
        snapshot = current_frame
        if not static_image:
            for _ in range(5):
                ret, f = cap.read()
                if ret and f is not None:
                    snapshot = f
        
        # Run detection + OCR on snapshot
        print("  ⏳ Analyzing...")
        detections, _ = detector.detect(snapshot)
        yoloe_summary = detector.summarize(detections)
        ocr_summary = ocr.extract(snapshot)
        det_count = len(detections)
        
        # Show detection overlay
        display = detector.draw(snapshot.copy(), detections)
        display = draw_status(display, "THINKING", subtitle, det_count)
        cv2.imshow("ShelfSight", display)
        cv2.waitKey(1)
        
        # Send to Gemini
        _, jpeg = cv2.imencode('.jpg', snapshot, [cv2.IMWRITE_JPEG_QUALITY, 95])
        
        try:
            response, elapsed, model = ask_gemini_with_ocr(
                jpeg.tobytes(), question, yoloe_summary, ocr_summary, memory
            )
            print(f"  🤖 [{model}, {elapsed:.0f}ms]: {response[:120]}...")
            
            memory.add("user", question)
            memory.add("assistant", response)
            
            status = "SPEAKING"
            subtitle = response[:70]
            display = draw_status(snapshot.copy(), status, subtitle, det_count)
            cv2.imshow("ShelfSight", display)
            cv2.waitKey(1)
            
            speak(response)
        except Exception as e:
            print(f"  ❌ {e}")
            speak("Sorry, something went wrong. Try again.")
        
        # Reset for next question
        status = "LISTENING"
        subtitle = "Speak now..."
        det_count = 0
        with voice_lock:
            voice_result["ready"] = True
            voice_result["text"] = None
    
    voice_result["quit"] = True
    if not static_image:
        cap.release()
    cv2.destroyAllWindows()
    print("  👋 Goodbye!")


if __name__ == "__main__":
    main()
