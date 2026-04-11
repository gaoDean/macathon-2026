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
The user is pointing their phone camera at a store shelf.

You are given:
1. The camera image
2. YOLOE object detection data (detected objects with positions and confidence)
3. Conversation history (previous questions and your answers)

Use BOTH the image AND the detection data to give the best answer.
The YOLOE data gives you precise positions (left/center/right, top/middle/bottom).
The image lets you read text, prices, and brand names.
Use conversation history to understand follow-up questions like "tell me more",
"what about that one?", "the one on the left", etc.

Rules:
- Be brief — 2-3 sentences max (spoken aloud via TTS)
- Give spatial directions: "left side", "top shelf", "third from the right"
- Always mention prices when visible
- If YOLOE found objects that help answer, reference them
- Speak naturally like a helpful friend"""

# YOLOE classes for grocery/navigation
SHELF_CLASSES = [
    "bottle", "box", "can", "bag", "package", "container",
    "person", "shopping cart", "basket", "shelf", "sign",
    "price tag", "product", "food", "snack", "cereal",
    "drink", "fruit", "vegetable",
]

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
    
    def draw(self, frame, detections):
        """Draw bounding boxes on frame."""
        for det in detections:
            x, y, w, h = int(det["x"] - det["w"]/2), int(det["y"] - det["h"]/2), int(det["w"]), int(det["h"])
            color = (0, 255, 100)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            label = f"{det['name']} {det['confidence']:.0%}"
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
            lines.append(f"  - {len(items)}x {name} ({avg_conf:.0%} avg conf) at: {', '.join(positions)}")
        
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
        "gemini-2.5-flash-lite",
        "gemini-2.5-flash",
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
    
    raise Exception("All models quota-exhausted.")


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


# ── Main ────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  🦯 ShelfSight v3 — YOLOE + Gemini + Memory")
    print("=" * 60)
    
    # Init conversation memory
    memory = ConversationMemory(max_turns=6)
    
    # Init YOLOE
    detector = YOLOEDetector()
    detector.load("shelf")
    
    # Image source
    static_image = None
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        static_image = sys.argv[1]
        static_frame = cv2.imread(static_image)
        h, w = static_frame.shape[:2]
        if w > 900:
            scale = 900 / w
            static_frame = cv2.resize(static_frame, (int(w * scale), int(h * scale)))
        print(f"  📸 Image: {static_image}")
    else:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("  ❌ Can't open camera.")
            sys.exit(1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        print("  📹 Camera opened")
    
    # Pre-run YOLOE on the frame
    print("  ⏳ Running YOLOE detection...")
    if static_image:
        frame_for_detect = static_frame.copy()
    else:
        _, frame_for_detect = cap.read()
    
    detections, yoloe_ms = detector.detect(frame_for_detect)
    yoloe_summary = detector.summarize(detections)
    print(f"  ✓ YOLOE: {len(detections)} objects in {yoloe_ms:.0f}ms")
    if detections:
        print(f"  {yoloe_summary}")
    
    print(f"\n  🎤 Ask me anything. Say 'end' to quit.")
    print(f"  💬 I remember our conversation — ask follow-up questions!")
    speak("ShelfSight is ready. I can see the shelf. Ask me anything.")
    
    while True:
        # Get current frame
        if static_image:
            current_frame = static_frame.copy()
        else:
            ret, current_frame = cap.read()
            if not ret:
                continue
            # Re-run YOLOE on new camera frame
            detections, _ = detector.detect(current_frame)
            yoloe_summary = detector.summarize(detections)
        
        # Draw YOLOE boxes + status
        display = detector.draw(current_frame.copy(), detections)
        display = draw_status(display, "LISTENING", "Speak now...", len(detections))
        cv2.imshow("ShelfSight", display)
        cv2.waitKey(1)
        
        # Chime to indicate listening
        chime()
        
        # Listen
        question = listen()
        
        if question is None:
            display = draw_status(current_frame.copy(), "READY", "Didn't catch that. Speak again or press SPACE to type.")
            cv2.imshow("ShelfSight", display)
            key = cv2.waitKey(2000) & 0xFF
            if key == ord('q'):
                break
            elif key == ord(' '):
                try:
                    question = input("  ⌨️  > ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if not question:
                    continue
            else:
                continue
        
        print(f"  🎤 \"{question}\"")
        
        if question.lower().strip() in ["end", "terminate", "stop", "quit", "exit", "bye"]:
            speak("Goodbye! Happy shopping.")
            break
        
        # Handle "new" or "reset" to clear memory
        if question.lower().strip() in ["new", "reset", "clear", "start over", "new shelf"]:
            memory.clear()
            speak("Got it, starting fresh. What do you see?")
            continue
        
        # Snap frame for Gemini
        if not static_image:
            _, current_frame = cap.read()
            detections, _ = detector.detect(current_frame)
            yoloe_summary = detector.summarize(detections)
        
        # Show THINKING state
        display = detector.draw(current_frame.copy(), detections)
        display = draw_status(display, "THINKING", f'"{question}"', len(detections))
        cv2.imshow("ShelfSight", display)
        cv2.waitKey(1)
        
        # Encode + send to Gemini with conversation memory
        _, jpeg = cv2.imencode('.jpg', current_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        
        try:
            response, elapsed, model = ask_gemini(jpeg.tobytes(), question, yoloe_summary, memory)
            print(f"  🤖 [{model}, {elapsed:.0f}ms]: {response[:120]}...")
            
            # Save to conversation memory
            memory.add("user", question)
            memory.add("assistant", response)
            
            display = draw_status(display, "SPEAKING", response[:70], len(detections))
            cv2.imshow("ShelfSight", display)
            cv2.waitKey(1)
            
            speak(response)
        except Exception as e:
            print(f"  ❌ {e}")
            speak("Sorry, something went wrong. Try again.")
    
    if not static_image:
        cap.release()
    cv2.destroyAllWindows()
    print("  👋 Goodbye!")


if __name__ == "__main__":
    main()
