"""
🦯 ShelfSight — Grocery Shelf Assistant for Blind Users
Interactive mode: speak your question, get a spoken answer.
Say "end" or "terminate" to quit.
"""

import os
import sys
import time
import subprocess

# ── Config ──────────────────────────────────────────────
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "AIzaSyBF097qejIKdzDQj54zIDuTIXIdlbrf4pA")

SYSTEM_PROMPT = """You are a grocery shopping assistant for a blind person. 
The user is pointing their phone camera at a store shelf and asking you a question.

Your job:
1. Read ALL visible product names, brands, prices, sizes/weights from the image
2. Answer the user's specific question
3. Give SPATIAL directions: "left side", "right side", "top shelf", "bottom shelf", "middle"
4. Be brief and natural — this will be spoken aloud via text-to-speech
5. If you can see price tags, always mention prices
6. If the image is blurry or you can't read something, say so honestly

Keep responses under 3 sentences unless the user asks for detail.
Speak naturally, like a helpful friend shopping with them."""


def ask_gemini(image_path, question):
    """Send image + question to Gemini."""
    from google import genai
    from google.genai import types
    from PIL import Image
    import io
    
    client = genai.Client(api_key=GEMINI_API_KEY)
    
    img = Image.open(image_path)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    image_bytes = buf.getvalue()
    
    prompt = f"{SYSTEM_PROMPT}\n\nUser's question: {question}"
    
    models_to_try = [
        "gemini-2.5-flash-lite",
        "gemini-2.5-flash",
        "gemini-2.0-flash-lite",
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
            error_str = str(e)
            if "429" in error_str or "quota" in error_str.lower():
                print(f"  ⚠ {model_name} quota hit, trying next...")
                continue
            else:
                raise e
    
    raise Exception("All models quota-exhausted. Try again in a minute.")


def speak(text):
    """Speak text aloud using macOS 'say' command."""
    subprocess.run(["say", "-r", "190", text], check=True)


def listen():
    """Listen for voice input from microphone. Returns transcribed text."""
    import speech_recognition as sr
    
    recognizer = sr.Recognizer()
    
    with sr.Microphone() as source:
        # Adjust for ambient noise briefly
        recognizer.adjust_for_ambient_noise(source, duration=0.5)
        print("  🎤 Listening... (speak now)")
        
        try:
            audio = recognizer.listen(source, timeout=10, phrase_time_limit=15)
            print("  ⏳ Processing speech...")
            
            # Use Google's free speech recognition
            text = recognizer.recognize_google(audio)
            return text
            
        except sr.WaitTimeoutError:
            return None
        except sr.UnknownValueError:
            return None
        except sr.RequestError as e:
            print(f"  ⚠ Speech recognition error: {e}")
            return None


def main():
    print("=" * 60)
    print("  🦯 ShelfSight — Voice-Powered Grocery Assistant")
    print("=" * 60)
    
    # Get image path
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        image_path = "test_cereal_closeup.jpg"
        if not os.path.exists(image_path):
            image_path = "test_shelf.jpg"
    
    if not os.path.exists(image_path):
        print(f"  ❌ No image found. Usage: python shelfsight.py <image.jpg>")
        sys.exit(1)
    
    print(f"\n  📸 Looking at: {image_path}")
    print(f"  🎤 Ask me anything about what you see!")
    print(f"  💬 Say 'end' or 'terminate' to quit.")
    print(f"  ⌨️  Or type your question (press Enter)")
    
    # Announce ready
    speak("ShelfSight is ready. Ask me what you see on the shelf.")
    
    while True:
        print(f"\n  {'─' * 50}")
        
        # Try voice input first, fall back to typed input
        try:
            question = listen()
        except Exception:
            question = None
        
        if question is None:
            print("  ⚠ Didn't catch that. You can also type your question:")
            try:
                question = input("  ⌨️  > ").strip()
            except (EOFError, KeyboardInterrupt):
                break
        else:
            print(f"  🎤 You said: \"{question}\"")
        
        if not question:
            continue
        
        # Check for exit commands
        if question.lower().strip() in ["end", "terminate", "stop", "quit", "exit", "bye"]:
            speak("Goodbye! Happy shopping.")
            print("\n  👋 Goodbye!")
            break
        
        # Ask Gemini
        try:
            response, elapsed, model = ask_gemini(image_path, question)
            print(f"\n  🤖 [{model}, {elapsed:.0f}ms]:")
            
            # Print with word wrapping
            words = response.split()
            line = "  "
            for word in words:
                if len(line) + len(word) > 65:
                    print(line)
                    line = "  " + word
                else:
                    line += " " + word
            if line.strip():
                print(line)
            
            # Speak the response
            print(f"\n  🔊 Speaking...")
            speak(response)
            
        except Exception as e:
            error_msg = f"Sorry, I had a problem: {e}"
            print(f"\n  ❌ {error_msg}")
            speak("Sorry, I had a problem processing that. Please try again.")


if __name__ == "__main__":
    main()
