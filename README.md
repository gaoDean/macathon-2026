# 🦯 ShelfSight — AI Grocery Assistant for the Visually Impaired

> **Macathon 2026** — Making grocery shopping accessible through multimodal AI

ShelfSight is a voice-interactive AI assistant that helps visually impaired people navigate grocery stores. Point your phone at a shelf, ask a question, and get instant spoken answers about products, prices, and locations.

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🎤 **Voice interaction** | Natural speech input/output — no screen needed |
| 📱 **iPhone camera** | Uses Continuity Camera to stream your iPhone camera to Mac |
| 🤖 **Multimodal AI** | Gemini 2.5 Flash for understanding images + natural language |
| 🔍 **Object detection** | YOLOE detects products and estimates distances |
| 📝 **Dual OCR** | Apple Vision + EasyOCR for reading prices and labels |
| 📊 **Barcode scanning** | Apple Vision barcode detection for product lookup |
| 🛒 **Shopping list** | Say "find milk" to track items you're looking for |
| 💬 **Conversation memory** | Handles follow-ups like "tell me more about that one" |
| 📏 **Distance estimation** | Measure-app-style distance feedback using object sizes |

## 🏗️ Architecture

```
iPhone Camera ──► OpenCV ──► Frame
                               │
                    ┌──────────┼──────────┐
                    ▼          ▼          ▼
                 YOLOE      OCR      Barcode
               Detection   (Apple    Scanner
              + Distance   Vision    (Apple
               Estimate   + Easy)    Vision)
                    │          │          │
                    └──────────┼──────────┘
                               ▼
                    Gemini 2.5 Flash
                  (Image + All Data +
                   Memory + Shopping List)
                               │
                               ▼
                        macOS TTS ──► Speaker
```

## 🚀 Quick Start

```bash
# 1. Clone
git clone https://github.com/gaoDean/macathon-2026.git
cd macathon-2026

# 2. Setup
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 3. Configure API key
echo "GEMINI_API_KEY=your_key_here" > .env

# 4. Run with iPhone camera (auto-detects)
python shelfsight.py

# Or with a specific camera
python shelfsight.py --camera=1

# Or with a static image
python shelfsight.py "path/to/image.jpg"
```

## 🎤 Voice Commands

| Say... | Action |
|--------|--------|
| Any question | "What's the cheapest?", "Any gluten-free options?" |
| "scan" / "what do you see" | Full shelf inventory scan |
| "find milk" / "looking for eggs" | Add to shopping list |
| "remove milk" | Remove from list |
| "clear list" | Empty shopping list |
| "tell me more" / "that one" | Follow-up using conversation memory |
| "new" / "reset" | Clear memory and list |
| "end" / "quit" | Exit |

## ⌨️ Keyboard Shortcuts

| Key | Action |
|-----|--------|
| `SPACE` | Type a question instead of speaking |
| `Q` | Quit |

## 🛠️ Tech Stack

- **AI Vision**: Google Gemini 2.5 Flash (multimodal reasoning)
- **Object Detection**: YOLOE (Ultralytics)
- **OCR**: Apple Vision Framework + EasyOCR
- **Barcode**: Apple Vision VNDetectBarcodesRequest
- **Voice**: SpeechRecognition + macOS `say` TTS
- **Camera**: OpenCV + AVFoundation (Continuity Camera)
- **Distance**: Pinhole camera model with known product sizes

## 📁 Project Structure

```
macathon-2026/
├── shelfsight.py      # Main application
├── requirements.txt   # Python dependencies
├── .env              # API key (gitignored)
├── .gitignore        # Excludes .env, models, etc.
└── README.md         # This file
```

## 🎯 Use Case

A visually impaired shopper walks into a grocery store with their iPhone:

1. **Navigate**: "Is there anyone in front of me?" → Distance alerts
2. **Find**: "Find milk" → Added to shopping list, scans shelves
3. **Compare**: "What's the cheapest cereal?" → Reads prices, gives location
4. **Read**: "What are the ingredients?" → OCR reads fine print
5. **Remember**: "Tell me more about that one" → Uses conversation context

## 👥 Team

Built at **Macathon 2026** by Team ShelfSight.

## 📄 License

MIT
