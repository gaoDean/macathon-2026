# 🦯 ShelfSight

**AI-powered grocery assistant for blind & visually impaired shoppers.**

Point your camera at a shelf → speak your question → get a spoken answer.

## How It Works

```
Camera → YOLOE (object detection) → Gemini (reads text + reasons) → TTS (speaks answer)
```

1. **YOLOE** detects objects on the shelf and maps their positions
2. **Gemini** reads product names, prices, and labels from the image
3. **Speech Recognition** captures your voice question
4. **Text-to-Speech** speaks the answer back to you

## Quick Start

```bash
# 1. Clone and setup
git clone git@github.com:gaoDean/macathon-2026.git
cd macathon-2026
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 2. Add your Gemini API key (get one at https://aistudio.google.com/apikey)
echo "GEMINI_API_KEY=your_key_here" > .env

# 3. Run with live camera
python shelfsight.py

# Or run with a saved image
python shelfsight.py path/to/shelf_photo.jpg
```

## Usage

- **Speak** your question (e.g. "What's the cheapest cereal?")
- **Press SPACE** to type a question instead
- **Press Q** in the camera window to quit
- **Say "end"** to quit via voice

## Examples

| Question | Answer |
|----------|--------|
| "What products are on this shelf?" | Lists all visible products with positions |
| "What's the cheapest item?" | Identifies lowest price and its location |
| "Is there anything gluten free?" | Reads labels and identifies options |
| "Where's the Weet-Bix?" | Gives spatial directions (left/right/shelf position) |

## Tech Stack

- **YOLOE** — On-device object detection & segmentation (Ultralytics)
- **Gemini 2.5 Flash** — Multimodal AI for reading text and reasoning
- **OpenCV** — Camera capture and display
- **SpeechRecognition** — Voice input via Google Speech API
- **macOS `say`** — Text-to-speech output

## Requirements

- macOS (uses built-in `say` for TTS)
- Python 3.9+
- Microphone access
- Internet (for Gemini API + Google Speech)
- Gemini API key (free at [aistudio.google.com](https://aistudio.google.com/apikey))

## License

Built for [Macathon 2026](https://macathon.org).
