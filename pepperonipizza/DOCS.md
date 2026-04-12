# pepperonipizza – Documentation

## Architecture Overview

The app uses **YOLO** (via the `yolo-ios-app` Swift package) for real-time object detection/segmentation on the camera feed. The main UI is in SwiftUI (`ContentView.swift`), while the YOLO library is UIKit-based.

### Key Files

| File | Purpose |
|------|---------|
| `ContentView.swift` | Main UI: prompt screen → detection screen with "Take Picture" |
| `YOLOCamera.swift` | SwiftUI wrapper around `YOLOView` (modified to add `YOLOCameraController`) |
| `YOLOView.swift` | UIKit view handling camera, inference, and rendering |
| `YOLOResult.swift` | Data structures: `Box`, `Masks`, `Probs`, etc. |

---

## "Take Picture" Feature

### Flow

1. User taps **Take Picture** on the detection screen.
2. The camera feed pauses (`YOLOCameraController.pause()`).
3. The last `YOLOResult` is frozen (captured from `onDetection` callback).
4. A high-res photo is captured from the camera (`capturePhoto`).
5. Each bounding box from the frozen `YOLOResult` is cropped from the photo into a `UIImage`.
6. The cropped images are stored in `[CroppedDetection]` and displayed in a review sheet.
7. User can tap **Resume** to go back to live detection.

### Data Structures

```swift
/// One cropped region, ready for OCR.
struct CroppedDetection: Identifiable {
    let id: UUID
    let label: String          // YOLO class name (e.g. "person")
    let confidence: Float      // 0.0–1.0
    let image: UIImage         // Cropped sub-image
    let normalizedBox: CGRect  // Original xywhn from YOLO
}
```

### Key Function

```swift
func extractBoundingBoxImages(from photo: UIImage, result: YOLOResult) -> [CroppedDetection]
```

Takes the full camera photo and the YOLO result, returns an array of cropped images.

---

### PipelineManager and Orchestration

The entire process—pausing the camera, capturing the high-res photo, cropping bounding boxes, running OCR, and querying the Bonsai model—is encapsulated in `PipelineManager.swift`.

```swift
@StateObject var pipelineManager = PipelineManager()
```

When the user taps "Take Picture":
1. `pipelineManager.takePictureAndProcess()` halts YOLO.
2. `cameraController.capturePhoto` grabs the main camera frame.
3. Box coordinates crop out sub-images from the full photo.
4. Each crop is passed to `recognizeText` (Apple Vision) concurrently.
5. OCR completions are joined and formatted.
6. The compiled string is fed into `ChatSession` (MLXLLM) using the local `Bonsai-1.7B-mlx-1bit` model to correct grammar and extract insight.

### Option A: Apple Vision Framework (Currently Integrated)

We are currently using `VNRecognizeTextRequest` from Apple's Vision framework via the `PipelineManager`. This is a built-in, fast, on-device OCR solution.

```swift
import Vision

func recognizeText(in image: UIImage, completion: @escaping (String?) -> Void) {
    guard let cgImage = image.cgImage else {
        completion(nil)
        return
    }

    let request = VNRecognizeTextRequest { request, error in
        guard let observations = request.results as? [VNRecognizedTextObservation] else {
            completion(nil)
            return
        }
        let text = observations
            .compactMap { $0.topCandidates(1).first?.string }
            .joined(separator: "\n")
        completion(text.isEmpty ? nil : text)
    }
    request.recognitionLevel = .accurate  // or .fast
    request.usesLanguageCorrection = true

    let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
    DispatchQueue.global(qos: .userInitiated).async {
        try? handler.perform([request])
    }
}
```

#### Integration point

In `ContentView.swift`, after `extractBoundingBoxImages()` returns, iterate and OCR each crop:

```swift
for crop in crops {
    recognizeText(in: crop.image) { text in
        // Store text alongside the CroppedDetection
        // e.g. add a `var recognizedText: String?` field to CroppedDetection
        print("[\(crop.label)] OCR: \(text ?? "no text")")
    }
}
```

### Option B: CoreML OCR Model

If you need a custom OCR model (e.g. for specific scripts, handwriting, etc.):

1. Export an OCR model to CoreML format (`.mlpackage` or `.mlmodel`).
2. Add it to the Xcode project (same as the YOLO model).
3. Load it with `VNCoreMLModel` and use `VNCoreMLRequest` instead of `VNRecognizeTextRequest`.

```swift
guard let mlModel = try? MyOCRModel(configuration: .init()).model,
      let vnModel = try? VNCoreMLModel(for: mlModel) else { return }

let request = VNCoreMLRequest(model: vnModel) { request, error in
    // Parse results based on your model's output
}
```

### Option C: Cloud OCR API

For maximum accuracy with complex scenes, call a cloud API:

```swift
func ocrViaAPI(image: UIImage) async throws -> String {
    guard let imageData = image.jpegData(compressionQuality: 0.8) else {
        throw NSError(domain: "OCR", code: -1)
    }
    let base64 = imageData.base64EncodedString()
    // POST to your OCR endpoint with the base64 image
    // Return the recognized text
}
```

### Recommended Next Steps for Custom Models

Currently `PipelineManager.swift` uses Apple's Vision framework (Option A) to perform raw OCR, and handles the `Bonsai-1.7B-mlx-1bit` evaluation for correction locally via Swift bindings to MLX. If you need a more advanced implementation:
1. **Choose an advanced OCR approach** like a custom CoreML model (Option B) or a Cloud API (Option C) if Vision isn't sufficient for complex scenes.
2. **Swap the parsing implementation** within `recognizeText()` inside `PipelineManager.swift`.
3. **Display Formatted Output**: Bind `pipelineManager.formattedOCRResult` to a user-facing view component.

---

## YOLOCameraController

Added in `YOLOCamera.swift` to bridge SwiftUI ↔ UIKit control:

```swift
@MainActor
public class YOLOCameraController: ObservableObject {
    func pause()
    func resume()
    func capturePhoto(completion: @escaping (UIImage?) -> Void)
}
```

Pass it to `YOLOCamera(... controller: myController)` and use it from SwiftUI to control the camera programmatically. The controller is backward-compatible — existing code that doesn't pass a controller is unaffected.