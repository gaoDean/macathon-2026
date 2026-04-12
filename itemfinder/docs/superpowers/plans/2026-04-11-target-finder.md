# Target Finder Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Refactor pepperonipizza into a high-performance "Proximity Feedback" target finder using YOLOE-seg and Core Haptics.

**Architecture:** Repurpose `PipelineManager` as a stateful target tracker, implement a dedicated `HapticManager` for continuous feedback, and update the SwiftUI HUD for real-time scanning.

**Tech Stack:** Swift, SwiftUI, CoreML, Core Haptics, YOLOE-seg.

---

### Task 1: Cleanup OCR and MLX LLM Code

**Files:**
- Modify: `pepperonipizza/PipelineManager.swift`
- Modify: `pepperonipizza/ContentView.swift`

- [ ] **Step 1: Remove OCR and MLX imports and properties**
Modify `PipelineManager.swift` to remove unnecessary imports and state.

```swift
// Remove these imports
// import MLX
// import MLXLLM
// ...

// Remove these properties
// @Published var croppedImages: [CroppedDetection] = []
// @Published var formattedOCRResult: String?
// @Published var isProcessingLLM = false
// private var modelContainer: ModelContainer?
// private var chatSession: ChatSession?
```

- [ ] **Step 2: Delete OCR and LLM methods**
Delete `loadModel`, `takePictureAndProcess`, `formatWithLLM`, `recognizeText`, and `extractBoundingBoxImages`.

- [ ] **Step 3: Update PipelineManager init**
Remove the `modelLoadingTask` from `init`.

- [ ] **Step 4: Cleanup ContentView and DetectionView**
Remove `showCroppedSheet`, `CroppedImagesView`, and all buttons in `DetectionView` footer.

- [ ] **Step 5: Commit**
```bash
git add pepperonipizza/PipelineManager.swift pepperonipizza/ContentView.swift
git commit -m "refactor: remove OCR and LLM components"
```

---

### Task 2: Implement HapticManager

**Files:**
- Create: `pepperonipizza/HapticManager.swift`

- [ ] **Step 1: Create HapticManager class**
Implement a basic `CHHapticEngine` wrapper.

```swift
import CoreHaptics
import Foundation

class HapticManager {
    private var engine: CHHapticEngine?
    private var continuousPlayer: CHHapticAdvancedPatternPlayer?

    init() {
        prepareEngine()
    }

    private func prepareEngine() {
        guard CHHapticEngine.capabilitiesForHardware().supportsHaptics else { return }
        do {
            engine = try CHHapticEngine()
            try engine?.start()
        } catch {
            print("Haptic Engine Error: \(error)")
        }
    }

    func startContinuousHaptic() {
        // Implementation for continuous buzz
    }

    func updateHaptic(intensity: Float, sharpness: Float) {
        // Dynamic update logic
    }

    func stop() {
        try? continuousPlayer?.stop(atTime: 0)
    }
}
```

- [ ] **Step 2: Implement continuous pattern**
Add the logic to create and start a continuous haptic pattern.

- [ ] **Step 3: Commit**
```bash
git add pepperonipizza/HapticManager.swift
git commit -m "feat: add HapticManager for continuous feedback"
```

---

### Task 4: Target Matching and EMA Filtering

**Files:**
- Modify: `pepperonipizza/PipelineManager.swift`

- [ ] **Step 1: Define FilteredDetection and state**
Add the new state to `PipelineManager`.

```swift
struct FilteredDetection {
    var box: CGRect
    var confidence: Float
    var label: String
}

@Published var targetLabel: String = ""
private var lastDetection: FilteredDetection?
private let alpha: CGFloat = 0.2
private let decayFactor: Float = 0.9 // Decays over frames
```

- [ ] **Step 2: Implement update loop**
Add a method `updateTarget(with result: YOLOResult)` that filters for `targetLabel` and applies EMA.

- [ ] **Step 3: Implement Magnitude calculation**
Calculate $M = Area * Centering^2 * Confidence$.

- [ ] **Step 4: Link to HapticManager**
Update `HapticManager` intensity in the update loop.

- [ ] **Step 5: Commit**
```bash
git add pepperonipizza/PipelineManager.swift
git commit -m "feat: implement target matching and EMA filtering"
```

---

### Task 5: UI Refinement and HUD

**Files:**
- Modify: `pepperonipizza/ContentView.swift`

- [ ] **Step 1: Add Crosshair Overlay**
Add a ZStack overlay to `DetectionView` with a crosshair.

- [ ] **Step 2: Update YOLOCamera for Target Highlighting**
Ensure `YOLOCamera` (or its underlying view) only highlights the `targetLabel`.

- [ ] **Step 3: Simplify Navigation**
Ensure `PromptView` passes the `targetLabel` correctly and `DetectionView` is clean.

- [ ] **Step 4: Final Verification**
Run the app and verify the proximity feedback loop.

- [ ] **Step 5: Commit**
```bash
git add pepperonipizza/ContentView.swift
git commit -m "ui: refine HUD with crosshair and simplified scan view"
```
