# Fix Memory Spikes During Camera Movement Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Resolve memory usage spikes during camera movement by implementing a backpressure mechanism in the prediction pipeline and optimizing segmentation mask generation.

**Architecture:** 
1. **Backpressure:** Use the existing `isUpdating` flag on the `Predictor` to prevent new predictions from starting while a previous one is still being processed.
2. **Synchronous Post-Processing:** Make `Segmenter.processObservations` synchronous to ensure it blocks the `cameraQueue`, allowing `AVCaptureVideoDataOutput` to naturally drop late frames.
3. **Allocation Optimization:** Disable the generation of individual probability masks in `generateCombinedMaskImage` as they are unused, significantly reducing heap allocations.

**Tech Stack:** Swift, AVFoundation, Vision, Accelerate

---

### Task 1: Enable Backpressure in VideoCapture

**Files:**
- Modify: `yolo-ios-app/Sources/YOLO/VideoCapture.swift:181-203`

- [ ] **Step 1: Update `predictOnFrame` to check `predictor.isUpdating`**

```swift
  private func predictOnFrame(sampleBuffer: CMSampleBuffer) {
    guard let predictor = predictor else {
      if debugFrameCount % 60 == 0 {
        print("[DEBUG-VideoCapture] predictOnFrame: predictor is nil! (frame \(debugFrameCount))")
      }
      debugFrameCount += 1
      return
    }
    
    // Check if predictor is already busy
    if predictor.isUpdating {
      return
    }

    if currentBuffer == nil, let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) {
      currentBuffer = pixelBuffer
      // ... rest of the code ...
      predictor.predict(sampleBuffer: sampleBuffer, onResultsListener: self, onInferenceTime: self)
      currentBuffer = nil
    }
    // ...
  }
```

- [ ] **Step 2: Commit changes**

```bash
git add yolo-ios-app/Sources/YOLO/VideoCapture.swift
git commit -m "fix: check isUpdating flag in VideoCapture for backpressure"
```

---

### Task 2: Manage `isUpdating` State in BasePredictor

**Files:**
- Modify: `yolo-ios-app/Sources/YOLO/BasePredictor.swift:256-285`

- [ ] **Step 1: Set `isUpdating = true` in `predict`**

```swift
  public func predict(
    sampleBuffer: CMSampleBuffer, onResultsListener: ResultsListener?,
    onInferenceTime: InferenceTimeListener?
  ) {
    if currentBuffer == nil, let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) {
      isUpdating = true // Set busy flag
      currentBuffer = pixelBuffer
      // ... existing code ...
      currentBuffer = nil
    }
  }
```

- [ ] **Step 2: Commit changes**

```bash
git add yolo-ios-app/Sources/YOLO/BasePredictor.swift
git commit -m "fix: set isUpdating=true at the start of prediction"
```

---

### Task 3: Optimize and Synchronize Segmenter

**Files:**
- Modify: `yolo-ios-app/Sources/YOLO/Segmenter.swift:24-132`

- [ ] **Step 1: Make `processObservations` synchronous and optimize mask generation**
Remove the `DispatchQueue.global().async` block. Call `generateCombinedMaskImage` with `returnIndividualMasks: false`.

```swift
  override func processObservations(for request: VNRequest, error: Error?) {
    // ... (parsing results) ...
    
    // Update timing
    self.updateTime()

    // Post-process masks synchronously to provide backpressure on cameraQueue
    if let processedMasks = generateCombinedMaskImage(
      detectedObjects: Array(limitedObjects),
      protos: masks,
      inputWidth: self.modelInputSize.width,
      inputHeight: self.modelInputSize.height,
      threshold: 0.5,
      returnIndividualMasks: false // Optimization: skip unused mask arrays
    ) as? (CGImage?, [[[Float]]]?) {
      
      let maskResults = Masks(masks: processedMasks.1 ?? [], combinedMask: processedMasks.0)
      let result = YOLOResult(
        orig_shape: self.inputSize, boxes: boxes, masks: maskResults,
        speed: self.t2,
        fps: 1 / self.t4, names: self.labels)
      
      self.currentOnResultsListener?.on(result: result)
    }
    
    // Note: isUpdating is reset to false in YOLOView.onPredict
  }
```

- [ ] **Step 2: Commit changes**

```bash
git add yolo-ios-app/Sources/YOLO/Segmenter.swift
git commit -m "fix: synchronize Segmenter post-processing and disable unused mask generation"
```

---

### Task 4: Ensure `isUpdating` is reset in other Predictors

**Files:**
- Modify: `yolo-ios-app/Sources/YOLO/ObjectDetector.swift`
- Modify: `yolo-ios-app/Sources/YOLO/Classifier.swift`
- Modify: `yolo-ios-app/Sources/YOLO/PoseEstimator.swift`
- Modify: `yolo-ios-app/Sources/YOLO/ObbDetector.swift`

- [ ] **Step 1: Reset `isUpdating = false` at the end of `processObservations` for each predictor**
Wait, I should check if `YOLOView` always resets it. If `YOLOView` always resets it, I might not need this. But it's safer to do it in the predictor too, or better, in a central place.

Since `YOLOView.onPredict` already resets it for `.segment`, `.classify`, `.pose`, `.obb`, etc., I should ensure it covers all cases.

- [ ] **Step 2: Update `YOLOView.swift` to ensure `isUpdating` is reset in all paths**

```swift
  public func onPredict(result: YOLOResult) {
    defer { self.videoCapture.predictor?.isUpdating = false } // Ensure reset
    // ... rest of the method ...
  }
```

- [ ] **Step 3: Commit changes**

```bash
git add yolo-ios-app/Sources/YOLO/YOLOView.swift
git commit -m "fix: ensure isUpdating is always reset in YOLOView.onPredict"
```

---

### Task 5: Verification

- [ ] **Step 1: Run existing tests**
Run: `swift test` (if applicable) or use Xcode to run tests in `yolo-ios-app/Tests/YOLOTests/`.

- [ ] **Step 2: Manual verification with MemoryMonitor**
The user can observe `MemoryMonitor` in the app to verify that spikes are reduced during movement.
