# Fix MLX Session Initialization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ensure the LLM correction step waits for the model to load if triggered early, and provide clear loading state feedback.

**Architecture:** Use a `Task` or a loading flag to synchronize the OCR completion with the asynchronous model loading process.

**Tech Stack:** Swift, MLX, SwiftUI

---

### Task 1: Update PipelineManager to track and wait for loading

**Files:**
- Modify: `pepperonipizza/PipelineManager.swift`

- [ ] **Step 1: Add loading state properties**
Update the class to track whether the model is loading and provide a way to wait for it.

```swift
// In PipelineManager class
@Published var isModelLoaded = false
private var modelLoadingTask: Task<Void, Never>?

// Update init
init() {
    modelLoadingTask = Task {
        await loadModel()
    }
}

// Update loadModel
private func loadModel() async {
    defer { isModelLoaded = true }
    // ... existing loading logic ...
}
```

- [ ] **Step 2: Update formatWithLLM to wait for the task**
Instead of returning immediately, wait for the `modelLoadingTask` to complete if `chatSession` is nil.

```swift
private func formatWithLLM(ocrText: String, pipelineStartTime: Double) {
    Task {
        // Wait for loading task if it exists
        _ = await modelLoadingTask?.result
        
        guard let session = self.chatSession else {
            print("[Pipeline] Error: Chat session failed to initialize.")
            return
        }
        
        // ... rest of the LLM logic ...
    }
}
```

### Task 2: Add UI Loading Indicator

**Files:**
- Modify: `pepperonipizza/ContentView.swift`

- [ ] **Step 1: Disable or show loading state on the trigger button**
Check the `pipelineManager.isModelLoaded` property to show a spinner or disable the "Process" button until ready.

```swift
// Example button logic
Button(action: { ... }) {
    if pipelineManager.isModelLoaded {
        Text("Process Image")
    } else {
        ProgressView("Loading Model...")
    }
}.disabled(!pipelineManager.isModelLoaded)
```

### Task 3: Verification

- [ ] **Step 1: Reproduce by launching and immediately tapping the trigger**
- [ ] **Step 2: Verify the "Warning" no longer appears and the LLM eventually processes the text.**
