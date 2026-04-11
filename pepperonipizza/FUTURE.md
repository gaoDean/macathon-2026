# Future Refactorings & Improvements

This document outlines recommended refactorings and technical improvements for the `pepperonipizza` project to enhance maintainability, performance, and code quality.

## 1. Concurrency Modernization
The `PipelineManager` currently uses a mix of completion handlers, `DispatchGroup`, and manual `DispatchQueue.main.async` calls. Transitioning to full Swift Concurrency (`async/await`) will improve readability and safety.

- **Objective**: Replace `recognizeText(in:completion:)` and the OCR loop in `takePictureAndProcess` with `async` functions.
- **Benefit**: Eliminates "callback hell" and ensures better thread safety when updating `@Published` properties.

## 2. Decompose `ContentView.swift`
`ContentView.swift` is currently serving as a "God View," containing the main logic for multiple screens and overlays.

- **Objective**: Move `PromptView`, `DetectionView`, `CroppedImagesView`, and `MemoryMonitorView` into their own dedicated files.
- **Benefit**: Improves modularity, makes the code easier to navigate, and facilitates unit testing for individual components.

## 3. Formalize Image Extraction Logic
The `extractBoundingBoxImages` function is currently a global free function.

- **Objective**: Refactor this logic into an extension of `UIImage` or a dedicated `ImageProcessor` utility.
- **Benefit**: Better organization and easier discovery of image-related utilities.

## 4. Enhanced Error Handling & UI Feedback
Currently, most errors are logged to the console, leaving the user with no feedback if a process fails (e.g., model loading or LLM correction).

- **Objective**: Add a `@Published var errorMessage: String?` property to `PipelineManager` and implement a corresponding UI alert or toast notification.
- **Benefit**: Significantly improves the user experience by providing visibility into background failures.

## 5. Performance Optimization: Parallel OCR
OCR on multiple crops currently happens in a loop that, while asynchronous, could be better managed.

- **Objective**: Use `withTaskGroup` to execute OCR requests in parallel across available CPU cores.
- **Benefit**: Faster overall processing time, especially when multiple objects are detected in a single frame.

## 6. Pipeline Robustness
The model loading process in `PipelineManager` is currently a "fire and forget" `Task` in the initializer.

- **Objective**: Implement a `loadingState` enum (`loading`, `ready`, `failed`) to prevent the user from starting a scan before the model is fully loaded.
- **Benefit**: Prevents race conditions and improves app stability.
