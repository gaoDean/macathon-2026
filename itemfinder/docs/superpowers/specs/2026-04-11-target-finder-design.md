# Target Finder: Proximity Feedback System

This document outlines the design for refactoring **pepperonipizza** from an OCR/LLM-based detector into a high-performance "Proximity Feedback" target finder. The system will use YOLOE-seg for real-time object detection and segmentation, providing continuous haptic feedback based on the target object's size and alignment in the camera's field of view.

## 1. Overview
The goal is to create a "tool-like" experience where the user inputs a target object (e.g., "dog"), and the phone vibrates more intensely as the user points the camera directly at the target and gets closer to it.

## 2. Architecture

### 2.1 Target Manager (`PipelineManager`)
`PipelineManager` will be repurposed into a central manager for the targeting session.
- **Removed:** All Vision OCR logic, MLX LLM (Bonsai) loading and inference.
- **New State:**
  - `targetLabel: String`: The label the user is searching for.
  - `filteredDetection: FilteredDetection?`: A stateful object holding the EMA-smoothed bounding box, confidence, and area.
  - `isScanning: Bool`: Whether the targeting session is active.
- **Processing Loop:**
  - Subscribes to `YOLOResult` from `YOLOCameraController`.
  - Filters results for the `targetLabel`.
  - Applies **Exponential Weighted Moving Average (EMA)** to the best match.

### 2.2 Haptic Manager (`HapticManager`)
A new service (integrated into `PipelineManager` or as a standalone class) using `CHHapticEngine`.
- **Initialization:** Sets up a continuous `HapticIntensity` and `HapticSharpness` pattern.
- **Update Loop:** Dynamically adjusts these parameters based on the `Magnitude` calculated from the filtered detection.

### 2.3 UI Components
- **PromptView:** Simplified for target input with a minimalistic, dark-themed style.
- **DetectionView:** A full-screen "HUD" with:
  - A central **crosshair** to guide alignment.
  - Real-time **segmentation mask highlighting** for the target object.
  - No "Capture" or "Resume" buttons; the experience is continuous and always-on.

## 3. Logic & Algorithms

### 3.1 Exponential Weighted Moving Average (EMA)
To eliminate jitter and random segmentation errors:
- **Smoothing Factor ($\alpha$):** 0.2 (X_new = 0.2 * X_detected + 0.8 * X_previous).
- **Target Tracking:** If multiple instances of the same class exist, the one closest to the center is prioritized.
- **Decay:** If the target is lost, the confidence decays toward zero over ~10 frames (~300ms).

### 3.2 Haptic Intensity Function
The haptic magnitude $M$ is calculated as follows:
1. **Area ($A$):** Normalized width × height of the bounding box ($0.0$ to $1.0$).
2. **Centering ($C$):** $1.0 - \text{RadialDistance from center}$.
3. **Confidence ($Conf$):** Smoothed detection confidence.
4. **Magnitude ($M$):** $A \times C^2 \times Conf$.

$M$ is then mapped to the `HapticIntensity` and `HapticSharpness` parameters of the continuous buzz pattern.

## 4. Implementation Tasks

### 4.1 Phase 1: Cleanup
- [ ] Remove OCR imports and methods in `PipelineManager`.
- [ ] Remove MLX LLM imports, loading logic, and inference methods in `PipelineManager`.
- [ ] Remove LLM/OCR UI elements from `ContentView` and `DetectionView`.

### 4.2 Phase 2: Haptic Engine
- [ ] Implement `HapticManager` using `CHHapticEngine`.
- [ ] Create a continuous buzzing pattern with dynamic parameter updates.

### 4.3 Phase 3: Targeting & Filtering
- [ ] Implement EMA filtering logic for `Box` and `Confidence`.
- [ ] Implement the Target Matching logic (filtering `YOLOResult.boxes` for `targetLabel`).
- [ ] Implement the `Magnitude` calculation function.

### 4.4 Phase 4: UI Refinement
- [ ] Add the central crosshair to `DetectionView`.
- [ ] Modify `DetectionView` to highlight target segmentation masks.
- [ ] Remove "Take Picture" and "Resume" controls.
- [ ] Ensure `PromptView` supports smooth transition to `DetectionView`.

## 5. Success Criteria
- [ ] Steady 30+ FPS performance without jitter in detection highlighting.
- [ ] Haptic feedback increases smoothly as the object gets larger and more centered.
- [ ] Haptic feedback stops/decays when the object is out of view.
- [ ] No residual OCR or LLM code remaining in the application logic.
