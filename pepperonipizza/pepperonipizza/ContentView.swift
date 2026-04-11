//
//  ContentView.swift
//  pepperonipizza
//
//  Real-time segmentation MVP
//

import SwiftUI
import YOLO
import Vision

struct ContentView: View {
    @State private var searchText = ""
    @State private var isDetecting = false
    @StateObject private var memoryMonitor = MemoryMonitor()
    var body: some View {
        Group {
            if isDetecting {
                DetectionView(searchText: searchText, onBack: {
                    isDetecting = false
                })
            } else {
                PromptView(searchText: $searchText, onGo: {
                    isDetecting = true
                })
            }
        }
        .overlay(alignment: .topTrailing) {
            MemoryMonitorView(monitor: memoryMonitor)
                .padding(.top, 50)
                .padding(.trailing, 16)
        }
    }
}

struct MemoryMonitorView: View {
    @ObservedObject var monitor: MemoryMonitor
    
    var body: some View {
        VStack(alignment: .trailing, spacing: 4) {
            Text("RAM: \(Int(monitor.currentMemory))MB")
            Text("MAX: \(Int(monitor.peakMemory))MB")
        }
        .font(.system(size: 10, weight: .bold, design: .monospaced))
        .foregroundColor(.green)
        .padding(6)
        .background(Color.black.opacity(0.6))
        .cornerRadius(6)
    }
}

// MARK: - Prompt Screen

struct PromptView: View {
    @Binding var searchText: String
    var onGo: () -> Void

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()

            VStack(spacing: 32) {
                Spacer()

                Text("🔍")
                    .font(.system(size: 64))

                Text("What do you want to find?")
                    .font(.system(size: 28, weight: .bold))
                    .foregroundColor(.white)

                TextField("e.g. person, car, dog...", text: $searchText)
                    .textFieldStyle(.plain)
                    .font(.system(size: 20))
                    .padding()
                    .background(Color.white.opacity(0.15))
                    .cornerRadius(12)
                    .foregroundColor(.white)
                    .autocorrectionDisabled()
                    .textInputAutocapitalization(.never)
                    .padding(.horizontal, 32)

                Button(action: onGo) {
                    Text("Start Scanning")
                        .font(.system(size: 18, weight: .semibold))
                        .foregroundColor(.black)
                        .padding(.horizontal, 48)
                        .padding(.vertical, 14)
                        .background(Color.white)
                        .cornerRadius(12)
                }
                .disabled(searchText.trimmingCharacters(in: .whitespaces).isEmpty)
                .opacity(searchText.trimmingCharacters(in: .whitespaces).isEmpty ? 0.4 : 1.0)

                Spacer()
                Spacer()
            }
        }
    }
}

// MARK: - Detection Screen

struct DetectionView: View {
    let searchText: String
    var onBack: () -> Void

    /// Controller to pause/resume/capture from the YOLOView
    @StateObject private var cameraController = YOLOCameraController()

    /// Most recent detection result (updated every frame)
    @State private var latestResult: YOLOResult?

    /// Whether the camera is currently paused for capture
    @State private var isPaused = false

    /// Cropped bounding-box images extracted from the last capture
    @State private var croppedImages: [CroppedDetection] = []

    /// Show the cropped-images review sheet
    @State private var showCroppedSheet = false

    /// Capture in progress indicator
    @State private var isCapturing = false

    var body: some View {
        ZStack {
            // Full-screen YOLO camera with segmentation
            YOLOCamera(
                modelPathOrName: "yoloe-26s-seg",
                task: .segment,
                cameraPosition: .back,
                controller: cameraController
            ) { result in
                // Continuously store the latest result
                latestResult = result
            }
            .ignoresSafeArea()

            // Overlay controls
            VStack {
                // Top bar: Back button
                HStack {
                    Button(action: onBack) {
                        HStack(spacing: 6) {
                            Image(systemName: "chevron.left")
                            Text("Back")
                        }
                        .font(.system(size: 16, weight: .semibold))
                        .foregroundColor(.white)
                        .padding(.horizontal, 16)
                        .padding(.vertical, 8)
                        .background(Color.black.opacity(0.5))
                        .cornerRadius(20)
                    }
                    Spacer()
                }
                .padding(.horizontal, 16)
                .padding(.top, 8)

                Spacer()

                // Bottom controls
                VStack(spacing: 16) {
                    // Take Picture button
                    Button(action: takePicture) {
                        HStack(spacing: 8) {
                            if isCapturing {
                                ProgressView()
                                    .tint(.black)
                            } else {
                                Image(systemName: "camera.viewfinder")
                            }
                            Text(isCapturing ? "Capturing…" : "Take Picture")
                        }
                        .font(.system(size: 16, weight: .semibold))
                        .foregroundColor(.black)
                        .padding(.horizontal, 24)
                        .padding(.vertical, 12)
                        .background(
                            isPaused
                                ? Color.yellow
                                : Color.white
                        )
                        .cornerRadius(25)
                    }
                    .disabled(isCapturing)
                    .opacity(isCapturing ? 0.6 : 1.0)

                    // Resume button (visible when paused)
                    if isPaused && !isCapturing {
                        Button(action: resumeCamera) {
                            HStack(spacing: 6) {
                                Image(systemName: "play.fill")
                                Text("Resume")
                            }
                            .font(.system(size: 14, weight: .semibold))
                            .foregroundColor(.white)
                            .padding(.horizontal, 20)
                            .padding(.vertical, 10)
                            .background(Color.green.opacity(0.8))
                            .cornerRadius(20)
                        }
                    }

                    // Search label
                    Text("Looking for: \(searchText)")
                        .font(.system(size: 16, weight: .medium))
                        .foregroundColor(.white)
                        .padding(.horizontal, 20)
                        .padding(.vertical, 10)
                        .background(Color.black.opacity(0.6))
                        .cornerRadius(20)
                }
                .padding(.bottom, 100) // clear the YOLO toolbar
            }
        }
        .sheet(isPresented: $showCroppedSheet) {
            CroppedImagesView(
                croppedImages: croppedImages,
                onDismiss: {
                    showCroppedSheet = false
                }
            )
        }
    }

    // MARK: - Take Picture Flow

    /// 1. Pause camera  2. Capture photo  3. Crop bounding boxes  4. Show results
    private func takePicture() {
        guard !isCapturing else { return }
        isCapturing = true

        // Freeze the current detection result
        let frozenResult = latestResult

        // Pause the camera feed
        cameraController.pause()
        isPaused = true

        // Capture a high-res photo from the camera
        cameraController.capturePhoto { photo in
            defer { isCapturing = false }

            guard let photo = photo, let frozenResult = frozenResult else {
                print("[TakePicture] No photo or no detections available")
                return
            }

            // Crop each bounding box from the captured photo
            var crops = extractBoundingBoxImages(from: photo, result: frozenResult)
            
            // Run OCR on each crop
            let dispatchGroup = DispatchGroup()
            for i in 0..<crops.count {
                dispatchGroup.enter()
                recognizeText(in: crops[i].image) { text in
                    DispatchQueue.main.async {
                        crops[i].recognizedText = text
                        dispatchGroup.leave()
                    }
                }
            }
            
            dispatchGroup.notify(queue: .main) {
                croppedImages = crops

                if !crops.isEmpty {
                    showCroppedSheet = true
                }

                print("[TakePicture] Extracted \(crops.count) cropped images from \(frozenResult.boxes.count) boxes with OCR")
            }
        }
    }

    private func resumeCamera() {
        cameraController.resume()
        isPaused = false
    }
}

// MARK: - Bounding Box Image Extraction

/// A single cropped detection: the class label, confidence, and the cropped UIImage.
struct CroppedDetection: Identifiable {
    let id = UUID()
    let label: String
    let confidence: Float
    let image: UIImage
    /// Normalized bounding box (xywhn) from the YOLO result
    let normalizedBox: CGRect
    var recognizedText: String?
}

/// Extract sub-images for each detected bounding box from a full camera frame.
///
/// - Parameters:
///   - photo: The full-resolution captured UIImage.
///   - result: The YOLOResult containing bounding boxes (in normalized coords).
/// - Returns: Array of CroppedDetection with the cropped UIImage for each box.
func extractBoundingBoxImages(from photo: UIImage, result: YOLOResult) -> [CroppedDetection] {
    guard let cgImage = photo.cgImage else { return [] }

    let imgWidth = CGFloat(cgImage.width)
    let imgHeight = CGFloat(cgImage.height)

    var crops: [CroppedDetection] = []

    for box in result.boxes {
        // box.xywhn is normalized (0..1) with origin at top-left, (x, y) = center, w/h = size
        // Convert to pixel rect
        let x = box.xywhn.origin.x * imgWidth
        let y = box.xywhn.origin.y * imgHeight
        let w = box.xywhn.width * imgWidth
        let h = box.xywhn.height * imgHeight

        // Clamp to image bounds
        let cropRect = CGRect(
            x: max(0, x),
            y: max(0, y),
            width: min(w, imgWidth - max(0, x)),
            height: min(h, imgHeight - max(0, y))
        )

        guard cropRect.width > 0, cropRect.height > 0 else { continue }

        if let croppedCG = cgImage.cropping(to: cropRect) {
            let croppedImage = UIImage(cgImage: croppedCG)
            crops.append(CroppedDetection(
                label: box.cls,
                confidence: box.conf,
                image: croppedImage,
                normalizedBox: box.xywhn
            ))
        }
    }

    return crops
}

// MARK: - OCR Integration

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
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = true

    let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
    DispatchQueue.global(qos: .userInitiated).async {
        try? handler.perform([request])
    }
}

// MARK: - Cropped Images Review View

/// Sheet that displays the extracted bounding-box crops for review before OCR.
struct CroppedImagesView: View {
    let croppedImages: [CroppedDetection]
    var onDismiss: () -> Void

    var body: some View {
        NavigationView {
            ScrollView {
                LazyVStack(spacing: 16) {
                    Text("\(croppedImages.count) regions captured")
                        .font(.system(size: 14, weight: .medium))
                        .foregroundColor(.secondary)
                        .padding(.top, 8)

                    ForEach(croppedImages) { crop in
                        VStack(alignment: .leading, spacing: 8) {
                            // Cropped image
                            Image(uiImage: crop.image)
                                .resizable()
                                .scaledToFit()
                                .frame(maxHeight: 200)
                                .cornerRadius(8)
                                .overlay(
                                    RoundedRectangle(cornerRadius: 8)
                                        .stroke(Color.white.opacity(0.2), lineWidth: 1)
                                )

                            // Label + confidence
                            HStack {
                                Text(crop.label)
                                    .font(.system(size: 14, weight: .bold))
                                Spacer()
                                Text(String(format: "%.1f%%", crop.confidence * 100))
                                    .font(.system(size: 12, weight: .medium))
                                    .foregroundColor(.secondary)
                            }
                            
                            if let text = crop.recognizedText {
                                Text("OCR:")
                                    .font(.system(size: 12, weight: .semibold))
                                    .foregroundColor(.secondary)
                                Text(text)
                                    .font(.system(size: 14, design: .serif))
                                    .foregroundColor(.primary)
                            } else {
                                Text("No text detected")
                                    .font(.system(size: 12, weight: .medium))
                                    .foregroundColor(.secondary)
                            }
                        }
                        .padding()
                        .background(Color(.systemGray6))
                        .cornerRadius(12)
                    }
                }
                .padding()
            }
            .navigationTitle("Captured Regions")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .navigationBarTrailing) {
                    Button("Done", action: onDismiss)
                }
            }
        }
    }
}
