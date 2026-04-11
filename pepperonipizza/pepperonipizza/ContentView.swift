//
//  ContentView.swift
//  pepperonipizza
//
//  Camera + Shutter + VLM OCR Text Extraction
//

import SwiftUI
// YOLOE integration commented out — preserved for future use
// import YOLO
// import Vision

struct ContentView: View {
    @StateObject private var cameraManager = CameraManager()
    @StateObject private var vlmManager = QwenVLMManager()
    @StateObject private var memoryMonitor = MemoryMonitor()

    @State private var showResults = false
    @State private var capturedImage: UIImage?
    @State private var isCapturing = false

    var body: some View {
        ZStack {
            // Camera preview (full screen)
            CameraPreviewView(session: cameraManager.session)
                .ignoresSafeArea()

            // Dark overlay when showing results
            if showResults {
                Color.black.opacity(0.6)
                    .ignoresSafeArea()
                    .transition(.opacity)
            }

            VStack {
                // Top bar
                HStack {
                    // Model status indicator
                    HStack(spacing: 6) {
                        Circle()
                            .fill(vlmManager.isModelLoaded ? Color.green : Color.orange)
                            .frame(width: 8, height: 8)
                        Text(vlmManager.isModelLoaded ? "VLM Ready" : "Loading VLM...")
                            .font(.system(size: 12, weight: .semibold, design: .monospaced))
                            .foregroundColor(.white)
                    }
                    .padding(.horizontal, 12)
                    .padding(.vertical, 6)
                    .background(Color.black.opacity(0.5))
                    .cornerRadius(20)

                    Spacer()
                }
                .padding(.horizontal, 16)
                .padding(.top, 8)

                Spacer()

                // Results panel (slides up from bottom)
                if showResults {
                    ResultsPanel(
                        text: vlmManager.streamingText.isEmpty ? vlmManager.extractedText : vlmManager.streamingText,
                        isProcessing: vlmManager.isProcessing,
                        capturedImage: capturedImage,
                        onDismiss: {
                            withAnimation(.spring(response: 0.3)) {
                                showResults = false
                                capturedImage = nil
                                vlmManager.streamingText = ""
                                vlmManager.extractedText = ""
                            }
                        }
                    )
                    .transition(.move(edge: .bottom).combined(with: .opacity))
                }

                // Shutter button
                if !showResults {
                    ShutterButton(
                        isCapturing: isCapturing,
                        isModelReady: vlmManager.isModelLoaded
                    ) {
                        Task {
                            await captureAndProcess()
                        }
                    }
                    .padding(.bottom, 40)
                }
            }
        }
        .overlay(alignment: .topTrailing) {
            MemoryMonitorView(monitor: memoryMonitor)
                .padding(.top, 50)
                .padding(.trailing, 16)
        }
        .onAppear {
            cameraManager.startSession()
            Task {
                await vlmManager.loadModel()
            }
        }
        .onDisappear {
            cameraManager.stopSession()
        }
    }

    private func captureAndProcess() async {
        guard !isCapturing, vlmManager.isModelLoaded else { return }

        isCapturing = true
        defer { isCapturing = false }

        // Capture and compress photo
        guard let photo = await cameraManager.capturePhoto() else {
            print("❌ [Pipeline] Failed to capture photo")
            return
        }

        capturedImage = photo

        withAnimation(.spring(response: 0.3)) {
            showResults = true
        }

        // Run VLM text extraction
        let _ = await vlmManager.extractText(from: photo)
    }
}

// MARK: - Memory Monitor View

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

// MARK: - Shutter Button

struct ShutterButton: View {
    let isCapturing: Bool
    let isModelReady: Bool
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            ZStack {
                // Outer ring
                Circle()
                    .stroke(Color.white, lineWidth: 4)
                    .frame(width: 76, height: 76)

                // Inner fill
                Circle()
                    .fill(isCapturing ? Color.gray : Color.white)
                    .frame(width: 64, height: 64)

                if isCapturing {
                    ProgressView()
                        .progressViewStyle(CircularProgressViewStyle(tint: .black))
                }
            }
        }
        .disabled(isCapturing || !isModelReady)
        .opacity(isModelReady ? 1.0 : 0.4)
    }
}

// MARK: - Results Panel

struct ResultsPanel: View {
    let text: String
    let isProcessing: Bool
    let capturedImage: UIImage?
    let onDismiss: () -> Void

    var body: some View {
        VStack(spacing: 0) {
            // Drag handle
            RoundedRectangle(cornerRadius: 3)
                .fill(Color.white.opacity(0.4))
                .frame(width: 40, height: 5)
                .padding(.top, 10)

            // Header
            HStack {
                if isProcessing {
                    ProgressView()
                        .progressViewStyle(CircularProgressViewStyle(tint: .white))
                        .scaleEffect(0.8)
                    Text("Extracting text...")
                        .font(.system(size: 14, weight: .semibold))
                        .foregroundColor(.white.opacity(0.8))
                } else {
                    Image(systemName: "doc.text")
                        .foregroundColor(.green)
                    Text("Extracted Text")
                        .font(.system(size: 14, weight: .semibold))
                        .foregroundColor(.white)
                }

                Spacer()

                Button(action: onDismiss) {
                    Image(systemName: "xmark.circle.fill")
                        .font(.system(size: 22))
                        .foregroundColor(.white.opacity(0.6))
                }
            }
            .padding(.horizontal, 16)
            .padding(.top, 12)
            .padding(.bottom, 8)

            // Thumbnail of captured image
            if let image = capturedImage {
                Image(uiImage: image)
                    .resizable()
                    .aspectRatio(contentMode: .fit)
                    .frame(height: 100)
                    .cornerRadius(8)
                    .padding(.horizontal, 16)
                    .padding(.bottom, 8)
            }

            // Text content
            ScrollView {
                Text(text.isEmpty ? (isProcessing ? "Processing..." : "No text extracted") : text)
                    .font(.system(size: 14, design: .monospaced))
                    .foregroundColor(text.isEmpty ? .white.opacity(0.5) : .white)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.horizontal, 16)
                    .padding(.bottom, 16)
                    .textSelection(.enabled)
            }
            .frame(maxHeight: 250)
        }
        .background(
            RoundedRectangle(cornerRadius: 20)
                .fill(Color.black.opacity(0.85))
        )
        .padding(.horizontal, 8)
        .padding(.bottom, 8)
    }
}

// MARK: - Preserved YOLOE Views (commented out, not deleted)

/*
// ────────────────────────────────────────────────────────────────
// YOLOE Prompt Screen — preserved for future re-integration
// ────────────────────────────────────────────────────────────────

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

                Text("Target Finder")
                    .font(.system(size: 28, weight: .bold))
                    .foregroundColor(.white)

                TextField("What do you want to find?", text: $searchText)
                    .textFieldStyle(.plain)
                    .submitLabel(.go)
                    .onSubmit {
                        if !searchText.trimmingCharacters(in: .whitespaces).isEmpty {
                            onGo()
                        }
                    }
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

// ────────────────────────────────────────────────────────────────
// YOLOE Detection Screen — preserved for future re-integration
// ────────────────────────────────────────────────────────────────

struct DetectionView: View {
    let searchText: String
    @ObservedObject var pipelineManager: PipelineManager
    var onBack: () -> Void

    var body: some View {
        ZStack {
            // YOLOCamera was here — requires `import YOLO`
            // YOLOCamera(
            //     searchText: searchText,
            //     controller: pipelineManager.cameraController,
            //     onResult: { result in
            //         pipelineManager.updateTarget(with: result)
            //     }
            // )
            // .ignoresSafeArea()

            // HUD Overlays
            VStack {
                HStack {
                    Button(action: {
                        pipelineManager.stopScanning()
                        onBack()
                    }) {
                        HStack(spacing: 6) {
                            Image(systemName: "chevron.left")
                            Text("Stop")
                        }
                        .font(.system(size: 16, weight: .semibold))
                        .foregroundColor(.white)
                        .padding(.horizontal, 16)
                        .padding(.vertical, 8)
                        .background(Color.black.opacity(0.5))
                        .cornerRadius(20)
                    }
                    Spacer()

                    Text(searchText.uppercased())
                        .font(.system(size: 14, weight: .black, design: .monospaced))
                        .foregroundColor(.white)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 6)
                        .background(Color.blue)
                        .cornerRadius(6)
                }
                .padding(.horizontal, 16)
                .padding(.top, 8)

                Spacer()

                // Centering HUD (Crosshair)
                ZStack {
                    Circle()
                        .stroke(Color.white.opacity(0.3), lineWidth: 1)
                        .frame(width: 40, height: 40)

                    Rectangle()
                        .fill(Color.white.opacity(0.5))
                        .frame(width: 1, height: 20)

                    Rectangle()
                        .fill(Color.white.opacity(0.5))
                        .frame(width: 20, height: 1)
                }

                Spacer()

                // Proximity Indicator
                if let detection = pipelineManager.filteredDetection {
                    VStack(spacing: 8) {
                        Text("TARGET FOUND")
                            .font(.system(size: 12, weight: .bold))
                            .foregroundColor(.green)
                            .shadow(radius: 2)

                        ProgressView(value: detection.confidence)
                            .progressViewStyle(LinearProgressViewStyle(tint: .green))
                            .frame(width: 120)
                            .background(Color.black.opacity(0.3))
                            .cornerRadius(2)
                    }
                    .padding(.bottom, 60)
                }
            }
        }
        .onAppear {
            pipelineManager.startScanning(for: searchText)
        }
    }
}
*/
