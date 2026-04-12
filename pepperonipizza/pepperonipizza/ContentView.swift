import SwiftUI

struct ContentView: View {
    @StateObject private var cameraManager = CameraManager()
    @StateObject private var yoloManager = YOLOEManager()
    @StateObject private var vlmManager = QwenVLMManager()
    @StateObject private var memoryMonitor = MemoryMonitor()

    @State private var showResults = false
    @State private var llmInputPreviewImage: UIImage?
    @State private var segmentationOverlayImage: UIImage?
    @State private var isPipelineBusy = false

    var body: some View {
        ZStack {
            CameraPreviewView(session: cameraManager.session)
                .ignoresSafeArea()

            if let overlay = segmentationOverlayImage {
                Image(uiImage: overlay)
                    .resizable()
                    .scaledToFill()
                    .ignoresSafeArea()
                    .opacity(0.45)
                    .allowsHitTesting(false)
            }

            if showResults {
                Color.black.opacity(0.6)
                    .ignoresSafeArea()
                    .transition(.opacity)
            }

            VStack {
                HStack(spacing: 10) {
                    statusPill(
                        dot: yoloManager.isModelLoaded ? .green : .orange,
                        text: yoloManager.isModelLoaded ? "YOLOE Ready" : "Loading YOLOE..."
                    )

                    statusPill(
                        dot: vlmManager.isModelLoaded ? .green : .gray,
                        text: vlmManager.isModelLoaded ? "LLM Loaded" : "LLM Lazy"
                    )

                    Spacer()
                }
                .padding(.horizontal, 16)
                .padding(.top, 8)

                Spacer()

                if showResults {
                    ResultsPanel(
                        text: vlmManager.streamingText.isEmpty ? vlmManager.extractedText : vlmManager.streamingText,
                        isProcessing: vlmManager.isProcessing || isPipelineBusy,
                        capturedImage: llmInputPreviewImage,
                        onDismiss: {
                            withAnimation(.spring(response: 0.3)) {
                                showResults = false
                                llmInputPreviewImage = nil
                                vlmManager.streamingText = ""
                                vlmManager.extractedText = ""
                            }
                        }
                    )
                    .transition(.move(edge: .bottom).combined(with: .opacity))
                }
            }
        }
        .overlay(alignment: .topTrailing) {
            MemoryMonitorView(monitor: memoryMonitor)
                .padding(.top, 50)
                .padding(.trailing, 16)
        }
        .onAppear {
            cameraManager.onFrame = { pixelBuffer in
                Task { await handleFrame(pixelBuffer) }
            }
            cameraManager.startSession()
            Task {
                await yoloManager.loadModel()
            }
        }
        .onDisappear {
            cameraManager.onFrame = nil
            cameraManager.stopSession()
            yoloManager.unloadModel()
            vlmManager.unloadModel()
        }
    }

    @ViewBuilder
    private func statusPill(dot: Color, text: String) -> some View {
        HStack(spacing: 6) {
            Circle().fill(dot).frame(width: 8, height: 8)
            Text(text)
                .font(.system(size: 12, weight: .semibold, design: .monospaced))
                .foregroundColor(.white)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
        .background(Color.black.opacity(0.5))
        .cornerRadius(20)
    }

    private func handleFrame(_ pixelBuffer: CVPixelBuffer) async {
        guard !isPipelineBusy else { return }
        guard let analysis = await yoloManager.analyzeFrame(in: pixelBuffer, minAreaRatio: 0.30) else { return }

        segmentationOverlayImage = analysis.overlayImage

        guard let hit = analysis.hit else { return }

        print("🎯 [YOLOE] Triggered \(hit.label) conf=\(hit.confidence) area=\(String(format: "%.2f", hit.areaRatio * 100))%")

        guard let cropped = YOLOEManager.cropNormalizedRect(from: pixelBuffer, normalizedBox: hit.normalizedBox) else {
            print("❌ [Pipeline] Failed to crop segment")
            return
        }

        let imageForLLM = CameraManager.compressForVLM(cropped) ?? cropped
        llmInputPreviewImage = imageForLLM

        // LLM handoff temporarily disabled for segmentation QA.
        // withAnimation(.spring(response: 0.3)) {
        //     showResults = true
        // }
        //
        // yoloManager.unloadModel()
        // defer {
        //     Task { @MainActor in
        //         await yoloManager.loadModel()
        //     }
        // }
        //
        // let _ = await vlmManager.extractText(from: imageForLLM)
        // vlmManager.unloadModel()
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

struct ResultsPanel: View {
    let text: String
    let isProcessing: Bool
    let capturedImage: UIImage?
    let onDismiss: () -> Void

    var body: some View {
        VStack(spacing: 0) {
            RoundedRectangle(cornerRadius: 3)
                .fill(Color.white.opacity(0.4))
                .frame(width: 40, height: 5)
                .padding(.top, 10)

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

            if let image = capturedImage {
                Image(uiImage: image)
                    .resizable()
                    .aspectRatio(contentMode: .fit)
                    .frame(height: 100)
                    .cornerRadius(8)
                    .padding(.horizontal, 16)
                    .padding(.bottom, 8)
            }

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
