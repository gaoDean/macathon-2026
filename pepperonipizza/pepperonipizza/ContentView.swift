import SwiftUI

struct ContentView: View {
    @StateObject private var cameraManager = CameraManager()
    @StateObject private var yoloManager = YOLOEManager()
    @StateObject private var vlmManager = QwenVLMManager()
    @StateObject private var memoryMonitor = MemoryMonitor()

    @State private var showResults = false
    @State private var llmInputPreviewImage: UIImage?
    @State private var latestHit: YOLOESegmentHit?
    @State private var segmentationOverlayImage: UIImage?
    @State private var isPipelineBusy = false

    var body: some View {
        ZStack {
            // DEBUG TEMP: preview video hidden
            // CameraPreviewView(session: cameraManager.session)
            //     .ignoresSafeArea()

            // DEBUG TEMP: segmentation overlay hidden
            // if let overlay = segmentationOverlayImage {
            //     GeometryReader { geo in
            //         Image(uiImage: overlay)
            //             .resizable()
            //             .scaledToFill()
            //             .frame(width: geo.size.width, height: geo.size.height)
            //             .clipped()
            //             .ignoresSafeArea()
            //             .opacity(0.45)
            //             .allowsHitTesting(false)
            //     }
            // }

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
                                latestHit = nil
                                vlmManager.streamingText = ""
                                vlmManager.extractedText = ""
                            }
                        }
                    )
                    .transition(.move(edge: .bottom).combined(with: .opacity))
                }

                // DEBUG TEMP: confidence/IoU sliders hidden
                // VStack(spacing: 8) {
                //     VStack(alignment: .leading, spacing: 4) {
                //         Text("Confidence: \(String(format: "%.2f", yoloManager.confidenceThreshold))")
                //             .foregroundColor(.white)
                //             .font(.system(size: 12, weight: .semibold, design: .monospaced))
                //         Slider(value: $yoloManager.confidenceThreshold, in: 0.05...0.95, step: 0.01)
                //             .tint(.green)
                //     }
                //
                //     VStack(alignment: .leading, spacing: 4) {
                //         Text("IoU: \(String(format: "%.2f", yoloManager.iouThreshold))")
                //             .foregroundColor(.white)
                //             .font(.system(size: 12, weight: .semibold, design: .monospaced))
                //         Slider(value: $yoloManager.iouThreshold, in: 0.05...0.95, step: 0.01)
                //             .tint(.orange)
                //     }
                // }
                // .padding(.horizontal, 16)
                // .padding(.vertical, 10)
                // .background(Color.black.opacity(0.55))
                // .cornerRadius(12)
                // .padding(.horizontal, 12)
                // .padding(.bottom, 24)
            }
        }
        .overlay(alignment: .topTrailing) {
            MemoryMonitorView(monitor: memoryMonitor)
                .padding(.top, 50)
                .padding(.trailing, 16)
        }
        // DEBUG TEMP: bottom-right match preview window hidden
        // .overlay(alignment: .bottomTrailing) {
        //     if let hit = latestHit {
        //         VStack(alignment: .leading, spacing: 6) {
        //             Text("MATCH")
        //                 .font(.system(size: 10, weight: .black, design: .monospaced))
        //                 .foregroundColor(.green)
        //
        //             if let preview = llmInputPreviewImage {
        //                 Image(uiImage: preview)
        //                     .resizable()
        //                     .aspectRatio(contentMode: .fill)
        //                     .frame(width: 120, height: 80)
        //                     .clipped()
        //                     .cornerRadius(8)
        //             }
        //
        //             Text(hit.label)
        //                 .font(.system(size: 11, weight: .semibold, design: .monospaced))
        //                 .foregroundColor(.white)
        //             Text("conf \(String(format: "%.2f", hit.confidence))")
        //                 .font(.system(size: 10, weight: .regular, design: .monospaced))
        //                 .foregroundColor(.white.opacity(0.85))
        //             Text("area \(String(format: "%.1f", hit.areaRatio * 100))%")
        //                 .font(.system(size: 10, weight: .regular, design: .monospaced))
        //                 .foregroundColor(.white.opacity(0.85))
        //         }
        //         .padding(8)
        //         .background(Color.black.opacity(0.65))
        //         .cornerRadius(10)
        //         .padding(.trailing, 12)
        //         .padding(.bottom, 110)
        //     }
        // }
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
        guard let analysis = await yoloManager.analyzeFrame(in: pixelBuffer, minAreaRatio: 0.04) else { return }

        // DEBUG TEMP: segmentation overlay display disabled
        // segmentationOverlayImage = analysis.overlayImage

        guard let hit = analysis.hit else { return }

        isPipelineBusy = true
        defer { isPipelineBusy = false }

        latestHit = hit
        print("🎯 [YOLOE] Triggered \(hit.label) conf=\(hit.confidence) area=\(String(format: "%.2f", hit.areaRatio * 100))%")

        guard let cropped = YOLOEManager.cropNormalizedRect(from: pixelBuffer, normalizedBox: hit.normalizedBox) else {
            print("❌ [Pipeline] Failed to crop segment")
            return
        }

        let imageForLLM = CameraManager.compressForVLM(cropped) ?? cropped
        llmInputPreviewImage = imageForLLM

        // LLM handoff re-enabled.
        withAnimation(.spring(response: 0.3)) {
            showResults = true
        }

        yoloManager.unloadModel()
        defer {
            Task { @MainActor in
                await yoloManager.loadModel()
            }
        }

        let _ = await vlmManager.extractText(from: imageForLLM)
        vlmManager.unloadModel()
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
