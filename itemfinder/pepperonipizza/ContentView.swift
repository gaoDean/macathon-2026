import SwiftUI
import QuartzCore

struct ContentView: View {
    @StateObject private var cameraManager = CameraManager()
    @StateObject private var yoloManager = YOLOEManager()
    @StateObject private var speechManager = SpeechManager()
    @StateObject private var speechInput = SpeechInputManager()
    @StateObject private var pipelineManager = PipelineManager()

    @State private var statusText: String = "Loading detector..."
    @State private var isReady = false
    @State private var speechPermissionGranted = false
    @State private var didSubmitDuringHold = false
    @State private var fpsWindowStart: CFTimeInterval = 0
    @State private var fpsFrameCount: Int = 0
    @State private var fpsEMA: Double = 0
    @State private var alignmentEMA: Float = 0

    var body: some View {
        ZStack {
            CameraPreviewView(session: cameraManager.session)
                .ignoresSafeArea()

            pipelineManager.guidanceColor
                .opacity(0.22)
                .ignoresSafeArea()

            VStack(spacing: 16) {
                Spacer()

                VStack(spacing: 8) {
                    Text(pipelineManager.targetLabel.isEmpty ? "Object Finder" : "Finding \(pipelineManager.targetLabel)")
                        .font(.system(size: 24, weight: .bold))
                        .foregroundColor(.white)

                    Text(statusText)
                        .font(.system(size: 17, weight: .semibold))
                        .foregroundColor(.white.opacity(0.95))

                    Text(pipelineManager.directionText)
                        .font(.system(size: 20, weight: .bold))
                        .foregroundColor(pipelineManager.guidanceColor)
                        .padding(.top, 4)
                }
                .padding(.horizontal, 20)
                .padding(.vertical, 16)
                .background(Color.black.opacity(0.4))
                .cornerRadius(16)

                Image(systemName: speechInput.isListening ? "mic.circle.fill" : "mic.circle")
                    .font(.system(size: 84, weight: .regular))
                    .foregroundColor(speechInput.isListening ? .red : .white)
                    .scaleEffect(speechInput.isListening ? 1.08 : 1.0)
                    .gesture(
                        DragGesture(minimumDistance: 0)
                            .onChanged { _ in
                                beginHoldToRecord()
                            }
                            .onEnded { _ in
                                endHoldToRecord()
                            }
                    )
                    .padding(.bottom, 36)
            }
        }
        .onAppear {
            cameraManager.onFrame = { pixelBuffer in
                Task { await handleFrame(pixelBuffer) }
            }
            cameraManager.startSession()

            Task {
                await yoloManager.loadModel()
                yoloManager.confidenceThreshold = 0.70
                isReady = yoloManager.isModelLoaded
                statusText = isReady ? "Hold the mic and say the object" : "Detector failed to load"
            }
        }
        .onDisappear {
            cameraManager.onFrame = nil
            cameraManager.stopSession()
            speechInput.stopListening()
            yoloManager.unloadModel()
            pipelineManager.stopScanning()
        }
    }

    private func beginHoldToRecord() {
        guard isReady else { return }
        guard !speechInput.isListening else { return }

        // Reset current target/guidance immediately so UI doesn't keep saying "Finding ..."
        pipelineManager.stopScanning()

        Task {
            if !speechPermissionGranted {
                speechPermissionGranted = await speechInput.requestPermissions()
            }
            guard speechPermissionGranted else {
                statusText = "Speech permission denied"
                return
            }

            didSubmitDuringHold = false
            statusText = "Listening..."
            speechInput.startListening { finalText in
                didSubmitDuringHold = true
                submitSearch(from: finalText)
            }
        }
    }

    private func endHoldToRecord() {
        guard speechInput.isListening else { return }
        speechInput.stopListening()

        if !didSubmitDuringHold {
            submitSearch(from: speechInput.transcript)
        }
    }

    private func submitSearch(from text: String) {
        let cleaned = text
            .lowercased()
            .trimmingCharacters(in: .whitespacesAndNewlines)

        guard !cleaned.isEmpty else {
            statusText = "I didn't catch that"
            return
        }

        pipelineManager.startScanning(for: cleaned)
        statusText = "Finding \(cleaned)"
        speechManager.speak("Finding \(cleaned)")
    }

    private func handleFrame(_ pixelBuffer: CVPixelBuffer) async {
        guard isReady else { return }
        guard !pipelineManager.targetLabel.isEmpty else { return }

        let hit = await yoloManager.analyzeFrame(
            in: pixelBuffer,
            targetLabel: pipelineManager.targetLabel,
            minAreaRatio: 0.01,
            minConfidence: 0.70
        )

        await MainActor.run {
            // FPS debug log (YOLO inference loop)
            let now = CACurrentMediaTime()
            if fpsWindowStart == 0 { fpsWindowStart = now }
            fpsFrameCount += 1
            let dt = now - fpsWindowStart
            if dt >= 1.0 {
                let fps = Double(fpsFrameCount) / dt
                let fpsSmoothed = ema(next: fps, current: &fpsEMA, alpha: 0.30)
                print(String(format: "📈 [YOLO] Inference FPS: %.1f (ema %.1f)", fps, fpsSmoothed))
                fpsFrameCount = 0
                fpsWindowStart = now
            }

            pipelineManager.update(with: hit)
            let alignedSmoothed = ema(next: pipelineManager.guidanceScore, current: &alignmentEMA, alpha: 0.35)
            if alignedSmoothed > 0.08 {
                statusText = "\(Int(alignedSmoothed * 100))% aligned"
            } else {
                statusText = "Searching for \(pipelineManager.targetLabel)"
            }
        }
    }

    private func ema(next: Double, current: inout Double, alpha: Double) -> Double {
        if current == 0 {
            current = next
        } else {
            current = alpha * next + (1 - alpha) * current
        }
        return current
    }

    private func ema(next: Float, current: inout Float, alpha: Float) -> Float {
        if current == 0 {
            current = next
        } else {
            current = alpha * next + (1 - alpha) * current
        }
        return current
    }
}
