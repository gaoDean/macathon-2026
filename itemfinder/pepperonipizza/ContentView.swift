import SwiftUI
import QuartzCore

private enum UIStage {
    case loading
    case ready
    case recording
    case scanning
}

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
    @State private var pulse = false

    private var stage: UIStage {
        if !isReady || !speechInput.isRecognizerAvailable { return .loading }
        if speechInput.isListening { return .recording }
        if !pipelineManager.targetLabel.isEmpty { return .scanning }
        return .ready
    }

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()

            PulseOverlay(
                color: pulseColor,
                amplitude: pulseAmplitude,
                pulse: pulse
            )

            EmptyView()
        }
        .contentShape(Rectangle())
        .gesture(
            DragGesture(minimumDistance: 0)
                .onChanged { _ in beginHoldToRecord() }
                .onEnded { _ in endHoldToRecord() }
        )
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(accessibilityLabel)
        .accessibilityValue(accessibilityValue)
        .accessibilityHint(accessibilityHint)
        .accessibilityAddTraits(.isButton)
        .accessibilityAction {
            // VoiceOver users can double-tap to toggle hold-to-record behavior.
            if speechInput.isListening {
                endHoldToRecord()
            } else {
                beginHoldToRecord()
            }
        }
        .onAppear {
            withAnimation(.easeInOut(duration: 0.7).repeatForever(autoreverses: true)) {
                pulse = true
            }

            cameraManager.onFrame = { pixelBuffer in
                Task { await handleFrame(pixelBuffer) }
            }
            cameraManager.startSession()

            Task {
                await yoloManager.loadModel()
                yoloManager.confidenceThreshold = 0.70
                isReady = yoloManager.isModelLoaded
                statusText = isReady ? "Hold anywhere and say object" : "Detector failed to load"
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

    private var pulseColor: Color {
        switch stage {
        case .loading:
            return .black
        case .ready:
            return .blue
        case .recording:
            return .purple
        case .scanning:
            return scoreColor(alignmentEMA)
        }
    }

    private var pulseAmplitude: Double {
        switch stage {
        case .loading:
            return 0
        case .ready:
            return 0.75
        case .recording:
            return Double(max(0.15, speechInput.inputLevel))
        case .scanning:
            return Double(max(0.2, alignmentEMA))
        }
    }

    private var accessibilityLabel: String {
        switch stage {
        case .loading:
            return "Object finder loading"
        case .ready:
            return "Object finder ready"
        case .recording:
            return "Listening"
        case .scanning:
            return "Finding object"
        }
    }

    private var accessibilityValue: String {
        switch stage {
        case .loading:
            return "Please wait"
        case .ready:
            return "Hold anywhere and say the object"
        case .recording:
            return "Release to start search"
        case .scanning:
            let pct = Int(max(0, min(100, alignmentEMA * 100)))
            return "\(pct) percent aligned. \(pipelineManager.directionText)"
        }
    }

    private var accessibilityHint: String {
        speechInput.isListening
            ? "Release your finger to submit speech"
            : "Press and hold to record speech"
    }

    private func beginHoldToRecord() {
        guard isReady else { return }
        guard !speechInput.isListening else { return }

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
            alignmentEMA = 0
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

    private func scoreColor(_ score: Float) -> Color {
        let s = max(0, min(1, Double(score)))
        return Color(hue: 0.33 * s, saturation: 1.0, brightness: 1.0)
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

private struct PulseOverlay: View {
    let color: Color
    let amplitude: Double
    let pulse: Bool

    var body: some View {
        let base = max(0, min(1, amplitude))

        return ZStack {
            color
                .opacity((pulse ? 0.25 : 0.12) * base)
                .ignoresSafeArea()

            Circle()
                .fill(color)
                .scaleEffect(pulse ? (1.8 + base * 0.5) : 0.9)
                .blur(radius: 36)
                .opacity(0.70 * base)
                .ignoresSafeArea()

            Circle()
                .stroke(color.opacity(0.95), lineWidth: 36)
                .scaleEffect(pulse ? (1.5 + base * 0.35) : 0.7)
                .blur(radius: 8)
                .opacity(0.65 * base)
                .ignoresSafeArea()
        }
    }
}
