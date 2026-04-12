import SwiftUI

struct ContentView: View {
    @StateObject private var cameraManager = CameraManager()
    @StateObject private var yoloManager = YOLOEManager()
    @StateObject private var speechManager = SpeechManager()
    @StateObject private var speechInput = SpeechInputManager()
    @StateObject private var pipelineManager = PipelineManager()

    @State private var statusText: String = "Loading detector..."
    @State private var isReady = false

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

                Button(action: toggleListening) {
                    Image(systemName: speechInput.isListening ? "stop.circle.fill" : "mic.circle.fill")
                        .font(.system(size: 76, weight: .regular))
                        .foregroundColor(speechInput.isListening ? .red : .white)
                }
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
                statusText = isReady ? "Tap the mic and say the object" : "Detector failed to load"
                if isReady {
                    speechManager.speak("Object finder ready. Tap and say what you want to find.")
                }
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

    private func toggleListening() {
        guard isReady else { return }

        if speechInput.isListening {
            speechInput.stopListening()
            statusText = "Stopped listening"
            return
        }

        Task {
            let allowed = await speechInput.requestPermissions()
            guard allowed else {
                statusText = "Speech permission denied"
                speechManager.speak("Speech permission is required.")
                return
            }

            statusText = "Listening..."
            speechInput.startListening { finalText in
                let cleaned = finalText
                    .lowercased()
                    .trimmingCharacters(in: .whitespacesAndNewlines)

                guard !cleaned.isEmpty else {
                    statusText = "I didn't catch that"
                    speechManager.speak("I did not catch that. Please try again.")
                    return
                }

                pipelineManager.startScanning(for: cleaned)
                statusText = "Finding \(cleaned)"
                speechManager.speak("Finding \(cleaned)")
            }
        }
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
            pipelineManager.update(with: hit)
            if hit == nil {
                statusText = "Searching for \(pipelineManager.targetLabel)"
            } else {
                statusText = "\(Int(pipelineManager.guidanceScore * 100))% aligned"
            }
        }
    }
}
