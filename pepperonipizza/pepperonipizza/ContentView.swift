import SwiftUI

private enum AppPhase: Equatable {
    case initializing
    case scanning
    case llmComputing
    case result(String)
}

struct ContentView: View {
    @StateObject private var cameraManager = CameraManager()
    @StateObject private var yoloManager = YOLOEManager()
    @StateObject private var vlmManager = QwenVLMManager()
    @StateObject private var speechManager = SpeechManager()

    @State private var phase: AppPhase = .initializing
    @State private var isPipelineBusy = false

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()

            switch phase {
            case .initializing:
                EmptyView()

            case .scanning:
                PulseOverlay(color: .blue)

            case .llmComputing:
                PulseOverlay(color: .green)

            case .result(let priceText):
                LargePriceView(priceText: priceText)
            }
        }
        .onTapGesture {
            if case .result = phase {
                Task { await resetToScanning() }
            }
        }
        .onAppear {
            cameraManager.onFrame = { pixelBuffer in
                Task { await handleFrame(pixelBuffer) }
            }
            cameraManager.startSession()

            Task {
                await yoloManager.loadModel()
                if yoloManager.isModelLoaded {
                    phase = .scanning
                }
            }
        }
        .onDisappear {
            cameraManager.onFrame = nil
            cameraManager.stopSession()
            yoloManager.unloadModel()
            vlmManager.unloadModel()
        }
    }

    private func handleFrame(_ pixelBuffer: CVPixelBuffer) async {
        guard phase == .scanning, !isPipelineBusy else { return }
        guard let hit = await yoloManager.analyzeFrame(in: pixelBuffer, minAreaRatio: 0.04) else { return }

        isPipelineBusy = true
        defer { isPipelineBusy = false }

        guard let cropped = YOLOEManager.cropNormalizedRect(from: pixelBuffer, normalizedBox: hit.normalizedBox) else {
            return
        }

        let imageForLLM = CameraManager.compressForVLM(cropped) ?? cropped

        phase = .llmComputing

        // Keep only one heavy model in memory at a time.
        yoloManager.unloadModel()

        let output = await vlmManager.extractText(from: imageForLLM)
        vlmManager.unloadModel()

        let normalizedPrice = normalizePriceText(output)
        phase = .result(normalizedPrice)
        speechManager.speakPrice(normalizedPrice)
    }

    private func normalizePriceText(_ text: String) -> String {
        let pattern = #"\d+(?:\.\d+)?"#
        if let regex = try? NSRegularExpression(pattern: pattern),
           let match = regex.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)),
           let range = Range(match.range, in: text) {
            return "$" + String(text[range])
        }
        return text.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func resetToScanning() async {
        guard !isPipelineBusy else { return }
        vlmManager.unloadModel()
        await yoloManager.loadModel()
        if yoloManager.isModelLoaded {
            phase = .scanning
        } else {
            phase = .initializing
        }
    }
}

private struct PulseOverlay: View {
    let color: Color
    @State private var pulse = false

    var body: some View {
        ZStack {
            color
                .opacity(pulse ? 0.95 : 0.65)
                .ignoresSafeArea()

            Circle()
                .fill(color)
                .scaleEffect(pulse ? 2.2 : 0.9)
                .blur(radius: 36)
                .opacity(0.95)
                .ignoresSafeArea()

            Circle()
                .stroke(color.opacity(1.0), lineWidth: 42)
                .scaleEffect(pulse ? 1.8 : 0.6)
                .blur(radius: 8)
                .opacity(0.9)
                .ignoresSafeArea()
        }
        .onAppear {
            withAnimation(.easeInOut(duration: 0.7).repeatForever(autoreverses: true)) {
                pulse = true
            }
        }
    }
}

private struct LargePriceView: View {
    let priceText: String

    var body: some View {
        GeometryReader { geo in
            ZStack {
                Color.black

                // Layout text in a landscape-sized box first, then rotate.
                Text(priceText)
                    .font(.system(size: geo.size.height * 2.0, weight: .black, design: .rounded))
                    .minimumScaleFactor(0.001)
                    .lineLimit(1)
                    .foregroundColor(.white)
                    .frame(width: geo.size.height * 0.98, height: geo.size.width * 0.98)
                    .rotationEffect(.degrees(90))
                    .frame(width: geo.size.width, height: geo.size.height)
                    .clipped()
            }
        }
        .ignoresSafeArea()
    }
}
