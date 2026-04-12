import AVFoundation
import Foundation
import Speech

@MainActor
final class SpeechInputManager: NSObject, ObservableObject {
    @Published var transcript: String = ""
    @Published var isListening: Bool = false
    @Published var authorizationDenied: Bool = false
    @Published var inputLevel: Float = 0

    private let audioEngine = AVAudioEngine()
    private let recognizer = SFSpeechRecognizer(locale: Locale(identifier: "en-US"))

    var isRecognizerAvailable: Bool {
        recognizer?.isAvailable ?? false
    }
    private var recognitionRequest: SFSpeechAudioBufferRecognitionRequest?
    private var recognitionTask: SFSpeechRecognitionTask?
    private var isTapInstalled = false

    func requestPermissions() async -> Bool {
        let speechStatus = await withCheckedContinuation { continuation in
            SFSpeechRecognizer.requestAuthorization { status in
                continuation.resume(returning: status)
            }
        }

        guard speechStatus == .authorized else {
            authorizationDenied = true
            return false
        }

        let micGranted = await AVAudioApplication.requestRecordPermission()
        authorizationDenied = !micGranted
        return micGranted
    }

    func startListening(onFinalResult: @escaping (String) -> Void) {
        stopListening()

        guard let recognizer, recognizer.isAvailable else {
            return
        }

        do {
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.playAndRecord, mode: .measurement, options: [.duckOthers, .mixWithOthers, .defaultToSpeaker])
            try session.setPreferredSampleRate(44_100)
            try session.setPreferredIOBufferDuration(0.02)
            try session.setActive(true, options: .notifyOthersOnDeactivation)

            let request = SFSpeechAudioBufferRecognitionRequest()
            request.shouldReportPartialResults = true
            request.requiresOnDeviceRecognition = false
            self.recognitionRequest = request

            let inputNode = audioEngine.inputNode
            var format = inputNode.inputFormat(forBus: 0)
            if format.sampleRate <= 0 || format.channelCount == 0 {
                format = inputNode.outputFormat(forBus: 0)
            }

            guard format.sampleRate > 0, format.channelCount > 0 else {
                print("❌ [SpeechInput] Invalid input format: \(format)")
                stopListening()
                return
            }

            inputNode.installTap(onBus: 0, bufferSize: 1024, format: format) { [weak self] buffer, _ in
                self?.recognitionRequest?.append(buffer)

                guard let channelData = buffer.floatChannelData?[0] else { return }
                let frames = Int(buffer.frameLength)
                guard frames > 0 else { return }

                var sum: Float = 0
                for i in 0..<frames {
                    let x = channelData[i]
                    sum += x * x
                }
                let rms = sqrt(sum / Float(frames))
                let normalized = min(1.0, max(0.0, rms * 8.0))

                Task { @MainActor in
                    self?.inputLevel = normalized
                }
            }
            isTapInstalled = true

            audioEngine.prepare()
            try audioEngine.start()
            isListening = true
            transcript = ""

            recognitionTask = recognizer.recognitionTask(with: request) { [weak self] result, error in
                guard let self else { return }

                if let result {
                    let text = result.bestTranscription.formattedString
                    Task { @MainActor in
                        self.transcript = text
                    }

                    if result.isFinal {
                        Task { @MainActor in
                            self.stopListening()
                            onFinalResult(text)
                        }
                    }
                }

                if error != nil {
                    Task { @MainActor in
                        self.stopListening()
                    }
                }
            }
        } catch {
            stopListening()
        }
    }

    func stopListening() {
        if audioEngine.isRunning {
            audioEngine.stop()
        }

        if isTapInstalled {
            audioEngine.inputNode.removeTap(onBus: 0)
            isTapInstalled = false
        }

        recognitionRequest?.endAudio()
        recognitionTask?.cancel()
        recognitionTask = nil
        recognitionRequest = nil
        isListening = false
        inputLevel = 0

        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }
}
