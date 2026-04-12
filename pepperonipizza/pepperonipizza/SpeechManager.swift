import AVFoundation
import Foundation

@MainActor
final class SpeechManager: ObservableObject {
    private let synthesizer = AVSpeechSynthesizer()

    private func configureAudioSessionIfNeeded() {
        let session = AVAudioSession.sharedInstance()
        do {
            try session.setCategory(.playback, mode: .spokenAudio, options: [.duckOthers])
            try session.setActive(true)
        } catch {
            print("❌ [Speech] Audio session setup failed: \(error.localizedDescription)")
        }
    }

    func speakPrice(_ priceText: String) {
        configureAudioSessionIfNeeded()

        let utterance = AVSpeechUtterance(string: priceText)
        utterance.rate = 0.62
        utterance.voice = AVSpeechSynthesisVoice(language: "en-US")
        utterance.volume = 1.0

        print("🔊 [Speech] Speaking: \(priceText)")
        synthesizer.stopSpeaking(at: .immediate)
        synthesizer.speak(utterance)
    }
}
