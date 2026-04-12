import CoreHaptics
import Foundation
import AVFoundation

class HapticManager {
    private var engine: CHHapticEngine?
    private var continuousPlayer: CHHapticAdvancedPatternPlayer?

    init() {
        prepareEngine()
    }

    private func prepareEngine() {
        guard CHHapticEngine.capabilitiesForHardware().supportsHaptics else { 
            print("❌ [Haptics] Hardware does not support Core Haptics.")
            return 
        }
        
        do {
            let audioSession = AVAudioSession.sharedInstance()
            try audioSession.setCategory(.playAndRecord, options: [.mixWithOthers, .defaultToSpeaker])
            try audioSession.setActive(true)
            
            engine = try CHHapticEngine()
            engine?.playsHapticsOnly = true
            
            engine?.resetHandler = { [weak self] in
                try? self?.engine?.start()
            }
            
            try engine?.start()
            print("✅ [Haptics] Core Haptics Engine Started.")
        } catch {
            print("⚠️ [Haptics] Core Haptics Initialization Error: \(error). Falling back to Impact Generator.")
        }
    }

    func startContinuousHaptic() {
        guard let engine = engine else { return }
        
        let intensity = CHHapticEventParameter(parameterID: .hapticIntensity, value: 1.0)
        let sharpness = CHHapticEventParameter(parameterID: .hapticSharpness, value: 1.0)
        let event = CHHapticEvent(eventType: .hapticContinuous, parameters: [intensity, sharpness], relativeTime: 0, duration: 10000)
        
        do {
            let pattern = try CHHapticPattern(events: [event], parameters: [])
            continuousPlayer = try engine.makeAdvancedPlayer(with: pattern)
            continuousPlayer?.loopEnabled = true
            try continuousPlayer?.start(atTime: 0)
        } catch {
            print("⚠️ [Haptics] Failed to start continuous player. Falling back to pulses.")
        }
    }

    func updateHaptic(intensity: Float, sharpness: Float) {
        // Continuous haptic only: no pulse fallback.
        if let player = continuousPlayer {
            let intensityParam = CHHapticDynamicParameter(parameterID: .hapticIntensityControl, value: intensity, relativeTime: 0)
            let sharpnessParam = CHHapticDynamicParameter(parameterID: .hapticSharpnessControl, value: sharpness, relativeTime: 0)
            do {
                try player.sendParameters([intensityParam, sharpnessParam], atTime: 0)
            } catch {
                // Ignore to avoid stalling main loop.
            }
        }
    }

    func stop() {
        try? continuousPlayer?.stop(atTime: 0)
        print("⏹️ [Haptics] Stopped.")
    }
}
