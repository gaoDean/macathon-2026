import CoreHaptics
import Foundation

class HapticManager {
    private var engine: CHHapticEngine?
    private var continuousPlayer: CHHapticAdvancedPatternPlayer?

    init() {
        prepareEngine()
    }

    private func prepareEngine() {
        guard CHHapticEngine.capabilitiesForHardware().supportsHaptics else { return }
        do {
            engine = try CHHapticEngine()
            engine?.stoppedHandler = { reason in
                print("Haptic Engine Stopped: \(reason)")
            }
            engine?.resetHandler = { [weak self] in
                print("Haptic Engine Reset")
                try? self?.engine?.start()
            }
            try engine?.start()
        } catch {
            print("Haptic Engine Error: \(error)")
        }
    }

    func startContinuousHaptic() {
        guard let engine = engine else { return }
        
        // Create a continuous haptic event
        let intensity = CHHapticEventParameter(parameterID: .hapticIntensity, value: 0)
        let sharpness = CHHapticEventParameter(parameterID: .hapticSharpness, value: 0)
        
        let event = CHHapticEvent(eventType: .hapticContinuous, parameters: [intensity, sharpness], relativeTime: 0, duration: 100)
        
        do {
            let pattern = try CHHapticPattern(events: [event], parameters: [])
            continuousPlayer = try engine.makeAdvancedPlayer(with: pattern)
            continuousPlayer?.loopEnabled = true
            try continuousPlayer?.start(atTime: 0)
        } catch {
            print("Failed to start continuous haptic: \(error)")
        }
    }

    func updateHaptic(intensity: Float, sharpness: Float) {
        guard let player = continuousPlayer else { return }
        
        let intensityParam = CHHapticDynamicParameter(parameterID: .hapticIntensityControl, value: intensity, relativeTime: 0)
        let sharpnessParam = CHHapticDynamicParameter(parameterID: .hapticSharpnessControl, value: sharpness, relativeTime: 0)
        
        do {
            try player.sendParameters([intensityParam, sharpnessParam], atTime: 0)
        } catch {
            print("Failed to update haptic parameters: \(error)")
        }
    }

    func stop() {
        try? continuousPlayer?.stop(atTime: 0)
    }
}
