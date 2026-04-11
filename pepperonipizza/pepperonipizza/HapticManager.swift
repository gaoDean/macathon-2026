import CoreHaptics
import Foundation
import AVFoundation
import UIKit

class HapticManager {
    private var engine: CHHapticEngine?
    private var continuousPlayer: CHHapticAdvancedPatternPlayer?
    private let impactGenerator = UIImpactFeedbackGenerator(style: .heavy)
    
    // Fallback pulse properties
    private var lastPulseTime: Date = Date()
    private var pulseInterval: TimeInterval = 1.0 // 1 second between pulses at min intensity
    private var lastIntensity: Float = 0.0

    init() {
        prepareEngine()
        impactGenerator.prepare()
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
        // Prepare impact generator as backup
        impactGenerator.prepare()
        
        guard let engine = engine else { return }
        
        let intensity = CHHapticEventParameter(parameterID: .hapticIntensity, value: 0.5)
        let sharpness = CHHapticEventParameter(parameterID: .hapticSharpness, value: 0.5)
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
        lastIntensity = intensity
        
        // 1. Try Core Haptics Update
        if let player = continuousPlayer {
            let intensityParam = CHHapticDynamicParameter(parameterID: .hapticIntensityControl, value: intensity, relativeTime: 0)
            let sharpnessParam = CHHapticDynamicParameter(parameterID: .hapticSharpnessControl, value: sharpness, relativeTime: 0)
            do {
                try player.sendParameters([intensityParam, sharpnessParam], atTime: 0)
            } catch {
                // Ignore and fall through to fallback
            }
        }
        
        // 2. Pulse Fallback (Always active as an extra signal if intensity > 0.1)
        // High intensity = high frequency pulses
        if intensity > 0.1 {
            let now = Date()
            // Map 0.1 -> 1.0s to 1.0 -> 0.1s interval
            let targetInterval = max(0.08, 1.1 - Double(intensity)) 
            
            if now.timeIntervalSince(lastPulseTime) >= targetInterval {
                impactGenerator.impactOccurred(intensity: CGFloat(intensity))
                lastPulseTime = now
            }
        }
    }

    func stop() {
        try? continuousPlayer?.stop(atTime: 0)
        print("⏹️ [Haptics] Stopped.")
    }
}
