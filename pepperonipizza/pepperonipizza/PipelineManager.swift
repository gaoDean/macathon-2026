import Foundation
import SwiftUI
// YOLOE integration commented out — preserved for future use
// import Vision
// import YOLO

struct FilteredDetection {
    var box: CGRect
    var confidence: Float
}

@MainActor
class PipelineManager: ObservableObject {
    // YOLOE camera controller commented out — preserved for future use
    // @Published var cameraController = YOLOCameraController()
    @Published var isPaused = false
    @Published var targetLabel: String = ""
    @Published var filteredDetection: FilteredDetection?

    private var hapticManager = HapticManager()
    private let alpha: CGFloat = 0.2
    private let decayFactor: Float = 0.9

    init() {
    }

    func resumeCamera() {
        // cameraController.resumeInference()
        isPaused = false
    }

    func startScanning(for label: String) {
        print("🎯 [Scanning] Starting for label: '\(label)'")
        self.targetLabel = label.lowercased().trimmingCharacters(in: .whitespaces)
        self.isPaused = false
        hapticManager.startContinuousHaptic()
    }

    func stopScanning() {
        print("🛑 [Scanning] Stopping.")
        hapticManager.stop()
        filteredDetection = nil
        targetLabel = ""
    }

    // YOLOE result processing commented out — preserved for future use
    /*
    func updateTarget(with result: YOLOResult) {
        guard !targetLabel.isEmpty else { return }
        // print("🔍 [Scanning] Processing result with \(result.boxes.count) boxes...")

        // Filter for targetLabel
        let matches = result.boxes.filter { $0.cls.lowercased().contains(targetLabel) || targetLabel.contains($0.cls.lowercased()) }

        if let bestMatch = matches.max(by: { $0.conf < $1.conf }) {
            // Apply EMA
            let newBox = bestMatch.xywhn
            let newConf = bestMatch.conf

            if let current = filteredDetection {
                let smoothedBox = CGRect(
                    x: current.box.origin.x * (1 - alpha) + newBox.origin.x * alpha,
                    y: current.box.origin.y * (1 - alpha) + newBox.origin.y * alpha,
                    width: current.box.size.width * (1 - alpha) + newBox.size.width * alpha,
                    height: current.box.size.height * (1 - alpha) + newBox.size.height * alpha
                )
                let smoothedConf = current.confidence * (1 - Float(alpha)) + newConf * Float(alpha)
                filteredDetection = FilteredDetection(box: smoothedBox, confidence: smoothedConf)
            } else {
                filteredDetection = FilteredDetection(box: newBox, confidence: newConf)
            }
        } else {
            // Decay
            if var current = filteredDetection {
                current.confidence *= decayFactor
                if current.confidence < 0.05 {
                    filteredDetection = nil
                } else {
                    filteredDetection = current
                }
            }
        }

        updateHaptics()
    }
    */

    private func updateHaptics() {
        guard let detection = filteredDetection else {
            hapticManager.updateHaptic(intensity: 0, sharpness: 0)
            return
        }

        // Intensity logic: Area * Centering^2 * Confidence
        let area = Float(detection.box.width * detection.box.height)

        // Centering: 1.0 - distance from (0.5, 0.5)
        let centerX = Float(detection.box.midX)
        let centerY = Float(detection.box.midY)
        let dx = centerX - 0.5
        let dy = centerY - 0.5
        let dist = sqrt(dx*dx + dy*dy)
        let centering = max(0, 1.0 - (dist / 1)) // Sharper centering falloff

        let magnitude = area * pow(Float(centering), 2) * detection.confidence

        // Map to [0, 1] - boosting significantly to be noticeable
        let intensity = min(1, magnitude * 40.0)
        let sharpness = Float(centering) // Crisper when centered

        // print("[Haptics] Magnitude: \(magnitude), Intensity: \(intensity), Sharpness: \(sharpness)")
        hapticManager.updateHaptic(intensity: intensity, sharpness: sharpness)
    }
}
