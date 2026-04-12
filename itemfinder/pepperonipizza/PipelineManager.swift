import Foundation
import SwiftUI

struct FilteredDetection {
    var box: CGRect
    var confidence: Float
}

@MainActor
final class PipelineManager: ObservableObject {
    @Published var targetLabel: String = ""
    @Published var filteredDetection: FilteredDetection?
    @Published var guidanceScore: Float = 0
    @Published var directionText: String = "Say an object to begin"

    private let hapticManager = HapticManager()
    private let alpha: CGFloat = 0.25
    private let decayFactor: Float = 0.9

    func startScanning(for label: String) {
        targetLabel = label.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        filteredDetection = nil
        guidanceScore = 0
        directionText = "Searching for \(targetLabel)"
        hapticManager.startContinuousHaptic()
    }

    func stopScanning() {
        hapticManager.stop()
        filteredDetection = nil
        guidanceScore = 0
        directionText = "Say an object to begin"
        targetLabel = ""
    }

    func update(with hit: YOLOESegmentHit?) {
        if let hit {
            let newBox = hit.normalizedBox
            let newConf = hit.confidence

            if let current = filteredDetection {
                let smoothedBox = CGRect(
                    x: current.box.origin.x * (1 - alpha) + newBox.origin.x * alpha,
                    y: current.box.origin.y * (1 - alpha) + newBox.origin.y * alpha,
                    width: current.box.width * (1 - alpha) + newBox.width * alpha,
                    height: current.box.height * (1 - alpha) + newBox.height * alpha
                )
                let smoothedConf = current.confidence * (1 - Float(alpha)) + newConf * Float(alpha)
                filteredDetection = FilteredDetection(box: smoothedBox, confidence: smoothedConf)
            } else {
                filteredDetection = FilteredDetection(box: newBox, confidence: newConf)
            }
        } else {
            if var current = filteredDetection {
                current.confidence *= decayFactor
                filteredDetection = current.confidence < 0.05 ? nil : current
            }
        }

        updateGuidanceAndHaptics()
    }

    var guidanceColor: Color {
        if guidanceScore < 0.25 { return .red }
        if guidanceScore < 0.5 { return .orange }
        if guidanceScore < 0.75 { return .yellow }
        return .green
    }

    private func updateGuidanceAndHaptics() {
        guard let detection = filteredDetection else {
            guidanceScore = 0
            directionText = "Move camera slowly"
            hapticManager.updateHaptic(intensity: 0, sharpness: 0)
            return
        }

        let centerX = Float(detection.box.midX)
        let centerY = Float(detection.box.midY)
        let dx = centerX - 0.5
        let dy = centerY - 0.5
        let dist = sqrt(dx * dx + dy * dy)
        let centering = max(0, 1.0 - (dist / 0.5))

        let area = Float(detection.box.width * detection.box.height)
        let proximity = min(1.0, area / 0.25)

        let score = min(1.0, 0.5 * centering + 0.3 * proximity + 0.2 * detection.confidence)
        guidanceScore = score

        if abs(dx) < 0.08 && abs(dy) < 0.08 {
            directionText = proximity > 0.75 ? "Target is right in front of you" : "Keep straight"
        } else if abs(dx) > abs(dy) {
            directionText = dx > 0 ? "Move right" : "Move left"
        } else {
            directionText = dy > 0 ? "Move down" : "Move up"
        }

        // Boost top-end haptics so "very close and centered" feels much stronger.
        let intensity = min(1.0, max(0.12, pow(score, 0.72)))
        let sharpness = min(1.0, max(0.25, pow(centering, 0.85)))
        hapticManager.updateHaptic(intensity: intensity, sharpness: sharpness)
    }
}
