import Foundation
import SwiftUI
import Vision
import YOLO

@MainActor
class PipelineManager: ObservableObject {
    @Published var cameraController = YOLOCameraController()

    @Published var isCapturing = false
    @Published var isPaused = false

    init() {
    }

    func resumeCamera() {
        cameraController.resumeInference()
        isPaused = false
    }
}
