import CoreImage
import Foundation
import QuartzCore
import UIKit
import YOLO

struct YOLOESegmentHit {
    let normalizedBox: CGRect
    let label: String
    let confidence: Float
    let areaRatio: CGFloat
}


@MainActor
final class YOLOEManager: ObservableObject {
    @Published var isModelLoaded = false
    @Published var isLoading = false

    @Published var confidenceThreshold: Double = 0.70 {
        didSet { model?.setConfidenceThreshold(confidenceThreshold) }
    }
    @Published var iouThreshold: Double = 0.45 {
        didSet { model?.setIouThreshold(iouThreshold) }
    }

    private var model: YOLO?
    private var isInferencing = false
    private var lastInferenceAt: CFTimeInterval = 0
    private let minInterval: CFTimeInterval = 0.2 // 5 FPS cap

    func loadModel() async {
        guard !isModelLoaded, !isLoading else { return }
        isLoading = true
        defer { isLoading = false }

        let modelSpecifier: String
        if let packageURL = Bundle.main.url(forResource: "yoloe-26m-seg", withExtension: "mlpackage", subdirectory: "YOLOE") ??
            Bundle.main.url(forResource: "yoloe-26m-seg", withExtension: "mlpackage") {
            modelSpecifier = packageURL.path
            print("📦 [YOLOE] Loading from mlpackage: \(packageURL.path)")
        } else if let compiledURL = Bundle.main.url(forResource: "yoloe-26m-seg", withExtension: "mlmodelc") {
            // YOLO initializer does not treat absolute .mlmodelc paths as direct file inputs,
            // so pass the resource base name for bundle lookup.
            modelSpecifier = "yoloe-26m-seg"
            print("📦 [YOLOE] Found mlmodelc at: \(compiledURL.path)")
            print("📦 [YOLOE] Loading by bundle resource name: \(modelSpecifier)")
        } else {
            // Name-based fallback if copied at bundle root in unusual build setups.
            modelSpecifier = "yoloe-26m-seg"
            print("⚠️ [YOLOE] Falling back to name lookup: yoloe-26m-seg")
        }

        let loaded: YOLO? = await withCheckedContinuation { continuation in
            let lock = NSLock()
            var resumed = false
            var pendingLoader: YOLO?

            func finish(_ value: YOLO?) {
                lock.lock()
                defer { lock.unlock() }
                guard !resumed else { return }
                resumed = true
                pendingLoader = nil // release temp loader reference
                continuation.resume(returning: value)
            }

            // IMPORTANT: keep a strong reference until completion fires.
            pendingLoader = YOLO(modelSpecifier, task: .segment) { result in
                switch result {
                case .success(let yolo):
                    finish(yolo)
                case .failure(let error):
                    print("❌ [YOLOE] Failed to load: \(error.localizedDescription)")
                    finish(nil)
                }
            }

            // Safety timeout fallback.
            DispatchQueue.main.asyncAfter(deadline: .now() + 12) {
                if !resumed {
                    print("⚠️ [YOLOE] Load timeout fallback fired")
                }
                finish(nil)
            }
        }

        model = loaded
        model?.setConfidenceThreshold(confidenceThreshold)
        model?.setIouThreshold(iouThreshold)
        model?.setNumItemsThreshold(8)

        isModelLoaded = (model != nil)
        if isModelLoaded {
            print("✅ [YOLOE] Model loaded")
        }
    }

    func unloadModel() {
        model = nil
        isModelLoaded = false
        isInferencing = false
        print("🧹 [YOLOE] Model unloaded")
    }

    func analyzeFrame(
        in pixelBuffer: CVPixelBuffer,
        targetLabel: String,
        minAreaRatio: CGFloat,
        minConfidence: Float = 0.70
    ) async -> YOLOESegmentHit? {
        guard let model else { return nil }
        guard !isInferencing else { return nil }

        let now = CACurrentMediaTime()
        guard now - lastInferenceAt >= minInterval else { return nil }
        lastInferenceAt = now
        isInferencing = true
        defer { isInferencing = false }

        let target = targetLabel.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        guard !target.isEmpty else { return nil }

        return await Task.detached(priority: .userInitiated) {
            let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
            let result = model(ciImage)

            let matches = result.boxes.filter { box in
                let cls = box.cls.lowercased()
                let labelMatches = cls.contains(target) || target.contains(cls)
                return labelMatches && box.conf >= minConfidence
            }

            guard let best = matches.max(by: {
                let lhs = $0.conf * Float($0.xywhn.width * $0.xywhn.height)
                let rhs = $1.conf * Float($1.xywhn.width * $1.xywhn.height)
                return lhs < rhs
            }) else {
                return nil
            }

            let area = best.xywhn.width * best.xywhn.height
            guard area >= minAreaRatio else { return nil }

            return YOLOESegmentHit(
                normalizedBox: best.xywhn,
                label: best.cls,
                confidence: best.conf,
                areaRatio: area
            )
        }.value
    }

    static func cropNormalizedRect(from pixelBuffer: CVPixelBuffer, normalizedBox: CGRect) -> UIImage? {
        let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
        let extent = ciImage.extent

        // Vision-style normalized coordinates are bottom-left based.
        let rect = CGRect(
            x: max(0, min(1, normalizedBox.minX)) * extent.width,
            y: max(0, min(1, 1.0 - normalizedBox.maxY)) * extent.height,
            width: max(0, min(1, normalizedBox.width)) * extent.width,
            height: max(0, min(1, normalizedBox.height)) * extent.height
        ).integral

        guard rect.width > 1, rect.height > 1 else { return nil }
        let clipped = rect.intersection(extent)
        guard !clipped.isNull, clipped.width > 1, clipped.height > 1 else { return nil }

        let context = CIContext()
        guard let cgImage = context.createCGImage(ciImage, from: clipped) else { return nil }
        return UIImage(cgImage: cgImage)
    }
}
