import Foundation
import SwiftUI
import Vision
import YOLO

// MLX LLM imports
import MLX
import MLXLLM
import MLXLMCommon
import MLXHuggingFace
import MLXLMTokenizers

@MainActor
class PipelineManager: ObservableObject {
    @Published var cameraController = YOLOCameraController()

    @Published var isCapturing = false
    @Published var isPaused = false
    @Published var croppedImages: [CroppedDetection] = []

    @Published var formattedOCRResult: String?
    @Published var isProcessingLLM = false

    // MLX LLM Session
    @Published var isModelLoaded = false
    private var modelLoadingTask: Task<Void, Never>?
    private var modelContainer: ModelContainer?
    private var chatSession: ChatSession?

    init() {
        // Load the model in the background
        modelLoadingTask = Task {
            await loadModel()
        }
    }

    private func loadModel() async {
        do {
            print("[PipelineManager] Initial Memory: \(Memory.snapshot().description)")

            // Set a conservative cache limit to prevent excessive growth
            // 5MB is often enough for recycle-reuse on mobile
            Memory.cacheLimit = 5 * 1024 * 1024

            // 1. Try to find the directory as a folder reference (Blue folder in Xcode)
            var modelURL = Bundle.main.url(forResource: "Bonsai-1.7B-mlx-1bit", withExtension: nil)

            // ... (rest of search logic) ...
            if modelURL == nil {
                let directURL = Bundle.main.resourceURL?.appendingPathComponent("Bonsai-1.7B-mlx-1bit")
                if let path = directURL?.path, FileManager.default.fileExists(atPath: path) {
                    modelURL = directURL
                    print("[PipelineManager] Found model via direct resourceURL path.")
                }
            }

            if modelURL == nil {
                if let configURL = Bundle.main.url(forResource: "config", withExtension: "json") {
                    modelURL = configURL.deletingLastPathComponent()
                } else {
                    let enumerator = FileManager.default.enumerator(at: Bundle.main.bundleURL, includingPropertiesForKeys: nil)
                    while let fileURL = enumerator?.nextObject() as? URL {
                        if fileURL.lastPathComponent == "config.json" {
                            modelURL = fileURL.deletingLastPathComponent()
                            break
                        }
                    }
                }
            }

            guard let finalURL = modelURL else {
                print("[PipelineManager] Error: Local model directory not found.")
                return
            }

            print("[PipelineManager] Loading model container...")
            let container = try await loadModelContainer(
                from: finalURL,
                using: TokenizersLoader()
            )
            self.modelContainer = container

            print("[PipelineManager] After Loading Memory: \(Memory.snapshot().description)")

            // Set explicit generation parameters
            let params = GenerateParameters(maxTokens: 256, temperature: 0.7)
            self.chatSession = ChatSession(container, generateParameters: params)

            // Clear cache immediately after loading to release transient buffers
            Memory.clearCache()
            print("[PipelineManager] After ClearCache Memory: \(Memory.snapshot().description)")

            await MainActor.run {
                self.isModelLoaded = true
            }

            print("[PipelineManager] Bonsai local model successfully loaded!")
        } catch {
            print("[PipelineManager] Failed to load local model: \(error)")
        }
    }
    func takePictureAndProcess(latestResult: YOLOResult?) {
        guard !isCapturing else { return }
        print("[Pipeline] Starting capture and process pipeline...")
        let startTime = CACurrentMediaTime()

        isCapturing = true
        isPaused = true

        let frozenResult = latestResult
        cameraController.pauseInference()

        cameraController.capturePhoto(includingOverlays: false) { [weak self] photo in
            guard let self = self else { return }
            let captureTime = CACurrentMediaTime()
            print("[Pipeline] Photo captured in \(String(format: "%.2f", captureTime - startTime))s")

            guard let photo = photo, let frozenResult = frozenResult else {
                print("[Pipeline] Error: No photo or no detections available")
                self.isCapturing = false
                return
            }

            print("[Pipeline] Extracting \(frozenResult.boxes.count) bounding box images...")
            var crops = extractBoundingBoxImages(from: photo, result: frozenResult)

            // Run Vision OCR on each crop
            print("[Pipeline] Running Vision OCR on \(crops.count) crops...")
            let ocrStartTime = CACurrentMediaTime()
            let dispatchGroup = DispatchGroup()
            for i in 0..<crops.count {
                dispatchGroup.enter()
                self.recognizeText(in: crops[i].image) { text in
                    DispatchQueue.main.async {
                        crops[i].recognizedText = text
                        dispatchGroup.leave()
                    }
                }
            }

            dispatchGroup.notify(queue: .main) {
                let ocrEndTime = CACurrentMediaTime()
                print("[Pipeline] OCR completed in \(String(format: "%.2f", ocrEndTime - ocrStartTime))s")
                self.croppedImages = crops

                // Construct combined string for LLM
                let combinedText = crops.compactMap { $0.recognizedText }.joined(separator: "\n")
                if !combinedText.isEmpty {
                    print("[Pipeline] Combined OCR text length: \(combinedText.count) chars")
                    self.isCapturing = false
                    self.formatWithLLM(ocrText: combinedText, pipelineStartTime: startTime)
                } else {
                    print("[Pipeline] No text found in crops, skipping LLM.")
                    self.isCapturing = false
                }
            }
        }
    }

    private func formatWithLLM(ocrText: String, pipelineStartTime: Double) {
        guard !isProcessingLLM else { return }
        Task {
            // Wait for model loading if it is still in progress
            _ = await modelLoadingTask?.value

            guard let session = self.chatSession else {
                print("[Pipeline] Warning: Chat session not yet initialized or failed. LLM correction skipped.")
                return
            }
            
            // Clear previous session history to free up KV cache memory
            // Each OCR correction should be an independent task
            await session.clear()

            print("[Pipeline] LLM Session is ready. Preparing prompt...")
            let llmStartTime = CACurrentMediaTime()
            isProcessingLLM = true

            let prompt = """
            You are a helpful assistant. I have performed OCR on an image, but the text might be disjointed, contain garbled words, or lack correct spacing.

            Here are the OCR results:
            \(ocrText)

            Please correct any obvious OCR errors and output a simplified, grammatically correct and formatted version. Don't add bold or italic text, nor any lists. Don't include any conversational fluff, only the formatted version.
            """

            print("[Pipeline] Sending prompt to LLM (Bonsai). Length: \(prompt.count) chars.")
            // print("[Pipeline] PROMPT: \n\(prompt)") // Optional: Uncomment for full prompt debugging

            do {
                print("[Pipeline] Awaiting session.streamResponse(to:)...")
                var combinedResponse = ""
                let streamStartTime = CACurrentMediaTime()
                var firstTokenReceived = false
                var tokenCount = 0

                for try await chunk in session.streamResponse(to: prompt) {
                    tokenCount += 1
                    if !firstTokenReceived {
                        let ttft = CACurrentMediaTime() - streamStartTime
                        print("[Pipeline] First token received in \(String(format: "%.2f", ttft))s")
                        firstTokenReceived = true
                    }

                    print("[Pipeline] Chunk #\(tokenCount): '\(chunk)'")
                    combinedResponse += chunk
                }

                let llmEndTime = CACurrentMediaTime()
                print("[Pipeline] Stream completed successfully. Total tokens: \(tokenCount), total chars: \(combinedResponse.count)")

                self.formattedOCRResult = combinedResponse
                self.isProcessingLLM = false

                print("[Pipeline] LLM Response received in \(String(format: "%.2f", llmEndTime - llmStartTime))s")
                print("[Pipeline] Total Pipeline Duration: \(String(format: "%.2f", llmEndTime - pipelineStartTime))s")
                print("[Pipeline] FINAL OUTPUT: \(combinedResponse)")
                
                // Clear MLX cache to release intermediate generation buffers
                Memory.clearCache()
                print("[Pipeline] Post-inference Memory: \(Memory.snapshot().description)")
            } catch {
                print("[Pipeline] LLM Error caught: \(error.localizedDescription)")
                print("[Pipeline] Error details: \(error)")
                self.isProcessingLLM = false
                Memory.clearCache()
            }
        }
    }
    func resumeCamera() {
        cameraController.resumeInference()
        isPaused = false
        croppedImages = []
        formattedOCRResult = nil
        isProcessingLLM = false
    }

    private func recognizeText(in image: UIImage, completion: @escaping (String?) -> Void) {
        guard let cgImage = image.cgImage else {
            completion(nil)
            return
        }

        let request = VNRecognizeTextRequest { request, error in
            guard let observations = request.results as? [VNRecognizedTextObservation] else {
                completion(nil)
                return
            }
            let text = observations
                .compactMap { $0.topCandidates(1).first?.string }
                .joined(separator: "\n")
            completion(text.isEmpty ? nil : text)
        }
        request.recognitionLevel = .accurate
        request.usesLanguageCorrection = true

        let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
        DispatchQueue.global(qos: .userInitiated).async {
            try? handler.perform([request])
        }
    }
}

// MARK: - Bounding Box Image Extraction

/// A single cropped detection: the class label, confidence, and the cropped UIImage.
struct CroppedDetection: Identifiable {
    let id = UUID()
    let label: String
    let confidence: Float
    let image: UIImage
    /// Normalized bounding box (xywhn) from the YOLO result
    let normalizedBox: CGRect
    var recognizedText: String?
}

/// Extract sub-images for each detected bounding box from a full camera frame.
func extractBoundingBoxImages(from photo: UIImage, result: YOLOResult) -> [CroppedDetection] {
    guard let cgImage = photo.cgImage else { return [] }

    let imgWidth = CGFloat(cgImage.width)
    let imgHeight = CGFloat(cgImage.height)

    var crops: [CroppedDetection] = []

    for box in result.boxes {
        let x = box.xywhn.origin.x * imgWidth
        let y = box.xywhn.origin.y * imgHeight
        let w = box.xywhn.width * imgWidth
        let h = box.xywhn.height * imgHeight

        let cropRect = CGRect(
            x: max(0, x),
            y: max(0, y),
            width: min(w, imgWidth - max(0, x)),
            height: min(h, imgHeight - max(0, y))
        )

        guard cropRect.width > 0, cropRect.height > 0 else { continue }

        if let croppedCG = cgImage.cropping(to: cropRect) {
            let croppedImage = UIImage(cgImage: croppedCG)
            crops.append(CroppedDetection(
                label: box.cls,
                confidence: box.conf,
                image: croppedImage,
                normalizedBox: box.xywhn
            ))
        }
    }

    return crops
}
