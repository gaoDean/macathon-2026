//
//  QwenVLMManager.swift
//  pepperonipizza
//
//  Wraps MLXVLM for Qwen 3.5 VLM text extraction from images.
//  Loads the bundled model once and reuses for all inferences.
//

import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXVLM
import Tokenizers
import UIKit

/// Bridges swift-tokenizers' Tokenizer protocol to MLXLMCommon's Tokenizer protocol
private struct TokenizerBridge: MLXLMCommon.Tokenizer {
    private let upstream: any Tokenizers.Tokenizer

    init(_ upstream: any Tokenizers.Tokenizer) {
        self.upstream = upstream
    }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        upstream.encode(text: text, addSpecialTokens: addSpecialTokens)
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        upstream.decode(tokenIds: tokenIds, skipSpecialTokens: skipSpecialTokens)
    }

    func convertTokenToId(_ token: String) -> Int? {
        upstream.convertTokenToId(token)
    }

    func convertIdToToken(_ id: Int) -> String? {
        upstream.convertIdToToken(id)
    }

    var bosToken: String? { upstream.bosToken }
    var eosToken: String? { upstream.eosToken }
    var unknownToken: String? { upstream.unknownToken }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        try upstream.applyChatTemplate(
            messages: messages, tools: tools, additionalContext: additionalContext)
    }
}

/// Loads tokenizers from a local directory using swift-tokenizers
private struct LocalTokenizerLoader: MLXLMCommon.TokenizerLoader {
    func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer {
        let upstream = try await AutoTokenizer.from(directory: directory)
        return TokenizerBridge(upstream)
    }
}

// MARK: - Grammar-Constrained Logit Processor

/// A LogitProcessor that restricts the model's output vocabulary to only
/// tokens that decode to allowed characters (digits 0-9 and ".") plus EOS.
///
/// This works at the logit level: before sampling, every disallowed token's
/// logit is set to -inf, so the model literally cannot produce it.
class GrammarMaskProcessor: LogitProcessor {
    /// Pre-computed mask: 0.0 for allowed tokens, -inf for disallowed.
    /// Lazy initialized on the first step to safely capture `vocabSize`.
    var mask: MLXArray?
    let tokenizer: any MLXLMCommon.Tokenizer

    init(tokenizer: any MLXLMCommon.Tokenizer) {
        self.tokenizer = tokenizer
    }

    // No-op
    func prompt(_ prompt: MLXArray) {}

    func process(logits: MLXArray) -> MLXArray {
        let vocabSize = logits.dim(-1)
        
        if mask == nil {
            let allowedChars = Set("0123456789.")
            var maskValues = [Float](repeating: -Float.infinity, count: vocabSize)

            var allowedCount = 0
            for id in 0..<vocabSize {
                if let eosToken = tokenizer.eosToken,
                   let eosId = tokenizer.convertTokenToId(eosToken),
                   id == eosId {
                    maskValues[id] = 0.0
                    allowedCount += 1
                    continue
                }

                let decoded = tokenizer.decode(tokenIds: [id])
                let trimmed = decoded.trimmingCharacters(in: .whitespaces)

                if !trimmed.isEmpty && trimmed.allSatisfy({ allowedChars.contains($0) }) {
                    maskValues[id] = 0.0
                    allowedCount += 1
                }
            }

            print("🔒 [Grammar] Built logit mask: \(allowedCount) tokens allowed out of \(vocabSize)")
            self.mask = MLXArray(maskValues).reshaped(1, vocabSize)
        }

        return logits + mask!
    }

    // No-op
    func didSample(token: MLXArray) {}
}

// MARK: - VLM Manager

@MainActor
class QwenVLMManager: ObservableObject {
    @Published var isModelLoaded = false
    @Published var isProcessing = false
    @Published var extractedText = ""
    @Published var loadError: String?
    @Published var streamingText = ""

    private var modelContainer: ModelContainer?

    /// Load the Qwen3.5-0.8B-MLX-4bit model from the app bundle.
    func loadModel() async {
        guard !isModelLoaded else { return }

        print("📦 [VLM] Loading Qwen3.5-0.8B-MLX-4bit from bundle...")

        // Xcode 16 flattens synchronized folders into the root of the app bundle
        let modelURL = Bundle.main.bundleURL
        
        let configURL = modelURL.appendingPathComponent("config.json")
        guard FileManager.default.fileExists(atPath: configURL.path) else {
            let error = "VLM config.json not found in bundle"
            print("❌ [VLM] \(error)")
            self.loadError = error
            return
        }

        do {
            let container = try await VLMModelFactory.shared.loadContainer(
                from: modelURL,
                using: LocalTokenizerLoader()
            )
            self.modelContainer = container
            self.isModelLoaded = true
            print("✅ [VLM] Model loaded successfully")
        } catch {
            let errorMsg = "Failed to load VLM: \(error.localizedDescription)"
            print("❌ [VLM] \(errorMsg)")
            self.loadError = errorMsg
        }
    }

    /// Extract price text from a UIImage using the VLM with grammar-constrained decoding.
    /// Only digits and "." can be output by the model.
    func extractText(from image: UIImage) async -> String {
        guard let container = modelContainer else {
            return "[Error: Model not loaded]"
        }

        guard !isProcessing else {
            return "[Error: Already processing]"
        }

        isProcessing = true
        streamingText = ""
        extractedText = ""

        // Strictly constrain MLX GPU caching on mobile devices
        MLX.GPU.set(cacheLimit: 100 * 1024 * 1024)

        defer {
            isProcessing = false
            MLX.GPU.clearCache()
        }

        do {
            print("🕒 [VLM] Starting price extraction...")
            let startTime = CFAbsoluteTimeGetCurrent()

            // Convert UIImage to CIImage for the VLM
            guard let ciImage = CIImage(image: image) else {
                print("❌ [VLM] Failed to convert UIImage to CIImage.")
                return "[Error: Could not convert image]"
            }

            // Build user input with image
            let userInput = UserInput(
                chat: [
                    .user(
                        "Extract the primary price from this supermarket price label. Output ONLY the numerical price using digits and a decimal point. Do not include currency symbols, units, or any other text.",
                        images: [.ciImage(ciImage)]
                    )
                ],
                processing: .init(resize: CGSize(width: 512, height: 512))
            )

            // Prepare input (tokenize + process image)
            let inputStartTime = CFAbsoluteTimeGetCurrent()
            let input = try await container.prepare(input: userInput)
            print("✅ [VLM] Input preparation complete. Time: \(String(format: "%.2f", CFAbsoluteTimeGetCurrent() - inputStartTime))s")

            // Use container.perform to get direct access to model/tokenizer
            // so we can inject our custom GrammarMaskProcessor
            let generateStartTime = CFAbsoluteTimeGetCurrent()

            let stream: AsyncStream<Generation> = try await container.perform { context in
                let grammarProcessor = GrammarMaskProcessor(tokenizer: context.tokenizer)

                let parameters = GenerateParameters(
                    maxTokens: 32,       // Prices are short — no need for 512
                    kvBits: 4,
                    temperature: 0.1
                )

                // Create TokenIterator with our custom processor injected
                let iterator = try TokenIterator(
                    input: input,
                    model: context.model,
                    processor: grammarProcessor,
                    sampler: parameters.sampler(),
                    prefillStepSize: parameters.prefillStepSize,
                    maxTokens: parameters.maxTokens
                )

                // Generate the stream using the low-level generateTask API
                let (stream, _) = generateTask(
                    promptTokenCount: input.text.tokens.size,
                    modelConfiguration: context.configuration,
                    tokenizer: context.tokenizer,
                    iterator: iterator
                )
                return stream
            }

            print("✅ [VLM] Generation stream created with grammar masking. Awaiting first token...")

            var result = ""
            var firstTokenReceived = false
            for await generation in stream {
                if !firstTokenReceived {
                    print("✅ [VLM] First token received! Prefill Time: \(String(format: "%.2f", CFAbsoluteTimeGetCurrent() - generateStartTime))s.")
                    firstTokenReceived = true
                }
                
                switch generation {
                case .chunk(let text):
                    result += text
                    self.streamingText = result
                case .info(let info):
                    print("📊 [VLM] Generation Complete: \(info.tokensPerSecond) tokens/sec. Prompt eval: \(info.promptTokensPerSecond) tokens/sec")
                case .toolCall:
                    break
                }
            }

            print("✅ [VLM] Finished extraction in \(String(format: "%.2f", CFAbsoluteTimeGetCurrent() - startTime))s")

            let cleaned = result.trimmingCharacters(in: .whitespacesAndNewlines)
            self.extractedText = cleaned
            return cleaned
        } catch {
            let errorMsg = "[Error: \(error.localizedDescription)]"
            self.extractedText = errorMsg
            return errorMsg
        }
    }
}
