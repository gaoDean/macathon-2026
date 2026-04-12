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
    var mask: MLXArray?
    let tokenizer: any MLXLMCommon.Tokenizer
    let allowedChars: Set<Character>
    let allowEOS: Bool

    init(tokenizer: any MLXLMCommon.Tokenizer, allowedChars: Set<Character>, allowEOS: Bool) {
        self.tokenizer = tokenizer
        self.allowedChars = allowedChars
        self.allowEOS = allowEOS
    }

    // No-op
    func prompt(_ prompt: MLXArray) {}

    func process(logits: MLXArray) -> MLXArray {
        let vocabSize = logits.dim(-1)
        
        if mask == nil {
            var maskValues = [Float](repeating: -Float.infinity, count: vocabSize)
            let eosId = tokenizer.eosToken.flatMap { tokenizer.convertTokenToId($0) }
            
            var allowedCount = 0
            for id in 0..<vocabSize {
                if allowEOS, let eos = eosId, id == eos {
                    maskValues[id] = 0.0
                    allowedCount += 1
                    continue
                }

                let decoded = tokenizer.decode(tokenIds: [id])
                // Qwen treats spaces explicitly, stripping whitespaces ensures we only validate the core payload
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

    func unloadModel() {
        modelContainer = nil
        isModelLoaded = false
        MLX.GPU.clearCache()
        print("🧹 [VLM] Model unloaded")
    }

    /// Extract price text from a UIImage using the VLM with grammar-constrained decoding.
    /// Only digits and "." can be output by the model.
    func extractText(from image: UIImage) async -> String {
        if modelContainer == nil {
            await loadModel()
        }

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

            // Use container.perform to orchestrate two separate generations manually
            // while holding the KV Cache perfectly in memory.
            let finalOutput: String = try await container.perform { context in
                let parameters = GenerateParameters(maxTokens: 16, kvBits: 4, temperature: 0.1)
                let eosId = context.tokenizer.eosToken.flatMap { context.tokenizer.convertTokenToId($0) }
                
                print("🕒 [VLM] Starting PHASE 1: Price Extraction")
                let userInput1 = UserInput(
                    chat: [.user("Extract the primary price from this supermarket price label. Output ONLY the numerical price using digits and a decimal point. Do not include currency symbols, units, or any other text.", images: [.ciImage(ciImage)])],
                    processing: .init(resize: CGSize(width: 512, height: 512))
                )
                let input1 = try await context.processor.prepare(input: userInput1)
                
                // Initialize cache once, will be shared across both generations
                let cache = context.model.newCache(parameters: parameters)
                
                let priceProcessor = GrammarMaskProcessor(tokenizer: context.tokenizer, allowedChars: Set("0123456789."), allowEOS: true)
                var iterator1 = try TokenIterator(
                    input: input1, model: context.model, cache: cache,
                    processor: priceProcessor, sampler: parameters.sampler(), maxTokens: parameters.maxTokens
                )
                
                var priceStr = ""
                var priceTokens = [Int]()
                while let token = iterator1.next() {
                    priceTokens.append(token)
                    if token == eosId { break }
                    let decoded = context.tokenizer.decode(tokenIds: [token])
                    priceStr += decoded
                    
                    let streamOut = "Price: $\(priceStr)"
                    await MainActor.run { self.streamingText = streamOut }
                }

                print("✅ [VLM] Phase 1 Complete. Price: \(priceStr). Starting PHASE 2...")
                
                // // PHASE 2: DISCOUNT STRATEGY
                // // We manually append the Qwen chat template tags to seamlessly inject the follow-up prompt
                // var nextPromptString = ""
                // if priceTokens.last != eosId {
                //     nextPromptString += "<|im_end|>"
                // }
                // nextPromptString += "\n<|im_start|>user\nWhat is the discount on this label? Choose strictly one from: [no discount, 5%, 10%, 20%, 25%, 30%, 40%, 50%, 60%, 75%, 80%]. Output ONLY the discount. No other text.<|im_end|>\n<|im_start|>assistant\n"
                
                // let nextTokens = context.tokenizer.encode(text: nextPromptString, addSpecialTokens: false)
                // let input2 = LMInput(tokens: MLXArray(nextTokens).reshaped(1, -1))
                
                // let discountProcessor = GrammarMaskProcessor(tokenizer: context.tokenizer, allowedChars: Set("0123456789%nodiscut "), allowEOS: true)
                // var iterator2 = try TokenIterator(
                //     input: input2, model: context.model, cache: cache,  // Use identical prefilled cache
                //     processor: discountProcessor, sampler: parameters.sampler(), maxTokens: parameters.maxTokens
                // )
                
                // var discountStr = ""
                // while let token = iterator2.next() {
                //     if token == eosId { break }
                //     let decoded = context.tokenizer.decode(tokenIds: [token])
                //     discountStr += decoded
                    
                //     let streamOut = "Price: $\(priceStr)\nDiscount: \(discountStr)"
                //     await MainActor.run { self.streamingText = streamOut }
                // }
                
                // print("✅ [VLM] Phase 2 Complete. Discount: \(discountStr).")
                
                // return "Price: $\(priceStr.trimmingCharacters(in: .whitespaces))\nDiscount: \(discountStr.trimmingCharacters(in: .whitespaces))"
                return "Price: $\(priceStr.trimmingCharacters(in: .whitespaces))\n"
            }

            print("✅ [VLM] Finished extraction in \(String(format: "%.2f", CFAbsoluteTimeGetCurrent() - startTime))s")

            self.extractedText = finalOutput
            return finalOutput
        } catch {
            let errorMsg = "[Error: \(error.localizedDescription)]"
            self.extractedText = errorMsg
            return errorMsg
        }
    }
}
