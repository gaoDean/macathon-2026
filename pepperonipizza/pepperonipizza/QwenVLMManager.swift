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

    /// Extract text from a UIImage using the VLM.
    /// Image should already be compressed to 680x680.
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

        // Strictly constrain MLX GPU caching on mobile devices (e.g. max 100MB of extra cache)
        MLX.GPU.set(cacheLimit: 100 * 1024 * 1024)

        defer {
            isProcessing = false
            // Clear MLX cache to free memory after inference
            MLX.GPU.clearCache()
        }

        do {
            print("🕒 [VLM] Starting text extraction...")
            let startTime = CFAbsoluteTimeGetCurrent()

            // Convert UIImage to CIImage for the VLM
            guard let ciImage = CIImage(image: image) else {
                print("❌ [VLM] Failed to convert UIImage to CIImage.")
                return "[Error: Could not convert image]"
            }
            print("🕒 [VLM] Image converted. Readying input (resizing/tokenizing).")

            // Build user input with image
            // Reduced to 512x512 to halve the number of visual tokens (and KV cache memory footprint)
            let userInput = UserInput(
                chat: [
                    .user(
                        "Extract all text visible in this image. Output only the extracted text, nothing else. If no text is found, output 'No text found.'",
                        images: [.ciImage(ciImage)]
                    )
                ],
                processing: .init(resize: CGSize(width: 512, height: 512))
            )

            // Prepare input
            let inputStartTime = CFAbsoluteTimeGetCurrent()
            let input = try await container.prepare(input: userInput)
            print("✅ [VLM] Input preparation complete. Time: \(String(format: "%.2f", CFAbsoluteTimeGetCurrent() - inputStartTime))s. Starting inference on GPU.")

            let parameters = GenerateParameters(
                maxTokens: 512,
                kvBits: 4,     // Quantize KV cache to 4-bits -> saves massive amount of memory
                temperature: 0.1  // Low temperature for factual extraction
            )

            let generateStartTime = CFAbsoluteTimeGetCurrent()
            let stream = try await container.generate(
                input: input,
                parameters: parameters
            )
            print("✅ [VLM] Generation stream created. Awaiting first token... (Prompt evaluation happens here)")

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

            // Clean up thinking tags if present
            let cleaned = cleanThinkingTags(result)
            self.extractedText = cleaned
            return cleaned
        } catch {
            let errorMsg = "[Error: \(error.localizedDescription)]"
            self.extractedText = errorMsg
            return errorMsg
        }
    }

    /// Remove <think>...</think> tags from model output
    private func cleanThinkingTags(_ text: String) -> String {
        var result = text

        // Remove <think>...</think> blocks (Qwen3.5 thinking mode)
        if let thinkStart = result.range(of: "<think>"),
           let thinkEnd = result.range(of: "</think>") {
            let endIndex = thinkEnd.upperBound
            result.removeSubrange(thinkStart.lowerBound..<endIndex)
        }

        return result.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
