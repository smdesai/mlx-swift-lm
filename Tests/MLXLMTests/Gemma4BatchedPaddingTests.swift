// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXVLM

/// MLXVLM's Gemma 4 in a left-padded batch, as `BatchGenerator` runs new prompts: each row's
/// logits must match that prompt run alone with the model's own caches. Prompts longer than the
/// sliding window caught the attention rotating by the batch cache's scalar `offset`, which
/// `BatchRotatingKVCache` caps at the window, instead of each row's `ropeOffset`.
struct Gemma4BatchedPaddingTests {

    /// The tiny model of `Gemma4ChunkedPrefillTests`, in f32: [sliding, sliding, full, sliding,
    /// sliding, full], the last two KV-shared, sliding window 8.
    private static func makeTinyModel() throws -> Gemma4 {
        let json = """
            {
                "text_config": {
                    "hidden_size": 64,
                    "num_hidden_layers": 6,
                    "intermediate_size": 128,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 1,
                    "head_dim": 16,
                    "global_head_dim": 32,
                    "vocab_size": 200,
                    "vocab_size_per_layer_input": 200,
                    "num_kv_shared_layers": 2,
                    "hidden_size_per_layer_input": 8,
                    "sliding_window": 8,
                    "sliding_window_pattern": 3,
                    "max_position_embeddings": 4096
                },
                "vision_config": {
                    "num_hidden_layers": 1,
                    "hidden_size": 16,
                    "intermediate_size": 32,
                    "num_attention_heads": 2,
                    "head_dim": 8,
                    "position_embedding_size": 64
                }
            }
            """
        let config = try JSONDecoder().decode(Gemma4Configuration.self, from: Data(json.utf8))
        return withRandomState(MLXRandom.RandomState(seed: 42)) { Gemma4(config) }
    }

    private static func tokens(_ count: Int, seed: Int) -> [Int] {
        (0 ..< count).map { ($0 * 7 + seed * 13 + 3) % 199 }
    }

    /// Logits of each decode step: every prompt token but the last fills the cache, then the last
    /// token and each continuation token go in one at a time.
    private static func decodeLogits(
        _ model: Gemma4, prompt: MLXArray, continuation: MLXArray, cache: [KVCache]
    ) -> [MLXArray] {
        let n = prompt.dim(1)
        _ = model(prompt[0..., ..<(n - 1)], cache: cache)
        var steps = [model(prompt[0..., (n - 1)...], cache: cache)[0..., -1, 0...]]
        for j in 0 ..< continuation.dim(1) {
            steps.append(model(continuation[0..., j ..< (j + 1)], cache: cache)[0..., -1, 0...])
        }
        eval(steps)
        return steps
    }

    @Test(
        "Left-padded batch rows match each prompt alone",
        arguments: [
            [13, 11, 10],  // all longer than the window, two padded
            [20, 9],  // the padded one within the window
            [7, 5, 4],  // prompts within the window (decoding passes it)
        ])
    func paddedRowsMatchUnbatched(lengths: [Int]) throws {
        let model = try Self.makeTinyModel()
        let prompts = lengths.enumerated().map { Self.tokens($1, seed: $0) }
        let continuations = lengths.indices.map { Self.tokens(6, seed: $0 + 5) }
        let maxLength = lengths.max()!
        let padding = lengths.map { maxLength - $0 }

        // The caches BatchGenerator makes for new prompts.
        let batchCache: [KVCache] = try model.newCache(parameters: nil).map { cache in
            if let rotating = cache as? RotatingKVCache {
                BatchRotatingKVCache(maxSize: rotating.maxSize!, leftPadding: padding)
            } else {
                BatchKVCache(leftPadding: padding)
            }
        }
        let batched = Self.decodeLogits(
            model, prompt: leftPadPrompts(prompts, maxLength: maxLength),
            continuation: MLXArray(continuations.flatMap { $0 }).reshaped(lengths.count, -1),
            cache: batchCache)

        for row in lengths.indices {
            let alone = Self.decodeLogits(
                model, prompt: MLXArray(prompts[row]).reshaped(1, -1),
                continuation: MLXArray(continuations[row]).reshaped(1, -1),
                cache: try model.newCache(parameters: nil))
            for (step, logits) in alone.enumerated() {
                let drift = abs(batched[step][row] - logits[0]).max().item(Float.self)
                #expect(
                    drift < 1e-3,
                    "lengths \(lengths), row \(row) (padding \(padding[row])), step \(step): logits differ by \(drift)"
                )
            }
        }
    }
}
