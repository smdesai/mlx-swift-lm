// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Testing

@testable import MLXVLM

/// Chooses greedily `choices` times, keeping the logits it chose from.
private final class CheckpointRecorder: BatchRowController {
    let choices: Int
    private(set) var chosen: [Int] = []
    private(set) var logits: [MLXArray] = []

    init(choices: Int) { self.choices = choices }

    func sample(logits: MLXArray) -> MLXArray? {
        self.logits.append(logits)
        return argMax(logits, axis: -1)
    }

    func didSample(token: Int) -> BatchRowDecision {
        chosen.append(token)
        return chosen.count == choices ? .finish : .continue(forcing: [])
    }
}

/// Real checkpoints of ``BatchPositionedModel`` types, padded in a batch against each row alone.
///
/// Opt-in: set `MLX_BATCH_CHECK_MODELS` to comma-separated `llm:<directory>` or `vlm:<directory>`
/// entries (through xcodebuild, `TEST_RUNNER_MLX_BATCH_CHECK_MODELS`).
///
/// Rows of one length, unpadded, first measure how far a batch drifts from alone by numerics
/// alone (MLX's kernels for more than one row; Gemma 3n drifts by up to about 8). While a padded
/// row chooses what it chooses alone, its logits must stay within twice that drift, or
/// `MLX_BATCH_CHECK_TOLERANCE` (default 1) if larger. Where any row first chooses differently,
/// alone's margin between the two choices must be within twice its drift: a near tie.
struct BatchedCheckpointTests {
    struct Checkpoint: Sendable, CustomTestStringConvertible {
        let vlm: Bool
        let directory: URL
        var testDescription: String { directory.lastPathComponent }
    }

    static let checkpoints: [Checkpoint] =
        (ProcessInfo.processInfo.environment["MLX_BATCH_CHECK_MODELS"] ?? "")
        .split(separator: ",")
        .compactMap { entry in
            let parts = entry.trimmingCharacters(in: .whitespaces).split(
                separator: ":", maxSplits: 1)
            guard parts.count == 2 else { return nil }
            return Checkpoint(
                vlm: parts[0] == "vlm", directory: URL(fileURLWithPath: String(parts[1])))
        }

    static let tolerance =
        Float(ProcessInfo.processInfo.environment["MLX_BATCH_CHECK_TOLERANCE"] ?? "") ?? 1

    struct Row {
        let prefix: [Int]
        let suffix: [Int]
    }

    /// Tokens from 1,000 up, clear of the special tokens at the start of most vocabularies.
    private static func row(prefix: Int, suffix: Int, seed: Int) -> Row {
        let all = (0 ..< prefix + suffix).map { 1_000 + ($0 * 7_919 + seed * 104_729) % 20_000 }
        return Row(prefix: Array(all[..<prefix]), suffix: Array(all[prefix...]))
    }

    /// Unpadded rows of one length, the numeric baseline.
    static let unpadded = [
        row(prefix: 0, suffix: 130, seed: 9), row(prefix: 0, suffix: 130, seed: 10),
        row(prefix: 0, suffix: 130, seed: 11),
    ]

    /// Padded by up to 560 tokens, one row past Gemma 3n's 512-token window.
    static let cases: [(String, [Row])] = [
        ("one row", [row(prefix: 150, suffix: 40, seed: 12)]),
        (
            "new prompts",
            [
                row(prefix: 0, suffix: 600, seed: 0), row(prefix: 0, suffix: 130, seed: 1),
                row(prefix: 0, suffix: 40, seed: 2),
            ]
        ),
        (
            "cached prefixes",
            [
                row(prefix: 200, suffix: 30, seed: 3), row(prefix: 20, suffix: 120, seed: 4),
                row(prefix: 330, suffix: 5, seed: 5),
            ]
        ),
        (
            "new and cached",
            [
                row(prefix: 0, suffix: 80, seed: 6), row(prefix: 150, suffix: 40, seed: 7),
                row(prefix: 300, suffix: 1, seed: 8),
            ]
        ),
    ]

    /// The M-RoPE delta keys of the models that continue a warm cache alone only with one.
    private static let ropeDeltasKeys = [
        "glm_ocr": "glmocr.ropeDeltas", "qwen3_vl": "qwen35vl.ropeDeltas",
        "qwen3_vl_moe": "qwen3VLMoE.ropeDeltas",
    ]

    /// The model, and the state a row of tokens alone continues its cache with: a rope delta of
    /// zero for an M-RoPE model, as its `prepare` gives a prompt without images.
    private static func load(_ checkpoint: Checkpoint) async throws
        -> (any LanguageModel, LMOutput.State?)
    {
        let data = try Data(contentsOf: checkpoint.directory.appending(component: "config.json"))
        let base = try JSONDecoder().decode(BaseConfiguration.self, from: data)
        let model: any LanguageModel =
            if checkpoint.vlm {
                try await VLMTypeRegistry.shared.createModel(
                    configuration: data, modelType: base.modelType)
            } else {
                try await LLMTypeRegistry.shared.createModel(
                    configuration: data, modelType: base.modelType)
            }
        try await loadWeights(
            modelDirectory: checkpoint.directory, model: model,
            perLayerQuantization: base.perLayerQuantization)
        model.train(false)
        eval(model)
        guard let key = ropeDeltasKeys[base.modelType] else { return (model, nil) }
        var state = LMOutput.State()
        state[LMOutput.Key<MLXArray>(key)] = MLXArray(Int32(0))
        return (model, state)
    }

    private static func feed(
        _ model: any LanguageModel, _ tokens: [Int], cache: [KVCache],
        state: LMOutput.State? = nil
    ) -> MLXArray {
        let input = MLXArray(tokens.map(Int32.init)).reshaped(1, tokens.count)
        return model(LMInput.Text(tokens: input), cache: cache, state: state).logits[
            0..., -1, 0...]
    }

    private static func prefixCache(_ model: any LanguageModel, _ prefix: [Int]) throws
        -> [KVCache]
    {
        let cache = try model.newCache(parameters: nil)
        if !prefix.isEmpty {
            _ = feed(model, prefix, cache: cache)
            eval(cache.flatMap { $0.innerState() })
        }
        return cache
    }

    private static func alone(
        _ model: any LanguageModel, _ row: Row, choices: Int, state: LMOutput.State?
    ) throws -> ([Int], [MLXArray]) {
        let cache = try prefixCache(model, row.prefix)
        if row.suffix.count > 1 {
            _ = feed(model, Array(row.suffix.dropLast()), cache: cache, state: state)
        }
        var logits = feed(model, [row.suffix.last!], cache: cache, state: state)
        var chosen: [Int] = []
        var seen: [MLXArray] = []
        while true {
            eval(logits)
            seen.append(logits)
            chosen.append(argMax(logits, axis: -1).item(Int.self))
            if chosen.count == choices { return (chosen, seen) }
            logits = feed(model, [chosen.last!], cache: cache, state: state)
        }
    }

    /// The rows read together where the generator can (padded by up to 1,024 tokens), in
    /// 128-token chunks; every row's recorder and the generator's reads.
    private static func batched(_ model: any LanguageModel, _ rows: [Row], choices: Int) throws
        -> ([CheckpointRecorder], [Int])
    {
        let generator = BatchGenerator(
            model: model, completionBatchSize: 8, prefillBatchSize: 8, prefillStepSize: 128,
            promptReading: .togetherWhereSafe)
        generator.prefillPaddingLimit = 1_024
        let recorders = rows.map { _ in CheckpointRecorder(choices: choices) }
        try generator.insert(
            prompts: rows.map(\.suffix),
            caches: try rows.map { try prefixCache(model, $0.prefix) },
            controllers: recorders)
        while !(try generator.next()).isEmpty {}
        return (recorders, generator.promptGroupSizes)
    }

    /// How a batched row compares with the row alone.
    struct Comparison {
        /// Steps choosing what alone chooses.
        let same: Int
        /// The largest logit difference up to and including the first step choosing differently.
        let drift: Float
        /// Alone's margin between its choice and the batch's at that step, or 0.
        let margin: Float
    }

    private static func compare(
        _ model: any LanguageModel, _ rows: [Row], state: LMOutput.State?, choices: Int,
        _ label: String, _ name: String
    ) throws -> [Comparison] {
        let (recorders, reads) = try batched(model, rows, choices: choices)
        return try zip(rows, recorders).enumerated().map { index, pair in
            let (row, recorder) = pair
            let (chosen, logits) = try alone(model, row, choices: choices, state: state)
            let same = zip(recorder.chosen, chosen).prefix(while: { $0.0 == $0.1 }).count
            var drift: Float = 0
            for step in 0 ..< min(same + 1, choices) {
                let got = recorder.logits[step].asType(.float32)
                drift = max(drift, abs(got - logits[step].asType(.float32)).max().item(Float.self))
            }
            var margin: Float = 0
            if same < choices {
                let expected = logits[same].asType(.float32).reshaped(-1)
                margin =
                    expected[chosen[same]].item(Float.self)
                    - expected[recorder.chosen[same]].item(Float.self)
            }
            print(
                "BATCH-CHECK \(name) | \(label) | row \(index) (prefix \(row.prefix.count), "
                    + "suffix \(row.suffix.count)) | reads \(reads) | same tokens \(same)/"
                    + "\(choices) | max drift \(drift) | margin \(margin)")
            #expect(
                margin <= 2 * drift,
                "\(name) \(label) row \(index): chose differently at step \(same) by \(margin)")
            return Comparison(same: same, drift: drift, margin: margin)
        }
    }

    @Test(arguments: checkpoints)
    func checkpointWritesWhatItWritesAlone(_ checkpoint: Checkpoint) async throws {
        let (model, aloneState) = try await Self.load(checkpoint)
        let name = checkpoint.directory.lastPathComponent
        #expect(model is BatchPositionedModel, "\(name) is not a BatchPositionedModel")
        let choices = 12
        let baseline =
            try Self.compare(
                model, Self.unpadded, state: aloneState, choices: choices, "unpadded rows", name
            ).map(\.drift).max() ?? 0
        let allowed = max(Self.tolerance, 2 * baseline)
        for (label, rows) in Self.cases {
            let comparisons = try Self.compare(
                model, rows, state: aloneState, choices: choices, label, name)
            for (index, comparison) in comparisons.enumerated() {
                #expect(
                    comparison.drift < allowed,
                    "\(name) \(label) row \(index): logits differ by \(comparison.drift), unpadded by \(baseline)"
                )
            }
        }
    }
}
