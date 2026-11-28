// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXVLM

/// Chooses greedily `choices` times, keeping the logits it chose from.
private final class Recorder: BatchRowController {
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

/// `LlamaModel` without ``BatchPositionedModel``, as a model that rotates every row by the batch
/// cache's one offset is treated.
private final class Unpositioned: Module, LanguageModel {
    let inner: LlamaModel

    init(_ inner: LlamaModel) { self.inner = inner }

    func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        try inner.prepare(input, cache: cache, state: state, prefill: prefill)
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        inner(inputs, cache: cache)
    }

    func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try inner.newCache(parameters: parameters)
    }
}

/// `BatchGenerator`'s `.togetherWhereSafe` prompt reading: prompts that wait together are read as
/// one padded batch, new ones left-padded and ones continuing cached prefixes of other lengths
/// right-padded, and each row then writes what it writes alone. On a tiny f32 Llama (on the CPU)
/// and the tiny Gemma 4 of `Gemma4BatchedPaddingTests`, whose sliding window of 8 the prefixes,
/// suffixes and padding here pass.
@Suite(.serialized)
struct BatchedPrefillTests {

    /// A prompt: the tokens a cache already holds (none for a new prompt), and the tokens to read.
    struct Row {
        let prefix: [Int]
        let suffix: [Int]
    }

    enum Kind: String, CaseIterable, Sendable {
        case llama, gemma4
    }

    private static func llama() -> LlamaModel {
        withRandomState(MLXRandom.RandomState(seed: 11)) {
            let model = LlamaModel(
                LlamaConfiguration(
                    hiddenSize: 64, hiddenLayers: 2, intermediateSize: 128, attentionHeads: 2,
                    rmsNormEps: 0.00001, vocabularySize: 100, kvHeads: 1))
            eval(model)
            return model
        }
    }

    /// [sliding, sliding, full, sliding, sliding, full], the last two KV-shared, window 8.
    private static func gemma4() throws -> Gemma4 {
        let json = """
            {
                "text_config": {
                    "hidden_size": 64, "num_hidden_layers": 6, "intermediate_size": 128,
                    "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16,
                    "global_head_dim": 32, "vocab_size": 200, "vocab_size_per_layer_input": 200,
                    "num_kv_shared_layers": 2, "hidden_size_per_layer_input": 8,
                    "sliding_window": 8, "sliding_window_pattern": 3,
                    "max_position_embeddings": 4096
                },
                "vision_config": {
                    "num_hidden_layers": 1, "hidden_size": 16, "intermediate_size": 32,
                    "num_attention_heads": 2, "head_dim": 8, "position_embedding_size": 64
                }
            }
            """
        let config = try JSONDecoder().decode(
            MLXVLM.Gemma4Configuration.self, from: Data(json.utf8))
        let model = withRandomState(MLXRandom.RandomState(seed: 42)) { Gemma4(config) }
        eval(model)
        return model
    }

    private static func tokens(_ count: Int, seed: Int) -> [Int] {
        (0 ..< count).map { ($0 * 7 + seed * 13 + 3) % 97 }
    }

    private static func row(prefix: Int, suffix: Int, seed: Int) -> Row {
        let all = tokens(prefix + suffix, seed: seed)
        return Row(prefix: Array(all[..<prefix]), suffix: Array(all[prefix...]))
    }

    private static func feed(
        _ model: any LanguageModel, _ tokens: [Int], cache: [KVCache]
    ) -> MLXArray {
        let input = MLXArray(tokens.map(Int32.init)).reshaped(1, tokens.count)
        return model(LMInput.Text(tokens: input), cache: cache, state: nil).logits[0..., -1, 0...]
    }

    /// A cache holding `prefix`, read alone, as a prompt snapshot is.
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

    /// What `row` writes alone, decoded with the model's own cache: its choices and the logits
    /// each came from.
    private static func alone(_ model: any LanguageModel, _ row: Row, choices: Int) throws
        -> ([Int], [MLXArray])
    {
        let cache = try prefixCache(model, row.prefix)
        if row.suffix.count > 1 { _ = feed(model, Array(row.suffix.dropLast()), cache: cache) }
        var logits = feed(model, [row.suffix.last!], cache: cache)
        var chosen: [Int] = []
        var seen: [MLXArray] = []
        while true {
            seen.append(logits)
            chosen.append(argMax(logits, axis: -1).item(Int.self))
            if chosen.count == choices { return (chosen, seen) }
            logits = feed(model, [chosen.last!], cache: cache)
        }
    }

    /// `rows` through one generator, inserted in `waves` (the rows of each wave join together,
    /// after the previous wave's first two steps); every row's recorder, the generator's reads,
    /// and the shared prefixes it read.
    private static func batched(
        _ model: any LanguageModel, _ waves: [[Row]], choices: Int, stepSize: Int,
        paddingLimit: Int = 64
    ) throws -> ([Recorder], [Int], [Int]) {
        let generator = BatchGenerator(
            model: model, completionBatchSize: 8, prefillBatchSize: 8, prefillStepSize: stepSize,
            promptReading: .togetherWhereSafe)
        generator.prefillPaddingLimit = paddingLimit
        var recorders: [Recorder] = []
        for (index, wave) in waves.enumerated() {
            let rows = wave.map { _ in Recorder(choices: choices) }
            recorders += rows
            try generator.insert(
                prompts: wave.map(\.suffix),
                caches: try wave.map { try prefixCache(model, $0.prefix) },
                controllers: rows)
            let steps = index == waves.count - 1 ? Int.max : 2
            var step = 0
            while step < steps, !(try generator.next()).isEmpty { step += 1 }
        }
        return (recorders, generator.promptGroupSizes, generator.sharedPrefixLengths)
    }

    private static func expectAlone(
        _ model: any LanguageModel, _ rows: [Row], _ recorders: [Recorder], choices: Int,
        tolerance: Float, _ label: String
    ) throws {
        for (index, (row, recorder)) in zip(rows, recorders).enumerated() {
            let (chosen, logits) = try alone(model, row, choices: choices)
            #expect(recorder.chosen == chosen, "\(label): row \(index)")
            for (step, (got, expected)) in zip(recorder.logits, logits).enumerated() {
                let drift = abs(got.asType(.float32) - expected.asType(.float32)).max().item(
                    Float.self)
                #expect(
                    drift < tolerance,
                    "\(label): row \(index), step \(step): logits differ by \(drift)")
            }
        }
    }

    /// Runs `body` with the model, Llama on the CPU and Gemma 4 (whose fused kernels need it) on
    /// the GPU, and the logits drift each allows.
    private static func withModel(
        _ kind: Kind, _ body: (any LanguageModel, Float) throws -> Void
    ) throws {
        switch kind {
        case .llama: try Stream.withNewDefaultStream(device: .cpu) { try body(llama(), 1e-4) }
        case .gemma4: try body(gemma4(), 1e-3)
        }
    }

    static let cases: [(String, [Row])] = [
        (
            "new prompts",
            [
                row(prefix: 0, suffix: 9, seed: 0), row(prefix: 0, suffix: 21, seed: 1),
                row(prefix: 0, suffix: 6, seed: 2),
            ]
        ),
        (
            "cached prefixes",
            [
                row(prefix: 13, suffix: 7, seed: 3), row(prefix: 4, suffix: 19, seed: 4),
                row(prefix: 20, suffix: 3, seed: 5),
            ]
        ),
        (
            "new and cached",
            [
                row(prefix: 0, suffix: 10, seed: 6), row(prefix: 9, suffix: 5, seed: 7),
                row(prefix: 15, suffix: 1, seed: 8),
            ]
        ),
        // One right-padded column to read, which a rotating cache mustn't write into its ring.
        (
            "one column",
            [row(prefix: 12, suffix: 2, seed: 25), row(prefix: 3, suffix: 1, seed: 26)]
        ),
    ]

    /// Rows that wait together are read as one batch, chunked, and each writes what it writes
    /// alone.
    @Test(arguments: Kind.allCases)
    func rowsReadTogetherWriteWhatTheyWriteAlone(kind: Kind) throws {
        try Self.withModel(kind) { model, tolerance in
            for (label, rows) in Self.cases {
                let (recorders, reads, _) = try Self.batched(model, [rows], choices: 6, stepSize: 4)
                #expect(reads == [rows.count], "\(kind) \(label): reads \(reads)")
                try Self.expectAlone(
                    model, rows, recorders, choices: 6, tolerance: tolerance, "\(kind) \(label)")
            }
        }
    }

    /// Rows that join a running batch together are read together, whatever rows are free.
    @Test(arguments: Kind.allCases)
    func rowsJoiningTogetherAreReadTogether(kind: Kind) throws {
        try Self.withModel(kind) { model, tolerance in
            let first = [
                Self.row(prefix: 0, suffix: 11, seed: 9), Self.row(prefix: 0, suffix: 8, seed: 10),
            ]
            let second = [
                Self.row(prefix: 12, suffix: 6, seed: 11),
                Self.row(prefix: 0, suffix: 14, seed: 12),
                Self.row(prefix: 3, suffix: 9, seed: 13),
            ]
            let (recorders, reads, _) = try Self.batched(
                model, [first, second], choices: 5, stepSize: 5)
            #expect(reads == [2, 3], "\(kind): reads \(reads)")
            try Self.expectAlone(
                model, first + second, recorders, choices: 5, tolerance: tolerance,
                "\(kind) joining")
        }
    }

    /// New prompts that start alike have what they share read once, then the rest together.
    @Test(arguments: Kind.allCases)
    func newPromptsSharingAPrefixReadItOnce(kind: Kind) throws {
        try Self.withModel(kind) { model, tolerance in
            let shared = Self.tokens(70, seed: 20)
            let rows = [
                Row(prefix: [], suffix: shared + Self.tokens(3, seed: 21)),
                Row(prefix: [], suffix: shared + Self.tokens(9, seed: 22)),
                Row(prefix: [], suffix: shared + Self.tokens(1, seed: 23)),
                Self.row(prefix: 0, suffix: 40, seed: 24),
            ]
            let (recorders, reads, sharedReads) = try Self.batched(
                model, [rows], choices: 5, stepSize: 16)
            #expect(sharedReads == [70], "\(kind): shared \(sharedReads)")
            #expect(reads == [4], "\(kind): reads \(reads)")
            try Self.expectAlone(
                model, rows, recorders, choices: 5, tolerance: tolerance, "\(kind) shared")
        }
    }

    /// Prompts further apart than `prefillPaddingLimit` are read apart.
    @Test
    func promptsFarApartAreReadApart() throws {
        try Self.withModel(.llama) { model, tolerance in
            let rows = [
                Self.row(prefix: 0, suffix: 5, seed: 14), Self.row(prefix: 0, suffix: 30, seed: 15),
                Self.row(prefix: 6, suffix: 6, seed: 16),
            ]
            let (recorders, reads, _) = try Self.batched(
                model, [rows], choices: 4, stepSize: 8, paddingLimit: 2)
            #expect(reads == [2, 1])
            try Self.expectAlone(
                model, rows, recorders, choices: 4, tolerance: tolerance, "far apart")
        }
    }

    /// A model that doesn't position each row by its own offset has each prompt read alone.
    @Test
    func aModelWithoutRowPositionsReadsEachPromptAlone() throws {
        try Stream.withNewDefaultStream(device: .cpu) {
            let model = Unpositioned(Self.llama())
            for (label, rows) in Self.cases {
                let (recorders, reads, _) = try Self.batched(model, [rows], choices: 4, stepSize: 4)
                #expect(reads == Array(repeating: 1, count: rows.count), "\(label): reads \(reads)")
                try Self.expectAlone(
                    model, rows, recorders, choices: 4, tolerance: 1e-4, "unpositioned \(label)")
            }
        }
    }
}
