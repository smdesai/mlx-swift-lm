// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import Foundation
import FoundationModels
import MLX
import MLXGuidedGeneration
import MLXLMCommon
import MLXNN
import Synchronization
import Testing

@testable import MLXFoundationModels

/// Concurrent `LanguageModelSession` requests with batching on write, with greedy settings, what
/// the same requests write one after another without it: plain text, typed answers, and an
/// agent-like exchange of required tool calls (prompt, call, result, call), whose second request
/// continues from its first prompt's snapshot. Prompts that arrive together are read as one batch
/// (`readsPromptsTogether`) or one at a time. On a tiny random model, so no download.
@Suite(.serialized)
struct BatchSchedulerTests {

    enum Kind: String, CaseIterable, Sendable {
        case text, typed, exchange
    }

    private static let questions = [
        "When does the Falcon launch?",
        "What is the budget for the third quarter, and who approved it?",
        "Who owns hiring?",
    ]

    @Test(arguments: Kind.allCases, [true, false])
    func concurrentRequestsWriteWhatTheyWriteOneAfterAnother(kind: Kind, together: Bool)
        async throws
    {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let tiny = TinyByteModel()
        eval(tiny)

        let alone = Self.model(tiny, id: "test/batch-off-\(UUID().uuidString)", batching: nil)
        var expected: [String] = []
        for question in Self.questions {
            expected.append(try await Self.run(kind, question, on: alone))
        }

        let batched = Self.model(
            tiny, id: "test/batch-on-\(UUID().uuidString)",
            batching: .init(
                maxRows: 4, companionWait: .milliseconds(200), readsPromptsTogether: together))
        let rowsBefore = BatchScheduler.rowsAdded
        let readTogetherBefore = BatchScheduler.promptsReadTogether
        let got = try await withThrowingTaskGroup(of: (Int, String).self) { group in
            for (index, question) in Self.questions.enumerated() {
                group.addTask { (index, try await Self.run(kind, question, on: batched)) }
            }
            var got = Array(repeating: "", count: Self.questions.count)
            for try await (index, outcome) in group { got[index] = outcome }
            return got
        }

        #expect(got == expected)
        // The requests that overlapped generated as rows: every one here, but an exchange's last
        // second request, which may find the batch gone and run alone.
        let rows = BatchScheduler.rowsAdded - rowsBefore
        if kind == .exchange {
            #expect(rows >= 2 * Self.questions.count - 1)
            // Two calls each, and each second request continued from its first prompt.
            for outcome in got {
                #expect(outcome.split(separator: ";")[0].split(separator: ",").count == 2)
                #expect(!outcome.hasSuffix("reused 0"))
            }
        } else {
            #expect(rows == Self.questions.count)
        }
        // The first requests arrive together, so their prompts are read as one batch, or apart.
        let readTogether = BatchScheduler.promptsReadTogether - readTogetherBefore
        if together {
            #expect(readTogether >= Self.questions.count)
        } else {
            #expect(readTogether == 0)
        }
        await alone.evict()
        await batched.evict()
    }

    /// A model that doesn't position each row by its own offset runs every request alone, as
    /// without batching: a batch's rows are padded.
    @Test
    func aModelWithoutRowPositionsRunsEachRequestAlone() async throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let tiny = TinyByteModel()
        eval(tiny)
        let alone = Self.model(tiny, id: "test/batch-off-\(UUID().uuidString)", batching: nil)
        var expected: [String] = []
        for question in Self.questions {
            expected.append(try await Self.run(.typed, question, on: alone))
        }
        let batched = Self.model(
            UnpositionedTinyModel(tiny), id: "test/batch-on-\(UUID().uuidString)",
            batching: .init(maxRows: 4, companionWait: .milliseconds(200)))
        let rowsBefore = BatchScheduler.rowsAdded
        let got = try await withThrowingTaskGroup(of: (Int, String).self) { group in
            for (index, question) in Self.questions.enumerated() {
                group.addTask { (index, try await Self.run(.typed, question, on: batched)) }
            }
            var got = Array(repeating: "", count: Self.questions.count)
            for try await (index, outcome) in group { got[index] = outcome }
            return got
        }
        #expect(got == expected)
        #expect(BatchScheduler.rowsAdded == rowsBefore)
        await alone.evict()
        await batched.evict()
    }

    /// A request that finds the model idle runs alone, as without batching.
    @Test
    func aLoneRequestRunsAsWithoutBatching() async throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let tiny = TinyByteModel()
        eval(tiny)
        let alone = Self.model(tiny, id: "test/batch-off-\(UUID().uuidString)", batching: nil)
        let batched = Self.model(
            tiny, id: "test/batch-on-\(UUID().uuidString)",
            batching: .init(companionWait: .milliseconds(1)))
        let rowsBefore = BatchScheduler.rowsAdded
        for kind in Kind.allCases {
            let expected = try await Self.run(kind, Self.questions[1], on: alone)
            #expect(try await Self.run(kind, Self.questions[1], on: batched) == expected)
        }
        #expect(BatchScheduler.rowsAdded == rowsBefore)
        await alone.evict()
        await batched.evict()
    }

    // MARK: - Requests

    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    @Generable
    enum Topic: String {
        case launch, budget, hiring
    }

    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    @Generable
    struct Pick {
        var topic: Topic
        @Guide(.range(0 ... 9)) var count: Int
    }

    struct Done: Error {}

    /// Searches the notes; its second call ends the exchange, as `final_answer` ends the app's.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    final class SearchTool: FoundationModels.Tool {
        @Generable
        struct Arguments {
            @Guide(description: "What to search for.") var topic: Topic
        }

        let name = "search_notes"
        let description = "Searches the user's notes on a topic."
        let calls = Mutex<[String]>([])

        func call(arguments: Arguments) async throws -> String {
            let count = calls.withLock {
                $0.append(arguments.topic.rawValue)
                return $0.count
            }
            if count == 2 { throw Done() }
            return "Notes on \(arguments.topic.rawValue): the Falcon launches on March 3."
        }
    }

    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private static func run(_ kind: Kind, _ question: String, on model: MLXLanguageModel)
        async throws -> String
    {
        switch kind {
        case .text:
            let session = LanguageModelSession(model: model, instructions: "Answer briefly.")
            return try await session.respond(
                to: question,
                options: GenerationOptions(samplingMode: .greedy, maximumResponseTokens: 16)
            ).content
        case .typed:
            let session = LanguageModelSession(model: model, instructions: "Pick a topic.")
            let pick = try await session.respond(
                to: question, generating: Pick.self,
                options: GenerationOptions(samplingMode: .greedy, maximumResponseTokens: 48)
            ).content
            return "\(pick.topic.rawValue) \(pick.count)"
        case .exchange:
            let tool = SearchTool()
            let session = LanguageModelSession(
                model: model, tools: [tool], instructions: "Search the notes, then answer.")
            // Records, at the end, how much of the second request's prompt a snapshot held.
            let sink = GuidedGenerationDiagnosticSink()
            do {
                try await GuidedGenerationDiagnosticSink.$current.withValue(sink) {
                    _ = try await session.respond(
                        to: question,
                        options: GenerationOptions(
                            samplingMode: .greedy, maximumResponseTokens: 160,
                            toolCallingMode: .required))
                }
                Issue.record("the exchange ended without a second call")
            } catch let error as LanguageModelSession.ToolCallError
                where error.underlyingError is Done
            {
            }
            let calls = tool.calls.withLock { $0.joined(separator: ",") }
            return "\(calls); reused \(sink.reusedPromptTokenCount)"
        }
    }

    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private static func model(
        _ tiny: any MLXLMCommon.LanguageModel, id: String, batching: MLXLanguageModel.Batching?
    ) -> MLXLanguageModel {
        let loaded = ModelContainer(
            context: ModelContext(
                configuration: ModelConfiguration(id: id), model: tiny,
                processor: ByteChatProcessor(), tokenizer: EOSByteTokenizer()))
        return MLXLanguageModel(
            configuration: ModelConfiguration(id: id),
            capabilities: [.guidedGeneration, .toolCalling], batching: batching,
            weightsLocation: { _ in URL(fileURLWithPath: "/tmp") },
            load: { _, _ in loaded })
    }
}

// MARK: - A tiny model

/// Byte-level tokenizer: token id = byte value, 255 = EOS.
private struct EOSByteTokenizer: MLXLMCommon.Tokenizer {
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { text.utf8.map(Int.init) }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        String(bytes: tokenIds.filter { $0 != 255 }.map(UInt8.init), encoding: .utf8) ?? ""
    }
    func convertTokenToId(_ token: String) -> Int? {
        if token == "<eos>" { return 255 }
        return token.utf8.count == 1 ? token.utf8.first.map(Int.init) : nil
    }
    func convertIdToToken(_ id: Int) -> String? {
        if id == 255 { return "<eos>" }
        return id >= 0 && id < 255 ? String(UnicodeScalar(UInt8(id))) : nil
    }
    var bosToken: String? { nil }
    var eosToken: String? { "<eos>" }
    var unknownToken: String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
}

/// Renders a chat as bytes: the tools' names, then each message's role and content.
private struct ByteChatProcessor: UserInputProcessor {
    func prepare(input: UserInput) async throws -> LMInput {
        var text = ""
        if let tools = input.tools {
            let names = tools.compactMap {
                ($0["function"] as? [String: any Sendable])?["name"] as? String
            }
            text += "tools: \(names.joined(separator: ","))\n"
        }
        if case .chat(let messages) = input.prompt {
            for message in messages { text += "\(message.role.rawValue): \(message.content)\n" }
        }
        text += "assistant: "
        return LMInput(tokens: MLXArray(text.utf8.map { Int32($0) }))
    }
}

private final class TinyBlock: Module {
    let attentionNorm: RMSNorm
    let wq: Linear
    let wk: Linear
    let wv: Linear
    let wo: Linear
    let rope: RoPE
    let mlpNorm: RMSNorm
    let up: Linear
    let down: Linear
    let heads = 4
    let headDim = 8

    override init() {
        let dim = heads * headDim
        attentionNorm = RMSNorm(dimensions: dim)
        wq = Linear(dim, dim, bias: false)
        wk = Linear(dim, dim, bias: false)
        wv = Linear(dim, dim, bias: false)
        wo = Linear(dim, dim, bias: false)
        rope = RoPE(dimensions: headDim)
        mlpNorm = RMSNorm(dimensions: dim)
        up = Linear(dim, 4 * dim, bias: false)
        down = Linear(4 * dim, dim, bias: false)
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let (batch, length) = (x.dim(0), x.dim(1))
        let h = attentionNorm(x)
        var queries = wq(h).reshaped(batch, length, heads, headDim).transposed(0, 2, 1, 3)
        var keys = wk(h).reshaped(batch, length, heads, headDim).transposed(0, 2, 1, 3)
        let values = wv(h).reshaped(batch, length, heads, headDim).transposed(0, 2, 1, 3)
        let offset = cache?.ropeOffset
        queries = applyRotaryPosition(rope, to: queries, offset: offset)
        keys = applyRotaryPosition(rope, to: keys, offset: offset)
        let attended = attentionWithCacheUpdate(
            queries: queries, keys: keys, values: values, cache: cache,
            scale: 1 / Float(headDim).squareRoot(), mask: mask
        ).transposed(0, 2, 1, 3).reshaped(batch, length, -1)
        let r = x + wo(attended)
        return r + down(gelu(up(mlpNorm(r))))
    }
}

/// A two-layer transformer over bytes with random weights, in f32 (as `BatchedGuidedGenerationTests`).
private final class TinyByteModel: Module, MLXLMCommon.LanguageModel {
    let embed: Embedding
    let layers: [TinyBlock]
    let norm: RMSNorm
    let head: Linear

    override init() {
        embed = Embedding(embeddingCount: 256, dimensions: 32)
        layers = [TinyBlock(), TinyBlock()]
        norm = RMSNorm(dimensions: 32)
        head = Linear(32, 256, bias: false)
    }

    /// As `BatchGenerator` reads a prompt: every token but the last fills the cache, and the last
    /// is the first step.
    func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        let tokens = input.text.tokens.flattened()
        let n = tokens.dim(0)
        if n > 1 {
            _ = self(LMInput.Text(tokens: tokens[..<(n - 1)][.newAxis]), cache: cache, state: nil)
        }
        return .tokens(LMInput.Text(tokens: tokens[(n - 1)...]))
    }

    func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        layers.map { _ in KVCacheSimple() }
    }

    func callAsFunction(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        var h = embed(input.tokens)
        let mask = createAttentionMask(h: h, cache: cache?.first)
        for (i, layer) in layers.enumerated() {
            h = layer(h, mask: mask, cache: cache?[i])
        }
        return LMOutput(logits: head(norm(h)))
    }
}

// Each block rotates by its row's own `cache.ropeOffset`.
extension TinyByteModel: BatchPositionedModel {}

/// `TinyByteModel` without ``BatchPositionedModel``, as a model that rotates every row by the
/// batch cache's one offset is treated.
private final class UnpositionedTinyModel: Module, MLXLMCommon.LanguageModel {
    let inner: TinyByteModel

    init(_ inner: TinyByteModel) { self.inner = inner }

    func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        try inner.prepare(input, cache: cache, state: state, prefill: prefill)
    }

    func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try inner.newCache(parameters: parameters)
    }

    func callAsFunction(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        inner(input, cache: cache, state: state)
    }
}

#endif  // FoundationModelsIntegration && canImport(FoundationModels)
