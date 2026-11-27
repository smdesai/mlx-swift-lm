// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXGuidedGeneration

/// Byte-level tokenizer: token id = byte value, 255 = EOS.
private struct ByteTokenizer: MLXLMCommon.Tokenizer {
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

private struct UnusedProcessor: UserInputProcessor {
    func prepare(input: UserInput) async throws -> LMInput {
        fatalError("the test supplies the prepared input")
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

/// A two-layer transformer over bytes with random weights, in f32: small enough for the CPU, and
/// real enough that a row's tokens depend on its prompt and on every token it was fed, through
/// caches that batch (`KVCacheSimple`, left-padded `BatchKVCache` in a batch).
private final class TinyByteModel: Module, LanguageModel {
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

@Suite(.serialized)
struct BatchedGuidedGenerationTests {

    private enum Grammar {
        case ebnf(String)
        case jsonSchema(String)
        case structuralTag(String)
    }

    private struct Case {
        var prompt: String
        var grammar: Grammar
        var maxTokens: Int
        var biased = false
        /// Stop after this many text deltas.
        var stopAfter: Int? = nil
    }

    /// What a request produced: equal alone and batched.
    private struct Outcome: Equatable, CustomStringConvertible {
        var text: String
        var result: String
        var sampled: [Int]
        var fastForwarded: [Int]
        var grammarTerminated: Bool

        var description: String {
            "\(result), \(sampled.count) sampled + \(fastForwarded.count) fast-forwarded: \(text)"
        }
    }

    private static let tokenizer = ByteTokenizer()

    /// Tool-call-like requests of different prompt lengths (so the batch left-pads), grammars and
    /// ends: two structural tags whose fixed strings fast-forward (one with a JSON schema inside),
    /// a JSON schema under the closing and whitespace biases, an EBNF grammar, one that runs out
    /// of tokens, and one whose consumer stops.
    private static let cases: [Case] = [
        Case(
            prompt: "Weather in Paris?",
            grammar: .structuralTag(
                """
                {"type": "structural_tag", "format": {"type": "triggered_tags",
                "triggers": ["<call>"], "tags": [
                {"type": "tag", "begin": "<call>get_weather", "content": {"type": "grammar",
                "grammar": "root ::= \\"{city:\\" [a-z]{1,8} \\",unit:\\" (\\"c\\" | \\"f\\") \\"}\\""},
                "end": "</call>"},
                {"type": "tag", "begin": "<call>get_time", "content": {"type": "grammar",
                "grammar": "root ::= \\"{zone:\\" [A-Z]{3} \\"}\\""}, "end": "</call>"}],
                "at_least_one": true, "stop_after_first": true}}
                """),
            maxTokens: 64),
        Case(
            prompt: "id?",
            grammar: .jsonSchema(
                """
                {"type": "object", "properties": {"id": {"type": "integer", "minimum": 0,
                "maximum": 99}, "ok": {"type": "boolean"}}, "required": ["id", "ok"],
                "additionalProperties": false}
                """),
            maxTokens: 48, biased: true),
        Case(
            prompt: "A longer prompt than the others, to pad the rest",
            grammar: .ebnf(#"root ::= "{\"key\":\"" [a-z]{1,12} "\"}""#),
            maxTokens: 40),
        Case(
            prompt: "Search the notes",
            grammar: .structuralTag(
                """
                {"type": "structural_tag", "format": {"type": "triggered_tags",
                "triggers": ["<call>"], "tags": [{"type": "tag", "begin": "<call>search",
                "content": {"type": "json_schema", "json_schema": {"type": "object",
                "properties": {"query": {"type": "string", "maxLength": 10}},
                "required": ["query"], "additionalProperties": false}}, "end": "</call>"}],
                "at_least_one": true, "stop_after_first": true}}
                """),
            maxTokens: 64, biased: true),
        Case(
            prompt: "Too short a budget",
            grammar: .ebnf(#"root ::= "{\"key\":\"" [a-z]{4,12} "\"}""#),
            maxTokens: 6),
        Case(
            prompt: "Stop me",
            grammar: .ebnf(#"root ::= "{\"a\":" [0-9]{1,6} ",\"b\":" [0-9]{1,6} "}""#),
            maxTokens: 40, stopAfter: 3),
    ]

    private static func context(_ model: TinyByteModel) -> ModelContext {
        ModelContext(
            configuration: ModelConfiguration(id: "tiny"), model: model,
            processor: UnusedProcessor(), tokenizer: tokenizer)
    }

    private static func constraint(_ grammar: Grammar) throws -> GrammarConstraint {
        let vocabulary = (0 ..< 256).map { String(format: "<0x%02X>", $0) }
        let grammarTokenizer = try GrammarTokenizer(
            vocab: vocabulary, vocabType: .byteFallback, eosTokenId: 255)
        switch grammar {
        case .ebnf(let source):
            return try GrammarConstraint(
                tokenizer: grammarTokenizer, grammar: source, fastForward: true,
                hostTokenizer: tokenizer)
        case .jsonSchema(let source):
            return try GrammarConstraint(
                tokenizer: grammarTokenizer, jsonSchema: source, fastForward: true,
                hostTokenizer: tokenizer)
        case .structuralTag(let source):
            return try GrammarConstraint(
                tokenizer: grammarTokenizer, structuralTag: source, fastForward: true,
                hostTokenizer: tokenizer)
        }
    }

    private static func request(
        _ c: Case, sink: GuidedGenerationDiagnosticSink
    ) throws -> BatchedGuidedRequest {
        let (whitespace, whitespaceIDs) = WhitespaceTokenBias.compute(tokenizer: tokenizer)
        return BatchedGuidedRequest(
            input: LMInput(tokens: MLXArray(tokenizer.encode(text: c.prompt).map(Int32.init))),
            constraint: try constraint(c.grammar),
            maxTokens: c.maxTokens,
            completionReserve: c.biased ? 16 : 64,
            hardReserve: c.biased ? 8 : 0,
            closingBias: c.biased
                ? ClosingTokenBias.compute(tokenizer: tokenizer, eosTokenId: 255) : nil,
            whitespaceBias: c.biased ? whitespace : nil,
            whitespaceTokenIDs: c.biased ? whitespaceIDs : [],
            diagnosticSink: sink)
    }

    private static func describe(_ result: Result<Int, any Error>) -> String {
        switch result {
        case .success(let count): "\(count) tokens"
        case .failure(GuidedGenerationError.incompleteOutput): "incompleteOutput"
        case .failure(let error): "\(error)"
        }
    }

    private static func outcome(
        text: String, result: Result<Int, any Error>, sink: GuidedGenerationDiagnosticSink
    ) -> Outcome {
        Outcome(
            text: text, result: describe(result), sampled: sink.sampledTokenIDs,
            fastForwarded: sink.fastForwardTokenIDs, grammarTerminated: sink.grammarTerminated)
    }

    /// `c` through `GuidedGenerationLoop.run`.
    private static func alone(_ c: Case, model: TinyByteModel) throws -> Outcome {
        let sink = GuidedGenerationDiagnosticSink()
        let r = try request(c, sink: sink)
        var text = ""
        var deltas = 0
        let result = Result {
            try GuidedGenerationDiagnosticSink.$current.withValue(sink) {
                try GuidedGenerationLoop.run(
                    input: r.input, context: context(model), constraint: r.constraint,
                    maxTokens: r.maxTokens, vocabSize: 256,
                    completionReserve: r.completionReserve, hardReserve: r.hardReserve,
                    closingBias: r.closingBias, whitespaceBias: r.whitespaceBias,
                    whitespaceTokenIDs: r.whitespaceTokenIDs
                ) {
                    text += $0
                    deltas += 1
                    return deltas != c.stopAfter
                }
            }
        }
        return outcome(text: text, result: result, sink: sink)
    }

    /// Every case through one `BatchedGuidedGeneration.run`.
    private static func batched(
        _ cases: [Case], model: TinyByteModel, completionBatchSize: Int?, prefillBatchSize: Int?
    ) throws -> [Outcome] {
        let sinks = cases.map { _ in GuidedGenerationDiagnosticSink() }
        let requests = try zip(cases, sinks).map { try request($0, sink: $1) }
        var texts = cases.map { _ in "" }
        var deltas = cases.map { _ in 0 }
        let results = try BatchedGuidedGeneration.run(
            requests: requests, context: context(model), vocabSize: 256,
            completionBatchSize: completionBatchSize, prefillBatchSize: prefillBatchSize
        ) { index, text in
            texts[index] += text
            deltas[index] += 1
            return deltas[index] != cases[index].stopAfter
        }
        return cases.indices.map { outcome(text: texts[$0], result: results[$0], sink: sinks[$0]) }
    }

    /// Each row of a batch writes what its request writes alone, token for token: read together
    /// (left-padded), or with rows joining the batch as others finish.
    @Test(arguments: [(nil, nil), (2, 1)] as [(Int?, Int?)])
    func batchedRowsMatchEachRequestAlone(completionBatchSize: Int?, prefillBatchSize: Int?)
        throws
    {
        try Stream.withNewDefaultStream(device: .cpu) {
            let model = withRandomState(MLXRandom.RandomState(seed: 7)) { TinyByteModel() }
            let alone = try Self.cases.map { try Self.alone($0, model: model) }
            let batched = try Self.batched(
                Self.cases, model: model, completionBatchSize: completionBatchSize,
                prefillBatchSize: prefillBatchSize)

            for (index, (a, b)) in zip(alone, batched).enumerated() {
                #expect(a == b, "request \(index): alone \(a); batched \(b)")
            }

            // The cases cover what they say: fast-forward, unequal prompts, rows ending at
            // different steps, a row out of tokens, a stopped consumer.
            #expect(alone.contains { !$0.fastForwarded.isEmpty })
            #expect(Set(alone.map { $0.sampled.count + $0.fastForwarded.count }).count > 3)
            #expect(alone[4].result == "incompleteOutput")
            #expect(alone[5].result.hasSuffix("tokens") && !alone[5].grammarTerminated)
            #expect(alone.filter { $0.grammarTerminated }.count >= 3)
        }
    }

    /// A request that ends at its first choice (a grammar that only accepts the empty string)
    /// leaves the batch before it's fed a token; the others carry on.
    @Test
    func aRowEndingAtItsFirstChoiceLeavesTheOthersRunning() throws {
        try Stream.withNewDefaultStream(device: .cpu) {
            let model = withRandomState(MLXRandom.RandomState(seed: 7)) { TinyByteModel() }
            let cases = [
                Case(prompt: "Nothing to say", grammar: .ebnf(#"root ::= """#), maxTokens: 8),
                Self.cases[2],
            ]
            let alone = try cases.map { try Self.alone($0, model: model) }
            let batched = try Self.batched(
                cases, model: model, completionBatchSize: nil, prefillBatchSize: nil)
            #expect(alone == batched)
            #expect(batched[0].text.isEmpty && batched[0].result == "0 tokens")
        }
    }
}
