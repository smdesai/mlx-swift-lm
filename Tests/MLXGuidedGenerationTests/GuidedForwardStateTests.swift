// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXGuidedGeneration

/// Byte-level tokenizer: token id = byte value, 255 = EOS.
private struct ByteTokenizer: MLXLMCommon.Tokenizer {
    /// Decodes EOS as `<eos>`, as a chat model's tokenizer decodes `<|im_end|>`.
    var decodesEOS = false

    func encode(text: String, addSpecialTokens: Bool) -> [Int] { text.utf8.map(Int.init) }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        guard decodesEOS else {
            return String(bytes: tokenIds.filter { $0 != 255 }.map(UInt8.init), encoding: .utf8)
                ?? ""
        }
        return tokenIds.map { $0 == 255 ? "<eos>" : String(UnicodeScalar(UInt8($0))) }.joined()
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

/// Records every token it is fed. Its logits prefer EOS, so the grammar
/// decides the output.
private final class RecordingModel: Module, LanguageModel {
    var forwarded: [Int] = []

    func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult { .tokens(input.text) }

    func newCache(parameters: GenerateParameters?) throws -> [KVCache] { [] }

    func callAsFunction(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        let ids = input.tokens.flattened().asArray(Int32.self).map(Int.init)
        forwarded += ids
        var row = (0 ..< 256).map { -Float($0) / 1000 }
        row[255] = 20
        let rows = Array(repeating: row, count: ids.count).flatMap { $0 }
        return LMOutput(logits: MLXArray(rows).reshaped(1, ids.count, 256))
    }
}

@Suite(.serialized)
struct GuidedForwardStateTests {

    /// The model must see exactly the prompt followed by every emitted token,
    /// including a sampled token that the grammar follows with forced tokens.
    @Test(arguments: [false, true])
    func modelSeesEveryEmittedToken(fastForward: Bool) throws {
        try Stream.withNewDefaultStream(device: .cpu) {
            let tokenizer = ByteTokenizer()
            let vocabulary = (0 ..< 256).map { String(format: "<0x%02X>", $0) }
            let grammarTokenizer = try GrammarTokenizer(
                vocab: vocabulary, vocabType: .byteFallback, eosTokenId: 255)
            let grammar = #"root ::= "{\"key\":\"" ("A" | "B") "\"}""#
            let constraint = try GrammarConstraint(
                tokenizer: grammarTokenizer, grammar: grammar, fastForward: fastForward,
                hostTokenizer: tokenizer)
            let model = RecordingModel()
            let context = ModelContext(
                configuration: ModelConfiguration(id: "recording"), model: model,
                processor: UnusedProcessor(), tokenizer: tokenizer)
            let prompt: [Int32] = [1, 2, 3]
            let sink = GuidedGenerationDiagnosticSink()
            var output = ""
            _ = try GuidedGenerationDiagnosticSink.$current.withValue(sink) {
                try GuidedGenerationLoop.run(
                    input: LMInput(tokens: MLXArray(prompt)), context: context,
                    constraint: constraint, maxTokens: 64, vocabSize: 256
                ) {
                    output += $0
                    return true
                }
            }

            #expect(output == #"{"key":"A"}"#)
            #expect(sink.grammarTerminated)
            #expect(sink.fastForwardTokenIDs.isEmpty != fastForward)
            #expect(model.forwarded == prompt.map(Int.init) + output.utf8.map(Int.init))
        }
    }

    /// One generation against `model`, returning the output, the tokens the model was fed, and
    /// how many prompt tokens a restored snapshot already held.
    private func generate(
        _ prompt: [Int32], model: RecordingModel, promptCache: PromptCacheStore?
    ) throws -> (output: String, forwarded: [Int], reused: Int) {
        let tokenizer = ByteTokenizer()
        let vocabulary = (0 ..< 256).map { String(format: "<0x%02X>", $0) }
        let grammarTokenizer = try GrammarTokenizer(
            vocab: vocabulary, vocabType: .byteFallback, eosTokenId: 255)
        let constraint = try GrammarConstraint(
            tokenizer: grammarTokenizer, grammar: #"root ::= "{\"key\":\"" ("A" | "B") "\"}""#,
            fastForward: false, hostTokenizer: tokenizer)
        let context = ModelContext(
            configuration: ModelConfiguration(id: "recording"), model: model,
            processor: UnusedProcessor(), tokenizer: tokenizer)
        model.forwarded = []
        let sink = GuidedGenerationDiagnosticSink()
        var output = ""
        _ = try GuidedGenerationDiagnosticSink.$current.withValue(sink) {
            try GuidedGenerationLoop.run(
                input: LMInput(tokens: MLXArray(prompt)), context: context,
                constraint: constraint, maxTokens: 64, vocabSize: 256, promptCache: promptCache
            ) {
                output += $0
                return true
            }
        }
        return (output, model.forwarded, sink.reusedPromptTokenCount)
    }

    /// The next request in a conversation extends the last prompt: the model is fed only what's
    /// new, and writes what it writes from a cold start.
    @Test
    func aPromptThatExtendsTheLastOneReadsOnlyTheNewTokens() throws {
        try Stream.withNewDefaultStream(device: .cpu) {
            let model = RecordingModel()
            let store = PromptCacheStore()
            let cold = try generate([1, 2, 3], model: model, promptCache: nil)

            let first = try generate([1, 2, 3], model: model, promptCache: store)
            #expect(first.output == cold.output)
            #expect(first.forwarded == [1, 2, 3] + first.output.utf8.map(Int.init))
            #expect(first.reused == 0)

            let second = try generate([1, 2, 3, 4, 5], model: model, promptCache: store)
            #expect(second.output == cold.output)
            #expect(second.forwarded == [4, 5] + second.output.utf8.map(Int.init))
            #expect(second.reused == 3)
        }
    }

    /// Where a prompt parts from an earlier one, a checkpoint keeps what they share, and a third
    /// prompt that shares it reads only past it.
    @Test
    func aCheckpointCarriesTheSharedStartToTheNextConversation() throws {
        try Stream.withNewDefaultStream(device: .cpu) {
            let model = RecordingModel()
            let store = PromptCacheStore(minimumCheckpointGain: 2)
            _ = try generate([1, 2, 3, 4, 9], model: model, promptCache: store)

            let second = try generate([1, 2, 3, 4, 7, 8], model: model, promptCache: store)
            #expect(second.forwarded == [1, 2, 3, 4, 7, 8] + second.output.utf8.map(Int.init))
            #expect(second.reused == 0)
            #expect(store.snapshotTokens.contains([1, 2, 3, 4]))

            let third = try generate([1, 2, 3, 4, 5, 6], model: model, promptCache: store)
            #expect(third.forwarded == [5, 6] + third.output.utf8.map(Int.init))
            #expect(third.reused == 4)
            #expect(third.output == second.output)
        }
    }

    /// Where the grammar allows free text (before a `triggered_tags` trigger) its mask excludes
    /// nothing, so the loop's own end-of-sequence check doesn't run, and the grammar accepts the
    /// stop token as the end. The stop token ends the output; it isn't part of it.
    @Test
    func aStopTokenInFreeTextIsNotEmitted() throws {
        try Stream.withNewDefaultStream(device: .cpu) {
            let tokenizer = ByteTokenizer(decodesEOS: true)
            let vocabulary = (0 ..< 256).map { String(format: "<0x%02X>", $0) }
            let grammarTokenizer = try GrammarTokenizer(
                vocab: vocabulary, vocabType: .byteFallback, eosTokenId: 255)
            let structuralTag = """
                {"type": "structural_tag", "format": {"type": "triggered_tags",
                "triggers": ["<call>"], "tags": [{"type": "tag", "begin": "<call>",
                "content": {"type": "const_string", "value": "x"}, "end": "</call>"}],
                "at_least_one": false, "stop_after_first": true}}
                """
            let constraint = try GrammarConstraint(
                tokenizer: grammarTokenizer, structuralTag: structuralTag,
                hostTokenizer: tokenizer)
            let model = RecordingModel()
            let context = ModelContext(
                configuration: ModelConfiguration(id: "recording"), model: model,
                processor: UnusedProcessor(), tokenizer: tokenizer)
            let sink = GuidedGenerationDiagnosticSink()
            var output = ""
            let generated = try GuidedGenerationDiagnosticSink.$current.withValue(sink) {
                try GuidedGenerationLoop.run(
                    input: LMInput(tokens: MLXArray([1, 2, 3] as [Int32])), context: context,
                    constraint: constraint, maxTokens: 64, vocabSize: 256
                ) {
                    output += $0
                    return true
                }
            }

            #expect(output == "")
            #expect(generated == 0)
            #expect(!sink.sampledTokenIDs.contains(255))
        }
    }
}
