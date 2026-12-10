// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import Foundation
import MLXGuidedGeneration
import Testing

@testable import MLXFoundationModels

/// `MLXLanguageModel.makeConstraint` compiles a grammar once and hands each request a fresh
/// matcher on it. Before, it cached only what it could `clone()`, which needs xgrammar's
/// `Fork()` (absent from the vendored v0.1.30), so every request compiled its grammar again:
/// about 0.9 s on an iPhone for the XML function-call grammar.
@Suite(.serialized)
struct ConstraintTemplateCacheTests {

    private func byteTokenizer() throws -> GrammarTokenizer {
        try GrammarTokenizer(
            vocab: (0 ..< 256).map { String(format: "<0x%02X>", $0) },
            vocabType: .byteFallback, eosTokenId: 255)
    }

    private let schema = #"{"type":"object","properties":{"a":{"type":"string"}},"required":["a"]}"#

    @Test
    func aGrammarIsCompiledOnceAndEachRequestStartsAtItsBeginning() async throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let modelID = "test/constraint-cache-\(UUID().uuidString)"
        let tokenizer = try byteTokenizer()
        let brace = Int32(UInt8(ascii: "{"))

        let first = try await MLXLanguageModel.makeConstraint(
            modelID: modelID, kind: .json, source: schema, tokenizer: tokenizer,
            hostTokenizer: ByteTokenizer(), fastForward: false)
        _ = try first.commitToken(brace)

        let second = try await MLXLanguageModel.makeConstraint(
            modelID: modelID, kind: .json, source: schema, tokenizer: tokenizer,
            hostTokenizer: ByteTokenizer(), fastForward: false)
        #expect(await MLXLanguageModel.cachedConstraintTemplateCount(modelID: modelID) == 1)
        // A fresh matcher, not the first request's: it still expects the opening brace.
        _ = try second.commitToken(brace)
        #expect(throws: (any Error).self, "the first matcher is past its brace") {
            _ = try first.commitToken(brace)
        }
    }

    /// A template keeps its fast-forward setting, so each setting gets its own template.
    @Test
    func fastForwardIsPartOfTheKey() async throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let modelID = "test/constraint-cache-\(UUID().uuidString)"
        let tokenizer = try byteTokenizer()
        for fastForward in [false, true, false] {
            _ = try await MLXLanguageModel.makeConstraint(
                modelID: modelID, kind: .json, source: schema, tokenizer: tokenizer,
                hostTokenizer: ByteTokenizer(), fastForward: fastForward)
        }
        #expect(await MLXLanguageModel.cachedConstraintTemplateCount(modelID: modelID) == 2)
    }
}

#endif  // FoundationModelsIntegration && canImport(FoundationModels)
