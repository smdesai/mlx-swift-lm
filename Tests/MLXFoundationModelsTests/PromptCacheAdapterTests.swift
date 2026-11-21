// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import Foundation
import MLXLMCommon
import Testing

@testable import MLXFoundationModels

/// How the adapter owns prompt reuse: on by default, one store per model, and gone with the model.
/// What the store and the loop do with it is covered by `PromptCacheStoreTests` and
/// `GuidedForwardStateTests`.
@Suite(.serialized)
struct PromptCacheAdapterTests {

    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private func model(id: String, reusesPromptCache: Bool? = nil) -> MLXLanguageModel {
        let load: MLXLanguageModel.ProgressContainerLoader = { _, _ in
            fatalError("not loaded in this test")
        }
        if let reusesPromptCache {
            return MLXLanguageModel(
                configuration: ModelConfiguration(id: id), reusesPromptCache: reusesPromptCache,
                weightsLocation: { _ in URL(fileURLWithPath: "/tmp") }, load: load)
        }
        return MLXLanguageModel(
            configuration: ModelConfiguration(id: id),
            weightsLocation: { _ in URL(fileURLWithPath: "/tmp") }, load: load)
    }

    @Test
    func promptReuseIsOnByDefaultAndCanBeTurnedOff() {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        #expect(model(id: "test/model").reusesPromptCache)
        #expect(!model(id: "test/model", reusesPromptCache: false).reusesPromptCache)
    }

    @Test
    func aModelKeepsOneStore() async {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let id = "test/prompt-cache-\(UUID().uuidString)"
        let first = await MLXLanguageModel.promptCache(modelID: id)
        let second = await MLXLanguageModel.promptCache(modelID: id)
        #expect(first === second)
        await model(id: id).evict()
    }

    /// Snapshots hold the model's arrays, so evicting the model drops them.
    @Test
    func aModelsSnapshotsGoWhenItIsEvicted() async {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let id = "test/prompt-cache-\(UUID().uuidString)"
        _ = await MLXLanguageModel.promptCache(modelID: id)
        #expect(await MLXLanguageModel.hasPromptCache(modelID: id))
        await model(id: id).evict()
        #expect(!(await MLXLanguageModel.hasPromptCache(modelID: id)))
    }
}

#endif  // FoundationModelsIntegration && canImport(FoundationModels)
