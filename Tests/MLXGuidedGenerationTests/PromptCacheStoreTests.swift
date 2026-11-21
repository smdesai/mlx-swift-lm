// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXGuidedGeneration

/// How `PromptCacheStore` picks a snapshot to continue from and where to checkpoint.
@Suite(.serialized)
struct PromptCacheStoreTests {

    private func storage(positions: Int = 0) -> KVCacheStorage {
        let cache = KVCacheSimple()
        if positions > 0 {
            _ = cache.update(
                keys: MLXArray.zeros([1, 1, positions, 2]),
                values: MLXArray.zeros([1, 1, positions, 2]))
        }
        return KVCacheStorage(
            [cache], plan: KVCachePlan(configuration: nil), processedTokenCount: positions)
    }

    @Test
    func theLongestStrictPrefixIsRestored() {
        let store = PromptCacheStore()
        store.save(tokens: [1, 2, 3], storage: storage(), state: nil)
        store.save(tokens: [1, 2, 3, 4, 5], storage: storage(), state: nil)
        store.save(tokens: [1, 2, 9], storage: storage(), state: nil)
        let plan = store.plan(for: [1, 2, 3, 4, 5, 6])
        #expect(plan.restored?.tokens == [1, 2, 3, 4, 5])
        #expect(plan.reusedTokenCount == 5)
        #expect(store.lastReusedTokenCount == 5)
    }

    /// A snapshot of exactly the prompt would leave nothing to read, so nothing to sample from.
    @Test
    func anExactMatchIsNotRestored() {
        let store = PromptCacheStore()
        store.save(tokens: [1, 2, 3], storage: storage(), state: nil)
        let plan = store.plan(for: [1, 2, 3])
        #expect(plan.restored == nil)
        #expect(store.lastReusedTokenCount == 0)
    }

    @Test
    func aColdPromptGetsNoPlan() {
        let store = PromptCacheStore(minimumCheckpointGain: 2)
        store.save(tokens: [7, 8, 9], storage: storage(), state: nil)
        let plan = store.plan(for: [1, 2, 3, 4])
        #expect(plan.restored == nil)
        #expect(plan.checkpoint == nil)
    }

    /// Where a prompt parts from a snapshot is what the two share: the next conversation's start.
    @Test
    func aCheckpointGoesWhereAPromptPartsFromASnapshot() {
        let store = PromptCacheStore(minimumCheckpointGain: 2)
        store.save(tokens: [1, 2, 3, 4, 9], storage: storage(), state: nil)
        let plan = store.plan(for: [1, 2, 3, 4, 7, 8])
        #expect(plan.restored == nil)
        #expect(plan.checkpoint == 4)
    }

    @Test
    func aCheckpointBeyondTheRestoredSnapshot() {
        let store = PromptCacheStore(minimumCheckpointGain: 2)
        store.save(tokens: [1, 2], storage: storage(), state: nil)
        store.save(tokens: [1, 2, 3, 4, 5, 9], storage: storage(), state: nil)
        let plan = store.plan(for: [1, 2, 3, 4, 5, 6, 7])
        #expect(plan.restored?.tokens == [1, 2])
        #expect(plan.checkpoint == 5)
    }

    @Test
    func aCheckpointNeedsTheMinimumGain() {
        let store = PromptCacheStore(minimumCheckpointGain: 64)
        store.save(tokens: [1, 2, 3, 4, 9], storage: storage(), state: nil)
        #expect(store.plan(for: [1, 2, 3, 4, 7, 8]).checkpoint == nil)
    }

    /// A prompt that's a prefix of a snapshot still has a last token to read after its checkpoint.
    @Test
    func aCheckpointLeavesATokenToRead() {
        let store = PromptCacheStore(minimumCheckpointGain: 2)
        store.save(tokens: [1, 2, 3, 4, 5, 6], storage: storage(), state: nil)
        let plan = store.plan(for: [1, 2, 3, 4])
        #expect(plan.restored == nil)
        #expect(plan.checkpoint == 3)
    }

    @Test
    func theLeastRecentlyUsedSnapshotIsDropped() {
        let store = PromptCacheStore(capacity: 2)
        store.save(tokens: [1, 1], storage: storage(), state: nil)
        store.save(tokens: [2, 2], storage: storage(), state: nil)
        _ = store.plan(for: [1, 1, 5])  // uses [1, 1]
        store.save(tokens: [3, 3], storage: storage(), state: nil)
        #expect(store.snapshotTokens == [[3, 3], [1, 1]])
    }

    @Test
    func savingTheSameTokensReplacesTheSnapshot() {
        let store = PromptCacheStore()
        store.save(tokens: [1, 2], storage: storage(), state: nil)
        store.save(tokens: [1, 2], storage: storage(positions: 2), state: nil)
        #expect(store.count == 1)
        #expect(store.plan(for: [1, 2, 3]).restored?.storage.processedTokenCount == 2)
    }

    /// Neither the cache that was saved nor a restored copy can change what the store holds.
    @Test
    func snapshotsAreIndependentCopies() throws {
        try Stream.withNewDefaultStream(device: .cpu) {
            let store = PromptCacheStore()
            let original = storage(positions: 3)
            store.save(tokens: [1, 2, 3], storage: original, state: nil)

            // the original keeps growing after it was saved
            _ = original.cache[0].update(
                keys: MLXArray.zeros([1, 1, 2, 2]), values: MLXArray.zeros([1, 1, 2, 2]))
            #expect(original.cache[0].offset == 5)

            let first = try #require(store.plan(for: [1, 2, 3, 4]).restored)
            #expect(first.storage.cache[0].offset == 3)
            #expect(first.storage.processedTokenCount == 3)

            // a restored copy grows too, and the stored snapshot still doesn't
            _ = first.storage.cache[0].update(
                keys: MLXArray.zeros([1, 1, 1, 2]), values: MLXArray.zeros([1, 1, 1, 2]))
            let second = try #require(store.plan(for: [1, 2, 3, 4]).restored)
            #expect(second.storage.cache[0].offset == 3)
        }
    }
}
