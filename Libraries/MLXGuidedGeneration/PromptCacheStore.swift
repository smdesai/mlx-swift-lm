// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon

/// Snapshots of a model's cache, each taken where a prompt the model read ends, so that a later
/// request whose prompt starts with one of them reads only what's new.
///
/// A snapshot is matched by token ids, so it's reused only for exactly the tokens it represents.
/// It's copied in and out and never rewound, which works the same for caches that can be trimmed
/// (attention) and for those that can't (the short-convolution or recurrent state of hybrid
/// models such as LFM3).
///
/// There are two kinds of snapshot:
/// - **A request's whole prompt**, taken before the model writes anything. The next request in
///   the same conversation, which adds a tool call and its result, extends it.
/// - **A checkpoint where a prompt parted from an earlier one.** It holds what two conversations
///   share, such as an agent's instructions and tool schemas, so the next conversation reuses
///   it too.
///
/// `GuidedGenerationLoop.run` plans and saves through it. Requests to one model run one at a time
/// in this package's adapter, but the store is locked anyway.
public final class PromptCacheStore: @unchecked Sendable {

    /// A cache that represents `tokens`, and the model state that goes with it.
    package struct Snapshot {
        package let tokens: [Int]
        package let storage: KVCacheStorage
        package let state: LMOutput.State?
    }

    /// How to read a prompt.
    package struct Plan {
        /// A private copy of the cache to continue from; nil to start from an empty cache.
        package let restored: Snapshot?
        /// Where to stop after the restored tokens, save a checkpoint, and then read the rest;
        /// nil for no checkpoint.
        package let checkpoint: Int?

        /// How many of the prompt's tokens the restored cache already represents.
        package var reusedTokenCount: Int { restored?.tokens.count ?? 0 }
    }

    /// How many snapshots are kept, most recently used first.
    public let capacity: Int
    /// How many more tokens than the restored snapshot a checkpoint must hold to be worth a stop.
    public let minimumCheckpointGain: Int

    private let lock = NSLock()
    private var snapshots: [Snapshot] = []
    private var lastReused = 0

    public init(capacity: Int = 4, minimumCheckpointGain: Int = 64) {
        precondition(capacity > 0, "a prompt cache keeps at least one snapshot")
        self.capacity = capacity
        self.minimumCheckpointGain = minimumCheckpointGain
    }

    /// How many snapshots the store holds.
    public var count: Int { lock.withLock { snapshots.count } }

    /// How many prompt tokens the most recent plan reused.
    public var lastReusedTokenCount: Int { lock.withLock { lastReused } }

    /// Drops every snapshot.
    public func removeAll() {
        lock.withLock {
            snapshots.removeAll()
            lastReused = 0
        }
    }

    /// How to read `prompt`.
    ///
    /// - The restored snapshot is the longest one whose tokens are a strict prefix of `prompt`
    ///   (at least one token is left to read), given as a copy so the stored one stays as it was.
    /// - The checkpoint is the longest stretch `prompt` shares with a snapshot that isn't its
    ///   prefix, when it holds at least `minimumCheckpointGain` tokens more than the restored
    ///   snapshot. It too leaves at least one token to read.
    package func plan(for prompt: [Int]) -> Plan {
        lock.withLock {
            var best: (index: Int, length: Int)?
            var longestShared = 0
            for (index, snapshot) in snapshots.enumerated() {
                let shared = Self.commonPrefixLength(snapshot.tokens, prompt)
                if shared == snapshot.tokens.count, shared < prompt.count {
                    if shared > (best?.length ?? 0) { best = (index, shared) }
                } else {
                    longestShared = Swift.max(longestShared, shared)
                }
            }

            var restored: Snapshot?
            if let best {
                let snapshot = snapshots.remove(at: best.index)
                snapshots.insert(snapshot, at: 0)
                restored = Snapshot(
                    tokens: snapshot.tokens, storage: snapshot.storage.copy(),
                    state: snapshot.state)
            }
            let restoredLength = restored?.tokens.count ?? 0
            let checkpointLength = Swift.min(longestShared, prompt.count - 1)
            let checkpoint =
                checkpointLength - restoredLength >= minimumCheckpointGain
                ? checkpointLength : nil
            lastReused = restoredLength
            return Plan(restored: restored, checkpoint: checkpoint)
        }
    }

    /// Keeps a copy of `storage`, which represents `tokens`, with the model `state` that goes with
    /// it. A snapshot of the same tokens is replaced; beyond `capacity`, the least recently used
    /// one is dropped.
    package func save(tokens: [Int], storage: KVCacheStorage, state: LMOutput.State?) {
        let copy = storage.copy()
        // Materialize it now, so the snapshot holds arrays rather than the graph that made them.
        eval(copy.cache)
        lock.withLock {
            snapshots.removeAll { $0.tokens == tokens }
            snapshots.insert(Snapshot(tokens: tokens, storage: copy, state: state), at: 0)
            if snapshots.count > capacity {
                snapshots.removeLast(snapshots.count - capacity)
            }
        }
    }

    /// The tokens each snapshot represents, most recently used first. Test seam.
    package var snapshotTokens: [[Int]] { lock.withLock { snapshots.map(\.tokens) } }

    static func commonPrefixLength(_ a: [Int], _ b: [Int]) -> Int {
        var length = 0
        let limit = Swift.min(a.count, b.count)
        while length < limit, a[length] == b[length] { length += 1 }
        return length
    }
}
