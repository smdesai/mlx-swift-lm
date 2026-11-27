// Copyright © 2024 Apple Inc.

import Foundation
import MLX
import MLXNN

// MARK: - Batch Statistics

/// Statistics about batch generation
public struct BatchStats: Sendable {
    public var promptTokens: Int = 0
    public var promptTPS: Double = 0
    public var promptTime: TimeInterval = 0
    public var generationTokens: Int = 0
    public var generationTPS: Double = 0
    public var generationTime: TimeInterval = 0
    public var peakMemory: Double = 0

    public init() {}
}

/// Response from batch generation
public struct BatchResponse {
    public let texts: [String]
    public let stats: BatchStats
    public let caches: [[KVCache]]?

    public init(texts: [String], stats: BatchStats, caches: [[KVCache]]? = nil) {
        self.texts = texts
        self.stats = stats
        self.caches = caches
    }
}

// MARK: - Per-Row Control

/// One row of a ``BatchGenerator`` batch that chooses its own tokens: a request with its own
/// constraint (a grammar), sampling and end, in place of the generator's `sampler`, `stopTokens`
/// and `maxTokens`, which don't apply to it.
///
/// Each step feeds every row one token. A row with forced tokens pending is fed the next of
/// them and isn't asked; any other row is asked for its next token from its row of the step's
/// logits (`sample(logits:)`).
///
/// The batch doesn't wait for a chosen token's value: the next step is fed it straight from the
/// GPU, and the controller is told the value (`didSample(token:)`) once that step's forward pass
/// is scheduled, before it's asked again. So a controller's CPU work (committing the token to a
/// grammar, computing the next mask) runs while the GPU does, and so does building and encoding
/// the next step: a controller must not need a token's value to choose the one after it before
/// `didSample(token:)`.
public protocol BatchRowController: AnyObject {
    /// This row's next token, lazily (a one-element integer array), from its row of the step's
    /// logits, `[1, vocabulary]`: the model's raw logits, not log-probabilities. Nil ends the row
    /// without a token.
    func sample(logits: MLXArray) -> MLXArray?

    /// The value of the token `sample(logits:)` returned, once the step feeding it is scheduled:
    /// whether the row goes on, and what to force after it.
    func didSample(token: Int) -> BatchRowDecision

    /// Whether the row wants its cache once its prompt is read (`didRead(promptCache:)`).
    var wantsPromptCache: Bool { get }

    /// The row's own cache once its whole prompt is read, before any token it chose is fed, as
    /// single-sequence caches (lazy).
    func didRead(promptCache: [KVCache])
}

extension BatchRowController {
    public var wantsPromptCache: Bool { false }
    public func didRead(promptCache: [KVCache]) {}
}

/// What a ``BatchRowController`` does after the token it chose.
public enum BatchRowDecision: Equatable, Sendable {
    /// Go on: feed each of `forcing` in the steps after the token, one per step (a batch step
    /// feeds every row one token), before the row is asked again.
    case `continue`(forcing: [Int])
    /// The row is done and leaves the batch at the end of this step: the token went into the step
    /// now running (to no use), and nothing more does.
    case finish
}

/// What a controlled row is fed in the coming step.
enum BatchRowInput {
    /// A forced token.
    case forced(Int)
    /// The token its controller chose, still on the GPU; the controller is told its value once the
    /// step feeding it is scheduled.
    case chosen(MLXArray)
}

// MARK: - Batch Structure

/// Represents a batch of sequences being generated
public struct Batch {
    /// Unique IDs for each sequence
    public var uids: [Int]

    /// Current tokens [B, 1]
    public var y: MLXArray

    /// Log probabilities for each sequence
    public var logprobs: [MLXArray]

    /// Maximum tokens for each sequence
    public var maxTokens: [Int]

    /// Tokens generated so far for each sequence
    public var numTokens: [Int]

    /// Batch-aware KV caches
    public var cache: [KVCache]

    /// Each row's controller, nil for rows the generator samples itself.
    var controllers: [BatchRowController?]

    /// Each controlled row's tokens still to force after `inputs`, fed one per step before its
    /// controller is asked again.
    var forced: [[Int]]

    /// What each controlled row is fed in the coming step (the tokens of `y`); nil for other rows,
    /// and before a prompt's first step.
    var inputs: [BatchRowInput?]

    public var count: Int { uids.count }

    /// Filter to keep only specified indices
    public mutating func filter(keepIdx: [Int]) {
        uids = keepIdx.map { uids[$0] }
        logprobs = keepIdx.map { logprobs[$0] }
        maxTokens = keepIdx.map { maxTokens[$0] }
        numTokens = keepIdx.map { numTokens[$0] }
        controllers = keepIdx.map { controllers[$0] }
        forced = keepIdx.map { forced[$0] }
        inputs = keepIdx.map { inputs[$0] }

        let keepIndices = MLXArray(keepIdx.map { Int32($0) })
        y = y[keepIndices]

        for c in cache {
            filterCacheEntry(c, batchIndices: keepIndices)
        }
    }

    /// Extend this batch with another batch
    public mutating func extend(_ other: Batch) {
        uids.append(contentsOf: other.uids)
        y = concatenated([y, other.y], axis: 0)
        logprobs.append(contentsOf: other.logprobs)
        numTokens.append(contentsOf: other.numTokens)
        maxTokens.append(contentsOf: other.maxTokens)
        controllers.append(contentsOf: other.controllers)
        forced.append(contentsOf: other.forced)
        inputs.append(contentsOf: other.inputs)

        for (c, o) in zip(cache, other.cache) {
            extendCacheEntry(c, with: o)
        }
    }

    /// Extract cache for a single sequence
    public func extractCache(at index: Int) -> [KVCache] {
        cache.map { c in
            extractCacheEntry(c, at: index)
        }
    }
}

// MARK: - Cache Entry Helpers (CacheList-aware)

/// Recursively filter a cache entry, handling CacheList by filtering each sub-cache
private func filterCacheEntry(_ cache: KVCache, batchIndices: MLXArray) {
    if let cacheList = cache as? CacheList {
        for i in 0 ..< cacheList.count {
            filterCacheEntry(cacheList[i], batchIndices: batchIndices)
        }
    } else if let batchCache = cache as? BatchKVCache {
        batchCache.filter(batchIndices: batchIndices)
    } else if let batchRotatingCache = cache as? BatchRotatingKVCache {
        batchRotatingCache.filter(batchIndices: batchIndices)
    } else if let arraysCache = cache as? ArraysCache {
        arraysCache.filter(batchIndices: batchIndices)
    }
}

/// Recursively extend a cache entry with another, handling CacheList by extending each sub-cache
private func extendCacheEntry(_ cache: KVCache, with other: KVCache) {
    if let cacheList = cache as? CacheList, let otherList = other as? CacheList {
        for i in 0 ..< cacheList.count {
            extendCacheEntry(cacheList[i], with: otherList[i])
        }
    } else if let batchCache = cache as? BatchKVCache, let otherCache = other as? BatchKVCache {
        batchCache.extend(otherCache)
    } else if let batchRotatingCache = cache as? BatchRotatingKVCache,
        let otherCache = other as? BatchRotatingKVCache
    {
        batchRotatingCache.extend(otherCache)
    } else if let arraysCache = cache as? ArraysCache, let otherCache = other as? ArraysCache {
        arraysCache.extend(other: otherCache)
    }
}

/// Recursively extract a single sequence's cache from a batch cache entry
private func extractCacheEntry(_ cache: KVCache, at index: Int) -> KVCache {
    if let cacheList = cache as? CacheList {
        var extracted: [KVCache] = []
        for i in 0 ..< cacheList.count {
            extracted.append(extractCacheEntry(cacheList[i], at: index))
        }
        return CacheList(array: extracted)
    } else if let batchCache = cache as? BatchKVCache {
        return batchCache.extract(at: index)
    } else if let batchRotatingCache = cache as? BatchRotatingKVCache {
        return batchRotatingCache.extract(at: index)
    } else if let arraysCache = cache as? ArraysCache {
        // copy() keeps the subclass (e.g. MambaCache); keep only this sequence's row.
        // Padding describes the batch layout, so the single-sequence cache drops it.
        let extracted = arraysCache.copy() as! ArraysCache
        extracted.filter(batchIndices: MLXArray([Int32(index)]))
        extracted.leftPadding = nil
        extracted.lengths = nil
        return extracted
    }
    return cache
}

// MARK: - Batch Generator

/// Generator for parallel sequence generation
///
/// A prompt inserted with a ``BatchRowController`` chooses its own tokens (see the protocol); its
/// responses still report each token fed to the model, chosen or forced. When its controller ends
/// it, that `next()`'s response for it has `finishReason` "controller" and no cache, and the row
/// leaves the batch. A row ended before its first token was fed gets no response.
public class BatchGenerator {

    /// Response for a single sequence in the batch
    public struct Response {
        public let uid: Int
        public let token: Int
        public let logprobs: MLXArray
        public let finishReason: String?
        public let promptCache: [KVCache]?
    }

    private typealias Prompt = (
        uid: Int, tokens: [Int], maxTokens: Int, cache: [KVCache], controller: BatchRowController?
    )

    private let model: any LanguageModel
    private var unprocessedPrompts: [Prompt]

    public var maxTokens: Int
    public var stopTokens: Set<Int>
    public var sampler: LogitSampler

    public var completionBatchSize: Int
    public var prefillBatchSize: Int
    public var prefillStepSize: Int

    private var uidCount: Int = 0
    private var activeBatch: Batch?
    private var stats = BatchStats()

    public init(
        model: any LanguageModel,
        maxTokens: Int = 128,
        stopTokens: Set<Int> = [],
        sampler: LogitSampler? = nil,
        completionBatchSize: Int = 32,
        prefillBatchSize: Int = 8,
        prefillStepSize: Int = 2048
    ) {
        self.model = model
        self.maxTokens = maxTokens
        self.stopTokens = stopTokens
        self.sampler = sampler ?? ArgMaxSampler()
        self.prefillBatchSize = prefillBatchSize
        self.completionBatchSize = max(completionBatchSize, prefillBatchSize)
        self.prefillStepSize = prefillStepSize
        self.unprocessedPrompts = []
    }

    /// Insert prompts for generation
    /// - Parameters:
    ///   - controllers: Each prompt's ``BatchRowController``, or nil (the default) for prompts the
    ///     generator samples with `sampler` and ends at `stopTokens` or `maxTokens`.
    /// - Returns: UIDs for the inserted prompts
    @discardableResult
    public func insert(
        prompts: [[Int]],
        maxTokens: [Int]? = nil,
        caches: [[KVCache]]? = nil,
        controllers: [BatchRowController?]? = nil
    ) throws -> [Int] {
        var uids: [Int] = []

        let maxToks = maxTokens ?? Array(repeating: self.maxTokens, count: prompts.count)
        var promptCaches = caches ?? Array(repeating: [KVCache](), count: prompts.count)
        let rowControllers =
            controllers ?? Array(repeating: BatchRowController?.none, count: prompts.count)

        // Create default caches if not provided
        for i in 0 ..< promptCaches.count where promptCaches[i].isEmpty {
            promptCaches[i] = try model.newCache(parameters: nil)
        }

        for i in 0 ..< prompts.count {
            let prompt = prompts[i]
            let maxTok = maxToks[i]
            let cache = promptCaches[i]
            unprocessedPrompts.append((uidCount, prompt, maxTok, cache, rowControllers[i]))
            uids.append(uidCount)
            uidCount += 1
        }

        // Sort by length (ascending) for efficient batching
        unprocessedPrompts.sort {
            $0.tokens.count + cacheLength($0.cache) < $1.tokens.count + cacheLength($1.cache)
        }

        return uids
    }

    private func cacheLength(_ cache: [KVCache]) -> Int {
        maxCacheOffset(cache)
    }

    /// Remove prompts by UID
    public func remove(uids: Set<Int>) {
        if var batch = activeBatch {
            let keepIdx = batch.uids.enumerated()
                .filter { !uids.contains($0.element) }
                .map { $0.offset }

            if keepIdx.isEmpty {
                activeBatch = nil
            } else if keepIdx.count < batch.count {
                batch.filter(keepIdx: keepIdx)
                activeBatch = batch
            }
        }

        unprocessedPrompts.removeAll { uids.contains($0.uid) }
    }

    private func makeBatchCacheEntry(
        _ cache: KVCache, layerId: Int, leftPadding: [Int]
    ) -> KVCache {
        if cache is RotatingKVCache {
            // Convert RotatingKVCache to BatchRotatingKVCache for batch attention
            let rotating = cache as! RotatingKVCache
            return BatchRotatingKVCache(
                maxSize: rotating.maxSize ?? 4096, leftPadding: leftPadding)
        } else if cache is MambaCache {
            // CRITICAL: Preserve MambaCache for hybrid models (e.g., GraniteMoeHybrid)
            // MambaCache stores conv state and SSM state, not attention keys/values.
            // Converting to BatchKVCache breaks Mamba layers since they cast to MambaCache.
            // ArraysCache (parent of MambaCache) already supports batching via filter/extend.
            return MambaCache(leftPadding: leftPadding)
        } else if let cacheList = cache as? CacheList {
            // Handle hybrid models that wrap multiple cache types per layer (e.g., FalconH1)
            // Create a CacheList where each sub-cache is the batch-aware version
            var batchSubCaches: [KVCache] = []
            for j in 0 ..< cacheList.count {
                batchSubCaches.append(
                    makeBatchCacheEntry(cacheList[j], layerId: layerId, leftPadding: leftPadding))
            }
            return CacheList(array: batchSubCaches)
        } else {
            // Convert KVCacheSimple and other attention caches to BatchKVCache
            let batchCache = BatchKVCache(leftPadding: leftPadding)
            batchCache.layerId = layerId
            return batchCache
        }
    }

    private func makeBatchCache(leftPadding: [Int]) throws -> [KVCache] {
        // Create batch caches based on model's cache type
        let sampleCache = try model.newCache(parameters: nil)

        return sampleCache.enumerated().map { (i, cache) -> KVCache in
            makeBatchCacheEntry(cache, layerId: i, leftPadding: leftPadding)
        }
    }

    /// Prefills `prompts` and chooses each one's first token. Nil when every row's controller
    /// finished it at that first choice.
    private func processPrompts(_ prompts: [Prompt]) throws -> Batch? {
        let uids = prompts.map { $0.uid }
        let inputs = prompts.map { $0.tokens }
        let maxTokens = prompts.map { $0.maxTokens }
        let caches = prompts.map { $0.cache }
        let controllers = prompts.map { $0.controller }

        let cacheLengths = caches.map { cacheLength($0) }
        let maxCacheLength = cacheLengths.max() ?? 0
        let lengths = inputs.map { $0.count }
        let maxLength = lengths.max() ?? 0
        let padding = lengths.map { maxLength - $0 }

        stats.promptTokens += lengths.reduce(0, +)

        // The chunks a single sequence's prefill reads (`PrefillParameters.forEachChunk`): equal ones,
        // so a row's cache is computed as a request alone computes its own.
        let chunkLength =
            PrefillParameters(stepSize: prefillStepSize).chunkLength(forChunking: maxLength - 1)
            ?? prefillStepSize

        var promptCache: [KVCache]
        var inputTokens: MLXArray

        // New prompts - left-pad inputs
        if maxCacheLength == 0 {
            inputTokens = leftPadPrompts(inputs, maxLength: maxLength)
            promptCache = try makeBatchCache(leftPadding: padding)

            // Every token but the last fills the cache, its logits never computed (MLX doesn't evaluate
            // the unused LM head); the last token is the first step below, so only its logits are:
            // [batch, 1, vocabulary]. Keeping the final chunk's logits held [batch, chunk, vocabulary]
            // instead: with Gemma 4's 262,144-token vocabulary, three ~590-token prompts took ~1.9 GB
            // more, and iOS killed the app.
            while inputTokens.dim(1) > 1 {
                let nToProcess = min(chunkLength, inputTokens.dim(1) - 1)
                let chunk = inputTokens[0..., ..<nToProcess]

                _ = model(LMInput.Text(tokens: chunk), cache: promptCache, state: nil)

                // CRITICAL FIX: Synchronize all cache offsets
                // Some models (like Granite hybrid) have non-attention layers that don't update their cache.
                // But mask creation uses cache?.first.offset, so we must sync all offsets.
                let maxOffset = maxCacheOffset(promptCache)
                syncCacheOffsets(promptCache, targetOffset: maxOffset)

                eval(promptCache.flatMap { $0.innerState() })

                inputTokens = inputTokens[0..., nToProcess...]
                Memory.clearCache()
            }
        } else {
            // Further prompt processing with existing caches
            let lastInputs = MLXArray(inputs.map { [$0.last!] }.flatMap { $0 })
                .reshaped([inputs.count, 1])
            inputTokens = rightPadPrompts(inputs, maxLength: maxLength)
            promptCache = mergeCaches(caches)

            // Prepare for right-padded inputs
            for c in promptCache {
                if let batchCache = c as? BatchKVCache {
                    batchCache.prepare(lengths: lengths, rightPadding: padding)
                } else if let batchRotatingCache = c as? BatchRotatingKVCache {
                    // The rotating cache rolls by offset - lengths, so it needs the prefilled
                    // lengths: the last token is fed again below as the first decode input.
                    batchRotatingCache.prepare(
                        lengths: lengths.map { $0 - 1 }, rightPadding: padding)
                } else if let arraysCache = c as? ArraysCache {
                    // Recurrent and conv state must stop at each prompt's last prefilled token.
                    arraysCache.prepare(lengths: lengths.map { $0 - 1 })
                }
            }

            // Process prompt in chunks
            while inputTokens.dim(1) > 1 {
                let nToProcess = min(chunkLength, inputTokens.dim(1) - 1)
                let chunk = inputTokens[0..., ..<nToProcess]

                let _ = model(LMInput.Text(tokens: chunk), cache: promptCache, state: nil)
                eval(promptCache.flatMap { $0.innerState() })

                inputTokens = inputTokens[0..., nToProcess...]
                Memory.clearCache()
            }

            // Finalize caches
            for c in promptCache {
                if let batchCache = c as? BatchKVCache {
                    batchCache.finalize()
                } else if let batchRotatingCache = c as? BatchRotatingKVCache {
                    batchRotatingCache.finalize()
                } else if let arraysCache = c as? ArraysCache {
                    arraysCache.finalize()
                }
            }
            eval(promptCache.flatMap { $0.innerState() })
            Memory.clearCache()

            inputTokens = lastInputs
        }

        // Generate first token

        // The last prompt token (or, with caches, each prompt's last token again) is the first step.
        var forced = Array(repeating: [Int](), count: uids.count)
        var rowInputs = Array(repeating: BatchRowInput?.none, count: uids.count)
        let (y, logprobs, _, finished) = step(
            inputTokens, cache: promptCache, controllers: controllers, forced: &forced,
            inputs: &rowInputs)

        asyncEval(y, logprobs)

        var batch = Batch(
            uids: uids,
            y: y,
            logprobs: (0 ..< uids.count).map { logprobs[$0] },
            maxTokens: maxTokens,
            numTokens: Array(repeating: 0, count: uids.count),
            cache: promptCache,
            controllers: controllers,
            forced: forced,
            inputs: rowInputs
        )
        // The step above fed each prompt's last token: the caches now hold exactly the prompts.
        for (row, controller) in controllers.enumerated() where controller?.wantsPromptCache == true
        {
            controller?.didRead(promptCache: batch.extractCache(at: row))
        }
        // A row its controller ended before choosing a first token is never fed one.
        if !finished.isEmpty {
            let keepIdx = (0 ..< batch.count).filter { !finished.contains($0) }
            guard !keepIdx.isEmpty else { return nil }
            batch.filter(keepIdx: keepIdx)
        }
        return batch
    }

    private func mergeCaches(_ caches: [[KVCache]]) -> [KVCache] {
        guard !caches.isEmpty, !caches[0].isEmpty else { return [] }

        return (0 ..< caches[0].count).map { i in
            let layerCaches = caches.map { $0[i] }
            return mergeCacheEntry(layerCaches)
        }
    }

    private func mergeCacheEntry(_ layerCaches: [KVCache]) -> KVCache {
        if let firstList = layerCaches[0] as? CacheList {
            // Recursively merge each sub-cache within the CacheList
            let lists = layerCaches.compactMap { $0 as? CacheList }
            var mergedSubCaches: [KVCache] = []
            for j in 0 ..< firstList.count {
                let subCaches = lists.map { $0[j] as KVCache }
                mergedSubCaches.append(mergeCacheEntry(subCaches))
            }
            return CacheList(array: mergedSubCaches)
        } else if layerCaches[0] is KVCacheSimple {
            return BatchKVCache.merge(layerCaches.compactMap { $0 as? KVCacheSimple })
        } else if layerCaches[0] is RotatingKVCache {
            return BatchRotatingKVCache.merge(layerCaches.compactMap { $0 as? RotatingKVCache })
        } else if layerCaches[0] is MambaCache {
            // Merge MambaCache instances by concatenating states along batch dimension (axis 0)
            let merged = MambaCache()
            let mambaCaches = layerCaches.compactMap { $0 as? ArraysCache }
            guard let first = mambaCaches.first else { return layerCaches[0] }
            merged.state = first.state
            for j in 1 ..< mambaCaches.count {
                merged.extend(other: mambaCaches[j])
            }
            return merged
        }

        return layerCaches[0]
    }

    /// Feeds `inputTokens` and chooses each row's next token: the next of its `forced` tokens, its
    /// controller's choice, or else `sampler`'s. Returns the tokens (lazy), the log-probabilities,
    /// the values of the tokens fed when every row has a controller (nil otherwise), and the rows
    /// whose controllers finished them (they're fed nothing more).
    ///
    /// `inputs` says what each controlled row is fed now, and becomes what it's fed next.
    private func step(
        _ inputTokens: MLXArray, cache: [KVCache], controllers: [BatchRowController?],
        forced: inout [[Int]], inputs: inout [BatchRowInput?]
    ) -> (MLXArray, MLXArray, [Int]?, Set<Int>) {
        let result = model(LMInput.Text(tokens: inputTokens), cache: cache, state: nil)

        // CRITICAL FIX: Synchronize all cache offsets after every model call
        // Hybrid models (like Granite) have non-attention layers that don't update their cache.
        // Mask creation uses cache?.first.offset, so we must sync all offsets.
        let maxOffset = maxCacheOffset(cache)
        syncCacheOffsets(cache, targetOffset: maxOffset)

        let logits = result.logits[0..., -1, 0...]
        let logprobs = logits - logSumExp(logits, axis: -1, keepDims: true)
        guard controllers.contains(where: { $0 != nil }) else {
            return (sampler.sample(logits: logprobs), logprobs, nil, [])
        }

        // Rows without a controller sample all at once, as without controllers.
        let sampled =
            controllers.contains(where: { $0 == nil }) ? sampler.sample(logits: logprobs) : nil
        asyncEval([logits, logprobs] + (sampled.map { [$0] } ?? []))

        // While the GPU runs the step, each controller is told the token it's fed (computed before
        // the step, so reading it doesn't wait for the step) and chooses the next.
        var fed = [Int](repeating: 0, count: controllers.count)
        var next: [MLXArray] = []
        var finished = Set<Int>()
        for (row, controller) in controllers.enumerated() {
            guard let controller else {
                next.append(sampled![row ..< (row + 1)])
                continue
            }
            switch inputs[row] {
            case .forced(let token)?:
                fed[row] = token
            case .chosen(let token)?:
                // `item(Int.self)` reads the integer without a conversion, which would be an
                // operation queued behind the step.
                fed[row] = token.item(Int.self)
                switch controller.didSample(token: fed[row]) {
                case .continue(let forcing): forced[row] = forcing
                case .finish: finished.insert(row)
                }
            case nil:
                break  // a prompt's last token
            }

            var input: BatchRowInput? = nil
            if finished.contains(row) {
                // Fed nothing more: it leaves the batch after this step.
            } else if !forced[row].isEmpty {
                input = .forced(forced[row].removeFirst())
            } else if let token = controller.sample(logits: logits[row ..< (row + 1)]) {
                input = .chosen(token.reshaped(1).asType(.uint32))
            } else {
                finished.insert(row)
            }
            inputs[row] = input
            switch input {
            case .forced(let token)?: next.append(MLXArray([UInt32(token)]))
            case .chosen(let token)?: next.append(token)
            case nil: next.append(MLXArray([UInt32(0)]))
            }
        }
        // The choices go right after the step, in their own evaluation: the next step reads them
        // without waiting for anything queued after them.
        let chosen = inputs.compactMap { input -> MLXArray? in
            if case .chosen(let token)? = input { token } else { nil }
        }
        asyncEval(chosen)

        // The sampler's own type (`argMax` gives uint32), so batches concatenate as before.
        return (concatenated(next), logprobs, sampled == nil ? fed : nil, finished)
    }

    /// Get the maximum offset across all caches, recursing into CacheList sub-caches
    private func maxCacheOffset(_ caches: [KVCache]) -> Int {
        var result = 0
        for c in caches {
            if let cacheList = c as? CacheList {
                for i in 0 ..< cacheList.count {
                    result = max(result, cacheList[i].offset)
                }
            } else {
                result = max(result, c.offset)
            }
        }
        return result
    }

    /// Recursively sync cache offsets, handling CacheList sub-caches
    private func syncCacheOffsets(_ caches: [KVCache], targetOffset: Int) {
        for c in caches {
            if let cacheList = c as? CacheList {
                for i in 0 ..< cacheList.count {
                    syncCacheOffset(cacheList[i], targetOffset: targetOffset)
                }
            } else {
                syncCacheOffset(c, targetOffset: targetOffset)
            }
        }
    }

    private func syncCacheOffset(_ cache: KVCache, targetOffset: Int) {
        if let batchCache = cache as? BatchKVCache, batchCache.offset != targetOffset {
            batchCache.offset = targetOffset
        }
    }

    /// Generate next token for all active sequences
    public func next() throws -> [Response] {
        let tic = Date()

        var promptProcessing = false
        let numActive = activeBatch?.count ?? 0
        var numToAdd = completionBatchSize - numActive

        // Process new prompts if we have capacity
        while numToAdd >= prefillBatchSize {
            let prompts = Array(unprocessedPrompts.prefix(prefillBatchSize))

            // Check current batch state (not stale numActive) when prompts are exhausted
            if prompts.isEmpty && activeBatch != nil {
                break
            } else if prompts.isEmpty {
                // No prompts and no active batch - nothing to do
                return []
            }

            if activeBatch != nil && !promptProcessing {
                eval(activeBatch!.y, activeBatch!.logprobs)
                stats.generationTime += Date().timeIntervalSince(tic)
            }

            let processed = try processPrompts(prompts)
            unprocessedPrompts.removeFirst(min(prefillBatchSize, unprocessedPrompts.count))
            promptProcessing = true
            guard let newBatch = processed else { continue }

            if activeBatch == nil {
                activeBatch = newBatch
            } else {
                activeBatch!.extend(newBatch)
            }

            numToAdd -= newBatch.count
        }

        guard var batch = activeBatch else {
            return []
        }

        // Generate next tokens
        let (nextY, nextLogprobs, fed, finishedRows) = step(
            batch.y[0..., .newAxis], cache: batch.cache, controllers: batch.controllers,
            forced: &batch.forced, inputs: &batch.inputs)

        // Controllers have read every fed token; reading `y` again would convert it, queued
        // behind the step.
        let y = fed ?? batch.y.asArray(Int.self)
        let toc = Date()

        if promptProcessing {
            stats.promptTime += toc.timeIntervalSince(tic)
        } else {
            stats.generationTime += toc.timeIntervalSince(tic)
        }

        var keepIdx: [Int] = []
        var responses: [Response] = []

        for e in 0 ..< y.count {
            let token = y[e]
            let uid = batch.uids[e]
            let numTok = batch.numTokens[e]
            let maxTok = batch.maxTokens[e]

            var cache: [KVCache]? = nil
            let newNumTok = numTok + 1
            batch.numTokens[e] = newNumTok

            let finishReason: String?
            if batch.controllers[e] != nil {
                // The controller ends its row, not `stopTokens` or `maxTokens`. Its cache isn't
                // extracted: the row's owner has what it needs from the controller.
                if finishedRows.contains(e) {
                    finishReason = "controller"
                } else {
                    finishReason = nil
                    keepIdx.append(e)
                }
            } else if stopTokens.contains(token) {
                finishReason = "stop"
                cache = batch.extractCache(at: e)
            } else if newNumTok >= maxTok {
                finishReason = "length"
                cache = batch.extractCache(at: e)
            } else {
                finishReason = nil
                keepIdx.append(e)
            }

            responses.append(
                Response(
                    uid: uid,
                    token: token,
                    logprobs: batch.logprobs[e],
                    finishReason: finishReason,
                    promptCache: cache
                ))
        }

        // Update batch state
        batch.y = nextY
        batch.logprobs = (0 ..< batch.count).map { nextLogprobs[$0] }

        // Remove finished sequences
        if !keepIdx.isEmpty && keepIdx.count < batch.count {
            batch.filter(keepIdx: keepIdx)
            activeBatch = batch
        } else if keepIdx.isEmpty {
            activeBatch = nil
        } else {
            activeBatch = batch
        }

        stats.generationTokens += responses.count

        asyncEval(nextY, nextLogprobs)

        return responses
    }

    /// Get generation statistics
    public func statistics() -> BatchStats {
        var s = stats
        if stats.promptTime > 0 {
            s.promptTPS = Double(stats.promptTokens) / stats.promptTime
        }
        if stats.generationTime > 0 {
            s.generationTPS = Double(stats.generationTokens) / stats.generationTime
        }
        s.peakMemory = Double(Memory.peakMemory) / 1e9
        return s
    }
}

// MARK: - High-Level API

/// Generate responses for a batch of prompts
///
/// - Parameters:
///   - model: The language model
///   - tokenizer: The tokenizer
///   - prompts: Array of token arrays (already encoded)
///   - promptCaches: Optional pre-computed caches
///   - maxTokens: Maximum tokens per response (or per-prompt array)
///   - sampler: Optional custom sampler
///   - returnPromptCaches: Whether to return caches for multi-turn
/// - Returns: BatchResponse with texts and statistics
public func batchGenerate(
    model: any LanguageModel,
    tokenizer: Tokenizer,
    prompts: [[Int]],
    promptCaches: [[KVCache]]? = nil,
    maxTokens: Int = 128,
    sampler: LogitSampler? = nil,
    returnPromptCaches: Bool = false,
    verbose: Bool = false
) throws -> BatchResponse {
    let stopTokens = Set([tokenizer.eosTokenId].compactMap { $0 })

    let generator = BatchGenerator(
        model: model,
        maxTokens: maxTokens,
        stopTokens: stopTokens,
        sampler: sampler
    )

    let numSamples = prompts.count
    var finished = 0

    if verbose {
        print("[batch_generate] Finished processing 0/\(numSamples) ...", terminator: "\r")
    }

    let uids = try generator.insert(prompts: prompts, caches: promptCaches)
    var results: [Int: [Int]] = Dictionary(uniqueKeysWithValues: uids.map { ($0, []) })
    var caches: [Int: [KVCache]] = [:]

    while true {
        let responses = try generator.next()
        if responses.isEmpty { break }

        for r in responses {
            if r.finishReason != nil {
                if returnPromptCaches, let cache = r.promptCache {
                    caches[r.uid] = cache
                }
                if verbose {
                    finished += 1
                    print(
                        "[batch_generate] Finished processing \(finished)/\(numSamples) ...",
                        terminator: "\r")
                }
            }
            if r.finishReason != "stop" {
                results[r.uid]?.append(r.token)
            }
        }
    }

    if verbose {
        print("[batch_generate] Finished processing \(finished)/\(numSamples)")
    }

    // Return results in order
    let texts = uids.map { tokenizer.decode(tokenIds: results[$0]!) }
    let stats = generator.statistics()
    let orderedCaches = returnPromptCaches ? uids.map { caches[$0]! } : nil

    if verbose {
        print(
            "[batch_generate] Prompt: \(stats.promptTokens) tokens, \(String(format: "%.3f", stats.promptTPS)) tokens-per-sec"
        )
        print(
            "[batch_generate] Generation: \(stats.generationTokens) tokens, \(String(format: "%.3f", stats.generationTPS)) tokens-per-sec"
        )
        print("[batch_generate] Peak memory: \(String(format: "%.3f", stats.peakMemory)) GB")
    }

    return BatchResponse(texts: texts, stats: stats, caches: orderedCaches)
}
