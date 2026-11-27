// Copyright © 2026 Apple Inc.

import MLX
import MLXLMCommon

/// One request of a ``BatchedGuidedGeneration`` batch: a prompt and the arguments
/// `GuidedGenerationLoop.run` takes for it.
public struct BatchedGuidedRequest {
    /// The prompt, tokens alone (no media or mask).
    public var input: LMInput
    /// The request's grammar, at its start. `fastForward` works as in `GuidedGenerationLoop.run`.
    public var constraint: GrammarConstraint
    public var maxTokens: Int
    public var completionReserve: Int
    public var hardReserve: Int
    public var closingBias: MLXArray?
    public var whitespaceBias: MLXArray?
    public var whitespaceTokenIDs: Set<Int>
    /// Records this request alone. `GuidedGenerationDiagnosticSink.current` isn't used: every row
    /// of a batch runs in the one task.
    public var diagnosticSink: GuidedGenerationDiagnosticSink?

    /// The arguments as `GuidedGenerationLoop.run` names them, with its defaults.
    public init(
        input: LMInput,
        constraint: GrammarConstraint,
        maxTokens: Int,
        completionReserve: Int = 64,
        hardReserve: Int = 0,
        closingBias: MLXArray? = nil,
        whitespaceBias: MLXArray? = nil,
        whitespaceTokenIDs: Set<Int> = [],
        diagnosticSink: GuidedGenerationDiagnosticSink? = nil
    ) {
        self.input = input
        self.constraint = constraint
        self.maxTokens = maxTokens
        self.completionReserve = completionReserve
        self.hardReserve = hardReserve
        self.closingBias = closingBias
        self.whitespaceBias = whitespaceBias
        self.whitespaceTokenIDs = whitespaceTokenIDs
        self.diagnosticSink = diagnosticSink
    }
}

public enum BatchedGuidedGenerationError: Error, Equatable {
    /// Request `index` has media, a mask or no tokens: a batch row reads a prompt of tokens alone.
    case unsupportedInput(index: Int)
}

/// Runs several independent guided requests as one batch, each producing what
/// `GuidedGenerationLoop.run` produces for it alone.
///
/// Every request is a row of one `BatchGenerator` batch: the prompts are read together, left-
/// padded to the longest, and each step feeds every row one token in one forward pass. Each row
/// keeps its own grammar, mask, zone and whitespace biases and token budget, and applies the
/// single loop's rules to its row of the step's logits, so with the same logits it chooses the
/// same tokens.
///
/// What the model is fed differs in two ways, neither of which changes what a row writes. Where
/// the single loop feeds a sampled token and the grammar's fast-forward tokens one after another
/// before sampling again, a row is fed them over as many steps, one per step, while the other
/// rows go on: the same tokens, one at a time, with only the logits after the last sampled from.
/// And a row's sampled token is fed before the grammar has seen it (the batch doesn't wait for
/// the CPU), so the token a row ends on, which the single loop never feeds, goes into one last
/// step whose result is dropped with the row.
///
/// Not covered (the single loop's options a batch doesn't take): prompt snapshots
/// (`PromptCacheStore`, every prompt is read in full; `row(for:...)` takes them), KV-cache
/// quantization, and media.
public enum BatchedGuidedGeneration {

    /// Runs `requests` as one batch, yielding each one's text deltas through `emit` with the
    /// request's index.
    ///
    /// - Parameters:
    ///   - requests: The requests, each with its own constraint (a fresh matcher; rows advance
    ///     them concurrently, so no two may share one).
    ///   - context: Model context (model, tokenizer, configuration), shared by every request.
    ///   - vocabSize: Number of tokens in the grammars' vocabulary, as `GuidedGenerationLoop.run`.
    ///   - prefillStepSize: Prompt positions read per forward pass while prefilling.
    ///   - completionBatchSize: Most rows generating at once; nil for every request. Requests
    ///     past it join as rows finish.
    ///   - prefillBatchSize: Most prompts read together; nil for every request.
    ///   - emit: Called with a request's index and a text delta. Return `false` to stop that
    ///     request alone.
    /// - Returns: Per request, in order, what `GuidedGenerationLoop.run` would return for it (its
    ///   generated token count, fast-forward tokens included) or throw
    ///   (`GuidedGenerationError.incompleteOutput`, a grammar error): one request's failure
    ///   doesn't stop the others.
    /// - Throws: `CancellationError` when the task is cancelled, and errors that stop the whole
    ///   batch (an unsupported input, making its caches).
    public static func run(
        requests: [BatchedGuidedRequest],
        context: ModelContext,
        vocabSize: Int,
        prefillStepSize: Int = PrefillParameters.defaultStepSize,
        completionBatchSize: Int? = nil,
        prefillBatchSize: Int? = nil,
        emit: (_ request: Int, _ text: String) -> Bool
    ) throws -> [Result<Int, any Error>] {
        guard !requests.isEmpty else { return [] }
        let stopTokenIDs = GuidedGenerationLoop.buildStopTokenIDs(
            tokenizer: context.tokenizer, configuration: context.configuration)

        var prompts: [[Int]] = []
        for (index, request) in requests.enumerated() {
            let input = request.input
            guard
                input.image == nil, input.video == nil, input.audio == nil,
                input.text.mask == nil, input.text.tokens.size > 0
            else {
                throw BatchedGuidedGenerationError.unsupportedInput(index: index)
            }
            prompts.append(
                input.text.tokens.flattened().asType(.int32).asArray(Int32.self).map(Int.init))
        }

        // The rows hold `emit` only for this call.
        return try withoutActuallyEscaping(emit) { emit in
            let rows = requests.enumerated().map { index, request in
                GuidedBatchRow(
                    request: request, vocabSize: vocabSize, stopTokenIDs: stopTokenIDs,
                    tokenizer: context.tokenizer, emit: { emit(index, $0) })
            }
            let generator = BatchGenerator(
                model: context.model,
                completionBatchSize: completionBatchSize ?? requests.count,
                prefillBatchSize: prefillBatchSize ?? requests.count,
                prefillStepSize: prefillStepSize)
            try generator.insert(prompts: prompts, controllers: rows.map { $0 })

            // Rows leave the batch as they finish; `next()` returns nothing once none is left.
            while true {
                try Task.checkCancellation()
                if try generator.next().isEmpty { break }
            }
            return rows.map { row in
                guard let result = row.result else {
                    preconditionFailure("a batch ended with a row still running")
                }
                return result
            }
        }
    }

    /// `request` as a row to add to a running `BatchGenerator`: the prompt tokens to insert, the
    /// caches to insert them with (empty for new ones), and the row.
    ///
    /// With `promptCache`, the prompt is planned as `GuidedGenerationLoop.run` plans it: the row
    /// continues from the longest snapshot it extends, a checkpoint is read here, and the row
    /// keeps its whole prompt once the batch has read it. Nil when the request can't be a row:
    /// media, a mask, or a snapshot with model state, which a batch doesn't carry.
    package static func row(
        for request: BatchedGuidedRequest, context: ModelContext, vocabSize: Int,
        promptCache: PromptCacheStore?, prefill: PrefillParameters,
        emit: @escaping (String) -> Bool
    ) throws -> (prompt: [Int], caches: [KVCache], row: GuidedBatchRow)? {
        let input = request.input
        guard
            input.image == nil, input.video == nil, input.audio == nil, input.text.mask == nil,
            input.text.tokens.size > 0
        else { return nil }
        let promptTokens = input.text.tokens.flattened().asType(.int32).asArray(Int32.self).map(
            Int.init)
        let stopTokenIDs = GuidedGenerationLoop.buildStopTokenIDs(
            tokenizer: context.tokenizer, configuration: context.configuration)
        func makeRow(reused: Int) -> GuidedBatchRow {
            GuidedBatchRow(
                request: request, vocabSize: vocabSize, stopTokenIDs: stopTokenIDs,
                tokenizer: context.tokenizer, emit: emit,
                promptSnapshot: promptCache.map { ($0, promptTokens) }, reusedPromptTokens: reused)
        }
        guard let promptCache else { return (promptTokens, [], makeRow(reused: 0)) }

        let plan = promptCache.plan(for: promptTokens)
        guard plan.restored?.state == nil else { return nil }
        var storage = plan.restored?.storage
        var promptStart = plan.reusedTokenCount
        if let checkpoint = plan.checkpoint {
            // As the single loop: read up to where this prompt parts from an earlier one, and keep it.
            let checkpointStorage =
                try storage
                ?? KVCacheStorage(context.model.newCache(parameters: nil), plan: .disabled)
            let state = try GuidedGenerationLoop.read(
                LMInput(tokens: input.text.tokens[.ellipsis, promptStart ..< checkpoint]),
                model: context.model, storage: checkpointStorage, state: nil, prefill: prefill)
            promptCache.save(
                tokens: Array(promptTokens[..<checkpoint]), storage: checkpointStorage, state: state
            )
            guard state == nil else { return nil }
            storage = checkpointStorage
            promptStart = checkpoint
        }
        return (
            Array(promptTokens[promptStart...]), storage?.cache ?? [],
            makeRow(reused: plan.reusedTokenCount)
        )
    }
}

/// One request's guided generation as a batch row: `GuidedGenerationLoop.run`'s rules, a step at
/// a time. Its loop body, from the mask check to the commit and fast-forward, is
/// `sample(logits:)` then `didSample(token:)`; feeding is the batch's.
package final class GuidedBatchRow: BatchRowController {
    private let constraint: GrammarConstraint
    private let vocabSize: Int
    private let maxTokens: Int
    private let completionReserve: Int
    private let hardReserve: Int
    private let closingBias: MLXArray?
    private let whitespaceBias: MLXArray?
    private let eosPenalty: MLXArray?
    private let stopTokenIDs: Set<Int>
    private let unknownTokenId: Int?
    private let diagnosticSink: GuidedGenerationDiagnosticSink?
    private let emit: (String) -> Bool
    /// Where the whole prompt is kept once the batch has read it, and its tokens.
    private let promptSnapshot: (store: PromptCacheStore, tokens: [Int])?

    private var detokenizer: any StreamingDetokenizer
    private var whitespaceTracker: WhitespaceRunTracker
    /// The mask of the token being chosen, from `sample(logits:)` to `didSample(token:)`.
    private var mask: MaskResult?
    private var tokenCount = 0
    private var grammarStopped = false
    private var consumerStopped = false

    /// Set when the row ends: what `GuidedGenerationLoop.run` returns or throws.
    package private(set) var result: Result<Int, any Error>?
    /// How many prompt tokens a restored snapshot held.
    package let reusedPromptTokenCount: Int

    init(
        request: BatchedGuidedRequest, vocabSize: Int, stopTokenIDs: Set<Int>,
        tokenizer: any Tokenizer, emit: @escaping (String) -> Bool,
        promptSnapshot: (store: PromptCacheStore, tokens: [Int])? = nil, reusedPromptTokens: Int = 0
    ) {
        self.constraint = request.constraint
        self.vocabSize = vocabSize
        self.maxTokens = request.maxTokens
        self.completionReserve = request.completionReserve
        self.hardReserve = request.hardReserve
        self.closingBias = request.closingBias
        self.whitespaceBias = request.whitespaceBias
        self.eosPenalty = GuidedGenerationLoop.eosPenalty(
            closingBias: request.closingBias, stopTokenIDs: stopTokenIDs)
        self.stopTokenIDs = stopTokenIDs
        self.unknownTokenId = tokenizer.unknownTokenId
        self.diagnosticSink = request.diagnosticSink
        self.emit = emit
        self.promptSnapshot = promptSnapshot
        self.reusedPromptTokenCount = reusedPromptTokens
        self.detokenizer = tokenizer.makeStreamingDetokenizer()
        self.whitespaceTracker = WhitespaceRunTracker(
            whitespaceTokenIDs: request.whitespaceTokenIDs)
        request.diagnosticSink?.recordReusedPromptTokens(reusedPromptTokens)
    }

    package var wantsPromptCache: Bool { promptSnapshot != nil }

    package func didRead(promptCache: [KVCache]) {
        guard let promptSnapshot else { return }
        // Compact copies: a row's slice of the batch's arrays would keep every row's alive.
        for var cache in promptCache {
            let metaState = cache.metaState
            cache.state = cache.state.map { contiguous($0) }
            cache.metaState = metaState
        }
        promptSnapshot.store.save(
            tokens: promptSnapshot.tokens, storage: KVCacheStorage(promptCache, plan: .disabled),
            state: nil)
    }

    package func sample(logits: MLXArray) -> MLXArray? {
        // The single loop's `while tokenCount < maxTokens`.
        guard tokenCount < maxTokens else {
            finish()
            return nil
        }
        // The single loop computes this mask while the GPU runs the forward pass that the logits
        // come from; so does this, called before the batch evaluates the step.
        let mask: MaskResult
        do {
            mask = try constraint.computeMask()
        } catch {
            result = .failure(error)
            return nil
        }
        if mask.isTerminated {
            grammarStopped = true
            finish()
            return nil
        }
        let bias = GuidedGenerationLoop.zoneBias(
            mask: mask, tokenCount: tokenCount, maxTokens: maxTokens,
            completionReserve: completionReserve, hardReserve: hardReserve,
            closingBias: closingBias, eosPenalty: eosPenalty,
            whitespaceBias: whitespaceTracker.isActive ? whitespaceBias : nil)
        let maskArray = GuidedGenerationLoop.buildMaskArray(
            for: mask, vocabSize: vocabSize, logitDim: logits.dim(-1))
        self.mask = mask
        return GuidedGenerationLoop.maskedArgMax(
            logits: logits, maskArray: maskArray, closingBias: bias)
    }

    package func didSample(token tokenId: Int) -> BatchRowDecision {
        guard let mask else { preconditionFailure("didSample(token:) without sample(logits:)") }
        self.mask = nil

        // Fast-forward tokens are NOT tracked (they are grammar-forced).
        if whitespaceBias != nil {
            _ = whitespaceTracker.record(tokenID: tokenId)
        }
        // EOS ends the output only where the grammar exposed a real mask: see the single loop.
        if mask.needsApply, tokenId == unknownTokenId || stopTokenIDs.contains(tokenId) {
            grammarStopped = true
            return finish()
        }

        let commitResult: CommitResult
        do {
            commitResult = try constraint.commitToken(Int32(tokenId))
        } catch {
            result = .failure(error)
            return .finish
        }
        // A stop token the grammar accepted (free text) ends the output; it isn't part of it.
        if commitResult.isTerminated && stopTokenIDs.contains(tokenId) {
            grammarStopped = true
            return finish()
        }

        diagnosticSink?.recordSampledToken(tokenId)
        guard yield(tokenId) else { return finish() }
        tokenCount += 1

        if commitResult.isTerminated {
            grammarStopped = true
            return finish()
        }

        // Emitted now, as the single loop does before feeding them; fed over the next steps.
        let ffTokens = commitResult.tokens.map(Int.init)
        for ffToken in ffTokens {
            if tokenCount >= maxTokens { return finish() }
            diagnosticSink?.recordFastForwardToken(ffToken)
            guard yield(ffToken) else { return finish() }
            tokenCount += 1
        }
        // The single loop would feed them, then stop at its `while` without sampling again.
        if tokenCount >= maxTokens { return finish() }
        return .continue(forcing: ffTokens)
    }

    /// Emits `token`'s text, if it completes any. False when the consumer stops.
    private func yield(_ token: Int) -> Bool {
        detokenizer.append(token: token)
        if let text = detokenizer.next(), !emit(text) {
            consumerStopped = true
            return false
        }
        return true
    }

    /// Ends the row as the single loop ends after its `while`.
    @discardableResult
    private func finish() -> BatchRowDecision {
        if !consumerStopped, let text = detokenizer.finish(), !text.isEmpty {
            _ = emit(text)
        }
        diagnosticSink?.recordTermination(
            grammarTerminated: grammarStopped, generatedTokenCount: tokenCount)
        result =
            !grammarStopped && tokenCount >= maxTokens
            ? .failure(GuidedGenerationError.incompleteOutput) : .success(tokenCount)
        return .finish
    }
}
