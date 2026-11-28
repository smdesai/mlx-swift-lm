// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration
#if canImport(FoundationModels, _version: 2)

import Foundation
import MLX
import MLXGuidedGeneration
import MLXLMCommon

/// Serves one loaded model's overlapping requests as one batch (`MLXLanguageModel.Batching`).
///
/// One task, the driver, holds the model's container while any request is waiting or generating,
/// and lends its context to one request at a time: a turn. In its turn a request runs as it would
/// under the container's lock, up to where it generates. A request that found nothing to run
/// with generates there, as without batching. Any other adds its row to the driver's
/// `BatchGenerator` (`Turn.guided`, `Turn.text`) and ends its turn; between turns the driver
/// steps every row at once, and each row hands its tokens to its own request.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
final class BatchScheduler: @unchecked Sendable {

    /// Guards `running` and every scheduler's `waiting`.
    private static let lock = NSLock()
    /// The schedulers with a driver, by container; one leaves when it has nothing left to run.
    nonisolated(unsafe) private static var running: [ObjectIdentifier: BatchScheduler] = [:]
    nonisolated(unsafe) private static var addedRows = 0
    nonisolated(unsafe) private static var groupedReads = 0

    /// How many rows have joined a batch, in this process. Internal test seam.
    static var rowsAdded: Int { lock.withLock { addedRows } }
    /// How many prompts were read in a batch with others, in this process. Internal test seam.
    static var promptsReadTogether: Int { lock.withLock { groupedReads } }

    private let batching: MLXLanguageModel.Batching
    private let prefillStepSize: Int
    /// Requests waiting for a turn, oldest first. Under `lock`.
    private var waiting: [CheckedContinuation<Turn, Never>] = []

    // The driver's, and a turn's while the driver waits for it.
    private var generator: BatchGenerator?
    /// How many of `generator`'s prompt reads `promptsReadTogether` has counted.
    private var countedReads = 0
    private var rows: [Row] = []

    private struct Row {
        /// Whether the row has ended, read after each step.
        let isDone: () -> Bool
        /// Hands the request what it's waiting for, or `error` when the batch failed.
        let finish: (_ error: (any Error)?) -> Void
    }

    private init(batching: MLXLanguageModel.Batching, prefillStepSize: Int) {
        self.batching = batching
        self.prefillStepSize = prefillStepSize
    }

    /// Runs `body` with the model's context, as `container.perform` does, in a turn that may add
    /// the request's generation to a batch.
    static func perform<V>(
        on container: ModelContainer, batching: MLXLanguageModel.Batching, prefillStepSize: Int,
        nonSendable values: consuming V,
        _ body: @Sendable (ModelContext, V, Turn) async throws -> Void
    ) async throws {
        let values = SendableBox(values)
        let priority = Task.currentPriority
        let turn = await withCheckedContinuation { granted in
            lock.withLock {
                let id = ObjectIdentifier(container)
                if let scheduler = running[id] {
                    scheduler.waiting.append(granted)
                    return
                }
                let scheduler = BatchScheduler(
                    batching: batching, prefillStepSize: prefillStepSize)
                scheduler.waiting.append(granted)
                running[id] = scheduler
                Task.detached(priority: priority) {
                    await container.perform { context in
                        await scheduler.drive(context, id: id)
                    }
                }
            }
        }
        do {
            try await body(turn.context, values.consume(), turn)
        } catch {
            // Settle the request's own GPU work while it still has the context, as `respond` does.
            if turn.holdsContext { Stream.gpu.synchronize() }
            turn.end()
            throw error
        }
        turn.end()
    }

    /// Lends the context to each waiting request in turn, and steps the batch between turns,
    /// until nothing is waiting or generating.
    private func drive(_ context: ModelContext, id: ObjectIdentifier) async {
        // A row of a batch is padded: a model that rotates every row by the batch's one offset
        // would put its tokens at the wrong positions, so such a model runs each request alone.
        let positionsRows = context.model is BatchPositionedModel
        while true {
            let next: CheckedContinuation<Turn, Never>? = Self.lock.withLock {
                guard !waiting.isEmpty, rows.count < batching.maxRows else { return nil }
                return waiting.removeFirst()
            }
            if let next {
                var batched = positionsRows && (!rows.isEmpty || hasWaiting)
                if positionsRows, !batched {
                    // Alone so far: give others a moment to arrive before running it as without
                    // batching.
                    let deadline = ContinuousClock.now + batching.companionWait
                    while ContinuousClock.now < deadline,
                        Self.lock.withLock({ waiting.count + 1 < batching.maxRows })
                    {
                        try? await Task.sleep(for: .milliseconds(1))
                    }
                    batched = hasWaiting
                }
                await withCheckedContinuation { ended in
                    next.resume(
                        returning: Turn(
                            context: context, batched: batched, scheduler: self, ended: ended))
                }
                continue
            }
            if rows.isEmpty {
                generator = nil
                countedReads = 0
                let done = Self.lock.withLock {
                    guard waiting.isEmpty else { return false }
                    Self.running[id] = nil
                    return true
                }
                if done { break }
                continue
            }
            step()
        }
        Stream.gpu.synchronize()
    }

    private var hasWaiting: Bool { Self.lock.withLock { !waiting.isEmpty } }

    /// One step of every row; rows that ended hand their requests what they produced.
    private func step() {
        do {
            _ = try generator?.next()
            if let reads = generator?.promptGroupSizes, reads.count > countedReads {
                let together = reads[countedReads...].filter { $0 > 1 }.reduce(0, +)
                countedReads = reads.count
                Self.lock.withLock { Self.groupedReads += together }
            }
        } catch {
            // What the batch holds is unknown after a failed step: end every row with the error.
            generator = nil
            countedReads = 0
            for row in rows { row.finish(error) }
            rows.removeAll()
            return
        }
        rows.removeAll { row in
            guard row.isDone() else { return false }
            row.finish(nil)
            return true
        }
    }

    /// Adds a row to the batch: in a turn, while the driver waits.
    private func add(
        prompt: [Int], caches: [KVCache], controller: BatchRowController, model: any LanguageModel,
        _ row: Row
    ) throws {
        let generator =
            self.generator
            ?? (batching.readsPromptsTogether
                // Prompts added in the same pause are read together where padding them is safe.
                ? BatchGenerator(
                    model: model, completionBatchSize: batching.maxRows,
                    prefillBatchSize: batching.maxRows, prefillStepSize: prefillStepSize,
                    promptReading: .togetherWhereSafe)
                // One prompt read at a time: no padding while reading, and a row's cache is one
                // `GuidedGenerationLoop.run` would read.
                : BatchGenerator(
                    model: model, completionBatchSize: batching.maxRows,
                    prefillBatchSize: 1, prefillStepSize: prefillStepSize))
        self.generator = generator
        try generator.insert(prompts: [prompt], caches: [caches], controllers: [controller])
        rows.append(row)
        Self.lock.withLock { Self.addedRows += 1 }
    }

    // MARK: - Turn

    /// A request's use of the context, until it adds a row or returns.
    final class Turn: @unchecked Sendable {
        fileprivate let context: ModelContext
        /// Whether the request may add a row. False for a request that runs alone, as without
        /// batching.
        let batched: Bool
        private let scheduler: BatchScheduler
        private let lock = NSLock()
        /// The driver, waiting for the turn to end.
        private var ended: CheckedContinuation<Void, Never>?

        fileprivate init(
            context: ModelContext, batched: Bool, scheduler: BatchScheduler,
            ended: CheckedContinuation<Void, Never>
        ) {
            self.context = context
            self.batched = batched
            self.scheduler = scheduler
            self.ended = ended
        }

        /// Whether the request still has the context: it hasn't added a row.
        var holdsContext: Bool { lock.withLock { ended != nil } }

        /// Hands the context back to the driver; once only.
        fileprivate func end() {
            lock.withLock {
                defer { ended = nil }
                return ended
            }?.resume()
        }

        /// A guided row's outcome: what `GuidedGenerationLoop.run` returns or throws for it, the
        /// text it wrote, and how many prompt tokens a snapshot held.
        struct GuidedOutcome: Sendable {
            let tokenCount: Result<Int, any Error>
            let text: String
            let reusedPromptTokenCount: Int
        }

        /// Generates `request` as a row of the batch, as `GuidedGenerationLoop.run` would alone
        /// (with `promptCache`, continuing from and saving snapshots), streaming its text to
        /// `onText`. Nil when the request generates alone instead: it runs alone, or it can't be a
        /// row (see `BatchedGuidedGeneration.row(for:...)`).
        func guided(
            _ request: BatchedGuidedRequest, vocabSize: Int, promptCache: PromptCacheStore?,
            onText: (@Sendable (String) -> Void)? = nil
        ) async throws -> GuidedOutcome? {
            guard batched else { return nil }
            try Task.checkCancellation()
            let ticket = Ticket()
            guard
                let made = try BatchedGuidedGeneration.row(
                    for: request, context: context, vocabSize: vocabSize,
                    promptCache: promptCache,
                    prefill: .init(stepSize: scheduler.prefillStepSize),
                    emit: { text in
                        ticket.text += text
                        onText?(text)
                        return !ticket.isCancelled
                    })
            else { return nil }
            let row = made.row
            try scheduler.add(
                prompt: made.prompt, caches: made.caches, controller: row, model: context.model,
                Row(isDone: { row.result != nil }, finish: ticket.finish))
            end()
            try await ticket.wait()
            guard let result = row.result else { throw CancellationError() }
            return GuidedOutcome(
                tokenCount: result, text: ticket.text,
                reusedPromptTokenCount: row.reusedPromptTokenCount)
        }

        /// Unconstrained generation of `input` as a row of the batch, streaming what
        /// `generate(input:parameters:context:)` streams. Nil when the request generates alone
        /// instead: it runs alone, or it can't be a row (media, a mask, KV-cache options, log
        /// probabilities).
        func text(input: LMInput, parameters: GenerateParameters) throws -> AsyncStream<Generation>?
        {
            guard batched,
                input.image == nil, input.video == nil, input.audio == nil, input.text.mask == nil,
                input.text.tokens.size > 0, parameters.kvBits == nil, parameters.kvCache == nil,
                parameters.maxKVSize == nil, parameters.logProbabilities == nil
            else { return nil }
            try Task.checkCancellation()
            let ticket = Ticket()
            let (stream, continuation) = AsyncStream<Generation>.makeStream()
            continuation.onTermination = { _ in ticket.cancel() }
            let prompt = input.text.tokens.flattened().asType(.int32).asArray(Int32.self).map(
                Int.init)
            let row = TextBatchRow(
                prompt: prompt, parameters: parameters, context: context,
                continuation: continuation, ticket: ticket)
            try scheduler.add(
                prompt: prompt, caches: [], controller: row, model: context.model,
                Row(
                    isDone: { row.isDone },
                    finish: { error in
                        if error != nil { continuation.finish() }
                    }))
            end()
            return stream
        }
    }
}

/// What a request waiting on its row shares with the driver.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
private final class Ticket: @unchecked Sendable {
    private let lock = NSLock()
    private var cancelled = false
    private var done = false
    private var failure: (any Error)?
    private var waiter: CheckedContinuation<Void, any Error>?

    /// The row's text so far: written by the driver, read once the row is done.
    var text = ""

    var isCancelled: Bool { lock.withLock { cancelled } }

    func cancel() { lock.withLock { cancelled = true } }

    /// Called by the driver once the row has ended, or the batch failed.
    func finish(_ error: (any Error)?) {
        let waiter: CheckedContinuation<Void, any Error>? = lock.withLock {
            done = true
            failure = error
            defer { self.waiter = nil }
            return self.waiter
        }
        if let error { waiter?.resume(throwing: error) } else { waiter?.resume() }
    }

    /// Waits for the row to end; cancelling the task ends the row at its next token.
    func wait() async throws {
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { waiter in
                let resume: Result<Void, any Error>? = lock.withLock {
                    guard done else {
                        self.waiter = waiter
                        return nil
                    }
                    return failure.map { .failure($0) } ?? .success(())
                }
                if let resume { waiter.resume(with: resume) }
            }
        } onCancel: {
            cancel()
        }
    }
}

/// Unconstrained generation as a batch row, streaming what `generate(input:parameters:context:)`
/// streams for it: the same sampler, logit processors, stop tokens and token-stream handler.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
private final class TextBatchRow: BatchRowController {
    private let sampler: LogitSampler
    private var processor: LogitProcessor?
    private var handler: TextToolTokenLoopHandler
    private let stopTokenIDs: Set<Int>
    private let unknownTokenID: Int?
    private let maxTokens: Int?
    private let promptTokenCount: Int
    private let continuation: AsyncStream<Generation>.Continuation
    private let ticket: Ticket
    private var tokenCount = 0
    private var start = Date.timeIntervalSinceReferenceDate
    private var promptTime: TimeInterval = 0

    private(set) var isDone = false

    init(
        prompt: [Int], parameters: GenerateParameters, context: ModelContext,
        continuation: AsyncStream<Generation>.Continuation, ticket: Ticket
    ) {
        let configuration = context.configuration
        let tokenizer = context.tokenizer
        sampler = parameters.sampler()
        processor = GenerationComponents().logitProcessor(
            parameters: parameters, model: context.model)
        processor?.prompt(MLXArray(prompt.map(Int32.init)))
        handler = TextToolTokenLoopHandler(
            tokenizer: tokenizer, stopStrings: configuration.effectiveStopStrings,
            format: configuration.toolCallFormat ?? .json, tools: nil,
            toolCallPolicy: parameters.toolCallPolicy,
            reasoning: configuration.reasoningConfig.map {
                (
                    config: $0,
                    primedInside: ReasoningEventEmitter.promptEndsInsideReasoning(
                        promptTokens: prompt, config: $0, tokenizer: tokenizer)
                )
            })
        stopTokenIDs = GuidedGenerationLoop.buildStopTokenIDs(
            tokenizer: tokenizer, configuration: configuration
        ).union(handler.additionalStopTokenIDs)
        unknownTokenID = tokenizer.unknownTokenId
        maxTokens = parameters.maxTokens
        promptTokenCount = prompt.count
        self.continuation = continuation
        self.ticket = ticket
    }

    func sample(logits: MLXArray) -> MLXArray? {
        if ticket.isCancelled {
            finish(.cancelled)
            return nil
        }
        if let maxTokens, tokenCount >= maxTokens {
            finish(.length)
            return nil
        }
        let logits = processor?.process(logits: logits) ?? logits
        let token = sampler.sample(logits: logits)
        processor?.didSample(token: token)
        return token
    }

    func didSample(token: Int) -> BatchRowDecision {
        if promptTime == 0 {
            let now = Date.timeIntervalSinceReferenceDate
            promptTime = now - start
            start = now
        }
        let emit = emitter
        if token == unknownTokenID || stopTokenIDs.contains(token) {
            // As the generate loop: a stop token reaches the handler only when it parses them.
            guard handler.receivesStopTokens, stopTokenIDs.contains(token) else {
                return finish(.stop)
            }
            switch handler.onStopToken(token, logProbabilities: nil, emit: emit) {
            case .more, .stop: return finish(.stop)
            case .cancelled: return finish(.cancelled)
            }
        }
        tokenCount += 1
        switch handler.onToken(token, logProbabilities: nil, emit: emit) {
        case .more: return .continue(forcing: [])
        case .stop: return finish(.stop)
        case .cancelled: return finish(.cancelled)
        }
    }

    private var emitter: (sending Generation) -> Bool {
        let continuation = continuation
        return {
            if case .terminated = continuation.yield($0) { return false }
            return true
        }
    }

    /// Ends the row as the generate loop ends: the handler's last events, then the info event.
    @discardableResult
    private func finish(_ reason: GenerateStopReason) -> BatchRowDecision {
        var stopReason = reason
        switch handler.onGenerationEnd(emit: emitter) {
        case .more: break
        case .stop: if stopReason != .cancelled { stopReason = .stop }
        case .cancelled: stopReason = .cancelled
        }
        let info = GenerateCompletionInfo(
            promptTokenCount: promptTokenCount, generationTokenCount: tokenCount,
            promptTime: promptTime,
            generationTime: Date.timeIntervalSinceReferenceDate - start, stopReason: stopReason)
        continuation.yield(handler.infoEvent(info))
        continuation.finish()
        isDone = true
        return .finish
    }
}

#endif  // canImport(FoundationModels)
#endif  // FoundationModelsIntegration
