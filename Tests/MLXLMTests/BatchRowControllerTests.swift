// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Testing

/// Chooses greedily, forcing `forcing` after each choice, and ends after `choices` choices.
private final class ForcingController: BatchRowController {
    let forcing: [Int]
    let choices: Int
    private(set) var chosen: [Int] = []

    init(forcing: [Int], choices: Int) {
        self.forcing = forcing
        self.choices = choices
    }

    func sample(logits: MLXArray) -> MLXArray? { argMax(logits, axis: -1) }

    func didSample(token: Int) -> BatchRowDecision {
        chosen.append(token)
        return chosen.count == choices ? .finish : .continue(forcing: forcing)
    }
}

/// `BatchGenerator`'s per-row controllers, on a tiny f32 Llama on the CPU.
@Suite(.serialized)
struct BatchRowControllerTests {

    private static func makeModel() -> LlamaModel {
        withRandomState(MLXRandom.RandomState(seed: 11)) {
            let model = LlamaModel(
                LlamaConfiguration(
                    hiddenSize: 64, hiddenLayers: 2, intermediateSize: 128, attentionHeads: 2,
                    rmsNormEps: 0.00001, vocabularySize: 100, kvHeads: 1))
            eval(model)
            return model
        }
    }

    private static let prompts = [
        [3, 14, 15, 92, 65],
        [35, 89, 79, 32, 38, 46, 26, 43, 38],
        [27, 18, 28],
    ]

    /// What a `ForcingController` chooses for `prompt`, decoded one token at a time with the
    /// model's own cache: feed the choice, then each forced token, and choose from the logits
    /// after the last.
    private static func reference(
        _ model: LlamaModel, prompt: [Int], forcing: [Int], choices: Int
    ) throws -> [Int] {
        let cache = try model.newCache(parameters: nil)
        func feed(_ tokens: [Int]) -> MLXArray {
            let input = MLXArray(tokens.map(Int32.init)).reshaped(1, tokens.count)
            return model(LMInput.Text(tokens: input), cache: cache, state: nil).logits[
                0..., -1, 0...]
        }
        _ = feed(Array(prompt.dropLast()))
        var logits = feed([prompt.last!])
        var chosen: [Int] = []
        while chosen.count < choices {
            let token = argMax(logits, axis: -1).item(Int.self)
            chosen.append(token)
            logits = feed([token])
            for forced in forcing { logits = feed([forced]) }
        }
        return chosen
    }

    /// Every response of `generator` until it's done, by uid.
    private static func drain(_ generator: BatchGenerator) throws -> [Int: [BatchGenerator
        .Response]]
    {
        var responses: [Int: [BatchGenerator.Response]] = [:]
        while true {
            let step = try generator.next()
            if step.isEmpty { return responses }
            for response in step { responses[response.uid, default: []].append(response) }
        }
    }

    /// Each controlled row chooses from the logits after its forced tokens, which it's fed one
    /// per step: read together (left-padded), or joining the batch as others finish.
    @Test(arguments: [(8, 8), (2, 1)])
    func choicesAndForcedTokensAreFedInOrder(completionBatchSize: Int, prefillBatchSize: Int)
        throws
    {
        try Stream.withNewDefaultStream(device: .cpu) {
            let model = Self.makeModel()
            let forcing = [[7, 8], [], [42]]
            let choices = [4, 6, 3]
            let controllers = zip(forcing, choices).map {
                ForcingController(forcing: $0, choices: $1)
            }
            let generator = BatchGenerator(
                model: model, completionBatchSize: completionBatchSize,
                prefillBatchSize: prefillBatchSize)
            let uids = try generator.insert(prompts: Self.prompts, controllers: controllers)
            let responses = try Self.drain(generator)

            for (row, uid) in uids.enumerated() {
                let expected = try Self.reference(
                    model, prompt: Self.prompts[row], forcing: forcing[row], choices: choices[row])
                #expect(controllers[row].chosen == expected, "row \(row)")
                // Responses report each token fed: every choice, each followed by its forced
                // tokens but the last; the last is where the controller ended it.
                let fed = expected.flatMap { [$0] + forcing[row] }.dropLast(forcing[row].count)
                #expect(responses[uid]?.map(\.token) == Array(fed), "row \(row)")
                #expect(responses[uid]?.last?.finishReason == "controller")
                #expect(responses[uid]?.dropLast().allSatisfy { $0.finishReason == nil } == true)
            }
        }
    }

    /// Rows without a controller sample as they would without the controlled rows beside them.
    @Test
    func rowsWithoutAControllerAreUnchanged() throws {
        try Stream.withNewDefaultStream(device: .cpu) {
            let model = Self.makeModel()
            func tokens(controlling: Bool) throws -> [[Int]] {
                let generator = BatchGenerator(model: model, maxTokens: 10)
                let controllers: [BatchRowController?] = [
                    nil, controlling ? ForcingController(forcing: [5], choices: 4) : nil, nil,
                ]
                let uids = try generator.insert(prompts: Self.prompts, controllers: controllers)
                let responses = try Self.drain(generator)
                return uids.map { responses[$0]?.map(\.token) ?? [] }
            }
            let plain = try tokens(controlling: false)
            let mixed = try tokens(controlling: true)
            #expect(mixed[0] == plain[0])
            #expect(mixed[2] == plain[2])
            #expect(plain[0].count == 10 && mixed[1].count == 7)
        }
    }
}
