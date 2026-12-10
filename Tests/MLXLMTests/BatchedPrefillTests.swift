// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXVLM

/// Chooses greedily `choices` times, keeping the logits it chose from.
private final class Recorder: BatchRowController {
    let choices: Int
    private(set) var chosen: [Int] = []
    private(set) var logits: [MLXArray] = []

    init(choices: Int) { self.choices = choices }

    func sample(logits: MLXArray) -> MLXArray? {
        self.logits.append(logits)
        return argMax(logits, axis: -1)
    }

    func didSample(token: Int) -> BatchRowDecision {
        chosen.append(token)
        return chosen.count == choices ? .finish : .continue(forcing: [])
    }
}

/// `LlamaModel` without ``BatchPositionedModel``, as a model that rotates every row by the batch
/// cache's one offset is treated.
private final class Unpositioned: Module, LanguageModel {
    let inner: LlamaModel

    init(_ inner: LlamaModel) { self.inner = inner }

    func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        try inner.prepare(input, cache: cache, state: state, prefill: prefill)
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        inner(inputs, cache: cache)
    }

    func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try inner.newCache(parameters: parameters)
    }
}

/// `BatchGenerator`'s `.togetherWhereSafe` prompt reading: prompts that wait together are read as
/// one padded batch, new ones left-padded and ones continuing cached prefixes of other lengths
/// right-padded, and each row then writes what it writes alone. On a tiny f32 Llama (on the CPU)
/// and the tiny Gemma 4 of `Gemma4BatchedPaddingTests`, whose sliding window of 8 the prefixes,
/// suffixes and padding here pass.
@Suite(.serialized)
struct BatchedPrefillTests {

    /// A prompt: the tokens a cache already holds (none for a new prompt), and the tokens to read.
    struct Row {
        let prefix: [Int]
        let suffix: [Int]
    }

    enum Kind: String, CaseIterable, Sendable {
        case llama, gemma4
    }

    private static func llama() -> LlamaModel {
        withRandomState(MLXRandom.RandomState(seed: 11)) {
            let model = LlamaModel(
                LlamaConfiguration(
                    hiddenSize: 64, hiddenLayers: 2, intermediateSize: 128, attentionHeads: 2,
                    rmsNormEps: 0.00001, vocabularySize: 100, kvHeads: 1))
            eval(model)
            return model
        }
    }

    /// [sliding, sliding, full, sliding, sliding, full], the last two KV-shared, window 8.
    private static func gemma4() throws -> Gemma4 {
        let json = """
            {
                "text_config": {
                    "hidden_size": 64, "num_hidden_layers": 6, "intermediate_size": 128,
                    "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16,
                    "global_head_dim": 32, "vocab_size": 200, "vocab_size_per_layer_input": 200,
                    "num_kv_shared_layers": 2, "hidden_size_per_layer_input": 8,
                    "sliding_window": 8, "sliding_window_pattern": 3,
                    "max_position_embeddings": 4096
                },
                "vision_config": {
                    "num_hidden_layers": 1, "hidden_size": 16, "intermediate_size": 32,
                    "num_attention_heads": 2, "head_dim": 8, "position_embedding_size": 64
                }
            }
            """
        let config = try JSONDecoder().decode(
            MLXVLM.Gemma4Configuration.self, from: Data(json.utf8))
        let model = withRandomState(MLXRandom.RandomState(seed: 42)) { Gemma4(config) }
        eval(model)
        return model
    }

    private static func tokens(_ count: Int, seed: Int) -> [Int] {
        (0 ..< count).map { ($0 * 7 + seed * 13 + 3) % 97 }
    }

    private static func row(prefix: Int, suffix: Int, seed: Int) -> Row {
        let all = tokens(prefix + suffix, seed: seed)
        return Row(prefix: Array(all[..<prefix]), suffix: Array(all[prefix...]))
    }

    private static func feed(
        _ model: any LanguageModel, _ tokens: [Int], cache: [KVCache],
        state: LMOutput.State? = nil
    ) -> MLXArray {
        let input = MLXArray(tokens.map(Int32.init)).reshaped(1, tokens.count)
        return model(LMInput.Text(tokens: input), cache: cache, state: state).logits[
            0..., -1, 0...]
    }

    /// A cache holding `prefix`, read alone, as a prompt snapshot is.
    private static func prefixCache(_ model: any LanguageModel, _ prefix: [Int]) throws
        -> [KVCache]
    {
        let cache = try model.newCache(parameters: nil)
        if !prefix.isEmpty {
            _ = feed(model, prefix, cache: cache)
            eval(cache.flatMap { $0.innerState() })
        }
        return cache
    }

    /// What `row` writes alone, decoded with the model's own cache: its choices and the logits
    /// each came from. `state` is what the model continues a warm cache with, if it needs any.
    private static func alone(
        _ model: any LanguageModel, _ row: Row, choices: Int, state: LMOutput.State? = nil
    ) throws -> ([Int], [MLXArray]) {
        let cache = try prefixCache(model, row.prefix)
        if row.suffix.count > 1 {
            _ = feed(model, Array(row.suffix.dropLast()), cache: cache, state: state)
        }
        var logits = feed(model, [row.suffix.last!], cache: cache, state: state)
        var chosen: [Int] = []
        var seen: [MLXArray] = []
        while true {
            seen.append(logits)
            chosen.append(argMax(logits, axis: -1).item(Int.self))
            if chosen.count == choices { return (chosen, seen) }
            logits = feed(model, [chosen.last!], cache: cache, state: state)
        }
    }

    /// `rows` through one generator, inserted in `waves` (the rows of each wave join together,
    /// after the previous wave's first two steps); every row's recorder, the generator's reads,
    /// and the shared prefixes it read.
    private static func batched(
        _ model: any LanguageModel, _ waves: [[Row]], choices: Int, stepSize: Int,
        paddingLimit: Int = 64
    ) throws -> ([Recorder], [Int], [Int]) {
        let generator = BatchGenerator(
            model: model, completionBatchSize: 8, prefillBatchSize: 8, prefillStepSize: stepSize,
            promptReading: .togetherWhereSafe)
        generator.prefillPaddingLimit = paddingLimit
        var recorders: [Recorder] = []
        for (index, wave) in waves.enumerated() {
            let rows = wave.map { _ in Recorder(choices: choices) }
            recorders += rows
            try generator.insert(
                prompts: wave.map(\.suffix),
                caches: try wave.map { try prefixCache(model, $0.prefix) },
                controllers: rows)
            let steps = index == waves.count - 1 ? Int.max : 2
            var step = 0
            while step < steps, !(try generator.next()).isEmpty { step += 1 }
        }
        return (recorders, generator.promptGroupSizes, generator.sharedPrefixLengths)
    }

    private static func expectAlone(
        _ model: any LanguageModel, _ rows: [Row], _ recorders: [Recorder], choices: Int,
        tolerance: Float, _ label: String, state: LMOutput.State? = nil
    ) throws {
        for (index, (row, recorder)) in zip(rows, recorders).enumerated() {
            let (chosen, logits) = try alone(model, row, choices: choices, state: state)
            #expect(recorder.chosen == chosen, "\(label): row \(index)")
            for (step, (got, expected)) in zip(recorder.logits, logits).enumerated() {
                let drift = abs(got.asType(.float32) - expected.asType(.float32)).max().item(
                    Float.self)
                #expect(
                    drift < tolerance,
                    "\(label): row \(index), step \(step): logits differ by \(drift)")
            }
        }
    }

    /// Runs `body` with the model, Llama on the CPU and Gemma 4 (whose fused kernels need it) on
    /// the GPU, and the logits drift each allows.
    private static func withModel(
        _ kind: Kind, _ body: (any LanguageModel, Float) throws -> Void
    ) throws {
        switch kind {
        case .llama: try Stream.withNewDefaultStream(device: .cpu) { try body(llama(), 1e-4) }
        case .gemma4: try body(gemma4(), 1e-3)
        }
    }

    static let cases: [(String, [Row])] = [
        (
            "new prompts",
            [
                row(prefix: 0, suffix: 9, seed: 0), row(prefix: 0, suffix: 21, seed: 1),
                row(prefix: 0, suffix: 6, seed: 2),
            ]
        ),
        (
            "cached prefixes",
            [
                row(prefix: 13, suffix: 7, seed: 3), row(prefix: 4, suffix: 19, seed: 4),
                row(prefix: 20, suffix: 3, seed: 5),
            ]
        ),
        (
            "new and cached",
            [
                row(prefix: 0, suffix: 10, seed: 6), row(prefix: 9, suffix: 5, seed: 7),
                row(prefix: 15, suffix: 1, seed: 8),
            ]
        ),
        // One right-padded column to read, which a rotating cache mustn't write into its ring.
        (
            "one column",
            [row(prefix: 12, suffix: 2, seed: 25), row(prefix: 3, suffix: 1, seed: 26)]
        ),
    ]

    /// Rows that wait together are read as one batch, chunked, and each writes what it writes
    /// alone.
    @Test(arguments: Kind.allCases)
    func rowsReadTogetherWriteWhatTheyWriteAlone(kind: Kind) throws {
        try Self.withModel(kind) { model, tolerance in
            for (label, rows) in Self.cases {
                let (recorders, reads, _) = try Self.batched(model, [rows], choices: 6, stepSize: 4)
                #expect(reads == [rows.count], "\(kind) \(label): reads \(reads)")
                try Self.expectAlone(
                    model, rows, recorders, choices: 6, tolerance: tolerance, "\(kind) \(label)")
            }
        }
    }

    /// Rows that join a running batch together are read together, whatever rows are free.
    @Test(arguments: Kind.allCases)
    func rowsJoiningTogetherAreReadTogether(kind: Kind) throws {
        try Self.withModel(kind) { model, tolerance in
            let first = [
                Self.row(prefix: 0, suffix: 11, seed: 9), Self.row(prefix: 0, suffix: 8, seed: 10),
            ]
            let second = [
                Self.row(prefix: 12, suffix: 6, seed: 11),
                Self.row(prefix: 0, suffix: 14, seed: 12),
                Self.row(prefix: 3, suffix: 9, seed: 13),
            ]
            let (recorders, reads, _) = try Self.batched(
                model, [first, second], choices: 5, stepSize: 5)
            #expect(reads == [2, 3], "\(kind): reads \(reads)")
            try Self.expectAlone(
                model, first + second, recorders, choices: 5, tolerance: tolerance,
                "\(kind) joining")
        }
    }

    /// New prompts that start alike have what they share read once, then the rest together.
    @Test(arguments: Kind.allCases)
    func newPromptsSharingAPrefixReadItOnce(kind: Kind) throws {
        try Self.withModel(kind) { model, tolerance in
            let shared = Self.tokens(70, seed: 20)
            let rows = [
                Row(prefix: [], suffix: shared + Self.tokens(3, seed: 21)),
                Row(prefix: [], suffix: shared + Self.tokens(9, seed: 22)),
                Row(prefix: [], suffix: shared + Self.tokens(1, seed: 23)),
                Self.row(prefix: 0, suffix: 40, seed: 24),
            ]
            let (recorders, reads, sharedReads) = try Self.batched(
                model, [rows], choices: 5, stepSize: 16)
            #expect(sharedReads == [70], "\(kind): shared \(sharedReads)")
            #expect(reads == [4], "\(kind): reads \(reads)")
            try Self.expectAlone(
                model, rows, recorders, choices: 5, tolerance: tolerance, "\(kind) shared")
        }
    }

    /// Prompts further apart than `prefillPaddingLimit` are read apart.
    @Test
    func promptsFarApartAreReadApart() throws {
        try Self.withModel(.llama) { model, tolerance in
            let rows = [
                Self.row(prefix: 0, suffix: 5, seed: 14), Self.row(prefix: 0, suffix: 30, seed: 15),
                Self.row(prefix: 6, suffix: 6, seed: 16),
            ]
            let (recorders, reads, _) = try Self.batched(
                model, [rows], choices: 4, stepSize: 8, paddingLimit: 2)
            #expect(reads == [2, 1])
            try Self.expectAlone(
                model, rows, recorders, choices: 4, tolerance: tolerance, "far apart")
        }
    }

    /// A model that doesn't position each row by its own offset has each prompt read alone.
    @Test
    func aModelWithoutRowPositionsReadsEachPromptAlone() throws {
        try Stream.withNewDefaultStream(device: .cpu) {
            let model = Unpositioned(Self.llama())
            for (label, rows) in Self.cases {
                let (recorders, reads, _) = try Self.batched(model, [rows], choices: 4, stepSize: 4)
                #expect(reads == Array(repeating: 1, count: rows.count), "\(label): reads \(reads)")
                try Self.expectAlone(
                    model, rows, recorders, choices: 4, tolerance: 1e-4, "unpositioned \(label)")
            }
        }
    }

    // MARK: - Every positioned model

    /// A tiny model of a registered type, for `markedModelsWriteWhatTheyWriteAlone`.
    struct Marked: Sendable, CustomTestStringConvertible {
        let modelType: String
        let vlm: Bool
        /// The whole configuration.
        let configuration: String
        /// Whether `.togetherWhereSafe` pads its prompts: every cache is a plain attention cache.
        /// Otherwise each prompt is read alone and its row then joins the batch.
        let readsTogether: Bool
        /// The state key of the M-RoPE delta an M-RoPE model needs to continue a warm cache
        /// alone; a batch's rows of tokens alone are positioned without one.
        var ropeDeltasKey: String? = nil

        var testDescription: String { modelType }

        /// What a row of tokens alone continues its cache with: a rope delta of zero, as the
        /// model's `prepare` gives a prompt without images.
        var aloneState: LMOutput.State? {
            guard let ropeDeltasKey else { return nil }
            var state = LMOutput.State()
            state[LMOutput.Key<MLXArray>(ropeDeltasKey)] = MLXArray(Int32(0))
            return state
        }

        /// Two layers, four heads of 16 over two KV heads, a vocabulary of 128 (the prompts here
        /// use tokens below 97); `keys` override these.
        static func llm(_ modelType: String, _ keys: String = "", readsTogether: Bool = true)
            -> Marked
        {
            let base = """
                {
                  "hidden_size": 64, "num_hidden_layers": 2, "intermediate_size": 128,
                  "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
                  "vocab_size": 128, "rms_norm_eps": 1e-5, "layer_norm_eps": 1e-5,
                  "norm_eps": 1e-5, "rope_theta": 10000.0, "max_position_embeddings": 4096,
                  "tie_word_embeddings": true
                }
                """
            func object(_ json: String) -> [String: Any] {
                (try? JSONSerialization.jsonObject(with: Data(json.utf8))) as? [String: Any] ?? [:]
            }
            var configuration = object(base)
            configuration["model_type"] = modelType
            configuration.merge(object("{\(keys)}")) { $1 }
            let data = try! JSONSerialization.data(withJSONObject: configuration)
            return Marked(
                modelType: modelType, vlm: false,
                configuration: String(decoding: data, as: UTF8.self),
                readsTogether: readsTogether)
        }

        static func vlm(
            _ modelType: String, _ configuration: String, readsTogether: Bool = true,
            ropeDeltasKey: String? = nil
        ) -> Marked {
            Marked(
                modelType: modelType, vlm: true, configuration: configuration,
                readsTogether: readsTogether, ropeDeltasKey: ropeDeltasKey)
        }

        func model() async throws -> any LanguageModel {
            let data = Data(configuration.utf8)
            let model = try await withRandomState(MLXRandom.RandomState(seed: 7)) {
                if vlm {
                    try await VLMTypeRegistry.shared.createModel(
                        configuration: data, modelType: modelType)
                } else {
                    try await LLMTypeRegistry.shared.createModel(
                        configuration: data, modelType: modelType)
                }
            }
            model.train(false)
            // Weights a checkpoint replaces, in a dtype the GPU runs: Bitnet's weight scales
            // start as float64, which only the CPU converts.
            model.apply { $0.dtype == .float64 ? $0.asType(.float32, stream: .cpu) : $0 }
            eval(model)
            return model
        }
    }

    /// Qwen 2 / 2.5 VL's text keys, image tokens above the prompts' tokens.
    private static let qwenVLText = """
        "hidden_size": 64, "num_hidden_layers": 2, "intermediate_size": 128,
        "num_attention_heads": 4, "num_key_value_heads": 2, "rms_norm_eps": 1e-6,
        "vocab_size": 128, "max_position_embeddings": 4096, "rope_theta": 1000000.0,
        "rope_traditional": false, "tie_word_embeddings": false, "image_token_id": 124,
        "video_token_id": 125, "vision_start_token_id": 126, "vision_end_token_id": 127,
        "vision_token_id": 123, "rope_scaling": {"type": "mrope", "mrope_section": [2, 3, 3]}
        """

    /// Qwen 3 VL's image tokens above the prompts' tokens, and its vision keys.
    private static let qwen3VLTokensAndVision = """
        "image_token_id": 124, "video_token_id": 125, "vision_start_token_id": 126,
        "vision_end_token_id": 127, "vocab_size": 128,
        "vision_config": {
          "model_type": "qwen3_vl", "depth": 1, "hidden_size": 32, "intermediate_size": 64,
          "out_hidden_size": 64, "num_heads": 2, "patch_size": 16, "spatial_merge_size": 2,
          "temporal_patch_size": 2, "num_position_embeddings": 64,
          "deepstack_visual_indexes": [0]
        }
        """

    /// Qwen 3 VL's text keys.
    private static let qwen3VLText = """
        "hidden_size": 64, "num_hidden_layers": 2, "intermediate_size": 128,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "vocab_size": 128,
        "max_position_embeddings": 4096, "rms_norm_eps": 1e-6, "rope_theta": 100000.0,
        "rope_scaling": {"type": "default", "mrope_section": [4, 2, 2]}
        """

    /// Gemma 4's text keys: [sliding, sliding, full, sliding, sliding, full], the last two
    /// KV-shared, window 8, and the norm epsilon its fused decode path requires.
    private static let gemma4Text = """
        "rms_norm_eps": 1e-6, "num_hidden_layers": 6, "num_attention_heads": 2, "num_key_value_heads": 1,
        "head_dim": 16, "global_head_dim": 32, "vocab_size_per_layer_input": 128,
        "num_kv_shared_layers": 2, "hidden_size_per_layer_input": 8, "sliding_window": 8,
        "sliding_window_pattern": 3, "use_double_wide_mlp": false,
        "layer_types": [
          "sliding_attention", "sliding_attention", "full_attention", "sliding_attention",
          "sliding_attention", "full_attention"
        ]
        """

    /// One case per model in MLXLLM's and MLXVLM's `BatchPositionedModels.swift`.
    static let marked: [Marked] = [
        .llm(
            "afmoe",
            """
            "moe_intermediate_size": 32, "num_experts": 4, "num_experts_per_tok": 2,
            "num_shared_experts": 1, "num_dense_layers": 1, "sliding_window": 8,
            "layer_types": ["sliding_attention", "full_attention"]
            """),
        .llm("apertus"),
        .llm(
            "baichuan_m1",
            """
            "sliding_window": 8, "sliding_window_layers": [1], "conv_window": 2,
            "num_swa_attention_heads": 4, "num_swa_key_value_heads": 2
            """, readsTogether: false),
        .llm(
            "bailing_moe",
            """
            "moe_intermediate_size": 32, "num_experts": 4, "num_shared_experts": 1,
            "num_experts_per_tok": 2, "norm_topk_prob": true, "first_k_dense_replace": 1,
            "use_bias": false, "use_qkv_bias": false, "use_qk_norm": true,
            "partial_rotary_factor": 0.5, "moe_router_enable_expert_bias": false,
            "routed_scaling_factor": 1.0, "score_function": "sigmoid", "n_group": 2,
            "topk_group": 1
            """),
        .llm("bitnet"),
        .llm("cohere", #""logit_scale": 0.0625"#),
        .llm("deepseek_v2"),
        .llm(
            "deepseek_v3",
            """
            "moe_intermediate_size": 32, "n_routed_experts": 4, "n_shared_experts": 1,
            "num_experts_per_tok": 2, "n_group": 2, "topk_group": 1, "norm_topk_prob": true,
            "routed_scaling_factor": 1.0, "first_k_dense_replace": 1, "moe_layer_freq": 1,
            "q_lora_rank": 16, "kv_lora_rank": 16, "qk_rope_head_dim": 8,
            "qk_nope_head_dim": 8, "v_head_dim": 16, "attention_bias": false,
            "rope_scaling": {
              "type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32,
              "beta_fast": 32.0, "beta_slow": 1.0, "mscale": 1.0, "mscale_all_dim": 1.0
            }
            """),
        .llm("dory", #""tie_word_embeddings": false"#),
        .llm("ernie4_5", #""use_bias": false"#),
        .llm("exaone4"),
        .llm("gemma"),
        .llm(
            "gemma2",
            """
            "attn_logit_softcapping": 50.0, "final_logit_softcapping": 30.0,
            "query_pre_attn_scalar": 16, "sliding_window": 8
            """),
        .llm(
            "gemma3_text",
            #""sliding_window": 8, "sliding_window_pattern": 2, "query_pre_attn_scalar": 16"#),
        // [sliding, full, sliding, full], the last two KV-shared, window 8.
        .llm(
            "gemma3n",
            """
            "num_hidden_layers": 4, "rms_norm_eps": 1e-6, "num_kv_shared_layers": 2,
            "vocab_size_per_layer_input": 128, "sliding_window": 8,
            "rope_local_base_freq": 10000.0, "rope_theta": 1000000.0,
            "final_logit_softcapping": 30.0,
            "layer_types": [
              "sliding_attention", "full_attention", "sliding_attention", "full_attention"
            ],
            "activation_sparsity_pattern": [0.95, 0.0, 0.0, 0.0],
            "hidden_size_per_layer_input": 8, "altup_num_inputs": 4, "altup_coef_clip": 120.0,
            "altup_correct_scale": true, "altup_active_idx": 0, "laurel_rank": 8
            """),
        .llm("gemma4", gemma4Text),
        .llm("gemma4_text", gemma4Text),
        .llm("glm4", #""attention_bias": false, "partial_rotary_factor": 0.5"#),
        .llm(
            "glm4_moe",
            """
            "moe_intermediate_size": 32, "norm_topk_prob": true, "n_group": 2,
            "topk_group": 1, "n_shared_experts": 1, "n_routed_experts": 4,
            "routed_scaling_factor": 1.0, "num_experts_per_tok": 2,
            "first_k_dense_replace": 1, "use_qk_norm": true, "attention_bias": false,
            "partial_rotary_factor": 0.5
            """),
        .llm(
            "glm4_moe_lite",
            """
            "moe_intermediate_size": 32, "n_shared_experts": 1, "n_routed_experts": 4,
            "routed_scaling_factor": 1.0, "kv_lora_rank": 16, "q_lora_rank": 16,
            "qk_rope_head_dim": 8, "qk_nope_head_dim": 8, "v_head_dim": 16,
            "norm_topk_prob": true, "n_group": 2, "topk_group": 1, "num_experts_per_tok": 2,
            "first_k_dense_replace": 1, "attention_bias": false, "partial_rotary_factor": 1.0,
            "num_nextn_predict_layers": 0
            """),
        .llm(
            "gpt_oss",
            """
            "num_local_experts": 4, "num_experts_per_tok": 2, "sliding_window": 8,
            "layer_types": ["sliding_attention", "full_attention"]
            """),
        .llm(
            "granite",
            """
            "logits_scaling": 1.0, "embedding_multiplier": 1.0, "attention_multiplier": 0.25,
            "residual_multiplier": 1.0, "attention_bias": false, "mlp_bias": false
            """),
        .llm("helium"),
        .llm("hunyuan_v1_dense"),
        .llm("internlm2"),
        .llm("lfm2"),
        .llm(
            "lfm3",
            """
            "num_hidden_layers": 4, "sliding_window": 8,
            "layer_types": ["conv", "full_attention", "conv", "sliding_attention"]
            """, readsTogether: false),
        .llm(
            "lille-130m",
            #""block_size": 4096, "n_embd": 64, "n_head": 4, "n_kv_heads": 2, "n_layer": 2"#),
        .llm("llama"),
        .llm(
            "mellum",
            """
            "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
            "sliding_window": 8, "layer_types": ["sliding_attention", "full_attention"],
            "mlp_layer_types": ["sparse", "dense"],
            "rope_parameters": {
              "full_attention": {
                "rope_type": "yarn", "rope_theta": 500000.0, "factor": 4.0,
                "original_max_position_embeddings": 32, "beta_fast": 32.0, "beta_slow": 1.0
              },
              "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0}
            }
            """),
        .llm("mimo"),
        .llm(
            "mimo_v2_flash",
            """
            "num_experts_per_tok": 2, "hybrid_layer_pattern": [1, 0], "moe_layer_freq": [0, 1],
            "add_swa_attention_sink_bias": true, "add_full_attention_sink_bias": false,
            "sliding_window_size": 8, "moe_intermediate_size": 32, "n_routed_experts": 4,
            "n_shared_experts": 1, "routed_scaling_factor": 1.0, "topk_method": "noaux_tc",
            "scoring_func": "sigmoid", "norm_topk_prob": true, "n_group": 1, "topk_group": 1,
            "layernorm_epsilon": 1e-5, "swa_rope_theta": 10000.0,
            "swa_num_attention_heads": 4, "swa_num_key_value_heads": 2, "v_head_dim": 16,
            "swa_head_dim": 16, "swa_v_head_dim": 16, "partial_rotary_factor": 0.5
            """),
        .llm("minicpm"),
        .llm(
            "minimax",
            """
            "intermediate_size": 32, "num_local_experts": 4, "num_experts_per_tok": 2,
            "shared_intermediate_size": 32, "rotary_dim": 8, "scoring_func": "sigmoid",
            "use_qk_norm": true
            """),
        .llm(
            "mistral3",
            """
            "rope_parameters": {
              "rope_theta": 10000.0, "llama_4_scaling_beta": 0.5,
              "original_max_position_embeddings": 4
            }
            """),
        .llm("mixtral"),
        .llm("nanbeige"),
        .llm("nanochat"),
        .llm("olmo2"),
        .llm("olmo3", #""sliding_window": 8"#),
        .llm("olmoe", #""num_experts": 4, "num_experts_per_tok": 2"#),
        .llm("openelm", #""model_dim": 64, "num_transformer_layers": 2, "ffn_dim_divisor": 8"#),
        .llm("phi", #""partial_rotary_factor": 0.5"#),
        .llm("phi3", #""original_max_position_embeddings": 4096"#),
        .llm(
            "phimoe",
            """
            "original_max_position_embeddings": 4096, "num_local_experts": 4,
            "num_experts_per_tok": 2
            """),
        .llm("qwen2"),
        .llm("qwen3"),
        .llm(
            "qwen3_moe",
            """
            "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
            "decoder_sparse_step": 1, "mlp_only_layers": [], "norm_topk_prob": true
            """),
        .llm("smollm3"),
        .llm("starcoder2"),
        .vlm(
            "fastvlm",
            """
            {
              "model_type": "fastvlm", "hidden_size": 16, "num_hidden_layers": 1,
              "intermediate_size": 32, "num_attention_heads": 2, "num_key_value_heads": 1,
              "vocab_size": 128, "eos_token_id": 127, "mm_projector_type": "mlp2x_gelu",
              "mm_hidden_size": 16, "tokenizer_model_max_length": 1024,
              "tokenizer_padding_side": "right",
              "vision_config": {
                "cls_ratio": 1, "down_patch_size": 3, "down_stride": 2,
                "downsamples": [false, false], "embed_dims": [16, 16], "hidden_size": 16,
                "image_size": 128, "intermediate_size": 32, "layers": [1, 1],
                "layer_scale_init_value": 0.00001, "mlp_ratios": [2, 2], "num_classes": 16,
                "patch_size": 99, "pos_embs_shapes": [null, null], "projection_dim": 16,
                "repmixer_kernel_size": 3, "token_mixers": ["repmixer", "repmixer"]
              }
            }
            """),
        .vlm(
            "gemma3",
            """
            {
              "model_type": "gemma3", "mm_tokens_per_image": 4,
              "text_config": {
                "model_type": "gemma3_text", "hidden_size": 16, "num_hidden_layers": 6,
                "intermediate_size": 32, "num_attention_heads": 2, "num_key_value_heads": 1,
                "head_dim": 8, "query_pre_attn_scalar": 8, "sliding_window": 8
              },
              "vision_config": {
                "model_type": "siglip_vision_model", "num_hidden_layers": 1, "hidden_size": 16,
                "intermediate_size": 32, "num_attention_heads": 2, "patch_size": 2,
                "image_size": 8
              }
            }
            """),
        .vlm(
            "gemma4",
            """
            {
              "text_config": {
                "hidden_size": 64, "num_hidden_layers": 6, "intermediate_size": 128,
                "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16,
                "global_head_dim": 32, "vocab_size": 200, "vocab_size_per_layer_input": 200,
                "num_kv_shared_layers": 2, "hidden_size_per_layer_input": 8,
                "sliding_window": 8, "sliding_window_pattern": 3,
                "max_position_embeddings": 4096
              },
              "vision_config": {
                "num_hidden_layers": 1, "hidden_size": 16, "intermediate_size": 32,
                "num_attention_heads": 2, "head_dim": 8, "position_embedding_size": 64
              }
            }
            """),
        .vlm(
            "gemma4_unified",
            """
            {
              "model_type": "gemma4_unified", "vocab_size": 128, "image_token_id": 124,
              "audio_token_id": 125, "video_token_id": 126, "boi_token_id": 120,
              "eoi_token_id": 121, "boa_token_id": 122, "eoa_token_id": 123,
              "text_config": {
                "model_type": "gemma4_unified_text", "hidden_size": 64, "num_hidden_layers": 2,
                "intermediate_size": 128, "num_attention_heads": 2, "num_key_value_heads": 1,
                "num_global_key_value_heads": 1, "head_dim": 16, "global_head_dim": 32,
                "vocab_size": 128, "sliding_window": 8, "sliding_window_pattern": 2,
                "use_double_wide_mlp": false,
                "layer_types": ["sliding_attention", "full_attention"]
              },
              "vision_config": null, "audio_config": null
            }
            """),
        .vlm(
            "glm_ocr",
            """
            {
              "model_type": "glm_ocr", "vocab_size": 128, "image_token_id": 124,
              "video_token_id": 125, "image_start_token_id": 126, "hidden_size": 64,
              "text_config": {
                "hidden_size": 64, "num_hidden_layers": 2, "intermediate_size": 128,
                "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
                "vocab_size": 128, "rms_norm_eps": 1e-5, "tie_word_embeddings": false,
                "rope_parameters": {
                  "mrope_section": [4, 2, 2], "rope_theta": 10000.0,
                  "partial_rotary_factor": 1.0
                }
              },
              "vision_config": {
                "depth": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2,
                "patch_size": 16, "out_hidden_size": 64, "spatial_merge_size": 2,
                "temporal_patch_size": 2, "in_channels": 3, "rms_norm_eps": 1e-5
              }
            }
            """, ropeDeltasKey: "glmocr.ropeDeltas"),
        .vlm(
            "idefics3",
            """
            {
              "model_type": "idefics3", "vocab_size": 128, "image_token_id": 127,
              "scale_factor": 2,
              "text_config": {
                "model_type": "llama", "hidden_size": 32, "num_hidden_layers": 2,
                "intermediate_size": 64, "num_attention_heads": 4, "num_key_value_heads": 2,
                "rms_norm_eps": 1e-5, "vocab_size": 128, "rope_theta": 10000.0
              },
              "vision_config": {
                "model_type": "idefics3_vision", "hidden_size": 16, "num_hidden_layers": 1,
                "intermediate_size": 32, "num_attention_heads": 2, "patch_size": 4,
                "image_size": 16
              }
            }
            """),
        .vlm(
            "lfm2_vl",
            """
            {
              "model_type": "lfm2_vl", "image_token_id": 127, "downsample_factor": 2,
              "projector_hidden_size": 16, "projector_use_layernorm": false,
              "text_config": {
                "model_type": "lfm2", "vocab_size": 128, "hidden_size": 32,
                "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
                "intermediate_size": 64, "block_dim": 32, "block_multiple_of": 8,
                "block_auto_adjust_ff_dim": false,
                "layer_types": ["full_attention", "full_attention"]
              },
              "vision_config": {
                "model_type": "siglip2_vision_model", "hidden_size": 16,
                "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2,
                "num_channels": 3, "num_patches": 16, "patch_size": 2, "layer_norm_eps": 1e-6
              }
            }
            """),
        .vlm(
            "lfm3_omni",
            """
            {
              "model_type": "lfm3_omni",
              "text_config": {
                "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 4,
                "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
                "vocab_size": 128, "conv_L_cache": 3, "sliding_window": 4,
                "layer_types": ["conv", "full_attention", "conv", "sliding_attention"],
                "rope_parameters": {
                  "full_attention": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.5},
                  "sliding_attention": {"rope_theta": 10000}
                }
              },
              "vision_config": {
                "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 2,
                "num_attention_heads": 2, "num_key_value_heads": 1, "patch_size": 2,
                "layer_types": ["conv", "full_attention"]
              },
              "audio_encoder_config": {
                "conv_channels": 8, "hidden_size": 16, "num_mel_bins": 16, "sliding_window": 4,
                "text_config": {
                  "hidden_size": 16, "intermediate_size": 48, "num_hidden_layers": 2,
                  "num_attention_heads": 2, "num_key_value_heads": 1, "norm_eps": 1e-5,
                  "conv_L_cache": 3, "block_multiple_of": 16,
                  "layer_types": ["conv", "full_attention"]
                }
              },
              "depth_config": {
                "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1,
                "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8,
                "vocab_size": 1, "layer_types": ["full_attention"], "use_sandwich_norm": false,
                "rope_parameters": {"full_attention": {"rope_theta": 1000000.0}}
              },
              "projector_hidden_size": 32, "num_codebooks": 2, "codebook_size": 5,
              "audio_eos_code": 4, "maskgit_schedule": [1, 1],
              "image_token_id": 120, "video_token_id": 121, "audio_token_id": 122,
              "audio_out_token_id": 123, "audio_start_token_id": 110, "text_end_token_id": 111,
              "mixed_start_token_id": 112, "eos_token_id": [113, 111]
            }
            """, readsTogether: false),
        .vlm(
            "mistral3",
            """
            {
              "model_type": "mistral3", "image_token_index": 127, "spatial_merge_size": 1,
              "vision_feature_layer": -1,
              "text_config": {
                "model_type": "mistral", "hidden_size": 32, "num_hidden_layers": 2,
                "intermediate_size": 64, "num_attention_heads": 2, "num_key_value_heads": 1,
                "head_dim": 16, "rms_norm_eps": 1e-5, "vocab_size": 128,
                "max_position_embeddings": 512,
                "rope_parameters": {
                  "rope_theta": 10000.0, "llama_4_scaling_beta": 0.5,
                  "original_max_position_embeddings": 4
                }
              },
              "vision_config": {
                "model_type": "pixtral", "hidden_size": 32, "num_hidden_layers": 1,
                "num_attention_heads": 2, "intermediate_size": 64, "patch_size": 8,
                "image_size": 32
              }
            }
            """),
        // [sliding, full], window 8.
        .vlm(
            "muse_glimmer",
            """
            {
              "model_type": "muse_glimmer", "image_token_id": 124, "video_token_id": 125,
              "out_hidden_size": 64, "projector_hidden_size": 32,
              "text_config": {
                "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
                "num_key_value_heads": 2, "head_dim": 8, "intermediate_size": 64,
                "sliding_window": 8, "vocab_size": 128,
                "rope_parameters": {"rope_theta": 500000.0}
              },
              "vision_config": {
                "hidden_size": 16, "intermediate_size": 32, "num_attention_heads": 2,
                "num_hidden_layers": 1, "patch_size": 14, "patch_temporal": 2, "merge_size": 2,
                "pos_emb_height": 32, "pos_emb_width": 32
              }
            }
            """),
        .vlm(
            "paligemma",
            """
            {
              "model_type": "paligemma", "vocab_size": 128, "ignore_index": -100,
              "image_token_index": 127, "hidden_size": 32, "pad_token_id": 126,
              "text_config": {
                "model_type": "gemma", "hidden_size": 32, "num_hidden_layers": 2,
                "intermediate_size": 64, "num_attention_heads": 4, "num_key_value_heads": 2,
                "vocab_size": 128
              },
              "vision_config": {
                "model_type": "siglip_vision_model", "hidden_size": 16, "num_hidden_layers": 1,
                "intermediate_size": 32, "num_attention_heads": 2, "patch_size": 2,
                "projection_dim": 32, "image_size": 8
              }
            }
            """),
        .vlm(
            "pixtral",
            """
            {
              "model_type": "pixtral", "vocab_size": 128, "image_token_index": 127,
              "text_config": {
                "model_type": "mistral", "hidden_size": 32, "num_hidden_layers": 2,
                "intermediate_size": 64, "num_attention_heads": 4, "num_key_value_heads": 2,
                "head_dim": 8, "rms_norm_eps": 1e-5, "vocab_size": 128, "rope_theta": 10000.0,
                "use_qk_norm": true
              },
              "vision_config": {
                "model_type": "pixtral", "hidden_size": 16, "num_hidden_layers": 1,
                "num_attention_heads": 2, "intermediate_size": 32, "patch_size": 4,
                "image_size": 8
              }
            }
            """),
        .vlm(
            "qwen2_vl",
            """
            {
              "model_type": "qwen2_vl", \(qwenVLText),
              "vision_config": {
                "depth": 1, "embed_dim": 32, "hidden_size": 64, "num_heads": 2,
                "patch_size": 16, "mlp_ratio": 2.0, "spatial_patch_size": 16,
                "spatial_merge_size": 2, "temporal_patch_size": 2, "in_channels": 3
              }
            }
            """),
        .vlm(
            "qwen2_5_vl",
            """
            {
              "model_type": "qwen2_5_vl", \(qwenVLText), "sliding_window": 32768,
              "use_sliding_window": false, "max_window_layers": 2,
              "vision_config": {
                "depth": 1, "hidden_size": 32, "intermediate_size": 64, "out_hidden_size": 64,
                "num_heads": 2, "patch_size": 16, "spatial_patch_size": 16,
                "spatial_merge_size": 2, "temporal_patch_size": 2, "window_size": 64,
                "fullatt_block_indexes": [0], "tokens_per_second": 2, "in_chans": 3
              }
            }
            """),
        .vlm(
            "qwen3_vl",
            """
            {
              "model_type": "qwen3_vl", \(qwen3VLTokensAndVision),
              "text_config": {"model_type": "qwen3_vl", \(qwen3VLText)}
            }
            """, ropeDeltasKey: "qwen35vl.ropeDeltas"),
        .vlm(
            "qwen3_vl_moe",
            """
            {
              "model_type": "qwen3_vl_moe", \(qwen3VLTokensAndVision),
              "text_config": {
                "model_type": "qwen3_vl_moe", \(qwen3VLText), "num_experts": 4,
                "num_experts_per_tok": 2, "decoder_sparse_step": 1, "mlp_only_layers": [],
                "moe_intermediate_size": 32, "shared_expert_intermediate_size": 32
              }
            }
            """, ropeDeltasKey: "qwen3VLMoE.ropeDeltas"),
    ]

    /// Every model marked ``BatchPositionedModel``, tiny and on the GPU: rows read together, or
    /// read alone and joined, write what they write alone, in every case above. A model that
    /// rotates each row by the batch cache's one offset fails the cases with cached prefixes:
    /// PaliGemma's logits, so padded, differ by more than 1.
    @Test(arguments: marked)
    func markedModelsWriteWhatTheyWriteAlone(_ marked: Marked) async throws {
        let model = try await marked.model()
        #expect(model is BatchPositionedModel, "\(marked.modelType) is not a BatchPositionedModel")
        for (label, rows) in Self.cases {
            let (recorders, reads, _) = try Self.batched(model, [rows], choices: 5, stepSize: 4)
            let expected = marked.readsTogether ? [rows.count] : rows.map { _ in 1 }
            #expect(reads == expected, "\(marked.modelType) \(label): reads \(reads)")
            try Self.expectAlone(
                model, rows, recorders, choices: 5, tolerance: 1e-3,
                "\(marked.modelType) \(label)", state: marked.aloneState)
        }
    }
}
