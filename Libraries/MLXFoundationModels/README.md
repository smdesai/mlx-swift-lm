# MLXFoundationModels

An MLX adapter conforming to Apple's `FoundationModels.LanguageModel`. It provides `MLXLanguageModel` (analogous to `SystemLanguageModel`), usable directly with `LanguageModelSession`, so existing FoundationModels code (guided `@Generable` output, tool calling, streaming) works unchanged. Requires the macOS/iOS/visionOS 27.0 SDK.

## Usage

Build an `MLXLanguageModel` with the `#huggingFaceLanguageModel` macro and pass it to a `LanguageModelSession`.

```swift
import Foundation
import FoundationModels
import HuggingFace
import MLXFoundationModels
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import Tokenizers

if #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) {
    let model = #huggingFaceLanguageModel(
        configuration: LLMRegistry.qwen3_0_6b_4bit,
        capabilities: [.reasoning])
    let session = LanguageModelSession(model: model)

    let answer = try await session.respond(
        to: "I have three hours near the Loop in Chicago. Is the Art Institute or the Field Museum the better use of my time?")
    print(answer.content)
}
```

The macro synthesizes the `weightsLocation:` and `load:` parameters (Hugging Face download plus tokenizer loading) that you would otherwise pass to the `MLXLanguageModel` initializer by hand.

### Direct initializer

The macro above expands to the call below. Use the initializer directly to point `weightsLocation:` at your own on-disk directory or to swap `load:` for a different downloader or tokenizer.

```swift
import Foundation
import FoundationModels
import HuggingFace
import MLXFoundationModels
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import Tokenizers

if #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) {
    let model = MLXLanguageModel(
        configuration: LLMRegistry.qwen3_0_6b_4bit,
        capabilities: [.reasoning],
        weightsLocation: { id in
            let cache = HubCache.default
            guard let repo = Repo.ID(rawValue: id) else { return cache.cacheDirectory }
            if let commit = cache.resolveRevision(repo: repo, kind: .model, ref: "main"),
                let snapshot = try? cache.snapshotPath(repo: repo, kind: .model, commitHash: commit) {
                return snapshot
            }
            return cache.repoDirectory(repo: repo, kind: .model)
        },
        load: { configuration, progress in
            try await loadModelContainer(
                from: #hubDownloader(),
                using: #huggingFaceTokenizerLoader(),
                configuration: configuration,
                progress: progress)
        })
    let session = LanguageModelSession(model: model)
}
```

## Capabilities

Declare what a model may do with the `capabilities:` list at construction. Declaration is explicit: the adapter does not infer capabilities from the model id; it defaults to `[.guidedGeneration]`. A request that exceeds the declared capabilities fails with a typed error.

| Capability | What it enables |
|---|---|
| `.guidedGeneration` | Grammar-constrained output. Pass a `GenerationSchema` to `respond(to:schema:)` or a `@Generable` type to `respond(to:generating:)`, and the result always matches the schema. See [`MLXGuidedGeneration`](../MLXGuidedGeneration/README.md). |
| `.toolCalling` | Expose Swift `Tool`s to the model. |
| `.reasoning` | Run "thinking" models that emit a reasoning trace. |
| `.vision` | Accept image inputs. |

### The schema in the prompt

During guided generation, `MLXLanguageModel` adds the response schema, including its `@Guide` descriptions, to the session's system prompt, so the model knows what each property is for. To leave the prompt unchanged, pass `includeSchemaInPrompt: false`. The grammar enforces the structure either way, but including the schema directly gives the model more information about what it's generating.

Consider `includeSchemaInPrompt: false` when:
- The schema is large relative to the model's context. Every guided request carries the full schema JSON, which also adds prefill time before the first token.
- Your instructions or prompt already describe the response.
- You want to control the wording or placement within the transcript, such as in cases where multiple different schemas are used within a single session.

## Batching

Requests to one loaded model run one at a time by default: a request that arrives while another generates waits for it. Pass `batching:` to serve requests that overlap as one batch instead, such as several agents running at once:

```swift
let model = MLXLanguageModel(
    configuration: configuration,
    capabilities: [.guidedGeneration, .toolCalling],
    batching: .init(maxRows: 4, companionWait: .milliseconds(20)),
    weightsLocation: weightsLocation,
    load: load)
```

A request that arrives while others are waiting or generating joins one running batch as its own row, and leaves when it finishes. Every step of the batch reads all its rows' next tokens in one forward pass. Each request keeps its own sampling, grammar (typed answers and required tool calls), token budget, streamed text, usage and errors. With greedy sampling, a request writes what it writes alone.

- **Alone, as before.** A request that finds the model idle waits up to `companionWait` for others. If none arrives, it runs exactly as without batching.
- **Prompt reuse.** A row continues from the longest prompt snapshot it extends, as a request alone does, and its whole prompt is kept once the batch has read it. So an agent's next turn reads only what's new, batched or not. The store keeps two snapshots per row (at least four), so that interleaved conversations don't push each other's out.
- **What runs as a row.** Unconstrained text, typed answers and required tool calls, for prompts of tokens alone. Anything else (allowed tool calls, reasoning, images) runs alone between the batch's steps. Up to `maxRows` requests generate at once; the rest wait for a row to finish.
- **Prompts read together.** Rows that join in the same pause between steps have their prompts read as one batch. New prompts that start with the same 64 or more tokens, such as several requests to one agent, have what they share read once; each row then continues from its own copy. The rest is read as one batch: new prompts left-padded to the longest, and prompts that continue cached prefixes right-padded, with each row's padding then moved to its left. Prompts more than 64 tokens apart in length are read in separate batches. A batch's forward pass holds at most `prefillStepSize` tokens in all, as one prompt's does, so memory stays as it is for one. A prompt is read alone when its cache isn't a plain attention cache, such as LFM3's convolution state. Pass `readsPromptsTogether: false` to read every prompt alone before its row joins.
- **Which models.** A batch pads its rows, so only a model that rotates each row by its own position (`BatchPositionedModel`) is batched. These are listed in MLXLLM's and MLXVLM's `BatchPositionedModels.swift`, each checked by a test: in MLXLLM, Gemma 4, LFM3, Llama and Mistral, Qwen 2 and 3 (and Qwen 3 MoE), Gemma 1 to 3, Phi, the Olmo, GLM 4, Granite, Mixtral and others with plain attention; in MLXVLM, Gemma 3 and 4, LFM3-Omni, LFM2-VL, Qwen 2 and 2.5 VL, Idefics3, Mistral 3, Pixtral and FastVLM. Any other model, such as the hybrid Qwen 3.5 and Qwen 3 Next, runs every request alone, as without batching.

## Availability

`MLXLanguageModel` exposes an `availability` property — `.available`, `.downloading`, `.unavailable(...)` — for gating on model and download state.

## SwiftPM trait

`FoundationModelsIntegration` is the single SwiftPM trait that turns on the adapter, and it is enabled by default. It is the integration point: with it on, `MLXFoundationModels` provides the `MLXLanguageModel` bridge to `FoundationModels.LanguageModel`.

The full capabilities also require the macOS/iOS/visionOS 27.0 SDK. The bridge is guarded by both the trait and the SDK, so anything short of "trait on, 27.0 SDK" compiles `MLXFoundationModels` down to an empty module.

| Trait | SDK | What you get |
|---|---|---|
| On (default) | 27.0 | The full `MLXLanguageModel` adapter bridging to `FoundationModels.LanguageModel`. |
| On (default) | Older | Nothing; the adapter (and its download-progress observable) is compiled out. |
| Off (`.disableDefaultTraits`) | Any | Nothing compiled in. Use this for iOS-17-era consumers that want `MLXLLM` / `MLXLMCommon` without the adapter. |

## See also

To learn more about the `LanguageModel` protocol this adapter conforms to, see [Bring an LLM provider to the Foundation Models framework](https://www.youtube.com/watch?v=u06ZVpSl0J4) from WWDC26.
