// Copyright © 2026 Apple Inc.

import MLXLMCommon

// The MLXVLM models a batch can pad (`BatchPositionedModel`) for prompts of tokens alone: their
// attention rotates each row by its own `cache.ropeOffset` (M-RoPE: each row's offset, with no rope
// delta) and takes its mask from the cache, so a padded row reads and writes what it does alone.
// Each is checked in `BatchedPrefillTests.markedModelsWriteWhatTheyWriteAlone`; add a model here
// together with its case there. Any other model runs each request alone.

extension FastVLM: BatchPositionedModel {}
extension Gemma3: BatchPositionedModel {}
extension Gemma4: BatchPositionedModel {}
extension Gemma4Unified: BatchPositionedModel {}
extension GlmOcr: BatchPositionedModel {}
extension Idefics3: BatchPositionedModel {}
extension LFM2VL: BatchPositionedModel {}
extension LFM3Omni: BatchPositionedModel {}
extension Mistral3VLM: BatchPositionedModel {}
extension MuseGlimmer: BatchPositionedModel {}
extension PaliGemma: BatchPositionedModel {}
extension PixtralVLM: BatchPositionedModel {}
extension Qwen25VL: BatchPositionedModel {}
extension Qwen2VL: BatchPositionedModel {}
extension Qwen3VL: BatchPositionedModel {}
extension Qwen3VLMoE: BatchPositionedModel {}
