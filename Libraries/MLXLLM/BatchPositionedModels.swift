// Copyright © 2026 Apple Inc.

import MLXLMCommon

// The MLXLLM models a batch can pad (`BatchPositionedModel`): their attention rotates each row by
// its own `cache.ropeOffset` and takes its mask from the cache, so a padded row reads and writes
// what it does alone. Each is checked in `BatchedPrefillTests.markedModelsWriteWhatTheyWriteAlone`;
// add a model here together with its case there. Any other model runs each request alone.

extension AfMoEModel: BatchPositionedModel {}
extension ApertusModel: BatchPositionedModel {}
extension BaichuanM1Model: BatchPositionedModel {}
extension BailingMoeModel: BatchPositionedModel {}
extension BitnetModel: BatchPositionedModel {}
extension CohereModel: BatchPositionedModel {}
extension DeepseekV2Model: BatchPositionedModel {}
extension DeepseekV3Model: BatchPositionedModel {}
extension DoryModel: BatchPositionedModel {}
extension Ernie45Model: BatchPositionedModel {}
extension Exaone4Model: BatchPositionedModel {}
extension GLM4MoELiteModel: BatchPositionedModel {}
extension GLM4MoEModel: BatchPositionedModel {}
extension GLM4Model: BatchPositionedModel {}
extension GPTOSSModel: BatchPositionedModel {}
extension Gemma2Model: BatchPositionedModel {}
extension Gemma3TextModel: BatchPositionedModel {}
extension Gemma3nTextModel: BatchPositionedModel {}
extension Gemma4Model: BatchPositionedModel {}
extension Gemma4TextModel: BatchPositionedModel {}
extension GemmaModel: BatchPositionedModel {}
extension GraniteModel: BatchPositionedModel {}
extension HeliumModel: BatchPositionedModel {}
extension HunyuanModel: BatchPositionedModel {}
extension InternLM2Model: BatchPositionedModel {}
extension LFM2Model: BatchPositionedModel {}
extension LFM3Model: BatchPositionedModel {}
extension Lille130mModel: BatchPositionedModel {}
extension LlamaModel: BatchPositionedModel {}
extension MellumModel: BatchPositionedModel {}
extension MiMoModel: BatchPositionedModel {}
extension MiMoV2FlashModel: BatchPositionedModel {}
extension MiniCPMModel: BatchPositionedModel {}
extension MiniMaxModel: BatchPositionedModel {}
extension Mistral3TextModel: BatchPositionedModel {}
extension MixtralModel: BatchPositionedModel {}
extension NanbeigeModel: BatchPositionedModel {}
extension NanoChatModel: BatchPositionedModel {}
extension Olmo2Model: BatchPositionedModel {}
extension Olmo3Model: BatchPositionedModel {}
extension OlmoEModel: BatchPositionedModel {}
extension OpenELMModel: BatchPositionedModel {}
extension Phi3Model: BatchPositionedModel {}
extension PhiMoEModel: BatchPositionedModel {}
extension PhiModel: BatchPositionedModel {}
extension Qwen2Model: BatchPositionedModel {}
extension Qwen3MoEModel: BatchPositionedModel {}
extension Qwen3Model: BatchPositionedModel {}
extension SmolLM3Model: BatchPositionedModel {}
extension Starcoder2Model: BatchPositionedModel {}
